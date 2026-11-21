"""Grade solver answers with an open Swiss AI grader (/chat/completions).

One request per (answer, exam question) (prompt p3v2): every request carries the
whole exam, reference solution and answer, plus the rubric of one question.
Inputs come from the workspace (questions, supporting material, reference
solution, rubric) and runs/baseline/run_index.json (answers). Each question's
grade is validated with the toolkit's exam_common; when all questions of an
answer are graded, they are combined into one grade, validated again, and
written with per-question requests, raw responses, timing and token metadata to
results/<harness_version>/<exam>/<answer_run_id>/<grader_tag>/.
Nothing is ever overwritten (every attempt keeps its own files); --check builds
all requests offline.
"""
import argparse
import base64
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'grading_toolkit'))
import exam_common as ec  # noqa: E402  (toolkit validation, strict JSON, no-overwrite writes)
from baseline_harness import api  # noqa: E402  (same request function as the solver stage)

GRADER_MODEL = 'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro'
GRADER_NAME = 'kimi-k3.1-pro'
# Fixed for a whole study; any change needs a new --label (fresh folder).
# Output budget includes reasoning and the final JSON grade.
GRADER_SETTINGS = {'temperature': 0, 'max_tokens': 32768, 'response_format': {'type': 'json_object'}}
SEND_IMAGES = True
# Transport only: the reply is streamed token by token and reassembled into the usual response.
# Streaming keeps the connection active while reasoning and grade tokens arrive.
STREAM = True
RENDER_VERSION = 'render_v2'  # bump when the request-building code below changes (v2: one request per question)
SYSTEM_PROMPT = ROOT / 'prompts/03_grading_system.txt'
USER_TEMPLATE = ROOT / 'prompts/03_grading_user.txt'
RUBRIC_FIELDS = ('rubric_item', 'rubric_name', 'max_points', 'allowed_points', 'description', 'levels',
                 'accepted_alternatives', 'common_errors', 'notes', 'correct_option', 'correct_answer')
RUBRIC_FILES = ('rubric.json', 'rubric_manifest.json', 'Rubrics/rubric.pdf',
                'Inputs/reference_solution.txt', 'exam_profile.json', 'exam_config.json')
PLACEHOLDER = re.compile(r'\{\{([A-Z_]+)\}\}')
APPROVED_HOSTS = ('api.swissai.svc.cscs.ch', 'serving.swissai.svc.cscs.ch')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_json(value):
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rel(path):
    return path.resolve().relative_to(ROOT).as_posix()


def strip_header(text):
    return '\n'.join(line for line in text.splitlines() if not line.lstrip().startswith('#')).strip()


def prompt_version():
    versions = {re.search(r'\(version (p3v\d+)\)', p.read_text(encoding='utf-8')).group(1)
                for p in (SYSTEM_PROMPT, USER_TEMPLATE)}
    if len(versions) != 1:
        raise ValueError('System prompt and user template carry different versions.')
    return versions.pop()


def rubric_version(workspace, section):
    """Return the rubric version whose recorded hashes all match this workspace."""
    matches = []
    for path in sorted((ROOT / 'rubric_versions').glob('*.json')):
        record = read_json(path)
        files = record.get(section, {}).get(workspace.name)
        if files and all(sha_bytes((workspace / f).read_bytes()) == h for f, h in files.items()):
            matches.append((record['rubric_version'], files))
    if len(matches) != 1:
        raise ValueError(f'{workspace.name}: rubric files match no recorded rubric version '
                         '(changed rubric? record rubric_v2 first).')
    return matches[0]


def load_exam(workspace):
    """Workspace inputs for grading; checks that rubric.json and the manifest agree."""
    profile = read_json(workspace / 'exam_profile.json')
    rubric = read_json(workspace / 'rubric.json')
    config = ec.load_config(workspace / 'exam_config.json')
    order = [(i['rubric_item'], i['rubric_name'], ec.number(i['max_points'], 'max_points')) for i in rubric['items']]
    if order != [(i.label, i.name, i.maximum) for i in config.items]:
        raise ValueError(f'{workspace.name}: rubric.json and rubric_manifest.json differ in items or order.')
    inputs = workspace / 'Inputs'
    supporting = ''
    if profile.get('supporting_text'):
        supporting = (inputs / profile['supporting_text']).read_text(encoding='utf-8')
    images = []
    if SEND_IMAGES:
        for entry in profile.get('images', []):
            raw = (inputs / entry['path']).read_bytes()
            mime = 'image/png' if raw.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg' if raw.startswith(b'\xff\xd8\xff') else None
            if mime is None:
                raise ValueError('Images must be PNG or JPEG.')
            images.append({'name': Path(entry['path']).name, 'description': entry.get('description', ''),
                           'mime': mime, 'data': raw})
    # One grading request per question: the profile's questions must match the rubric's parts, in order.
    parts = list(dict.fromkeys(i['part_id'] for i in rubric['items']))
    if [q['part_id'] for q in profile['questions']] != parts:
        raise ValueError(f'{workspace.name}: exam_profile questions and rubric parts differ.')
    return {'workspace': workspace, 'profile': profile, 'rubric': rubric, 'config': config,
            'questions': (inputs / 'questions.txt').read_text(encoding='utf-8'),
            'reference': (inputs / 'reference_solution.txt').read_text(encoding='utf-8'),
            'supporting': supporting, 'images': images}


def fill(template, values):
    """Single pass: inserted text is never scanned for placeholders again."""
    missing = set(PLACEHOLDER.findall(template)) - set(values)
    if missing:
        raise ValueError(f'Unfilled placeholders: {sorted(missing)}')
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def build_request(exam, answer, question):
    """Request for one question of one answer. Returns (payload sent to the API,
    payload stored on disk with image bytes replaced by hashes)."""
    system = strip_header(SYSTEM_PROMPT.read_text(encoding='utf-8'))
    template = strip_header(USER_TEMPLATE.read_text(encoding='utf-8'))
    if PLACEHOLDER.search(system):
        raise ValueError('The grading system prompt must not contain placeholders.')
    items = [i for i in exam['rubric']['items'] if i['part_id'] == question['part_id']]
    values = {
        'COURSE_NAME': exam['profile']['exam_title'],
        'GRADING_NOTES': exam['profile'].get('grading_notes', ''),
        'QUESTIONS': exam['questions'].strip(),
        'SUPPORTING_MATERIAL': (f"<supporting_material>\n{exam['supporting'].strip()}\n</supporting_material>\n\n"
                                if exam['supporting'] else ''),
        'REFERENCE_SOLUTION': exam['reference'].strip(),
        'ANSWER': answer,
        'QUESTION_ID': question['part_id'],
        'QUESTION_TEXT': question['question_text'].strip(),
        'RUBRIC': json.dumps([{k: i[k] for k in RUBRIC_FIELDS if k in i} for i in items], ensure_ascii=False, indent=1),
        'CRITERIA_LIST': '\n'.join(f"{i['rubric_item']} | {i['rubric_name']} | {i['max_points']}" for i in items),
    }
    if not exam['images']:
        content = stored = fill(template, values)
    else:
        # Figures go directly after the supporting-material block.
        head, tail = template.split('{{SUPPORTING_MATERIAL}}', 1)
        before = fill(head + '{{SUPPORTING_MATERIAL}}', values)
        content, stored = [{'type': 'text', 'text': before}], [{'type': 'text', 'text': before}]
        for image in exam['images']:
            label = {'type': 'text', 'text': f"Figure supplied with the supporting material: {image['name']} "
                                             f"({image['description']})"}
            url = f"data:{image['mime']};base64,{base64.b64encode(image['data']).decode('ascii')}"
            content += [label, {'type': 'image_url', 'image_url': {'url': url}}]
            stored += [label, {'type': 'image_url', 'image_url': {'url': f"sha256:{sha_bytes(image['data'])}"}}]
        after = fill(tail, values)
        content.append({'type': 'text', 'text': after})
        stored.append({'type': 'text', 'text': after})
    def payload(user):
        return {'model': GRADER_MODEL, 'messages': [{'role': 'system', 'content': system},
                                                    {'role': 'user', 'content': user}],
                **GRADER_SETTINGS, 'stream': False}
    return payload(content), payload(stored)


def question_config(config, part_id):
    """The exam config restricted to one question's criteria (for validating that question's grade)."""
    return dataclasses.replace(config, items=tuple(i for i in config.items if i.part == part_id))


def parse_grade(content):
    """Fence-tolerant: drops a reasoning block ending in </think> and ``` fences, nothing else."""
    if not isinstance(content, str) or not content.strip():
        raise ec.ExamError('Empty grader output.')
    text = content.split('</think>')[-1].strip()
    if text.startswith('```'):
        text = re.sub(r'^```[A-Za-z]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    return ec.strict_loads(text)


def correct_names(data, config):
    """Criterion names are normalized against the manifest; rubric_item is
    authoritative, so names are restored from the manifest and every correction is recorded.
    IDs, maxima and scores are never changed: validate_result still checks them."""
    names = {i.label: i.name for i in config.items}
    corrections = []
    for grade in (data.get('grades') if isinstance(data, dict) else None) or []:
        if isinstance(grade, dict) and grade.get('rubric_item') in names \
                and grade.get('rubric_name') != names[grade['rubric_item']]:
            corrections.append({'rubric_item': grade['rubric_item'], 'grader_wrote': grade.get('rubric_name')})
            grade['rubric_name'] = names[grade['rubric_item']]
    return corrections


def git_state():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        # Grading output under results/ is not a code change; exclude it so the flag means "code/prompts/rubrics edited".
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', '.', ':(exclude)results'], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {'commit': commit, 'uncommitted_changes': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'uncommitted_changes': None}


def answers_for(exam_name, run_id, ids, harness='baseline_v1', runs_root=None):
    """Answers of one run of one harness, from the registries runs/*/run_index.json."""
    runs = [r for path in sorted((runs_root or ROOT / 'runs').glob('*/run_index.json')) for r in read_json(path)['runs']
            if r['harness_version'] == harness and r['exam'] == exam_name and run_id in (None, r['answer_run_id'])
            and (run_id or r.get('purpose') != 'test')]  # test runs only when named with --answer-run-id
    if len(runs) != 1:
        raise ValueError(f'{exam_name}: expected one {harness} answer run, found {len(runs)}; pass --answer-run-id.')
    run = runs[0]
    selected = [a for a in run['answers'] if not ids or a['answer_id'] in ids]
    if ids and len(selected) != len(ids):
        raise ValueError(f'{exam_name}: unknown answer IDs requested.')
    for answer in selected:
        if sha_bytes((ROOT / answer['answer_txt']).read_bytes()) != answer['answer_txt_sha256']:
            raise ValueError(f"{answer['answer_txt']} differs from its hash in run_index.json.")
    return run, selected


def essay_author_text(reference):
    blocks = re.findall(r'\[ESSAY AUTHOR TEXT\]\n(.*?)\n\[/ESSAY AUTHOR TEXT\]', reference, re.S)
    return '\n\n'.join(b.strip() for b in blocks)


CONTEXT_EXCEEDED = re.compile(r"maximum context length|ContextWindowExceeded", re.IGNORECASE)


def stream_api(base, key, payload):
    """POST with stream=true; rebuild the non-streamed response shape from the server-sent events."""
    body = {**payload, 'stream': True, 'stream_options': {'include_usage': True}}
    started, first = time.monotonic(), None
    with requests.post(base + '/chat/completions', headers={'Authorization': f'Bearer {key}'}, json=body,
                       timeout=900, allow_redirects=False, stream=True) as response:
        if not response.ok:
            if response.status_code == 400 and CONTEXT_EXCEEDED.search(response.text[:2000]):
                raise RuntimeError('API HTTP 400: context length exceeded.')  # the request cannot fit the model
            raise RuntimeError(f'API HTTP {response.status_code}.')
        content, reasoning, finish, usage, info, chunks, done = [], [], None, None, {}, 0, False
        for raw in response.iter_lines():
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue  # blank separators and ': keep-alive' comments
            data = line[5:].strip()
            if data == '[DONE]':
                done = True
                break
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError('API error event in stream.')
            chunks += 1
            first = first if first is not None else round(time.monotonic() - started, 1)
            info = {k: event[k] for k in ('id', 'model', 'created') if k in event} or info
            usage = event.get('usage') or usage
            for choice in event.get('choices') or []:
                delta = choice.get('delta') or {}
                content.append(delta.get('content') or '')
                reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
                finish = choice.get('finish_reason') or finish
    if not done or finish is None:
        # Says whether tokens were flowing before the cut (total-time limit) or nothing arrived (buffering/queue).
        received = sum(map(len, content)) + sum(map(len, reasoning))
        raise RuntimeError(f'Stream ended before completion after {time.monotonic() - started:.0f} s: '
                           f'{chunks} chunks, {received} characters, first data after {first} s.')
    message = {'role': 'assistant', 'content': ''.join(content)}
    if any(reasoning):
        message['reasoning'] = ''.join(reasoning)
    return {**info, 'object': 'chat.completion', 'choices': [{'index': 0, 'finish_reason': finish, 'message': message}],
            'usage': usage, 'stream_chunks': chunks, 'first_data_seconds': first}


# HTTP 429 means "too many requests": the request itself is fine, so wait and send it again.
RATE_LIMIT_WAITS = (30, 60, 120, 240, 300)  # seconds; about 12.5 minutes in total before the call fails


def with_rate_limit_backoff(send, base, key, payload, sleep=None):
    """Call send(); on HTTP 429 wait and repeat. The result records the waits (not model time)."""
    waits, waited = 0, 0
    for delay in RATE_LIMIT_WAITS + (None,):
        try:
            result = send(base, key, payload)
        except RuntimeError as error:
            if 'HTTP 429' not in str(error) or delay is None:
                raise
            paused = time.monotonic()
            (sleep or time.sleep)(delay)  # looked up at call time (tests patch time.sleep)
            waits, waited = waits + 1, waited + time.monotonic() - paused  # measured, not nominal
            continue
        if waits:
            result['rate_limit_waits'], result['rate_limit_wait_seconds'] = waits, round(waited, 3)
        return result


def send_request(base, key, json):
    if STREAM:
        return with_rate_limit_backoff(stream_api, base, key, json)
    return with_rate_limit_backoff(lambda b, k, p: api(b, k, 'POST', '/chat/completions', json=p), base, key, json)


def attempt_files(folder, kind, stem, qid):
    """Files of earlier attempts for exactly this question (exact match: 'B.1' must not pick up 'B.1.a')."""
    pattern = re.compile(re.escape(qid) + r'\.a\d+\.json')
    directory = folder / kind / stem
    return sorted(p for p in directory.glob('*.json') if pattern.fullmatch(p.name)) if directory.is_dir() else []


def attempts_made(folder, stem, qid):
    """Attempts already on disk for one question (responses and failed requests; never overwritten)."""
    return sum(len(attempt_files(folder, kind, stem, qid)) for kind in ('responses', 'failures'))


def grade_question(base, key, folder, stem, question, payload, stored, metadata, config):
    """One attempt for one question: request, save, parse, validate. Returns (status, call record)."""
    qid = question['part_id']
    request_path = folder / 'requests' / stem / f'{qid}.json'
    if not request_path.exists():
        ec.write_new(request_path, ec.json_bytes(stored))
    elif request_path.read_bytes() != ec.json_bytes(stored):  # left by an earlier attempt
        raise ValueError(f'{rel(request_path)} differs from the request built now.')
    attempt = attempts_made(folder, stem, qid) + 1
    transport = 'stream' if STREAM else 'single_response'
    call = {'attempt': attempt, 'started_utc': datetime.now(timezone.utc).isoformat(), 'transport': transport}
    started = time.monotonic()
    try:
        result = send_request(base, key, json=payload)
    except (requests.RequestException, RuntimeError, ValueError) as error:
        message = str(error).replace(key, '[REDACTED]') if isinstance(error, RuntimeError) else type(error).__name__
        call.update(status='failed_request', error=message, elapsed_seconds=round(time.monotonic() - started, 3),
                    finished_utc=datetime.now(timezone.utc).isoformat())
        ec.write_new(folder / 'failures' / stem / f'{qid}.a{attempt}.json', ec.json_bytes(call))
        return 'failed_request', call
    waited = result.get('rate_limit_wait_seconds', 0)  # time spent waiting after HTTP 429, not grading time
    call.update(elapsed_seconds=round(time.monotonic() - started - waited, 3), rate_limit_wait_seconds=waited,
                finished_utc=datetime.now(timezone.utc).isoformat())
    ec.write_new(folder / 'responses' / stem / f'{qid}.a{attempt}.json', ec.json_bytes(result))
    choice = (result.get('choices') or [{}])[0]
    call.update(reported_model=result.get('model'), usage=result.get('usage'), finish_reason=choice.get('finish_reason'),
                first_data_seconds=result.get('first_data_seconds'))
    record = {**metadata, 'question_id': qid, 'call': call}
    try:
        if choice.get('finish_reason') != 'stop':
            raise ec.ExamError(f"finish_reason {choice.get('finish_reason')!r} (truncated or incomplete)")
        data = parse_grade((choice.get('message') or {}).get('content'))
        record['name_corrections'] = correct_names(data, config)
        grade = ec.validate_result(data, config)
    except ec.ExamError as error:
        call['status'] = 'invalid_output'
        record.update(status='invalid_output', error=str(error))
        ec.write_new(folder / 'metadata' / stem / f'{qid}.a{attempt}.json', ec.json_bytes(record))
        return 'invalid_output', call
    call['status'] = 'graded'
    record.update(status='graded', attempts=attempt)
    ec.write_new(folder / 'questions' / stem / f'{qid}.json', ec.json_bytes(grade))
    ec.write_new(folder / 'metadata' / stem / f'{qid}.json', ec.json_bytes(record))
    return 'graded', call


def usage_totals(usages):
    """Sum token counts over calls (missing fields count as 0)."""
    keys = {'prompt_tokens': (), 'completion_tokens': (), 'reasoning_tokens': ('completion_tokens_details',),
            'cached_tokens': ('prompt_tokens_details',)}
    totals = dict.fromkeys(keys, 0)
    for usage in usages:
        for name, path in keys.items():
            value = usage or {}
            for step in path:
                value = value.get(step) or {}
            totals[name] += (value.get(name) or 0) if isinstance(value, dict) else 0
    return totals


def combine_answer(folder, stem, exam, settings, info, run_info):
    """All questions graded: combine into one grade (validated for the whole exam) plus a timing/token summary."""
    grades, reviews, questions, calls = [], [], [], []
    for question in exam['profile']['questions']:
        qid = question['part_id']
        grade = read_json(folder / 'questions' / stem / f'{qid}.json')
        record = read_json(folder / 'metadata' / stem / f'{qid}.json')
        grades += grade['grades']
        if grade['human_review_recommended']:
            reviews.append(f"{qid}: {grade['human_review_reason']}")
        attempts = [read_json(p) for kind in ('failures', 'metadata') for p in attempt_files(folder, kind, stem, qid)]
        attempt_calls = [a.get('call', a) for a in attempts] + [record['call']]
        calls += attempt_calls
        questions.append({'question_id': qid, 'attempts': record['attempts'], 'elapsed_seconds': record['call']['elapsed_seconds'],
                          'usage': record['call'].get('usage'), 'name_corrections': record.get('name_corrections', [])})
    data = {'grades': grades, 'human_review_recommended': bool(reviews), 'human_review_reason': ' | '.join(reviews)}
    grade = ec.validate_result(data, exam['config'], ordered=False)
    starts = [c['started_utc'] for c in calls]
    ends = [c['finished_utc'] for c in calls if c.get('finished_utc')]
    wall = (datetime.fromisoformat(max(ends)) - datetime.fromisoformat(min(starts))).total_seconds()
    summary = {**settings, **info, **run_info, 'stem': stem, 'status': 'graded', 'grading_unit': 'question',
               'human_review_recommended': grade['human_review_recommended'],
               'questions': questions,
               'totals': {'questions': len(questions), 'requests': len(calls),
                          'failed_attempts': sum(c.get('status') != 'graded' for c in calls),
                          'grader_seconds': round(sum(c.get('elapsed_seconds') or 0 for c in calls), 3),
                          'wall_seconds': round(wall, 3), 'first_started_utc': min(starts), 'last_finished_utc': max(ends),
                          **usage_totals(c.get('usage') for c in calls)},
               'name_corrections': [dict(c, question_id=q['question_id']) for q in questions for c in q['name_corrections']],
               'graded_utc': max(ends)}
    ec.write_new(folder / 'evals' / f'{stem}.json', ec.json_bytes(grade))
    ec.write_new(folder / 'metadata' / f'{stem}.json', ec.json_bytes(summary))


def clock(seconds):
    seconds = int(seconds)
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--exam', type=Path, nargs='+', help='Private workspace folder(s)')
    parser.add_argument('--all', action='store_true', help='All development workspaces')
    parser.add_argument('--answers', type=int, nargs='+', help='Only these answer IDs (e.g. 3 for Exam003)')
    parser.add_argument('--answer-run-id', help='Answer run folder name, if an exam has several runs')
    parser.add_argument('--harness', default='baseline_v1', help='Harness version whose answers are graded (default baseline_v1)')
    parser.add_argument('--reference', action='store_true', help='Sanity check: grade the reference solution instead')
    parser.add_argument('--label', default='', help='Suffix for the grader tag, e.g. pilot (fresh folder)')
    parser.add_argument('--resume', action='store_true', help='Fill missing grades in an existing folder (identical settings only)')
    parser.add_argument('--check', action='store_true', help='Build all requests offline; no API calls, no writes')
    parser.add_argument('--workers', type=int, default=4, help='Requests running in parallel (default 4)')
    parser.add_argument('--max-attempts', type=int, default=2,
                        help='New attempts per question in this run (default 2: one rerun after a failure)')
    parser.add_argument('--held-out-plan', type=Path, help='Frozen held-out experiment plan')
    args = parser.parse_args()
    if bool(args.exam) == args.all:
        parser.error('Pass --exam WORKSPACE... or --all.')
    if args.label and not re.fullmatch(r'[a-z0-9-]+', args.label):
        parser.error('--label: lowercase letters, digits and hyphens only.')
    if args.reference and (args.answers or args.answer_run_id or args.harness != 'baseline_v1'):
        parser.error('--reference grades the reference solution; no answer selection.')
    if not 1 <= args.workers <= 8 or not 1 <= args.max_attempts <= 3:
        parser.error('--workers must be 1..8 and --max-attempts 1..3.')
    plan = None
    runs_root, results_root = ROOT / 'runs', ROOT / 'results'
    if args.held_out_plan:
        import held_out_experiment as he
        plan = he.load_plan(args.held_out_plan, ROOT)
        if args.all or args.reference or args.label:
            parser.error('Held-out mode requires explicit exams; no --all, --reference or --label.')
        if args.check:
            he.require_solvers_complete(plan, ROOT)
        else:
            he.seal_solvers(plan, ROOT)
        runs_root = ROOT / 'runs/held_out' / plan['experiment']
        results_root = ROOT / 'results/held_out' / plan['experiment']
    workspaces = sorted(p for p in (ROOT / 'workspaces').iterdir() if p.is_dir()) if args.all else [p.resolve() for p in args.exam]
    for w in workspaces:
        if plan:
            names = [n for i, (n, _) in enumerate(__import__('baseline_harness').MODELS, 1)
                     if not args.answers or i in args.answers]
            he.validate_job(plan, w, args.harness, names, ROOT)
        elif not w.is_relative_to(ROOT / 'workspaces'):
            parser.error(f'{w}: only development workspaces/ are graded (held-out evaluation is a separate, explicit step).')

    p_version = prompt_version()
    tag = '_'.join(x for x in (GRADER_NAME, p_version, '{rubric}', args.label) if x)
    load_dotenv(ROOT / '.env')
    base = os.getenv('SWISSAI_BASE_URL', 'https://api.swissai.svc.cscs.ch/v1').rstrip('/')
    url = urlparse(base)
    if url.scheme != 'https' or url.hostname not in APPROVED_HOSTS or url.username or url.password or url.query or url.fragment:
        parser.error('SWISSAI_BASE_URL must be an approved Swiss AI HTTPS endpoint.')
    key = os.getenv('SWISSAI_API_KEY', '').strip()
    if not args.check and (not key or key == 'REPLACE_ME'):
        parser.error('Set SWISSAI_API_KEY in .env.')

    jobs = []
    for workspace in workspaces:
        exam = load_exam(workspace)
        if plan:
            r_version, r_files = plan['rubric_version'], plan['rubric_files'][workspace.name]
        else:
            r_version, r_files = rubric_version(workspace, 'development')
        grader_tag = tag.replace('{rubric}', r_version)
        settings = {
            'exam': workspace.name, 'exam_id': exam['config'].raw['exam_id'],
            'grader_model': GRADER_MODEL, 'grader_tag': grader_tag, 'grader_settings': GRADER_SETTINGS,
            'send_images': SEND_IMAGES and bool(exam['images']), 'render_version': RENDER_VERSION,
            'prompt_version': p_version, 'grading_unit': 'question',
            'system_prompt_sha256': sha_bytes(SYSTEM_PROMPT.read_bytes()),
            'user_template_sha256': sha_bytes(USER_TEMPLATE.read_bytes()),
            'rubric_version': r_version, 'rubric_files_sha256': r_files,
        }
        if args.reference:
            text = exam['reference']
            if '[ESSAY AUTHOR TEXT]' in text:
                text = essay_author_text(text)  # author text only, without instructor comments
            folder = ROOT / 'results/reference_check' / workspace.name / grader_tag
            settings['graded_text'] = 'reference_solution' + (' (essay author text only)' if text != exam['reference'] else '')
            jobs.append((folder, settings, exam, [('Reference', text, {})]))
            continue
        run, selected = answers_for(workspace.name, args.answer_run_id, set(args.answers or ()), args.harness, runs_root)
        harness = read_json(ROOT / 'harnesses' / f"{run['harness_version']}.json")
        settings.update(harness_version=run['harness_version'], harness_components=harness['components'],
                        answer_run_id=run['answer_run_id'], run_label=run['run_label'])
        if plan:
            settings.update(split='held_out', experiment=plan['experiment'])
        folder = results_root / run['harness_version'] / workspace.name / run['answer_run_id'] / grader_tag
        entries = []
        for a in selected:
            text = (ROOT / a['answer_txt']).read_text(encoding='utf-8')
            info = {k: a[k] for k in ('answer_id', 'name', 'model', 'answer_txt', 'answer_txt_sha256',
                                      'input_condition', 'deviations')}
            info['answer_word_count'] = len(text.split())
            entries.append((f"Exam{a['answer_id']:03d}", text, info))
        jobs.append((folder, settings, exam, entries))

    if args.check:
        # Rough estimate only; actual tokenization depends on the serving model.
        tokens_in = tokens_out = images = requests_n = 0
        for folder, settings, exam, entries in jobs:
            questions = exam['profile']['questions']
            print(f"\n{settings['exam']}: {len(questions)} questions, {len(exam['rubric']['items'])} criteria, "
                  f"{len(exam['images'])} images per request -> {rel(folder)}{' (exists)' if folder.exists() else ''}")
            for stem, text, _ in entries:
                estimate = 0
                for question in questions:
                    payload, stored = build_request(exam, text, question)
                    estimate += len(json.dumps(stored['messages'], ensure_ascii=False)) / 4.0
                    criteria = sum(i['part_id'] == question['part_id'] for i in exam['rubric']['items'])
                    tokens_out += 100 * criteria + 200  # JSON grades without reasoning
                    images += len(exam['images'])
                    requests_n += 1
                tokens_in += estimate
                print(f'  {stem}: {len(questions)} requests, ~{estimate:,.0f} input tokens in total')
        print(f'\nCheck only: {requests_n} requests; ~{tokens_in:,.0f} input tokens (much of it a repeated prefix '
              f'the server may cache) + {images} images; ~{tokens_out:,.0f} output tokens before any reasoning. '
              'No API calls, nothing written.')
        return

    git = git_state()
    script_sha = sha_bytes(Path(__file__).read_bytes())
    tasks, answers = [], []
    for folder, settings, exam, entries in jobs:
        settings_path = folder / 'settings.json'
        if folder.exists():
            if not args.resume:
                parser.error(f'{rel(folder)} exists; use --resume (same settings) or a new --label.')
            if read_json(settings_path) != json.loads(ec.json_bytes(settings)):
                parser.error(f'{rel(folder)}: settings or hashes differ from this run; use a new --label.')
        else:
            ec.write_new(settings_path, ec.json_bytes(settings))
        for stem, text, info in entries:
            answers.append((folder, stem, exam, settings, info))
            if (folder / 'evals' / f'{stem}.json').exists():
                continue
            for question in exam['profile']['questions']:
                if (folder / 'questions' / stem / f"{question['part_id']}.json").exists():
                    continue
                payload, stored = build_request(exam, text, question)
                metadata = {**settings, **info, 'stem': stem, 'request_sha256': sha_json(stored), 'git': git,
                            'script_sha256': script_sha}
                sub = question_config(exam['config'], question['part_id'])
                tasks.append((folder, settings['exam'], stem, question, payload, stored, metadata, sub))

    total, lock, started = len(tasks), threading.Lock(), time.monotonic()
    progress = {'done': 0, 'failed': []}
    print(f'{total} question requests to grade ({len(answers)} answers in {len(jobs)} exams), '
          f'{args.workers} in parallel, up to {args.max_attempts} attempts each.', flush=True)

    def run(task):
        folder, exam_name, stem, question, payload, stored, metadata, sub = task
        for _ in range(args.max_attempts):
            status, call = grade_question(base, key, folder, stem, question, payload, stored, metadata, sub)
            if status == 'graded':
                break
        with lock:
            progress['done'] += 1
            done, elapsed = progress['done'], time.monotonic() - started
            if status != 'graded':
                progress['failed'].append(f"{exam_name} {stem} {question['part_id']}")
            eta = elapsed / done * (total - done)
            print(f"[{done}/{total} {100 * done / total:.0f}%] {exam_name} {stem} {question['part_id']}: {status} "
                  f"({call['elapsed_seconds']:.0f}s, attempt {call['attempt']}) | elapsed {clock(elapsed)} | "
                  f"left ~{clock(eta)} | failed {len(progress['failed'])}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, t) for t in tasks]):
            future.result()  # re-raise unexpected errors

    combined, incomplete = 0, []
    for folder, stem, exam, settings, info in answers:
        if (folder / 'evals' / f'{stem}.json').exists():
            continue
        if all((folder / 'questions' / stem / f"{q['part_id']}.json").exists() for q in exam['profile']['questions']):
            combine_answer(folder, stem, exam, settings, info, {'git': git, 'script_sha256': script_sha})
            combined += 1
        else:
            incomplete.append(f"{settings['exam']} {stem}")
    print(f'Done in {clock(time.monotonic() - started)}: {combined} answers combined; '
          f'{len(incomplete)} answers incomplete.', flush=True)
    if progress['failed']:
        raise RuntimeError('Not graded after the allowed attempts: ' + ', '.join(progress['failed'])
                           + '. Rerun with --resume to try again.')


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, RuntimeError, OSError, ValueError) as error:
        raise SystemExit(f'Error: {error}' if not isinstance(error, requests.RequestException) else 'Network error.')
