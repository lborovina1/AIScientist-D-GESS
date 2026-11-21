"""Run a solver harness (components added to baseline_v1) on development exams.

A harness version is a config file harnesses/<version>.json with on/off switches
(retrieval, improved_prompt, multi_agent, self_check).
Every model call starts from baseline_v1's request (prompt 2 as system message,
user-message layout v1, same models, images and reasoning settings); each
component only adds its own step:

  retrieval        the whole main text of the exam's course script (course_scripts/,
                   course_scripts.py) is appended to the user message of every call as
                   <course_script>. Same text for every model; exams without a script
                   (essay) get no block. A model whose context window cannot hold it is
                   recorded as not applicable (<model>.not_applicable/, no answer).
  improved_prompt  appends exam-type instructions (law / essay / analysis) to the
                   system message of every answering call.
  multi_agent      a coordinator call writes a plan; one worker call per exam
                   question (exam_profile.json questions) answers that question;
                   the code joins the answers in exam order.
  self_check       after the answer (or each worker answer) is written: a critique
                   call lists problems, a revision call writes the final text.

Output (never overwritten):
  runs/<harness_version>/<exam>/<run_id>/<model>/
      answer.txt                          final answer (graded)
      run.json                            summary: config, status, totals, files
      calls/NN_<stage>[__<question>].a<attempt>.json   every call: request
                                          (images hashed), response, timing, tokens
      <stage outputs>                     e.g. multi_agent_plan.txt,
                                          multi_agent_answers/<question>.txt,
                                          self_check_draft.txt, self_check_critique.txt
  runs/<harness_version>/run_index.json   registry of runs (as runs/baseline/)
Test runs get the suffix _test in their run id and "purpose": "test".
"""
import argparse
import base64
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

import baseline_harness as bh
import grade_answers as ga  # streamed request function (transport only)
import course_scripts

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / 'prompts/harness'
SWITCHES = ('improved_prompt', 'multi_agent', 'self_check', 'retrieval')
APPROVED_HOSTS = ('api.swissai.svc.cscs.ch', 'serving.swissai.svc.cscs.ch')
# A critique that only says this keeps the draft: the revision call is skipped (small models rewrote anyway).
NO_CHANGES = re.compile(r'[*_\s]*no changes needed\.?[*_\s]*', re.IGNORECASE)
END_TOKEN = re.compile(r'\s*<\|im_end\|>\s*$')
# Apertus with long inputs: its reasoning leaks into the answer, delimited by these markers (server quirk).
REASONING_START, REASONING_END = '<|inner_prefix|>', '<|inner_suffix|>'


def strip_reasoning(text):
    """Remove only text explicitly marked as reasoning (from <|inner_prefix|> to the next <|inner_suffix|>) and
    any stray marker; keep everything else. Returns (text, characters removed). Reasoning that is opened but
    never closed removes everything after its start (then the answer may be empty: an invalid output)."""
    kept, position = [], 0
    while (start := text.find(REASONING_START, position)) >= 0:
        kept.append(text[position:start])
        end = text.find(REASONING_END, start)
        position = len(text) if end < 0 else end + len(REASONING_END)
    kept.append(text[position:])
    clean = ''.join(kept).replace(REASONING_END, '').replace(REASONING_START, '').strip()
    return clean, len(text) - len(clean)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_json(value):
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def prompt_text(path, course=None, language=None, keep=()):
    """Prompt file without its '#' header; placeholders filled if given (those in keep are filled later)."""
    text = '\n'.join(l for l in path.read_text(encoding='utf-8').splitlines() if not l.lstrip().startswith('#')).strip()
    if course is not None:
        text = text.replace('{{COURSE_NAME}}', course).replace('{{EXAM_LANGUAGE}}', language)
    if not text or set(re.findall(r'\{\{[^{}]+\}\}', text)) - set(keep):
        raise ValueError(f'{path.name}: empty or unfilled placeholders.')
    return text


class ContextTooSmall(RuntimeError):
    """The model's context window cannot hold the request (server: maximum context length exceeded)."""


def script_block(config, exam):
    """(block, summary) of the retrieval component for one exam: the whole course script after an
    introduction; ('', None) when the switch is off, ('', summary with a note) when there is no script."""
    if not config['components']['retrieval']:
        return '', None
    intro = prompt_text(ROOT / config['prompts']['retrieval_full_script']['file'], keep=('{{SOURCE}}',))
    block, summary = course_scripts.script_block(exam, intro, config['retrieval']['manifest_sha256'])
    if re.search(r'\{\{[^{}]+\}\}', block[:5000]):
        raise ValueError('course script block: unfilled placeholder.')
    return block, summary


def load_harness(version):
    """Config plus a check that every prompt file still has the recorded hash."""
    path = ROOT / 'harnesses' / f'{version}.json'
    config = read_json(path)
    if config.get('harness_version') != version:
        raise ValueError(f'{path.name}: harness_version must be {version!r}.')
    components = config['components']
    if set(components) != set(SWITCHES) or not all(type(v) is bool for v in components.values()):
        raise ValueError(f'{path.name}: components must be the booleans {SWITCHES}.')
    required = {'answer_system'}
    if components['retrieval']:
        required |= {'retrieval_full_script'}
        if 'manifest_sha256' not in config.get('retrieval', {}):
            raise ValueError(f'{path.name}: retrieval.manifest_sha256 missing.')
        course_scripts.load_manifest(config['retrieval']['manifest_sha256'])  # scripts frozen with the version
    if components['improved_prompt']:
        required |= {f'improved_prompt_{t}' for t in set(config['exam_types'].values())}
    if components['multi_agent']:
        required |= {'multi_agent_coordinator', 'multi_agent_worker'}
    if components['self_check']:
        required |= {'self_check_critique', 'self_check_revise'}
    missing = required - set(config['prompts'])
    if missing:
        raise ValueError(f'{path.name}: prompts missing for the switched-on components: {sorted(missing)}')
    if config['prompts']['answer_system']['file'] != 'prompts/02_answering_prompt.txt':
        raise ValueError(f'{path.name}: the base system prompt must be prompts/02_answering_prompt.txt.')
    for name, entry in config['prompts'].items():
        if sha_bytes((ROOT / entry['file']).read_bytes()) != entry['sha256']:
            raise ValueError(f"{entry['file']} changed since {version} was recorded; record a new harness version.")
    return config


def system_message(config, materials, exam_type, role):
    """System message for one call. role: answer, coordinator, critique, revise; the
    multi_agent worker addition is added for answer/revise calls when multi_agent is on."""
    course, language = materials['course'], materials['language']
    prompts = config['prompts']
    if role == 'coordinator':
        return prompt_text(ROOT / prompts['multi_agent_coordinator']['file'], course, language)
    if role == 'critique':
        return prompt_text(ROOT / prompts['self_check_critique']['file'], course, language)
    parts = [bh.answering_prompt(course, language)]
    if config['components']['improved_prompt']:
        parts.append(prompt_text(ROOT / prompts[f'improved_prompt_{exam_type}']['file']))
    if config['components']['multi_agent']:
        parts.append(prompt_text(ROOT / prompts['multi_agent_worker']['file']))
    if role == 'revise':
        parts.append(prompt_text(ROOT / prompts['self_check_revise']['file']))
    return '\n\n'.join(parts)


def user_content(model, materials, max_tokens, extra=''):
    """baseline_v1 user message (layout v1) with the component's blocks appended at the end."""
    content = bh.make_request(model, materials['questions'], max_tokens, '', materials['paper'],
                              materials['images'], 'v1')['messages'][1]['content']
    if not extra:
        return content
    if isinstance(content, list):
        return content + [{'type': 'text', 'text': extra}]
    return content + extra


def stored_request(payload):
    """Request as saved on disk: image bytes replaced by their SHA-256."""
    stored = json.loads(json.dumps(payload))
    for message in stored['messages']:
        if isinstance(message['content'], list):
            for part in message['content']:
                if part.get('type') == 'image_url':
                    data = base64.b64decode(part['image_url']['url'].split(',', 1)[-1])
                    part['image_url']['url'] = 'sha256:' + sha_bytes(data)  # of the image bytes
    return stored


class Job:
    """One model on one exam under one harness: sequential calls, every call recorded."""

    def __init__(self, ctx, model_name, model, folder):
        self.ctx, self.name, self.model, self.folder = ctx, model_name, model, folder
        self.calls, self.number, self.revisions_skipped = [], 0, []

    def call(self, stage, system, extra='', question=None):
        ctx = self.ctx
        payload = bh.finish_request(self.model, user_content(self.model, ctx['materials'], ctx['max_tokens'], extra),
                                    ctx['max_tokens'], system)
        self.number += 1
        stem = f"{self.number:02d}_{stage}" + (f'__{question}' if question else '')
        for attempt in range(1, ctx['max_attempts'] + 1):
            record = {'stage': stage, 'question_id': question, 'attempt': attempt, 'model': self.model,
                      'started_utc': datetime.now(timezone.utc).isoformat(), 'transport': 'stream',
                      'request_sha256': sha_json(stored_request(payload)), 'request': stored_request(payload)}
            started = time.monotonic()
            status, text = 'failed_request', None
            try:
                result = ctx['send'](ctx['base'], ctx['key'], payload)
                choice = (result.get('choices') or [{}])[0]
                text = (choice.get('message') or {}).get('content')
                reasoning = (choice.get('message') or {}).get('reasoning') or ''
                if not (text or '').strip() and END_TOKEN.search(reasoning):
                    # Server quirk (Nemotron, long inputs): the whole answer arrives in the reasoning field,
                    # ending with the model's end-of-turn token. Used as the answer and flagged.
                    text = END_TOKEN.sub('', reasoning).strip()
                    record['answer_from_reasoning_field'] = True
                if isinstance(text, str) and (REASONING_START in text or REASONING_END in text):
                    text, record['reasoning_removed_chars'] = strip_reasoning(text)
                record.update(response=result, finish_reason=choice.get('finish_reason'), usage=result.get('usage'),
                              first_data_seconds=result.get('first_data_seconds'), reported_model=result.get('model'))
                ok = choice.get('finish_reason') == 'stop' and isinstance(text, str) and text.strip()
                status = 'ok' if ok else 'invalid_output'
                if not ok:
                    record['error'] = f"finish_reason {choice.get('finish_reason')!r} or empty content"
                used = (result.get('usage') or {}).get('completion_tokens') or 0
                window = (ctx['config'].get('retrieval') or {}).get('context_windows', {}).get(self.model)
                prompt = (result.get('usage') or {}).get('prompt_tokens') or 0
                if window and prompt + payload['max_tokens'] > window:
                    # Known window (measured): the request and the standard answer budget do not fit, whatever
                    # the answer's length; so the model is not applicable for every call of the job alike.
                    status = 'context_too_small'
                    record['error'] = (f'{prompt} prompt tokens + {payload["max_tokens"]} answer tokens exceed the '
                                       f'context window of {window}: context length exceeded')
                elif choice.get('finish_reason') == 'length' and used < payload['max_tokens']:
                    # Cut before the answer budget was used: the server shrank the budget to what was left of
                    # the context window (seen for Mistral with a course script: 124k of 131k tokens taken).
                    status = 'context_too_small'
                    record['error'] = (f'output cut by the context window after {used} of {payload["max_tokens"]} '
                                       'answer tokens: context length exceeded')
            except (requests.RequestException, RuntimeError, ValueError) as error:
                message = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                record['error'] = message.replace(ctx['key'], '[REDACTED]') if ctx['key'] else message
                if 'context length exceeded' in message:
                    status = 'context_too_small'
            waited = (record.get('response') or {}).get('rate_limit_wait_seconds', 0)  # HTTP 429 waits, not model time
            record.update(status=status, elapsed_seconds=round(time.monotonic() - started - waited, 3),
                          rate_limit_wait_seconds=waited, finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(self.folder / 'calls' / f'{stem}.a{attempt}.json', record)
            self.calls.append({k: record.get(k) for k in ('stage', 'question_id', 'attempt', 'status', 'started_utc',
                                                           'finished_utc', 'elapsed_seconds', 'first_data_seconds',
                                                           'finish_reason', 'usage', 'error',
                                                           'answer_from_reasoning_field', 'reasoning_removed_chars')}
                              | {'file': f'calls/{stem}.a{attempt}.json'})
            ctx['progress'](self, stage, question, status, record['elapsed_seconds'], attempt)
            if status == 'ok':
                return text
            if status == 'context_too_small':  # the same request cannot fit on a second attempt
                raise ContextTooSmall(f"{stage}: the model's context window cannot hold the request")
        raise RuntimeError(f'{stage}{" " + question if question else ""}: no valid output after '
                           f"{ctx['max_attempts']} attempts")

    def self_check(self, system_critique, system_revise, draft, question=None, block=''):
        """Critique, then revision; returns the revised text. Files named with the component."""
        suffix = f'__{question}' if question else ''
        (self.folder / f'self_check_draft{suffix}.txt').write_text(draft, encoding='utf-8')
        critique = self.call('self_check_critique', system_critique,
                             block + f'\n\n<draft_answer>\n{draft}\n</draft_answer>', question)
        (self.folder / f'self_check_critique{suffix}.txt').write_text(critique, encoding='utf-8')
        if NO_CHANGES.fullmatch(critique):
            self.revisions_skipped.append(question or 'answer')
            self.ctx['skipped'](self, question)  # one planned call fewer
            return draft
        return self.call('self_check_revise', system_revise,
                         block + f'\n\n<draft_answer>\n{draft}\n</draft_answer>\n\n<review>\n{critique}\n</review>',
                         question)


def solve(job):
    """The pipeline in fixed order: retrieval (the course script, same for every model) -> answering
    -> self_check. The script block comes right after the baseline request, before other blocks."""
    ctx = job.ctx
    config, materials, exam_type = ctx['config'], ctx['materials'], ctx['exam_type']
    on = config['components']
    script = ctx['script_block']  # '' when retrieval is off or the exam has no course script
    answer_system = system_message(config, materials, exam_type, 'answer')
    if not on['multi_agent']:
        answer = job.call('answer', answer_system, script)
        if on['self_check']:
            answer = job.self_check(system_message(config, materials, exam_type, 'critique'),
                                    system_message(config, materials, exam_type, 'revise'), answer,
                                    block=script)
        return answer
    plan = job.call('multi_agent_coordinator', system_message(config, materials, exam_type, 'coordinator'),
                    script)
    (job.folder / 'multi_agent_plan.txt').write_text(plan, encoding='utf-8')
    parts = []
    for question in ctx['questions']:
        qid = question['part_id']
        block = (script +
                 f'\n\n<coordinator_plan>\n{plan}\n</coordinator_plan>\n\n<question_to_answer>\n'
                 f"ID: {qid}\n{question['question_text'].strip()}\n</question_to_answer>")
        text = job.call('multi_agent_worker', answer_system, block, qid)
        if on['self_check']:
            text = job.self_check(system_message(config, materials, exam_type, 'critique'),
                                  system_message(config, materials, exam_type, 'revise'), text, qid, block)
        (job.folder / 'multi_agent_answers').mkdir(exist_ok=True)
        (job.folder / 'multi_agent_answers' / f'{qid}.txt').write_text(text, encoding='utf-8')
        parts.append(f'### Question {qid}\n\n{text.strip()}')
    return '\n\n'.join(parts) + '\n'  # joined by code, in exam order


def planned_calls(config, questions):
    """Upper bound: self_check skips the revision call when the critique finds nothing."""
    on = config['components']
    units = len(questions) if on['multi_agent'] else 1
    return (1 + units if on['multi_agent'] else 1) + (2 * units if on['self_check'] else 0)


def totals(calls):
    out = {'calls': len(calls), 'failed_attempts': sum(c['status'] not in ('ok', 'context_too_small') for c in calls),
           'model_seconds': round(sum(c['elapsed_seconds'] or 0 for c in calls), 3)}
    starts = [c['started_utc'] for c in calls]
    ends = [c['finished_utc'] for c in calls]
    if calls:
        out.update(first_started_utc=min(starts), last_finished_utc=max(ends),
                   wall_seconds=round((datetime.fromisoformat(max(ends)) - datetime.fromisoformat(min(starts)))
                                      .total_seconds(), 3))
    out.update(ga.usage_totals(c.get('usage') for c in calls))
    return out


def run_job(ctx, entry, run_dir):
    """Work in <model>.partial; rename to <model> when complete, <model>.failed_<n> otherwise."""
    final = run_dir / entry['name']
    work = run_dir / f"{entry['name']}.partial"
    if work.exists():  # left by an interrupted run: keep it apart as a failed attempt
        n = 1 + len(list(run_dir.glob(f"{entry['name']}.failed_*")))
        work.rename(run_dir / f"{entry['name']}.failed_{n}")
    work.mkdir(parents=True)
    job = Job(ctx, entry['name'], entry['model'], work)
    started = datetime.now(timezone.utc).isoformat()
    record = {'harness_version': ctx['config']['harness_version'], 'components': ctx['config']['components'],
              'exam': ctx['exam'], 'exam_type': ctx['exam_type'], 'run_id': run_dir.name, 'answer_id': entry['answer_id'],
              'name': entry['name'], 'model': entry['model'], 'created_utc': started, 'max_tokens': ctx['max_tokens'],
              'reasoning_effort': 'low' if entry['model'] == 'RCP-AIaaS/zai-org/GLM-5.3-Flash' else 'server default (not sent)',
              'input_condition': ctx['input_condition'](entry['model']), 'input_layout': bh.LAYOUTS['v1'],
              'images_sent': 0 if entry['model'] in bh.TEXT_INPUT_MODELS else len(ctx['materials']['images']),
              'planned_calls': planned_calls(ctx['config'], ctx['questions']),
              'retrieval': ctx['script_summary']}
    try:
        answer = solve(job)
        (work / 'answer.txt').write_text(answer, encoding='utf-8')
        record.update(status='complete', warnings=bh.response_warnings(answer, ctx['materials']['questions']))
    except ContextTooSmall as error:  # a property of the model, not a failure: recorded, never retried
        record.update(status='not_applicable', error=str(error),
                      note='* The model cannot receive the whole course script (context window too small).')
    except Exception as error:  # one job's failure must not stop the other jobs; it is recorded and kept apart
        record.update(status='failed', error=f'{type(error).__name__}: {error}'.replace(ctx['key'] or '\0', '[REDACTED]'))
    record.update(calls=job.calls, totals=totals(job.calls), self_check_revisions_skipped=job.revisions_skipped,
                  answers_from_reasoning_field=[c['file'] for c in job.calls if c.get('answer_from_reasoning_field')],
                  reasoning_removed_from=[c['file'] for c in job.calls if c.get('reasoning_removed_chars')],
                  # Compatibility with run.json of baseline_v1 (solver time and tokens in the tables).
                  elapsed_seconds=totals(job.calls)['model_seconds'],
                  usage={'prompt_tokens': totals(job.calls)['prompt_tokens'],
                         'completion_tokens': totals(job.calls)['completion_tokens'],
                         'completion_tokens_details': {'reasoning_tokens': totals(job.calls)['reasoning_tokens']}},
                  files=sorted(p.relative_to(work).as_posix() for p in work.rglob('*') if p.is_file()))
    write_json(work / 'run.json', record)
    if record['status'] == 'complete':
        work.rename(final)
    elif record['status'] == 'not_applicable':
        work.rename(run_dir / f"{entry['name']}.not_applicable")
    else:
        n = 1 + len(list(run_dir.glob(f"{entry['name']}.failed_*")))
        work.rename(run_dir / f"{entry['name']}.failed_{n}")
    return record


def registry_entry(config, exam, run_dir, run_label):
    """Run entry for runs/<harness>/run_index.json, built from the complete model folders."""
    answers = []
    for path in sorted(run_dir.glob('*/run.json')):
        if path.parent.name.endswith(('.partial', '.not_applicable')) or '.failed_' in path.parent.name \
                or '.superseded_' in path.parent.name:
            continue  # complete answers only (not applicable models are listed separately)
        r = read_json(path)
        answer = path.parent / 'answer.txt'
        answers.append({
            'answer_id': r['answer_id'], 'name': r['name'], 'model': r['model'],
            'answer_txt': answer.relative_to(ROOT).as_posix(), 'answer_pdf': None, 'created_utc': r['created_utc'],
            'max_tokens': r['max_tokens'], 'reasoning_effort': r['reasoning_effort'],
            'input_condition': r['input_condition'], 'images_sent': r['images_sent'], 'input_layout': r['input_layout'],
            'calls': r['totals']['calls'], 'completion_tokens': r['totals']['completion_tokens'],
            # Request hashes are per call: calls/*.json request_sha256.
            'answer_txt_sha256': sha_bytes(answer.read_bytes()), 'answer_pdf_sha256': None, 'deviations': []})
    answers.sort(key=lambda a: a['answer_id'])
    test = run_dir.name.endswith('_test')
    not_applicable = [{k: r[k] for k in ('answer_id', 'name', 'model', 'note')}
                      | {'run_json': path.relative_to(ROOT).as_posix()}
                      for path in sorted(run_dir.glob('*.not_applicable/run.json')) for r in [read_json(path)]]
    return {'exam': exam, 'answer_run_id': run_dir.name, 'run_label': 'test' if test else run_label,
            'purpose': 'test' if test else 'full', 'harness_version': config['harness_version'],
            'run_dir': run_dir.relative_to(ROOT).as_posix(), 'answers': answers,
            'not_applicable': sorted(not_applicable, key=lambda a: a['answer_id'])}


def update_registry(config, entry, runs_root=None):
    path = (runs_root or ROOT / 'runs') / config['harness_version'] / 'run_index.json'
    index = read_json(path) if path.exists() else {
        'description': f"Registry of solver runs under runs/{config['harness_version']}/ (harness "
                       f"{config['harness_version']}). One entry per exam run; rebuilt from the model folders "
                       'when a run is resumed; test runs have purpose "test".',
        'created': datetime.now(timezone.utc).date().isoformat(), 'runs': []}
    index['runs'] = [r for r in index['runs'] if r['answer_run_id'] != entry['answer_run_id'] or r['exam'] != entry['exam']]
    index['runs'].append(entry)
    write_json(path, index)


def clock(seconds):
    seconds = int(seconds)
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--harness', required=True, help='Harness version, e.g. self_check_v1 (harnesses/<version>.json)')
    parser.add_argument('--exam', type=Path, nargs='+', help='Workspace folder(s)')
    parser.add_argument('--all', action='store_true', help='All development workspaces')
    parser.add_argument('--models', nargs='+', help='Only these model names (e.g. apertus_8b glm_flash)')
    parser.add_argument('--test', action='store_true', help='Test run: run id suffix _test, purpose "test"')
    parser.add_argument('--resume', help='Run id to complete (only models without answer.txt are run)')
    parser.add_argument('--run-label', type=int, default=1,
                        help='Run label for repeated runs (default 1; the final rerun uses 2); kept on --resume')
    parser.add_argument('--workers', type=int, default=4, help='Model-exam jobs in parallel (default 4)')
    parser.add_argument('--max-attempts', type=int, default=2, help='Attempts per call (default 2: one rerun)')
    parser.add_argument('--check', action='store_true', help='Show the plan and build all first requests; no API calls')
    parser.add_argument('--held-out-plan', type=Path, help='Frozen plan from held_out_experiment.py; explicit held-out mode')
    args = parser.parse_args()
    if bool(args.exam) == args.all:
        parser.error('Pass --exam WORKSPACE... or --all.')
    if args.resume and args.test:
        parser.error('--resume completes an existing run; its run id already says whether it is a test.')
    if not 1 <= args.workers <= 8 or not 1 <= args.max_attempts <= 3:
        parser.error('--workers must be 1..8 and --max-attempts 1..3.')
    plan = None
    runs_root = ROOT / 'runs'
    if args.held_out_plan:
        import held_out_experiment as he
        plan = he.load_plan(args.held_out_plan, ROOT)
        if not args.check:
            he.assert_solver_open(plan, ROOT)
        if args.all or args.test:
            parser.error('Held-out mode needs explicit exams and models; no --all or --test.')
        config = he.harness_config(args.harness, ROOT)
        runs_root = ROOT / 'runs/held_out' / plan['experiment']
        if args.harness == 'baseline_v1':
            args.max_attempts = 1
    else:
        config = load_harness(args.harness)
    names = {n for n, _ in bh.MODELS}
    if args.models and not set(args.models) <= names:
        parser.error(f'Unknown model names; choose from {sorted(names)}.')
    models = [(i + 1, n, m) for i, (n, m) in enumerate(bh.MODELS) if not args.models or n in args.models]
    workspaces = sorted(p for p in (ROOT / 'workspaces').iterdir() if p.is_dir()) if args.all else [p.resolve() for p in args.exam]
    for w in workspaces:
        if plan:
            he.validate_job(plan, w, args.harness, args.models, ROOT)
        elif not w.is_relative_to(ROOT / 'workspaces'):
            parser.error(f'{w}: only development workspaces/ (held-out evaluation is a separate, explicit step).')

    load_dotenv(ROOT / '.env')
    base = os.getenv('SWISSAI_BASE_URL', 'https://api.swissai.svc.cscs.ch/v1').rstrip('/')
    url = urlparse(base)
    if url.scheme != 'https' or url.hostname not in APPROVED_HOSTS or url.username or url.password or url.query or url.fragment:
        parser.error('SWISSAI_BASE_URL must be an approved Swiss AI HTTPS endpoint.')
    key = os.getenv('SWISSAI_API_KEY', '').strip()
    if not args.check and (not key or key == 'REPLACE_ME'):
        parser.error('Set SWISSAI_API_KEY in .env.')
    max_tokens = config['settings']['max_tokens']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + ('_test' if args.test else '')

    if plan:
        if args.resume and args.resume != plan['experiment']:
            parser.error('Held-out run id must match the frozen experiment.')
        stamp = plan['experiment']
    exams = []
    for workspace in workspaces:
        source = workspace / 'Inputs/questions.txt'
        if source.is_symlink() or source.resolve() != source or not source.is_file():
            parser.error(f'{workspace.name}: expected an ordinary Inputs/questions.txt.')
        profile = read_json(workspace / 'exam_profile.json')
        if not plan and profile.get('split') == 'held_out':
            parser.error(f'{workspace.name}: held-out exam.')
        exam_type = profile.get('exam_type', config['exam_types'].get(workspace.name))
        if exam_type not in ('law', 'essay', 'analysis'):
            parser.error(f'{workspace.name}: no exam type in {args.harness}.json exam_types.')
        system, paper, images, sources = bh.student_materials(workspace)
        materials = {'course': profile['exam_title'], 'language': profile['exam_language'],
                     'questions': bh.question_text(source), 'paper': paper, 'images': images}
        # Only the exam questions' public fields; never review guidance, rubric or reference solution.
        questions = [{'part_id': q['part_id'], 'question_text': q['question_text']} for q in profile['questions']]
        run_dir = runs_root / args.harness / workspace.name / (args.resume or stamp)
        if args.resume and not run_dir.is_dir():
            parser.error(f'{run_dir.relative_to(ROOT)} does not exist.')
        if not args.resume and run_dir.exists():
            parser.error(f'{run_dir.relative_to(ROOT)} exists.')
        todo = [{'answer_id': i, 'name': n, 'model': m} for i, n, m in models
                if not (run_dir / n / 'answer.txt').exists() and not (run_dir / f'{n}.not_applicable').exists()]
        block, summary = script_block(config, workspace.name)  # the same course script for every model
        exams.append({'workspace': workspace, 'exam_type': exam_type, 'materials': materials, 'questions': questions,
                      'run_dir': run_dir, 'todo': todo, 'paper': paper, 'images': images,
                      'script_block': block, 'script_summary': summary})

    total = sum(planned_calls(config, e['questions']) * len(e['todo']) for e in exams)
    print(f"Harness {args.harness} ({', '.join(k for k, v in config['components'].items() if v) or 'no components'}); "
          f"{sum(len(e['todo']) for e in exams)} model-exam jobs, about {total} calls (more if calls are retried); "
          f'{args.workers} jobs in parallel; max_tokens {max_tokens}.', flush=True)
    for e in exams:
        print(f"  {e['workspace'].name} ({e['exam_type']}, {len(e['questions'])} questions) -> "
              f"{e['run_dir'].relative_to(ROOT)}: {', '.join(t['name'] for t in e['todo'])}", flush=True)
        if e['script_summary']:
            s = e['script_summary']
            text = f"{s['source']} ({s['words']} words)" if s['source'] else s['note']
            print(f'    course script: {text}', flush=True)
    if args.check:
        for e in exams:
            for t in e['todo']:
                payload = bh.finish_request(t['model'], user_content(t['model'], e['materials'], max_tokens,
                                                                     e['script_block']),
                                            max_tokens, system_message(config, e['materials'], e['exam_type'], 'answer'))
                text = json.dumps(stored_request(payload), ensure_ascii=False)  # images as hashes
            if e['todo']:
                print(f"  {e['workspace'].name}: first request of {e['todo'][-1]['name']} {len(text)} characters "
                      f"(~{len(text) // 4} tokens, images not counted)", flush=True)
        print('Check only: requests built, no API calls, nothing written.')
        return

    lock, started, state = threading.Lock(), time.monotonic(), {'done': 0, 'failed': 0, 'total': total}

    def skipped(job, question):
        with lock:
            state['total'] -= 1
            done, elapsed, planned = state['done'], time.monotonic() - started, state['total']
            left = elapsed / max(done, 1) * max(planned - done, 0)
            print(f"[{done}/{planned} {100 * min(done, planned) / planned:.0f}%] {job.ctx['exam']} {job.name} "
                  f"self_check_revise{' ' + question if question else ''}: skipped (No changes needed) | "
                  f"elapsed {clock(elapsed)} | left ~{clock(left)} | failed attempts {state['failed']}", flush=True)

    def progress(job, stage, question, status, seconds, attempt):
        with lock:
            state['done'] += 1
            state['failed'] += status not in ('ok', 'context_too_small')
            if status not in ('ok', 'context_too_small'):
                state['total'] += 1  # a retry is an extra call (none when the context is too small)
            done, elapsed, planned = state['done'], time.monotonic() - started, state['total']
            left = elapsed / done * max(planned - done, 0)
            print(f"[{done}/{planned} {100 * min(done, planned) / planned:.0f}%] {job.ctx['exam']} {job.name} {stage}"
                  f"{' ' + question if question else ''}: {status} ({seconds:.0f}s, attempt {attempt}) | "
                  f"elapsed {clock(elapsed)} | left ~{clock(left)} | failed attempts {state['failed']}", flush=True)

    def send(base_url, api_key, payload):
        return ga.with_rate_limit_backoff(ga.stream_api, base_url, api_key, payload)

    def condition(images, paper):
        return lambda model: ('paper_text_and_figure_captions_only' if images and model in bh.TEXT_INPUT_MODELS
                              else 'paper_text_and_images' if images else 'paper_text' if paper else 'questions_only')

    jobs = []
    for e in exams:
        e['run_dir'].mkdir(parents=True, exist_ok=True)
        ctx = {'config': config, 'exam': e['workspace'].name, 'exam_type': e['exam_type'], 'materials': e['materials'],
               'questions': e['questions'], 'max_tokens': max_tokens, 'max_attempts': args.max_attempts,
               'base': base, 'key': key, 'send': send, 'progress': progress, 'skipped': skipped,
               'input_condition': condition(e['images'], e['paper']),
               'script_block': e['script_block'], 'script_summary': e['script_summary']}
        jobs += [(ctx, t, e) for t in e['todo']]
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, ctx, t, e['run_dir']): (ctx, t) for ctx, t, e in jobs}
        for future in as_completed(futures):
            record = future.result()
            print(f"== {record['exam']} {record['name']}: {record['status']} "
                  f"({record['totals']['calls']} calls, {record['totals']['model_seconds']:.0f}s model time)", flush=True)
            if record['status'] == 'failed':
                failed.append(f"{record['exam']} {record['name']}")
    for e in exams:
        label = args.run_label
        if args.resume:  # keep the label the run already has
            path = runs_root / args.harness / 'run_index.json'
            old = [r for r in (read_json(path)['runs'] if path.exists() else [])
                   if r['answer_run_id'] == e['run_dir'].name and r['exam'] == e['workspace'].name]
            label = old[0]['run_label'] if old and old[0]['run_label'] != 'test' else label
        entry = registry_entry(config, e['workspace'].name, e['run_dir'], label)
        if plan:
            entry.update(split='held_out', experiment=plan['experiment'])
        update_registry(config, entry, runs_root)
    print(f'Done in {clock(time.monotonic() - started)}; registry: runs/{args.harness}/run_index.json', flush=True)
    if failed:
        raise RuntimeError('Failed: ' + ', '.join(failed) + '. Complete them with --resume <run id> --exam <workspace>.')


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, RuntimeError, OSError, ValueError) as error:
        raise SystemExit(f'Error: {error}' if not isinstance(error, requests.RequestException) else 'Network error.')
