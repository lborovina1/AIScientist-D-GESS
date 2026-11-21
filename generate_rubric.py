"""Generate a rubric with an approved Swiss AI model and export a toolkit workspace."""
import argparse
import base64
import json
import os
from pathlib import Path
import shutil
from xml.sax.saxutils import escape

import requests
from dotenv import load_dotenv
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak

ROOT = Path(__file__).resolve().parent
MODEL = 'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro'


def read_json(text):
    # Accept one complete Markdown JSON wrapper, but never extract fragments
    # or repair malformed/truncated JSON.
    text = text.strip()
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0] in ('```json', '```') and lines[-1] == '```':
        text = '\n'.join(lines[1:-1])
    def pairs(entries):
        result = {}
        for k, v in entries:
            if k in result:
                raise ValueError(f'Duplicate JSON key: {k}')
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))


def validate(data, profile):
    if set(data) != {'exam_id', 'items', 'review_flags'} or data['exam_id'] != profile['exam_id']:
        raise ValueError('Rubric must have the expected exam ID, items and review_flags.')
    parts = {p['part_id']: p for p in profile['questions']}
    totals = dict.fromkeys(parts, 0)
    counts = dict.fromkeys(parts, 0)
    seen = set()
    for item in data['items']:
        part = item['part_id']
        if part not in parts or item['problem_id'] != parts[part]['problem_id']:
            raise ValueError('Unknown question/section ID.')
        counts[part] += 1
        label = item['rubric_item']
        if label != f'{part}.c{counts[part]}' or label in seen:
            raise ValueError('Criterion IDs must be unique and sequential within each question.')
        seen.add(label)
        maximum = item['max_points']
        scores = item['allowed_points']
        if type(maximum) not in (int, float) or maximum <= 0 or maximum * 2 % 1:
            raise ValueError('Criterion maximum must be a positive half-point multiple.')
        if any(type(v) not in (int, float) or v < 0 or v > maximum or v * 2 % 1 for v in scores):
            raise ValueError('Invalid allowed score.')
        if scores != sorted(set(scores)) or not scores or scores[0] != 0 or scores[-1] != maximum:
            raise ValueError('Invalid allowed_points endpoints/order.')
        if item['score_mode'] != 'allowed' or item['dependencies'] != []:
            raise ValueError('Expected allowed score mode and empty dependencies.')
        if [level['points'] for level in item['levels']] != scores:
            raise ValueError('Score levels must exactly match allowed_points.')
        if any(not isinstance(level['descriptor'], str) or not level['descriptor'].strip() for level in item['levels']):
            raise ValueError('Missing level descriptor.')
        for field in ('rubric_name', 'description', 'accepted_alternatives', 'common_errors', 'notes'):
            if not isinstance(item[field], str) or (field != 'notes' and not item[field].strip()):
                raise ValueError(f'Invalid {field}.')
        if len(item['rubric_name']) > 65 or '\n' in item['rubric_name']:
            raise ValueError('Criterion name too long or multiline.')
        if ('correct_option' in item) != ('correct_answer' in item):
            raise ValueError('Multiple-choice keys require both option and answer.')
        if 'correct_option' in item and any(not isinstance(item[k], str) or not item[k].strip()
                                          for k in ('correct_option', 'correct_answer')):
            raise ValueError('Multiple-choice key must contain nonempty strings.')
        if item.get('difficulty_level') not in ('basic', 'intermediate', 'advanced'):
            raise ValueError('difficulty_level must be basic, intermediate or advanced.')
        if type(item.get('course_specific')) is not bool:
            raise ValueError('course_specific must be true or false.')
        totals[part] += maximum
    if not data['items'] or any(totals[p] != parts[p]['max_points'] for p in parts):
        raise ValueError('Missing questions or question totals do not match the profile.')
    if sum(totals.values()) != profile['total_points']:
        raise ValueError('Exam total does not match.')
    if not isinstance(data['review_flags'], list):
        raise ValueError('review_flags must be a list.')
    for flag in data['review_flags']:
        if flag['part_id'] not in parts or not isinstance(flag['detail'], str) or not flag['detail'].strip():
            raise ValueError('Invalid review flag.')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save_api_error(response, output, key):
    # Persist only the response body/status, never request headers or credentials.
    body = response.text
    if key:
        body = body.replace(key, '[REDACTED]')
    path = output / 'api_error.json'
    write_json(path, {'status_code': response.status_code,
                      'body': body[:20000], 'body_truncated': len(body) > 20000})
    return path


def supporting_material(profile, inputs):
    """Read optional local paper text and PNG/JPEG images; never fetch image URLs."""
    def local_file(name):
        path = (inputs / name).resolve()
        if not path.is_relative_to(inputs.resolve()) or not path.is_file():
            raise ValueError('Supporting files must exist inside Inputs/.')
        return path
    text = ''
    if profile.get('supporting_text'):
        text = local_file(profile['supporting_text']).read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError('Supporting text is empty.')
    images = []
    for entry in profile.get('images', []):
        path = local_file(entry['path'])
        raw = path.read_bytes()
        if raw.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'image/png'
        elif raw.startswith(b'\xff\xd8\xff'):
            mime = 'image/jpeg'
        else:
            raise ValueError('Supporting images must be PNG or JPEG.')
        if not entry.get('description', '').strip():
            raise ValueError('Every supporting image needs a description.')
        images.append((path, mime, entry['description']))
    return text, images


def user_content(profile, questions, solution, paper, images):
    text = 'EXAM PROFILE\n' + json.dumps(profile, ensure_ascii=False)
    text += '\n\nQUESTION TEXT\n' + questions + '\n\nREFERENCE SOLUTION\n' + solution
    if paper:
        text += '\n\nSUPPORTING MATERIAL (paper/source excerpt)\n' + paper
    if not images:
        return text  # Preserve the existing text-only request format.
    content = [{'type': 'text', 'text': text}]
    for path, mime, description in images:
        content.append({'type': 'text', 'text': 'ATTACHED IMAGE: ' + description})
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}})
    return content


def export(data, profile, output, toolkit, questions, solution, paper="", images=()):
    for name in ('Rubrics', 'Prompts', 'RawExams', 'evals', 'Inputs'):
        (output / name).mkdir(exist_ok=True)
    (output / 'Inputs/questions.txt').write_text(questions, encoding='utf-8')
    (output / 'Inputs/reference_solution.txt').write_text(solution, encoding='utf-8')
    items = []
    for item in data['items']:
        rec = {k: item[k] for k in ('rubric_item', 'rubric_name', 'problem_id', 'part_id',
                                   'max_points', 'score_mode', 'allowed_points', 'dependencies')}
        for key in ('correct_option', 'correct_answer'):
            if key in item:
                rec[key] = item[key]
        rec['notes'] = '\n'.join([
            item['description'],
            *[f"{v['points']} points: {v['descriptor']}" for v in item['levels']],
            'Accepted alternatives: ' + item['accepted_alternatives'],
            'Common errors: ' + item['common_errors'], item['notes'],
        ])
        items.append(rec)
    write_json(output / 'rubric_manifest.json', {
        'exam_id': profile['exam_id'], 'expected_total_max_points': profile['total_points'], 'items': items})
    config = read_json((toolkit / 'examples/minimal_exam/exam_config.json').read_text())
    config.update(exam_id=profile['exam_id'], exam_title=profile['exam_title'],
                  approved_for_scoring=False,
                  notes='DRAFT: review rubric.json and Rubrics/rubric.pdf before approval. Grading prompt supplied separately. '
                        + profile.get('grading_notes', '') + '\n' + json.dumps(data['review_flags'], ensure_ascii=False))
    write_json(output / 'exam_config.json', config)
    font = 'Helvetica'
    for candidate in ('/Library/Fonts/Arial Unicode.ttf',
                      '/System/Library/Fonts/Supplemental/Arial.ttf',
                      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(candidate).is_file():
            pdfmetrics.registerFont(TTFont('RubricFont', candidate))
            font = 'RubricFont'
            break
    body = ParagraphStyle('RubricBody', fontName=font, fontSize=10, leading=14, spaceAfter=7)
    heading = ParagraphStyle('Criterion', parent=body, fontSize=9, leading=13, spaceBefore=10)
    story = []
    def paragraph(text, style=body):
        story.append(Paragraph(escape(text).replace('\n', '<br/>'), style))
    paragraph(profile['exam_title'] + ' - DRAFT RUBRIC')
    paragraph('QUESTION TEXT (shared case and instructions included)')
    paragraph(questions)
    paragraph('REFERENCE SOLUTION')
    paragraph(solution)
    if paper:
        paragraph('SUPPORTING MATERIAL (paper/source excerpt)')
        paragraph(paper)
    for path, mime, description in images:
        story.append(PageBreak())
        paragraph(description)
        figure = Image(str(path))
        figure._restrictSize(460, 620)
        story.append(figure)
    if images:
        story.append(PageBreak())
    paragraph('SCORING CRITERIA')
    for item in items:
        paragraph(f"{item['rubric_item']} - {item['rubric_name']} - {item['max_points']:g} points:", heading)
        paragraph(item['notes'])
    paragraph('REVIEW FLAGS')
    for flag in data['review_flags']:
        paragraph(flag['part_id'] + ': ' + flag['detail'])
    SimpleDocTemplate(str(output / 'Rubrics/rubric.pdf')).build(story)
    # The grading template is supplied separately; do not prepare a grader prompt here.


def request_rubric(request, output, base, key):
    print(f"Generating rubric with {request['model']} ...", flush=True)
    response = requests.post(base + '/chat/completions', json=request,
                             headers={'Authorization': f'Bearer {key}'}, timeout=900,
                             allow_redirects=False)
    if response.status_code != 200:
        error_path = save_api_error(response, output, key)
        raise RuntimeError(f'API HTTP {response.status_code}; server error details saved to {error_path}. No automatic retry.')
    result = response.json()
    write_json(output / 'response.json', result)
    choice = result['choices'][0]
    raw = choice['message'].get('content') or ''
    (output / 'model_output.txt').write_text(raw, encoding='utf-8')
    if choice.get('finish_reason') != 'stop':
        raise ValueError('Incomplete response saved; retry explicitly with a suitable output budget.')
    return raw


def batch_profiles(profile, size):
    if size <= 0:
        raise ValueError('Batch size must be positive.')
    for start in range(0, len(profile['questions']), size):
        parts = profile['questions'][start:start + size]
        yield {**profile, 'questions': parts,
               'total_points': sum(p['max_points'] for p in parts)}


def generate_batches(request, profile, questions, solution, paper, images,
                     output, base, key, size, resume=False):
    combined = {'exam_id': profile['exam_id'], 'items': [], 'review_flags': []}
    profiles = list(batch_profiles(profile, size))
    for number, scoped in enumerate(profiles, 1):
        folder = output / 'batches' / f'{number:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        scope = ('BATCH SCOPE: Generate criteria only for the question part IDs in '
                 'EXAM PROFILE below. The full question/reference texts are retained '
                 'as context, not as additional scored parts. Use the original per-part '
                 'maxima and the same depth, partial-credit rules and quality standards. '
                 'Apply review guidance to the assigned parts; return review flags only '
                 'with their exact assigned part IDs. Do not rescale to the full-exam '
                 f"total ({profile['total_points']} points).\n\n")
        content = user_content(scoped, questions, solution, paper, images)
        if isinstance(content, str):
            content = scope + content
        else:
            content[0]['text'] = scope + content[0]['text']
        current = {**request, 'messages': [request['messages'][0],
                                         {'role': 'user', 'content': content}]}
        saved = folder / 'request.json'
        if saved.exists():
            if not resume or read_json(saved.read_text()) != current:
                raise ValueError('Batch request differs from saved inputs/settings; use a fresh output directory.')
        else:
            write_json(saved, current)
        ids = ', '.join(p['part_id'] for p in scoped['questions'])
        print(f'Batch {number}/{len(profiles)}: {ids}', flush=True)
        cached = folder / 'rubric.json'
        if resume and cached.exists():
            data = read_json(cached.read_text())
            print('Reusing validated saved batch; no API call.', flush=True)
        else:
            # Reuse completed responses after a parsing/validation failure; never
            # pay again just because a saved complete response needs local repair.
            raw_path = folder / 'model_output.txt'
            response_path = folder / 'response.json'
            complete = (resume and raw_path.exists() and response_path.exists()
                        and read_json(response_path.read_text())['choices'][0].get('finish_reason') == 'stop')
            raw = raw_path.read_text() if complete else request_rubric(current, folder, base, key)
            data = read_json(raw)
        validate(data, scoped)  # Reject omitted, duplicate/out-of-scope parts and wrong totals.
        write_json(cached, data)
        combined['items'].extend(data['items'])
        combined['review_flags'].extend(data['review_flags'])
    order = {p['part_id']: i for i, p in enumerate(profile['questions'])}
    combined['items'].sort(key=lambda item: order[item['part_id']])
    validate(combined, profile)  # Full original exam coverage and original total.
    return combined


def default_toolkit():
    # Scoring toolkit copied into the project (see grading_toolkit/UPSTREAM.md).
    return ROOT / 'grading_toolkit'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exam', type=Path, required=True, help='Path to the exam profile')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--batch-size', type=int,
                        help='Opt in to sequential batches of this many question parts; default: one request')
    parser.add_argument('--resume', action='store_true',
                        help='Resume an explicitly batched run with unchanged inputs/settings')
    parser.add_argument('--model', default=MODEL, choices=[
        'CSCS-Inference/google/gemma-4-31B-it',
        'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro'],
        help='Approved Swiss AI rubric model (default: Kimi)')
    parser.add_argument('--toolkit', type=Path, default=default_toolkit())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Check local inputs only; no API request')
    mode.add_argument('--generate', action='store_true', help='Send reference material to the Swiss AI API')
    mode.add_argument('--from-json', type=Path, help='Export/validate a saved rubric JSON without calling a model')
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error('--batch-size must be positive.')
    if args.batch_size is not None and args.from_json:
        parser.error('--batch-size is only for generation or local --check.')
    if args.resume and (not args.generate or args.batch_size is None):
        parser.error('--resume requires --generate and --batch-size.')
    profile_path = args.exam.resolve()
    profile = read_json(profile_path.read_text(encoding='utf-8'))
    inputs = profile_path.parent / 'Inputs'
    questions = (inputs / 'questions.txt').read_text(encoding='utf-8')
    solution = (inputs / 'reference_solution.txt').read_text(encoding='utf-8')
    prompt = (ROOT / 'prompts/01_rubric_generation_prompt.txt').read_text(encoding='utf-8')
    paper, images = supporting_material(profile, inputs)
    toolkit = args.toolkit.resolve()
    if not (toolkit / 'examples/minimal_exam/exam_config.json').is_file():
        raise ValueError('Toolkit config template not found; use --toolkit PATH.')
    if not questions.strip() or not solution.strip() or not prompt.strip():
        raise ValueError('An input is empty.')
    if sum(p['max_points'] for p in profile['questions']) != profile['total_points']:
        raise ValueError('Invalid exam profile totals.')
    for part in profile['questions']:
        if part['question_text'] not in ' '.join(questions.split()):
            raise ValueError('Profile question text is not present in questions.txt.')
    if args.check:
        print(f"Inputs ready: {len(profile['questions'])} questions, {profile['total_points']} points, {len(images)} images. No API call.")
        if args.batch_size is not None:
            for n, scoped in enumerate(batch_profiles(profile, args.batch_size), 1):
                print(f"Batch {n}: " + ', '.join(p['part_id'] for p in scoped['questions'])
                      + f"; {scoped['total_points']} points")
        return
    if args.output_dir is None:
        parser.error('Choose a fresh --output-dir for this draft.')
    output = args.output_dir.resolve()
    if output.exists() and not args.resume:
        raise ValueError('Output exists; choose a fresh directory.')
    # Offline conversion needs no credentials. Live mode trusts only the designated host.
    request = {'model': args.model, 'messages': [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': user_content(profile, questions, solution, paper, images)}],
        'stream': False}
    if args.generate:
        load_dotenv(ROOT / '.env')
        key = os.getenv('SWISSAI_API_KEY', '').strip()
        base = os.getenv('SWISSAI_BASE_URL', 'https://api.swissai.svc.cscs.ch/v1').rstrip('/')
        if base != 'https://api.swissai.svc.cscs.ch/v1':
            raise ValueError('Reference material may only be sent to the designated Swiss AI endpoint.')
        if not key or key == 'REPLACE_ME':
            raise ValueError('Set SWISSAI_API_KEY in the project .env.')
        request['max_tokens'] = int(os.getenv('SWISSAI_RUBRIC_MAX_TOKENS', '16000'))
    if args.resume:
        previous = output / 'request.json'
        if not previous.is_file() or read_json(previous.read_text()) != request:
            raise ValueError('Resume requires the same saved inputs, prompt, model and token budget.')
    output.mkdir(parents=True, exist_ok=args.resume)
    write_json(output / 'request.json', request)
    (output / 'prompt.txt').write_text(prompt, encoding='utf-8')
    if args.batch_size is not None:
        data = generate_batches(request, profile, questions, solution, paper, images,
                                output, base, key, args.batch_size, args.resume)
    else:
        if args.from_json:
            raw = args.from_json.read_text(encoding='utf-8')
        else:
            raw = request_rubric(request, output, base, key)
        data = read_json(raw)
    validate(data, profile)
    write_json(output / 'rubric.json', data)
    export(data, profile, output, toolkit, questions, solution, paper, images)
    write_json(output / 'exam_profile.json', profile)
    if paper:
        target = output / 'Inputs' / profile['supporting_text']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(paper, encoding='utf-8')
    for entry, (path, mime, description) in zip(profile.get('images', []), images):
        target = output / 'Inputs' / entry['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    print(f'Draft ready: {output}\nReview rubric.json and Rubrics/rubric.pdf. Then record its hashes in rubric_versions/ before grading with grade_answers.py.')


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError,
            RuntimeError) as error:
        key = os.getenv('SWISSAI_API_KEY', '')
        message = str(error)
        if key:
            message = message.replace(key, '[REDACTED]')
        raise SystemExit(message)
