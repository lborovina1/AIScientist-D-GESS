"""Swiss AI baseline: student exam materials -> seven models -> toolkit answer PDFs."""
import argparse
import base64
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import time
from urllib.parse import urlparse
from xml.sax.saxutils import escape

import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent
MODELS = (
    ('apertus_8b', 'CSCS-Inference/swiss-ai/Apertus-v1.5-8B'),
    ('apertus_70b', 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B'),
    ('gemma', 'CSCS-Inference/google/gemma-4-31B-it'),
    ('mistral', 'RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506'),
    ('qwen', 'RCP-AIaaS/Qwen/Qwen3.6-35B-A3B'),
    ('nemotron', 'CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16'),
    ('glm_flash', 'RCP-AIaaS/zai-org/GLM-5.3-Flash'),
)
ANSWER_PROMPT = ROOT / 'prompts/02_answering_prompt.txt'
# Text-only input policy; figure descriptions must be supplied in the supporting text.
TEXT_INPUT_MODELS = {MODELS[n][1] for n in (0, 1, 2, 5)}
# Student-input layouts: questions first (v1), or supporting material first (v2).
LAYOUTS = {'v1': 'questions_then_paper_tagged_v1', 'v2': 'supporting_material_then_questions_v2'}


def answering_prompt(course='Not specified; use the exam text', language='Use the language of each question'):
    text = '\n'.join(line for line in ANSWER_PROMPT.read_text(encoding='utf-8').splitlines()
                     if not line.lstrip().startswith('#')).strip()
    text = text.replace('{{COURSE_NAME}}', course).replace('{{EXAM_LANGUAGE}}', language)
    if not text or re.search(r'\{\{[^{}]+\}\}', text):
        raise ValueError('Answering prompt is empty or contains unfilled placeholders.')
    return text


def student_materials(workspace):
    # Select only public exam metadata; never serialize the profile/review guidance.
    profile = json.loads((workspace / 'exam_profile.json').read_text(encoding='utf-8'))
    course, language = profile['exam_title'], profile['exam_language']
    if not all(isinstance(v, str) and v.strip() for v in (course, language)):
        raise ValueError('Exam title and language must be nonempty strings.')
    inputs = workspace / 'Inputs'
    paper, images, sources = '', [], []
    def local(name):
        path = inputs / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError('Student materials must be ordinary files inside Inputs/.')
        return path
    if profile.get('supporting_text'):
        # Do not allow a configuration to redirect the solver to a reference solution.
        if profile['supporting_text'] != 'supporting_material.txt':
            raise ValueError('Only Inputs/supporting_material.txt is allowed as paper text.')
        path = local('supporting_material.txt');paper = path.read_text(encoding='utf-8')
        if not paper.strip():raise ValueError('Student paper text is empty.')
        sources.append(str(path))
    for entry in profile.get('images', []):
        name = entry['path']
        if not re.fullmatch(r'images/[A-Za-z0-9_-]+\.(?:png|jpg|jpeg)', name):
            raise ValueError('Student images must be PNG/JPEG files in Inputs/images/.')
        include = entry.get('solver_input', True)
        if type(include) is not bool:
            raise ValueError('solver_input must be true or false.')
        if not include:
            continue  # Paper text already transcribed; retain its images for source/rubric review.
        path = local(name);raw = path.read_bytes()
        if raw.startswith(b'\x89PNG\r\n\x1a\n'):mime = 'image/png'
        elif raw.startswith(b'\xff\xd8\xff'):mime = 'image/jpeg'
        else:raise ValueError('Invalid student image format.')
        images.append((str(path), mime, base64.b64encode(raw).decode('ascii')))
        sources.append(str(path))
    return answering_prompt(course, language), paper, images, sources



def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def question_text(path):
    if path.suffix.lower() == '.txt':
        text = path.read_text(encoding='utf-8')
    elif path.suffix.lower() == '.pdf':
        text = '\n\n'.join(page.extract_text() or '' for page in PdfReader(path).pages)
    else:
        raise ValueError('Questions must be a .txt or text-based .pdf file.')
    if not text.strip():
        raise ValueError('No question text found; transcribe scanned questions first.')
    return text


def make_request(model, questions, max_tokens, system_prompt=None, paper='', images=(), layout='v1'):
    if layout == 'v1':
        # Questions first, then the paper; no closing instruction (baseline_v1).
        content = '<exam_questions>\n' + questions + '\n</exam_questions>'
        if paper:
            content += '\n\n<provided_paper>\n' + paper + '\n</provided_paper>'
        if images and model in TEXT_INPUT_MODELS:
            content += ('\n\nInput limitation: this text-only model receives the supplied paper transcription '
                        'and its figure captions, but cannot receive the original images. '
                        'Do not infer unseen image details.')
        if images and model not in TEXT_INPUT_MODELS:
            content = [{'type': 'text', 'text': content}]
            for path, mime, encoded in images:
                content.append({'type': 'text', 'text': 'Student-provided exam image: ' + Path(path).name})
                content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}})
        return finish_request(model, content, max_tokens, system_prompt)
    if layout != 'v2':
        raise ValueError(f'Unknown layout {layout!r}.')
    # v2: student source material comes first; the task always ends the user message.
    supporting = ''
    if paper:
        supporting = 'PROVIDED PAPER, FIGURE CAPTIONS AND DESCRIPTIONS\n' + paper
    if images and model in TEXT_INPUT_MODELS:
        supporting += ('\n\nInput limitation: this text-input run receives the supplied paper transcription '
                       'with its figure captions and descriptions, but no original images. '
                       'Do not infer unseen image details.')
    task = ('EXAM QUESTIONS - ANSWER ALL\n' + questions.strip()
            + '\nEND OF EXAM QUESTIONS\n\nAnswer all the exam questions above now, '
              'using the supplied supporting material where applicable. '
              'Begin each answer with its question label; do not ask for the questions again.')
    if images and model not in TEXT_INPUT_MODELS:
        content = [{'type': 'text', 'text': supporting}]
        for path, mime, encoded in images:
            content.append({'type': 'text', 'text': 'Student-provided exam image: ' + Path(path).name})
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{encoded}'}})
        content.append({'type': 'text', 'text': 'END OF SUPPORTING MATERIAL\n\n' + task})
    else:
        content = (supporting + '\nEND OF SUPPORTING MATERIAL\n\n' if supporting else '') + task
    return finish_request(model, content, max_tokens, system_prompt)


def finish_request(model, content, max_tokens, system_prompt):
    payload = {
        'model': model,
        'messages': [{'role': 'system', 'content': system_prompt if system_prompt is not None else answering_prompt()},
                     {'role': 'user', 'content': content}],
        'max_tokens': max_tokens, 'stream': False,
    }
    # The GLM model card documents a default of max; use low for this baseline.
    if model == 'RCP-AIaaS/zai-org/GLM-5.3-Flash':
        payload['reasoning_effort'] = 'low'
    return payload


def response_warnings(answer, questions):
    """Flag obvious non-answers; this is not correctness or full semantic grading."""
    warnings = []
    if re.search(r'(?:please|kindly)\s+(?:provide|send|share)[^.!?\n]{0,180}questions', answer, re.I):
        warnings.append('Response asks for questions that were already supplied.')
    tokens = answer.split()
    if len(tokens) > 100:
        from collections import Counter
        count = Counter(tokens).most_common(1)[0][1]
        if count > len(tokens) * 0.5:
            warnings.append('Response is dominated by a repeated token.')
    # Network-style numbered headers can be checked without reading a rubric.
    # Other exams use nested numbering; their semantic coverage still needs review.
    labels = re.findall(r'^Question (\d+)(?: of \d+)?\s*:', questions, re.M)
    for label in labels:
        pattern = (r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:(?:Question|Answer)\s+)?'
                   + re.escape(label) + r'(?:[.):]|(?=\s|$))')
        if not re.search(pattern, answer, re.M | re.I):
            warnings.append(f'No identifiable answer label for question {label}; manual review required.')
    return warnings


def api(base, key, method, path, **kwargs):
    response = requests.request(method, base + path,
                                headers={'Authorization': f'Bearer {key}'},
                                timeout=900, allow_redirects=False, **kwargs)
    if not response.ok:
        raise RuntimeError(f'API HTTP {response.status_code}; no automatic retry.')
    return response.json()


def answer_pdf(answer, path):
    font = 'Helvetica'
    for candidate in ('/Library/Fonts/Arial Unicode.ttf',
                      '/System/Library/Fonts/Supplemental/Arial.ttf',
                      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(candidate).is_file():
            pdfmetrics.registerFont(TTFont('AnswerFont', candidate))
            font = 'AnswerFont'
            break
    style = getSampleStyleSheet()['BodyText']
    style.fontName = font
    story = []
    for paragraph in answer.split('\n\n'):
        story.extend([Paragraph(escape(paragraph).replace('\n', '<br/>'), style), Spacer(1, 8)])
    # A failed PDF export must never leave a partial file in the scoring input folder.
    temporary = path.with_suffix('.pdf.tmp')
    try:
        SimpleDocTemplate(str(temporary)).build(story)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_model(base, key, model, questions, max_tokens, output, pdf_path, question_file,
              system_prompt=None, paper='', images=(), sources=(), layout='v1'):
    output.mkdir(parents=True)
    payload = make_request(model, questions, max_tokens, system_prompt, paper, images, layout)
    record = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'base_url': base, 'request': payload,
        'question_file': str(question_file.resolve()),
        'answer_pdf': str(pdf_path.resolve()), 'status': 'started',
        'system_prompt_file': str(ANSWER_PROMPT), 'supporting_files': list(sources),
        'input_condition': ('paper_text_and_figure_captions_only' if images and model in TEXT_INPUT_MODELS
                            else 'paper_text_and_images' if images else 'paper_text' if paper else 'questions_only'),
        'images_sent': 0 if model in TEXT_INPUT_MODELS else len(images),
        'input_layout': LAYOUTS[layout],
    }
    write_json(output / 'run.json', record)
    started = time.monotonic()
    try:
        result = api(base, key, 'POST', '/chat/completions', json=payload)
        write_json(output / 'response.json', result)
        record.update(reported_model=result.get('model'), usage=result.get('usage'))
        choice = result['choices'][0]
        record['finish_reason'] = choice.get('finish_reason')
        answer = choice['message'].get('content')
        if choice.get('finish_reason') != 'stop' or not isinstance(answer, str) or not answer.strip():
            raise ValueError('Incomplete/empty response saved; no answer PDF exported.')
        (output / 'answer.txt').write_text(answer, encoding='utf-8')
        warnings = response_warnings(answer, questions)
        if warnings:
            record.update(status='invalid_response', validation_warnings=warnings)
        else:
            answer_pdf(answer, pdf_path)
            record['status'] = 'complete'
    except (requests.RequestException, RuntimeError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        # Do not log raw network exceptions, headers or response bodies as errors.
        record.update(status='failed', error=(str(error).replace(key, '[REDACTED]')
                      if isinstance(error, (RuntimeError, ValueError))
                      and not isinstance(error, requests.RequestException)
                      else f'{type(error).__name__}; inspect saved response if present.'))
    finally:
        record['elapsed_seconds'] = round(time.monotonic() - started, 3)
        write_json(output / 'run.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('questions', nargs='?', type=Path, help='Legacy single-model question-only TXT/PDF')
    parser.add_argument('--exam', type=Path, help='One workspace directory; runs the seven fixed models')
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--model', help='Single-model mode only')
    parser.add_argument('--output-dir', type=Path, help='Fresh folder for responses, text answers and run records')
    parser.add_argument('--first-id', type=int, default=1, help='First numeric answer ID (default 1; use 8 for a second seven-model run)')
    parser.add_argument('--max-tokens', type=int, help='Same output budget for all models (default SWISSAI_MAX_TOKENS or 16384)')
    parser.add_argument('--layout', choices=sorted(LAYOUTS), default='v1',
                        help='User-message layout (default v1, as in baseline_v1; v2: material first, then questions)')
    parser.add_argument('--check', action='store_true', help='Show question source, models and output paths; no API calls or writes')
    parser.add_argument('--allow-held-out', action='store_true', help='Explicitly permit final evaluation of a held-out workspace')
    args = parser.parse_args()
    if args.exam and (args.questions or args.model):
        parser.error('--exam cannot be combined with a question file or --model.')
    if args.list_models and (args.exam or args.questions or args.check):
        parser.error('--list-models is a separate command.')
    if not args.list_models and not (args.exam or args.questions):
        parser.error('Provide --exam WORKSPACE, a question file, or --list-models.')
    if args.first_id < 1:
        parser.error('--first-id must be positive.')
    load_dotenv(ROOT / '.env')
    base = os.getenv('SWISSAI_BASE_URL', 'https://api.swissai.svc.cscs.ch/v1').rstrip('/')
    url = urlparse(base)
    if (url.scheme != 'https' or url.hostname not in ('api.swissai.svc.cscs.ch', 'serving.swissai.svc.cscs.ch')
            or url.username or url.password or url.query or url.fragment):
        parser.error('SWISSAI_BASE_URL must be an approved Swiss AI HTTPS endpoint.')
    key = os.getenv('SWISSAI_API_KEY', '').strip()
    if args.list_models:
        if not key or key == 'REPLACE_ME':parser.error('Set SWISSAI_API_KEY in .env.')
        for model in api(base, key, 'GET', '/models')['data']:print(model['id'])
        return
    max_tokens = args.max_tokens if args.max_tokens is not None else int(os.getenv('SWISSAI_MAX_TOKENS', '16384'))
    if max_tokens <= 0:parser.error('--max-tokens must be positive.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    if args.exam:
        workspace = args.exam.resolve()
        # Fixed question path; separately allowlist student paper text and images.
        source = workspace / 'Inputs/questions.txt'
        if source.is_symlink() or source.resolve() != source or not source.is_file():
            parser.error('Expected an ordinary Inputs/questions.txt inside the workspace.')
        models = MODELS
        output = args.output_dir or ROOT / 'runs/baseline' / workspace.name / stamp
        pdf_dir = workspace / 'RawExams'
        split = json.loads((workspace / 'exam_profile.json').read_text(encoding='utf-8')).get('split')
        if split == 'held_out' and not (args.allow_held_out or args.check):
            parser.error('Held-out questions are reserved for final evaluation; use --allow-held-out only after freezing the harness.')
        system_prompt, paper, images, sources = student_materials(workspace)
    else:
        source = args.questions.resolve()
        model = args.model or os.getenv('SWISSAI_MODEL', '').strip()
        if not model or model == 'REPLACE_ME':parser.error('Set SWISSAI_MODEL or pass --model.')
        models = (('model', model),)
        output = args.output_dir or ROOT / 'runs/baseline' / stamp
        pdf_dir = output
        system_prompt, paper, images, sources = answering_prompt(), '', [], []
    questions = question_text(source)
    output = output.resolve()
    if output.exists():parser.error('Output directory already exists; choose a fresh --output-dir.')
    if pdf_dir.is_symlink():parser.error('Answer folder must not be a symlink.')
    plan = [{'answer_id': args.first_id + n, 'name': name, 'model': model,
             'pdf': str(pdf_dir / f'Exam{args.first_id + n:03d}.pdf')}
            for n, (name, model) in enumerate(models)]
    for entry in plan:
        if Path(entry['pdf']).exists():parser.error(f"Answer already exists: {entry['pdf']}; use a new --first-id.")
    print(f'Question source: {source}\nSystem prompt: {ANSWER_PROMPT}\nStudent paper text: {bool(paper)}; images: {len(images)}\nOutput budget: {max_tokens}; layout: {LAYOUTS[args.layout]}; records: {output}')
    for entry in plan:print(f"{entry['answer_id']:03d} {entry['name']}: {entry['model']} -> {entry['pdf']}")
    if images:
        print('Apertus, Gemma and Nemotron receive paper text, captions and descriptions without images; this is recorded.')
    if args.check:
        print('Check only: no API calls or files written.')
        return
    if not key or key == 'REPLACE_ME':parser.error('Set SWISSAI_API_KEY in .env.')
    output.mkdir(parents=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / 'models.json', plan)
    failed = []
    for entry in plan:
        print(f"Requesting {entry['name']} ...", flush=True)
        folder = output / entry['name'] if args.exam else output / 'model'
        record = run_model(base, key, entry['model'], questions, max_tokens,
                           folder, Path(entry['pdf']), source, system_prompt, paper, images, sources, args.layout)
        entry['status'] = record['status']
        write_json(output / 'models.json', plan)
        print(f"{entry['name']}: {record['status']} ({record['elapsed_seconds']}s)", flush=True)
        if record['status'] != 'complete':failed.append(entry['name'])
    print(f'Records saved in {output}')
    if failed:raise RuntimeError('Failed models: ' + ', '.join(failed) + '. No retries; inspect their run.json files.')


if __name__ == '__main__':
    try:
        main()
    except (requests.RequestException, RuntimeError, OSError, ValueError) as error:
        # Raw network exceptions may contain private URLs; keep those errors generic.
        if isinstance(error, requests.RequestException):raise SystemExit('Swiss AI network request failed.')
        key = os.getenv('SWISSAI_API_KEY', '')
        raise SystemExit(str(error).replace(key, '[REDACTED]') if key else str(error))
