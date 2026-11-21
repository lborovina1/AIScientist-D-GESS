"""Offline grader tests: request content, validation, traceability and no-overwrite rules."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grade_answers as g

ENV = {'SWISSAI_API_KEY': 'invented-secret', 'SWISSAI_BASE_URL': 'https://api.swissai.svc.cscs.ch/v1'}
RUN = '20260101_000000_000000'
ITEMS = [
    {'rubric_item': '1.c1', 'rubric_name': 'Invented criterion one', 'problem_id': '1', 'part_id': '1',
     'max_points': 2, 'score_mode': 'allowed', 'allowed_points': [0, 1, 2], 'dependencies': [],
     'difficulty_level': 'basic', 'course_specific': False, 'description': 'Invented description',
     'levels': [{'points': p, 'descriptor': f'Level {p}'} for p in (0, 1, 2)],
     'accepted_alternatives': [], 'common_errors': [], 'notes': ''},
    {'rubric_item': '1.c2', 'rubric_name': 'Invented criterion two', 'problem_id': '1', 'part_id': '1',
     'max_points': 1.5, 'score_mode': 'allowed', 'allowed_points': [0, 0.5, 1, 1.5], 'dependencies': [],
     'difficulty_level': 'advanced', 'course_specific': True, 'description': 'Invented description',
     'levels': [{'points': p, 'descriptor': f'Level {p}'} for p in (0, 0.5, 1, 1.5)],
     'accepted_alternatives': [], 'common_errors': [], 'notes': ''},
]
ITEM_Q2 = {**ITEMS[0], 'rubric_item': '2.c1', 'rubric_name': 'Invented criterion three', 'problem_id': '2',
           'part_id': '2', 'max_points': 1, 'allowed_points': [0, 1],
           'levels': [{'points': p, 'descriptor': f'Level {p}'} for p in (0, 1)]}
QUESTIONS = [{'problem_id': '1', 'part_id': '1', 'max_points': 3.5, 'question_text': '1. Invented question?'}]
QUESTION_2 = {'problem_id': '2', 'part_id': '2', 'max_points': 1, 'question_text': '2. Second invented question?'}
ANSWERS = {1: '# Heading kept\n1. Invented answer mentioning {{RUBRIC}} literally.', 2: 'Second invented answer.'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def reply(scores=(2, 1.5), content=None, finish='stop', items=ITEMS):
    grades = [{'rubric_item': i['rubric_item'], 'rubric_name': i['rubric_name'], 'max_points': i['max_points'],
               'awarded_points': s, 'explanation': 'Invented explanation.'} for i, s in zip(items, scores)]
    text = content if content is not None else json.dumps(
        {'grades': grades, 'human_review_recommended': False, 'human_review_reason': ''})
    return {'model': g.GRADER_MODEL, 'choices': [{'finish_reason': finish, 'message': {'content': text}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5,
                      'completion_tokens_details': {'reasoning_tokens': 3}, 'prompt_tokens_details': {'cached_tokens': 4}}}


def per_question(scores):
    """Fake grader for a multi-question exam: answers each request with the criteria of its question."""
    def answer(base, key, json):
        criteria = json['messages'][1]['content'].split('<criteria_list>\n')[1].split('\n</criteria_list>')[0]
        labels = [line.split(' | ')[0] for line in criteria.splitlines()]
        items = [i for i in ITEMS + [ITEM_Q2] if i['rubric_item'] in labels]
        return reply(scores=[scores[i['rubric_item']] for i in items], items=items)
    return answer


def build(root, images=False, two_questions=False):
    w = root / 'workspaces/exam'
    items = ITEMS + [ITEM_Q2] if two_questions else ITEMS
    (w / 'Inputs/images').mkdir(parents=True)
    (w / 'Rubrics').mkdir()
    profile = {'exam_title': 'Invented course', 'exam_language': 'English', 'grading_notes': 'Invented notes',
               'review_guidance': ['REVIEW_SENTINEL'], 'questions': QUESTIONS + ([QUESTION_2] if two_questions else [])}
    if images:
        profile.update(supporting_text='supporting_material.txt',
                       images=[{'path': 'images/fig.png', 'description': 'Invented figure'}])
        (w / 'Inputs/supporting_material.txt').write_text('Invented paper text.')
        (w / 'Inputs/images/fig.png').write_bytes(b'\x89PNG\r\n\x1a\ninvented')
    (w / 'exam_profile.json').write_text(json.dumps(profile))
    (w / 'Inputs/questions.txt').write_text('1. Invented question?')
    (w / 'Inputs/reference_solution.txt').write_text('Invented reference solution with {{ANSWER}} literally.')
    (w / 'Rubrics/rubric.pdf').write_bytes(b'%PDF-invented')
    (w / 'rubric.json').write_text(json.dumps({'exam_id': 'INVENTED', 'items': items,
                                               'review_flags': [{'part_id': '1', 'detail': 'FLAG_SENTINEL'}]}))
    keys = ('rubric_item', 'rubric_name', 'max_points', 'part_id', 'problem_id', 'score_mode', 'notes',
            'dependencies', 'allowed_points')
    (w / 'rubric_manifest.json').write_text(json.dumps({
        'exam_id': 'INVENTED', 'expected_total_max_points': sum(i['max_points'] for i in items),
        'items': [{k: i[k] for k in keys} for i in items]}))
    (w / 'exam_config.json').write_text(json.dumps({
        'schema_version': 1, 'exam_id': 'INVENTED', 'exam_title': 'Invented course', 'approved_for_scoring': False,
        'paths': {'manifest': 'rubric_manifest.json', 'rubric': 'Rubrics/rubric.pdf',
                  'prompt_template': 'Prompts/prompt.template.txt', 'prompt': 'Prompts/prompt.txt',
                  'exams': 'RawExams', 'evals': 'evals'},
        'filename_pattern': '^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$', 'identity_mode': 'numeric',
        'max_combined_pdf_bytes': 50000000, 'rubric_validation': {'mode': 'headings', 'approved_sha256': ''},
        'notes': ''}))
    (root / 'rubric_versions').mkdir()
    (root / 'rubric_versions/rubric_v1.json').write_text(json.dumps({'rubric_version': 'rubric_v1', 'development': {
        'exam': {f: sha((w / f).read_bytes()) for f in g.RUBRIC_FILES}}}))
    (root / 'harnesses').mkdir()
    (root / 'harnesses/baseline_v1.json').write_text(json.dumps({'components': {'self_check': False}}))
    answers = []
    for answer_id, text in ANSWERS.items():
        path = root / f'runs/baseline/exam/{RUN}/m{answer_id}/answer.txt'
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding='utf-8')
        answers.append({'answer_id': answer_id, 'name': f'm{answer_id}', 'model': 'invented/MODEL_SENTINEL',
                        'answer_txt': path.relative_to(root).as_posix(), 'answer_txt_sha256': sha(path.read_bytes()),
                        'input_condition': 'CONDITION_SENTINEL', 'deviations': []})
    (root / 'runs/baseline/run_index.json').write_text(json.dumps({'runs': [
        {'exam': 'exam', 'answer_run_id': RUN, 'run_label': 1, 'harness_version': 'baseline_v1', 'answers': answers}]}))
    return w


class GraderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.folder = self.root / f'results/baseline_v1/exam/{RUN}/kimi-k3.1-pro_p3v2_rubric_v1'

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, *args, **api):
        workers = () if '--workers' in args else ('--workers', '1')  # deterministic call order unless asked
        self.output = io.StringIO()
        with patch.dict(os.environ, ENV), patch.object(g, 'load_dotenv'), patch.object(g, 'ROOT', self.root), \
                patch.object(g, 'send_request', **api) as mock, \
                patch.object(sys, 'argv', ['grade_answers.py', '--exam', str(self.root / 'workspaces/exam'), *workers, *args]), \
                contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(io.StringIO()):
            g.main()
        return mock

    def sent_text(self, mock, call=0):
        user = mock.call_args_list[call].kwargs['json']['messages'][1]['content']
        return user if isinstance(user, str) else json.dumps(user)

    def meta(self, stem='Exam001', question=None):
        path = self.folder / 'metadata' / (f'{stem}/{question}.json' if question else f'{stem}.json')
        return json.loads(path.read_text())

    def test_check_makes_no_calls_and_writes_nothing(self):
        build(self.root)
        mock = self.invoke('--check')
        mock.assert_not_called()
        self.assertFalse((self.root / 'results').exists())

    def test_grades_are_validated_and_fully_recorded(self):
        build(self.root)
        mock = self.invoke(return_value=reply())
        self.assertEqual(mock.call_count, 2)  # one question, two answers
        payload = mock.call_args_list[0].kwargs['json']
        self.assertEqual(payload['model'], g.GRADER_MODEL)
        self.assertEqual(payload['temperature'], 0)
        for stem in ('Exam001', 'Exam002'):
            for path in (f'requests/{stem}/1.json', f'responses/{stem}/1.a1.json', f'questions/{stem}/1.json',
                         f'metadata/{stem}/1.json', f'evals/{stem}.json', f'metadata/{stem}.json'):
                self.assertTrue((self.folder / path).exists(), path)
        grade = json.loads((self.folder / 'evals/Exam001.json').read_text())
        self.assertEqual([x['awarded_points'] for x in grade['grades']], [2, 1.5])
        meta = self.meta()
        for key, value in (('status', 'graded'), ('rubric_version', 'rubric_v1'), ('prompt_version', 'p3v2'),
                           ('grading_unit', 'question'), ('harness_version', 'baseline_v1'), ('answer_run_id', RUN),
                           ('run_label', 1), ('model', 'invented/MODEL_SENTINEL'), ('answer_word_count', 9)):
            self.assertEqual(meta[key], value, key)
        question = self.meta(question='1')
        self.assertEqual(question['request_sha256'],
                         g.sha_json(json.loads((self.folder / 'requests/Exam001/1.json').read_text())))
        self.assertEqual((question['attempts'], question['call']['transport']), (1, 'stream'))

    def test_each_question_gets_its_own_request_and_grades_are_combined(self):
        build(self.root, two_questions=True)
        mock = self.invoke('--answers', '1', '--workers', '2', side_effect=per_question({'1.c1': 2, '1.c2': 0.5, '2.c1': 1}))
        self.assertEqual(mock.call_count, 2)
        sent = sorted(self.sent_text(mock, i) for i in range(2))
        self.assertIn('ID: 1\n1. Invented question?', sent[0])
        self.assertNotIn('2.c1', sent[0])
        self.assertIn('ID: 2\n2. Second invented question?', sent[1])
        self.assertNotIn('1.c1', sent[1])
        for text in sent:  # the whole exam and answer are in every request, before the question-specific part
            self.assertLess(text.index('</answer>'), text.index('<question_to_grade>'))
            self.assertIn('Invented reference solution', text)
        grade = json.loads((self.folder / 'evals/Exam001.json').read_text())
        self.assertEqual([(x['rubric_item'], x['awarded_points']) for x in grade['grades']],
                         [('1.c1', 2), ('1.c2', 0.5), ('2.c1', 1)])
        totals = self.meta()['totals']
        self.assertEqual((totals['questions'], totals['requests'], totals['failed_attempts']), (2, 2, 0))
        self.assertEqual((totals['prompt_tokens'], totals['completion_tokens'], totals['reasoning_tokens'],
                          totals['cached_tokens']), (20, 10, 6, 8))
        self.assertGreaterEqual(totals['wall_seconds'], 0)

    def test_progress_lines_show_counts_elapsed_and_time_left(self):
        build(self.root, two_questions=True)
        self.invoke(side_effect=per_question({'1.c1': 2, '1.c2': 0.5, '2.c1': 1}))
        lines = [l for l in self.output.getvalue().splitlines() if l.startswith('[')]
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[-1].startswith('[4/4 100%] exam Exam002 2: graded'), lines[-1])
        for part in ('elapsed ', 'left ~', 'failed 0'):
            self.assertIn(part, lines[-1])

    def test_request_contains_inputs_but_no_model_condition_or_review_material(self):
        build(self.root)
        mock = self.invoke(return_value=reply())
        text = self.sent_text(mock)
        for wanted in ('Invented reference solution with {{ANSWER}} literally.', 'Invented notes', '1.c2 | Invented criterion two | 1.5',
                       '# Heading kept', 'mentioning {{RUBRIC}} literally'):
            self.assertIn(wanted, text)
        for banned in ('MODEL_SENTINEL', 'CONDITION_SENTINEL', 'REVIEW_SENTINEL', 'FLAG_SENTINEL',
                       'difficulty_level', 'course_specific'):
            self.assertNotIn(banned, json.dumps(mock.call_args_list[0].kwargs['json']))

    def test_images_follow_supporting_material_and_are_hashed_on_disk(self):
        build(self.root, images=True)
        mock = self.invoke('--answers', '1', return_value=reply())
        parts = mock.call_args.kwargs['json']['messages'][1]['content']
        kinds = [p['type'] for p in parts]
        self.assertEqual(kinds, ['text', 'text', 'image_url', 'text'])
        self.assertTrue(parts[0]['text'].rstrip().endswith('</supporting_material>'))
        self.assertTrue(parts[2]['image_url']['url'].startswith('data:image/png;base64,'))
        stored = (self.folder / 'requests/Exam001/1.json').read_text()
        self.assertIn('sha256:', stored)
        self.assertNotIn('base64', stored)

    def test_fenced_output_with_reasoning_is_accepted(self):
        build(self.root)
        body = reply()['choices'][0]['message']['content']
        self.invoke('--answers', '1', return_value=reply(content=f'<think>x</think>\n```json\n{body}\n```'))
        self.assertTrue((self.folder / 'evals/Exam001.json').exists())

    def test_invalid_or_truncated_output_is_kept_and_retried_once(self):
        for kwargs in ({'scores': (2, 0.7)}, {'finish': 'length'}, {'content': 'not json'}):
            with self.subTest(**kwargs):
                self.tearDown(); self.setUp(); build(self.root)
                with self.assertRaises(RuntimeError):
                    mock = self.invoke('--answers', '1', return_value=reply(**kwargs))
                self.assertFalse((self.folder / 'evals/Exam001.json').exists())
                for attempt in (1, 2):  # both attempts kept, never overwritten
                    self.assertTrue((self.folder / f'responses/Exam001/1.a{attempt}.json').exists())
                    self.assertEqual(self.meta(question=f'1.a{attempt}')['status'], 'invalid_output')
                self.assertFalse((self.folder / 'responses/Exam001/1.a3.json').exists())

    def test_failed_attempt_is_retried_within_the_run_and_counted(self):
        build(self.root)
        mock = self.invoke('--answers', '1', side_effect=[RuntimeError('API HTTP 504; no automatic retry.'), reply()])
        self.assertEqual(mock.call_count, 2)
        self.assertTrue((self.folder / 'failures/Exam001/1.a1.json').exists())
        self.assertEqual(self.meta(question='1')['attempts'], 2)
        self.assertEqual(self.meta()['totals']['failed_attempts'], 1)
        self.assertEqual(self.meta()['totals']['requests'], 2)

    def test_attempt_files_match_the_question_exactly(self):
        folder = self.root / 'f'
        for name in ('B.1.a1.json', 'B.1.a.a1.json', 'B.1.a.json', 'B.10.a1.json'):
            (folder / 'responses/Exam001').mkdir(parents=True, exist_ok=True)
            (folder / 'responses/Exam001' / name).write_text('{}')
        self.assertEqual([p.name for p in g.attempt_files(folder, 'responses', 'Exam001', 'B.1')], ['B.1.a1.json'])
        self.assertEqual(g.attempts_made(folder, 'Exam001', 'B.1.a'), 1)

    def test_existing_folder_needs_resume_and_identical_settings(self):
        build(self.root)
        self.invoke('--answers', '1', return_value=reply())
        with self.assertRaises(SystemExit):
            self.invoke(return_value=reply())
        mock = self.invoke('--resume', return_value=reply())
        self.assertEqual(mock.call_count, 1)  # only the missing Exam002
        with patch.dict(g.GRADER_SETTINGS, temperature=0.5), self.assertRaises(SystemExit):
            self.invoke('--resume', return_value=reply())

    def test_miscopied_name_is_corrected_and_recorded_but_wrong_maximum_is_not(self):
        build(self.root)
        data = json.loads(reply()['choices'][0]['message']['content'])
        data['grades'][1]['rubric_name'] = 'Invented critreion two'
        self.invoke('--answers', '1', return_value=reply(content=json.dumps(data)))
        grade = json.loads((self.folder / 'evals/Exam001.json').read_text())
        self.assertEqual(grade['grades'][1]['rubric_name'], 'Invented criterion two')
        self.assertEqual(self.meta()['name_corrections'],
                         [{'rubric_item': '1.c2', 'grader_wrote': 'Invented critreion two', 'question_id': '1'}])
        data['grades'][1]['max_points'] = 2
        with self.assertRaises(RuntimeError):
            self.invoke('--answers', '2', '--resume', return_value=reply(content=json.dumps(data)))
        self.assertFalse((self.folder / 'evals/Exam002.json').exists())

    def test_resume_makes_a_new_attempt_and_keeps_the_old_ones(self):
        build(self.root)
        with self.assertRaises(RuntimeError):
            self.invoke('--answers', '1', '--max-attempts', '1', return_value=reply(scores=(3, 0)))
        self.invoke('--answers', '1', '--resume', return_value=reply())
        self.assertTrue((self.folder / 'responses/Exam001/1.a1.json').exists())
        self.assertTrue((self.folder / 'responses/Exam001/1.a2.json').exists())
        self.assertEqual(self.meta(question='1')['attempts'], 2)
        self.assertTrue((self.folder / 'evals/Exam001.json').exists())

    def test_changed_rubric_or_answer_stops_before_requests(self):
        for target in ('workspaces/exam/rubric.json', f'runs/baseline/exam/{RUN}/m1/answer.txt'):
            with self.subTest(target=target):
                self.tearDown(); self.setUp(); build(self.root)
                with open(self.root / target, 'a') as handle:
                    handle.write(' ')
                with self.assertRaises(ValueError):
                    mock = self.invoke(return_value=reply())
                self.assertFalse((self.root / 'results').exists())

    def test_request_failure_hides_key_and_resume_retries_it(self):
        build(self.root)
        with self.assertRaises(RuntimeError):
            self.invoke('--answers', '1', side_effect=RuntimeError('failure ' + ENV['SWISSAI_API_KEY']))
        for failure in (self.folder / 'failures/Exam001').iterdir():
            self.assertNotIn(ENV['SWISSAI_API_KEY'], failure.read_text())
        self.invoke('--answers', '1', '--resume', return_value=reply())
        self.assertTrue((self.folder / 'evals/Exam001.json').exists())
        self.assertEqual(self.meta(question='1')['attempts'], 3)

    def test_off_platform_endpoint_and_held_out_are_rejected(self):
        build(self.root)
        with patch.dict(ENV, {'SWISSAI_BASE_URL': 'https://example.org/v1'}), self.assertRaises(SystemExit):
            mock = self.invoke(return_value=reply())
        held = self.root / 'held_out/exam'
        held.mkdir(parents=True)
        with patch.dict(os.environ, ENV), patch.object(g, 'ROOT', self.root), patch.object(g, 'send_request') as api, \
                patch.object(sys, 'argv', ['grade_answers.py', '--exam', str(held), '--check']), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            g.main()
        api.assert_not_called()

    def test_reference_mode_grades_essay_author_text_only(self):
        w = build(self.root)
        (w / 'Inputs/reference_solution.txt').write_text(
            '[ESSAY AUTHOR TEXT]\nAuthor sentence.\n[/ESSAY AUTHOR TEXT]\n'
            '[INSTRUCTOR INLINE COMMENT | x]\nCOMMENT_SENTINEL\n[/INSTRUCTOR INLINE COMMENT]')
        files = json.loads((self.root / 'rubric_versions/rubric_v1.json').read_text())
        files['development']['exam']['Inputs/reference_solution.txt'] = sha((w / 'Inputs/reference_solution.txt').read_bytes())
        (self.root / 'rubric_versions/rubric_v1.json').write_text(json.dumps(files))
        mock = self.invoke('--reference', return_value=reply())
        answer = self.sent_text(mock).split('<answer>')[1].split('</answer>')[0]
        self.assertIn('Author sentence.', answer)
        self.assertNotIn('COMMENT_SENTINEL', answer)
        self.assertTrue((self.root / 'results/reference_check/exam/kimi-k3.1-pro_p3v2_rubric_v1/evals/Reference.json').exists())


class FakeStream:
    """Stands in for a streamed requests.Response (context manager with iter_lines)."""
    def __init__(self, lines, status=200):
        self.lines, self.status_code, self.ok = [l.encode('utf-8') for l in lines], status, status < 400

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        return iter(self.lines)


def event(**fields):
    return 'data: ' + json.dumps(fields)


class StreamTests(unittest.TestCase):
    PAYLOAD = {'model': g.GRADER_MODEL, 'messages': [], 'temperature': 0, 'stream': False}

    def call(self, lines, status=200):
        with patch.object(g.requests, 'post', return_value=FakeStream(lines, status)) as post:
            return g.stream_api('https://api.swissai.svc.cscs.ch/v1', 'invented-secret', self.PAYLOAD), post

    def test_stream_is_reassembled_into_the_usual_response(self):
        lines = [': keep-alive', '',
                 event(id='x1', model='kimi', created=1, choices=[{'delta': {'reasoning_content': 'Think '}}]),
                 event(id='x1', model='kimi', created=1, choices=[{'delta': {'reasoning_content': 'more.'}}]),
                 event(id='x1', model='kimi', created=1, choices=[{'delta': {'content': '{"gr'}}]),
                 event(id='x1', model='kimi', created=1, choices=[{'delta': {'content': 'ades": []}'},
                                                                   'finish_reason': 'stop'}]),
                 event(id='x1', model='kimi', created=1, choices=[], usage={'completion_tokens': 7}),
                 'data: [DONE]']
        result, post = self.call(lines)
        sent = post.call_args.kwargs['json']
        self.assertEqual((sent['stream'], sent['stream_options']), (True, {'include_usage': True}))
        self.assertEqual(sent['temperature'], 0)                  # same sampling settings as the stored request
        self.assertEqual(self.PAYLOAD['stream'], False)           # the stored (canonical) request is not modified
        choice = result['choices'][0]
        self.assertEqual(choice['message']['content'], '{"grades": []}')
        self.assertEqual(choice['message']['reasoning'], 'Think more.')
        self.assertEqual((choice['finish_reason'], result['usage'], result['model']), ('stop', {'completion_tokens': 7}, 'kimi'))

    def test_incomplete_stream_or_http_error_is_a_failed_request(self):
        cut = [event(choices=[{'delta': {'content': '{"gr'}}])]  # connection dropped: no finish, no [DONE]
        with self.assertRaisesRegex(RuntimeError, 'before completion'):
            self.call(cut)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 504') as caught:
            self.call([], status=504)
        self.assertNotIn('invented-secret', str(caught.exception))
        with self.assertRaisesRegex(RuntimeError, 'error event'):
            self.call([event(error={'message': 'overloaded'})])

    def test_rate_limit_waits_then_succeeds_or_gives_up(self):
        calls = iter([RuntimeError('API HTTP 429.'), RuntimeError('API HTTP 429.'), {'choices': []}])
        def send(base, key, payload):
            item = next(calls)
            if isinstance(item, Exception):
                raise item
            return item
        slept = []
        result = g.with_rate_limit_backoff(send, 'b', 'k', {}, sleep=slept.append)
        self.assertEqual((slept, result['rate_limit_waits']), ([30, 60], 2))
        with self.assertRaisesRegex(RuntimeError, '429'):
            g.with_rate_limit_backoff(lambda b, k, p: (_ for _ in ()).throw(RuntimeError('API HTTP 429.')),
                                      'b', 'k', {}, sleep=lambda s: None)
        with self.assertRaisesRegex(RuntimeError, '504'):  # other errors are not waited out
            g.with_rate_limit_backoff(lambda b, k, p: (_ for _ in ()).throw(RuntimeError('API HTTP 504.')),
                                      'b', 'k', {}, sleep=slept.append)
        self.assertEqual(slept, [30, 60])

    def test_transport_is_recorded_per_answer(self):
        case = GraderTests()
        case.setUp()
        try:
            build(case.root)
            case.invoke('--answers', '1', return_value=reply())
            meta = json.loads(next(case.root.glob('results/*/*/*/*/metadata/Exam001/1.json')).read_text())
            self.assertEqual(meta['call']['transport'], 'stream')
        finally:
            case.tearDown()

if __name__ == '__main__':
    unittest.main()
