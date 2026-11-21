"""Offline harness tests with a fake API: calls, prompts, files, isolation from grading material."""
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline_harness as bh
import grade_answers as ga
import run_harness as rh
import test_grade_answers as fixture  # invented exam with two questions, rubric and rubric versions

REAL = Path(__file__).resolve().parents[1]
ENV = {'SWISSAI_API_KEY': 'invented-secret', 'SWISSAI_BASE_URL': 'https://api.swissai.svc.cscs.ch/v1'}
LEAKS = ('Invented reference solution', 'Invented criterion', 'REVIEW_SENTINEL', 'FLAG_SENTINEL', 'Invented description')


def reply(text):
    return {'model': 'fake', 'choices': [{'finish_reason': 'stop', 'message': {'content': text}}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'completion_tokens_details': {'reasoning_tokens': 4}},
            'first_data_seconds': 0.1}


def fake_model(base, key, payload):
    """Answers by role, recognised from the system message; worker answers name their question."""
    system = payload['messages'][0]['content']
    user = payload['messages'][1]['content']
    user = user if isinstance(user, str) else json.dumps(user)
    question = re.search(r'<question_to_answer>\nID: (\S+)', user)
    if system.startswith('You coordinate a team'):
        return reply('PLAN')
    if system.startswith('You review a draft answer'):
        return reply('CRITIQUE' + (f' {question.group(1)}' if question else ''))
    if 'Revision step' in system:
        return reply('REVISED' + (f' {question.group(1)}' if question else ''))
    if 'Team setting' in system:
        return reply(f'WORKER {question.group(1)}')
    return reply('ANSWER')


class HarnessBase(unittest.TestCase):
    """Invented exam, real harness configs and prompts, fake API."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.workspace = fixture.build(self.root, two_questions=True)
        shutil.copytree(REAL / 'prompts/harness', self.root / 'prompts/harness')
        (self.root / 'prompts/02_answering_prompt.txt').write_bytes((REAL / 'prompts/02_answering_prompt.txt').read_bytes())
        for name in ('improved_prompt_v1', 'multi_agent_v1', 'self_check_v1'):
            config = json.loads((REAL / f'harnesses/{name}.json').read_text())
            config['exam_types'] = {'exam': 'law'}
            (self.root / f'harnesses/{name}.json').write_text(json.dumps(config))
        all_on = json.loads((REAL / 'harnesses/multi_agent_v1.json').read_text())
        all_on.update(harness_version='all_on_v1', exam_types={'exam': 'law'},
                      components={'improved_prompt': True, 'multi_agent': True, 'self_check': True, 'retrieval': False})
        all_on['prompts'] = json.loads((REAL / 'harnesses/improved_prompt_v1.json').read_text())['prompts'] | \
            json.loads((REAL / 'harnesses/multi_agent_v1.json').read_text())['prompts'] | \
            json.loads((REAL / 'harnesses/self_check_v1.json').read_text())['prompts']
        (self.root / 'harnesses/all_on_v1.json').write_text(json.dumps(all_on))

    def tearDown(self):
        self.tmp.cleanup()

    def run_harness(self, harness, *args, side_effect=fake_model):
        argv = ['run_harness.py', '--harness', harness, '--exam', str(self.workspace),
                '--models', 'apertus_8b', 'glm_flash', '--workers', '1', *args]
        self.output = io.StringIO()
        with patch.dict(os.environ, ENV), patch.object(rh, 'load_dotenv'), patch.object(rh, 'ROOT', self.root), \
                patch.object(rh.ga, 'stream_api', side_effect=side_effect) as api, patch.object(sys, 'argv', argv), \
                contextlib.redirect_stdout(self.output):
            rh.main()
        return api

    def run_dir(self, harness):
        return next((self.root / 'runs' / harness / 'exam').iterdir())

    def requests(self, api):
        return [c.args[2] for c in api.call_args_list]

    def assert_no_grading_material(self, api):
        for payload in self.requests(api):
            text = json.dumps(payload, ensure_ascii=False)
            for leak in LEAKS:
                self.assertNotIn(leak, text)


class HarnessTests(HarnessBase):
    def test_answer_call_is_exactly_the_baseline_v1_request(self):
        api = self.run_harness('self_check_v1')
        system, paper, images, _ = bh.student_materials(self.workspace)
        baseline = bh.make_request('CSCS-Inference/swiss-ai/Apertus-v1.5-8B', bh.question_text(
            self.workspace / 'Inputs/questions.txt'), 16384, system, paper, images, 'v1')
        self.assertEqual(self.requests(api)[0], baseline)  # first call of the first model

    def test_improved_prompt_appends_exam_type_instructions_to_one_call(self):
        api = self.run_harness('improved_prompt_v1')
        self.assertEqual(api.call_count, 2)  # one call per model
        system = self.requests(api)[0]['messages'][0]['content']
        self.assertTrue(system.startswith(bh.answering_prompt('Invented course', 'English')))
        self.assertIn('Additional instructions for law exams', system)
        folder = self.run_dir('improved_prompt_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), 'ANSWER')
        self.assertTrue((folder / 'calls/01_answer.a1.json').exists())
        self.assert_no_grading_material(api)

    def test_multi_agent_plans_answers_each_question_and_joins_in_order(self):
        api = self.run_harness('multi_agent_v1')
        self.assertEqual(api.call_count, 2 * (1 + 2))  # coordinator + two workers, per model
        payloads = self.requests(api)
        self.assertTrue(payloads[0]['messages'][0]['content'].startswith('You coordinate a team'))
        worker = json.dumps(payloads[1]['messages'][1]['content'])
        self.assertIn('<coordinator_plan>\\nPLAN\\n</coordinator_plan>', worker)
        self.assertIn('ID: 1\\n1. Invented question?', worker)
        self.assertIn('Team setting', payloads[1]['messages'][0]['content'])
        self.assertNotIn('Additional instructions', payloads[1]['messages'][0]['content'])
        folder = self.run_dir('multi_agent_v1') / 'glm_flash'
        self.assertEqual((folder / 'answer.txt').read_text(), '### Question 1\n\nWORKER 1\n\n### Question 2\n\nWORKER 2\n')
        self.assertEqual((folder / 'multi_agent_plan.txt').read_text(), 'PLAN')
        self.assertEqual((folder / 'multi_agent_answers/2.txt').read_text(), 'WORKER 2')
        calls = sorted(p.name for p in (folder / 'calls').iterdir())
        self.assertEqual(calls, ['01_multi_agent_coordinator.a1.json', '02_multi_agent_worker__1.a1.json',
                                 '03_multi_agent_worker__2.a1.json'])
        self.assert_no_grading_material(api)

    def test_self_check_drafts_critiques_and_revises(self):
        api = self.run_harness('self_check_v1')
        self.assertEqual(api.call_count, 2 * 3)
        payloads = self.requests(api)
        critique, revise = payloads[1], payloads[2]
        self.assertTrue(critique['messages'][0]['content'].startswith('You review a draft answer'))
        self.assertIn('<draft_answer>\nANSWER\n</draft_answer>', critique['messages'][1]['content'])
        self.assertIn('<review>\nCRITIQUE\n</review>', revise['messages'][1]['content'])
        self.assertIn('Revision step', revise['messages'][0]['content'])
        folder = self.run_dir('self_check_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), 'REVISED')
        self.assertEqual((folder / 'self_check_draft.txt').read_text(), 'ANSWER')
        self.assertEqual((folder / 'self_check_critique.txt').read_text(), 'CRITIQUE')
        record = json.loads((folder / 'run.json').read_text())
        self.assertEqual([c['stage'] for c in record['calls']], ['answer', 'self_check_critique', 'self_check_revise'])
        self.assertEqual((record['totals']['calls'], record['totals']['prompt_tokens'], record['totals']['reasoning_tokens']),
                         (3, 300, 12))
        self.assertEqual(record['planned_calls'], 3)
        self.assert_no_grading_material(api)

    def test_no_changes_needed_keeps_the_draft_without_a_revision_call(self):
        def satisfied(base, key, payload):
            if payload['messages'][0]['content'].startswith('You review a draft answer'):
                return reply('**No changes needed.**')
            return fake_model(base, key, payload)
        api = self.run_harness('self_check_v1', side_effect=satisfied)
        self.assertEqual(api.call_count, 2 * 2)  # answer + critique, no revision
        folder = self.run_dir('self_check_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), 'ANSWER')
        record = json.loads((folder / 'run.json').read_text())
        self.assertEqual(record['self_check_revisions_skipped'], ['answer'])
        self.assertEqual(record['totals']['calls'], 2)

    def test_components_combine_in_fixed_order(self):
        api = self.run_harness('all_on_v1')
        self.assertEqual(api.call_count, 2 * (1 + 2 * 3))  # coordinator, then per question: worker, critique, revise
        revise = [p for p in self.requests(api) if 'Revision step' in p['messages'][0]['content']][0]
        system = revise['messages'][0]['content']
        self.assertLess(system.index('Additional instructions for law exams'), system.index('Team setting'))
        self.assertLess(system.index('Team setting'), system.index('Revision step'))
        folder = self.run_dir('all_on_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), '### Question 1\n\nREVISED 1\n\n### Question 2\n\nREVISED 2\n')
        self.assertTrue((folder / 'self_check_critique__2.txt').exists())
        self.assert_no_grading_material(api)

    def test_registry_lists_complete_answers_and_test_runs_are_marked(self):
        self.run_harness('improved_prompt_v1', '--test')
        run_dir = self.run_dir('improved_prompt_v1')
        self.assertTrue(run_dir.name.endswith('_test'))
        index = json.loads((self.root / 'runs/improved_prompt_v1/run_index.json').read_text())
        run = index['runs'][0]
        self.assertEqual((run['purpose'], run['run_label'], run['harness_version']), ('test', 'test', 'improved_prompt_v1'))
        self.assertEqual([(a['answer_id'], a['name']) for a in run['answers']], [(1, 'apertus_8b'), (7, 'glm_flash')])
        self.assertEqual(run['answers'][0]['answer_txt_sha256'],
                         rh.sha_bytes((run_dir / 'apertus_8b/answer.txt').read_bytes()))

    def test_failed_call_is_retried_and_counted(self):
        effects = iter([RuntimeError('API HTTP 504.')] + [None] * 20)
        def flaky(base, key, payload):
            error = next(effects)
            if error:
                raise error
            return fake_model(base, key, payload)
        self.run_harness('improved_prompt_v1', side_effect=flaky)
        folder = self.run_dir('improved_prompt_v1') / 'apertus_8b'
        self.assertTrue((folder / 'calls/01_answer.a1.json').exists())
        self.assertEqual(json.loads((folder / 'calls/01_answer.a1.json').read_text())['status'], 'failed_request')
        self.assertEqual(json.loads((folder / 'run.json').read_text())['totals']['failed_attempts'], 1)
        self.assertIn('failed attempts 1', self.output.getvalue())

    def test_failed_model_is_kept_apart_and_resume_completes_the_run(self):
        def broken_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise RuntimeError('API HTTP 500.')
            return fake_model(base, key, payload)
        with self.assertRaises(RuntimeError):
            self.run_harness('self_check_v1', side_effect=broken_for_apertus)
        run_dir = self.run_dir('self_check_v1')
        self.assertTrue((run_dir / 'apertus_8b.failed_1').is_dir())
        self.assertFalse((run_dir / 'apertus_8b').exists())
        index = json.loads((self.root / 'runs/self_check_v1/run_index.json').read_text())
        self.assertEqual([a['name'] for a in index['runs'][0]['answers']], ['glm_flash'])
        api = self.run_harness('self_check_v1', '--resume', run_dir.name)
        self.assertEqual(api.call_count, 3)  # only apertus_8b
        index = json.loads((self.root / 'runs/self_check_v1/run_index.json').read_text())
        self.assertEqual(len(index['runs']), 1)
        self.assertEqual([a['name'] for a in index['runs'][0]['answers']], ['apertus_8b', 'glm_flash'])

    def test_changed_prompt_requires_a_new_harness_version(self):
        with open(self.root / 'prompts/harness/self_check_critique.txt', 'a') as handle:
            handle.write('\nchanged')
        with self.assertRaises(ValueError):
            self.run_harness('self_check_v1')
        self.assertFalse((self.root / 'runs/self_check_v1').exists())

    def test_harness_answers_can_be_graded(self):
        self.run_harness('multi_agent_v1')
        run_id = self.run_dir('multi_agent_v1').name
        case = fixture.GraderTests()
        case.root = self.root
        case.folder = self.root / f'results/multi_agent_v1/exam/{run_id}/kimi-k3.1-pro_p3v2_rubric_v1'
        case.invoke('--harness', 'multi_agent_v1', side_effect=fixture.per_question({'1.c1': 2, '1.c2': 1, '2.c1': 0}))
        meta = json.loads((case.folder / 'metadata/Exam007.json').read_text())
        self.assertEqual((meta['harness_version'], meta['harness_components']['multi_agent']), ('multi_agent_v1', True))
        self.assertTrue((case.folder / 'evals/Exam001.json').exists())


class ReviewFixTests(HarnessBase):
    """Regression tests for the code review of 2026-10-30."""

    def test_grader_ignores_test_runs_unless_named(self):
        self.run_harness('improved_prompt_v1', '--test')
        self.run_harness('improved_prompt_v1')
        full = [p for p in (self.root / 'runs/improved_prompt_v1/exam').iterdir() if not p.name.endswith('_test')][0]
        run, answers = self.answers('improved_prompt_v1', None)
        self.assertEqual(run['answer_run_id'], full.name)
        test = [p for p in (self.root / 'runs/improved_prompt_v1/exam').iterdir() if p.name.endswith('_test')][0]
        self.assertEqual(self.answers('improved_prompt_v1', test.name)[0]['purpose'], 'test')

    def answers(self, harness, run_id):
        with patch.object(ga, 'ROOT', self.root):
            return ga.answers_for('exam', run_id, set(), harness)

    def test_leftover_partial_folder_is_kept_apart_on_resume(self):
        def broken_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise RuntimeError('API HTTP 500.')
            return fake_model(base, key, payload)
        with self.assertRaises(RuntimeError):
            self.run_harness('improved_prompt_v1', side_effect=broken_for_apertus)
        run_dir = self.run_dir('improved_prompt_v1')
        (run_dir / 'apertus_8b.partial').mkdir()  # as left by an interrupted run
        self.run_harness('improved_prompt_v1', '--resume', run_dir.name)
        self.assertTrue((run_dir / 'apertus_8b/answer.txt').exists())
        self.assertEqual(sorted(p.name for p in run_dir.glob('apertus_8b.failed_*')), ['apertus_8b.failed_1', 'apertus_8b.failed_2'])

    def test_unexpected_error_fails_one_job_only(self):
        def bug_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise KeyError('unexpected')
            return fake_model(base, key, payload)
        with self.assertRaises(RuntimeError):
            self.run_harness('improved_prompt_v1', side_effect=bug_for_apertus)
        run_dir = self.run_dir('improved_prompt_v1')
        record = json.loads((run_dir / 'apertus_8b.failed_1/run.json').read_text())
        self.assertIn('KeyError', record['error'])
        self.assertTrue((run_dir / 'glm_flash/answer.txt').exists())

    def test_resumed_test_run_stays_a_test_run(self):
        def broken_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise RuntimeError('API HTTP 500.')
            return fake_model(base, key, payload)
        with self.assertRaises(RuntimeError):
            self.run_harness('improved_prompt_v1', '--test', side_effect=broken_for_apertus)
        self.run_harness('improved_prompt_v1', '--resume', self.run_dir('improved_prompt_v1').name)
        run = json.loads((self.root / 'runs/improved_prompt_v1/run_index.json').read_text())['runs'][0]
        self.assertEqual((run['purpose'], run['run_label'], len(run['answers'])), ('test', 'test', 2))

    def test_run_label_is_recorded(self):
        self.run_harness('improved_prompt_v1', '--run-label', '2')
        run = json.loads((self.root / 'runs/improved_prompt_v1/run_index.json').read_text())['runs'][0]
        self.assertEqual((run['purpose'], run['run_label']), ('full', 2))

    def test_missing_prompt_for_a_switch_is_rejected_before_any_call(self):
        config = json.loads((self.root / 'harnesses/self_check_v1.json').read_text())
        del config['prompts']['self_check_revise']
        (self.root / 'harnesses/self_check_v1.json').write_text(json.dumps(config))
        with self.assertRaises(ValueError):
            api = self.run_harness('self_check_v1')
        self.assertFalse((self.root / 'runs/self_check_v1').exists())

    def test_images_are_sent_to_image_models_and_hashed_from_their_bytes(self):
        shutil.rmtree(self.root / 'workspaces')
        shutil.rmtree(self.root / 'runs')
        shutil.rmtree(self.root / 'rubric_versions')
        shutil.rmtree(self.root / 'harnesses')
        self.workspace = fixture.build(self.root, images=True, two_questions=True)
        for name in ('improved_prompt_v1',):
            config = json.loads((REAL / f'harnesses/{name}.json').read_text())
            config['exam_types'] = {'exam': 'analysis'}
            (self.root / f'harnesses/{name}.json').write_text(json.dumps(config))
        api = self.run_harness('improved_prompt_v1', '--models', 'gemma', 'glm_flash')
        payloads = {p['model']: p for p in self.requests(api)}
        glm = payloads['RCP-AIaaS/zai-org/GLM-5.3-Flash']['messages'][1]['content']
        self.assertEqual([part['type'] for part in glm], ['text', 'text', 'image_url'])
        self.assertIsInstance(payloads['CSCS-Inference/google/gemma-4-31B-it']['messages'][1]['content'], str)
        self.assertIn('Input limitation', payloads['CSCS-Inference/google/gemma-4-31B-it']['messages'][1]['content'])
        self.assertIn('Additional instructions for analytical questions',
                      payloads['RCP-AIaaS/zai-org/GLM-5.3-Flash']['messages'][0]['content'])
        stored = json.loads(next((self.run_dir('improved_prompt_v1') / 'glm_flash/calls').iterdir()).read_text())
        url = stored['request']['messages'][1]['content'][2]['image_url']['url']
        self.assertEqual(url, 'sha256:' + rh.sha_bytes(b'\x89PNG\r\n\x1a\ninvented'))
        record = json.loads((self.run_dir('improved_prompt_v1') / 'glm_flash/run.json').read_text())
        self.assertEqual((record['images_sent'], record['input_condition']), (1, 'paper_text_and_images'))

    def test_rate_limit_is_waited_out_without_using_attempts(self):
        responses = iter([RuntimeError('API HTTP 429.'), RuntimeError('API HTTP 429.')] + [None] * 20)
        def limited(base, key, payload):
            error = next(responses)
            if error:
                raise error
            return fake_model(base, key, payload)
        with patch.object(rh.ga.time, 'sleep') as sleep:
            api = self.run_harness('improved_prompt_v1', side_effect=limited)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [30, 60])
        folder = self.run_dir('improved_prompt_v1') / 'apertus_8b'
        call = json.loads((folder / 'calls/01_answer.a1.json').read_text())
        self.assertEqual((call['status'], call['response']['rate_limit_waits']), ('ok', 2))
        self.assertGreaterEqual(call['elapsed_seconds'], 0)  # waiting time (measured) is not counted as model time
        self.assertFalse((folder / 'calls/01_answer.a2.json').exists())

    def test_persistent_rate_limit_fails_the_call(self):
        with patch.object(rh.ga.time, 'sleep'), self.assertRaises(RuntimeError):
            self.run_harness('improved_prompt_v1', side_effect=RuntimeError('API HTTP 429.'))
        record = json.loads((self.run_dir('improved_prompt_v1') / 'apertus_8b.failed_1/run.json').read_text())
        self.assertEqual(record['status'], 'failed')

    def test_resume_completes_several_exams_of_one_run(self):
        second = self.root / 'workspaces/exam2'
        shutil.copytree(self.workspace, second)
        for name in ('improved_prompt_v1',):
            config = json.loads((self.root / f'harnesses/{name}.json').read_text())
            config['exam_types']['exam2'] = 'law'
            (self.root / f'harnesses/{name}.json').write_text(json.dumps(config))
        def broken_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise RuntimeError('API HTTP 500.')
            return fake_model(base, key, payload)
        argv_exams = ['--exam', str(self.workspace), str(second)]
        with self.assertRaises(RuntimeError):
            self.run_harness('improved_prompt_v1', *argv_exams, side_effect=broken_for_apertus)
        run_id = self.run_dir('improved_prompt_v1').name
        api = self.run_harness('improved_prompt_v1', *argv_exams, '--resume', run_id)
        self.assertEqual(api.call_count, 2)  # apertus_8b on both exams
        index = json.loads((self.root / 'runs/improved_prompt_v1/run_index.json').read_text())
        self.assertEqual(sorted((r['exam'], len(r['answers'])) for r in index['runs']), [('exam', 2), ('exam2', 2)])

    def test_progress_reaches_the_total_when_revisions_are_skipped(self):
        def satisfied(base, key, payload):
            if payload['messages'][0]['content'].startswith('You review a draft answer'):
                return reply('No changes needed.')
            return fake_model(base, key, payload)
        self.run_harness('self_check_v1', side_effect=satisfied)
        lines = [l for l in self.output.getvalue().splitlines() if l.startswith('[')]
        self.assertTrue(lines[-1].startswith('[4/4 100%]'), lines[-1])


SCRIPT_TEXT = '[PDF PAGE 1]\nInvented script text about permits.\n\n[PDF PAGE 2]\nOwnership differs from possession.'


class RetrievalTests(HarnessBase):
    """retrieval switch: the whole (invented) course script in the request; fake API."""
    def setUp(self):
        super().setUp()
        patcher = patch.object(rh.course_scripts, 'ROOT', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_scripts(exams=['exam'])
        for name, components in (('retrieval_v1', {}), ('retrieval_multi_agent_v1', {'multi_agent': True})):
            config = json.loads((REAL / 'harnesses/retrieval_v1.json').read_text())
            config.update(harness_version=name, exam_types={'exam': 'law'})
            config['components'] |= components
            config['prompts'] |= json.loads((REAL / 'harnesses/multi_agent_v1.json').read_text())['prompts']
            (self.root / f'harnesses/{name}.json').write_text(json.dumps(config))
        self.record_manifest_hash()

    def write_scripts(self, exams):
        folder = self.root / 'course_scripts/text'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'src.txt').write_text(SCRIPT_TEXT, encoding='utf-8')
        manifest = {'sources': [{'id': 'src', 'title': 'Invented script', 'author': 'Invented author', 'version': 'v0',
                                 'exams': exams, 'text_file': 'course_scripts/text/src.txt', 'words': 12,
                                 'text_sha256': rh.sha_bytes((folder / 'src.txt').read_bytes())}]}
        (self.root / 'course_scripts/manifest.json').write_text(json.dumps(manifest))

    def record_manifest_hash(self):
        for name in ('retrieval_v1', 'retrieval_multi_agent_v1'):
            path = self.root / f'harnesses/{name}.json'
            config = json.loads(path.read_text())
            config['retrieval']['manifest_sha256'] = rh.sha_bytes((self.root / 'course_scripts/manifest.json').read_bytes())
            path.write_text(json.dumps(config))

    def baseline(self):
        system, paper, images, _ = bh.student_materials(self.workspace)
        return bh.make_request('CSCS-Inference/swiss-ai/Apertus-v1.5-8B', bh.question_text(
            self.workspace / 'Inputs/questions.txt'), 16384, system, paper, images, 'v1')

    def test_whole_script_is_appended_to_the_unchanged_baseline_request(self):
        api = self.run_harness('retrieval_v1')
        self.assertEqual(api.call_count, 2)  # one call per model
        sent, baseline = self.requests(api)[0], self.baseline()
        self.assertEqual(sent['messages'][0], baseline['messages'][0])  # system message unchanged
        user = sent['messages'][1]['content']
        self.assertTrue(user.startswith(baseline['messages'][1]['content']))
        block = user[len(baseline['messages'][1]['content']):]
        self.assertTrue(block.startswith('\n\n<course_script>\nBelow is the course script (Invented author, '
                                         'Invented script (v0))'))
        self.assertTrue(block.endswith(SCRIPT_TEXT + '\n</course_script>'))
        self.assertNotIn('{{', block)
        self.assertEqual(self.requests(api)[1]['messages'][1]['content'], user)  # same text for every model
        summary = json.loads((self.run_dir('retrieval_v1') / 'glm_flash/run.json').read_text())['retrieval']
        self.assertEqual((summary['source'], summary['text_sha256']),
                         ('src', rh.sha_bytes(SCRIPT_TEXT.encode('utf-8'))))
        self.assert_no_grading_material(api)

    def test_exam_without_course_script_gets_the_baseline_request(self):
        self.write_scripts(exams=['another_exam'])
        self.record_manifest_hash()
        api = self.run_harness('retrieval_v1')
        self.assertEqual(self.requests(api)[0], self.baseline())
        summary = json.loads((self.run_dir('retrieval_v1') / 'glm_flash/run.json').read_text())['retrieval']
        self.assertIsNone(summary['source'])
        self.assertIn('No course script available', summary['note'])

    def test_every_call_of_a_combination_gets_the_script_before_its_own_blocks(self):
        api = self.run_harness('retrieval_multi_agent_v1')
        coordinator, worker1, worker2 = (p['messages'][1]['content'] for p in self.requests(api)[:3])
        for user in (coordinator, worker1, worker2):
            self.assertIn(SCRIPT_TEXT, user)
        self.assertLess(worker2.index('</course_script>'), worker2.index('<coordinator_plan>'))

    def test_changed_script_requires_a_new_harness_version(self):
        manifest = self.root / 'course_scripts/manifest.json'
        manifest.write_text(manifest.read_text().replace('Invented script', 'Changed script'))
        with self.assertRaises(ValueError):
            self.run_harness('retrieval_v1')
        manifest.write_text(manifest.read_text().replace('Changed script', 'Invented script'))
        text = self.root / 'course_scripts/text/src.txt'
        text.write_text(SCRIPT_TEXT + ' changed', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_harness('retrieval_v1')

    def test_model_whose_context_is_too_small_is_not_applicable_and_not_retried(self):
        def too_small_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                raise RuntimeError('API HTTP 400: context length exceeded.')
            return fake_model(base, key, payload)
        api = self.run_harness('retrieval_v1', side_effect=too_small_for_apertus)  # no error: not a failure
        self.assertEqual(api.call_count, 2)  # Apertus once (no rerun), GLM once
        run_dir = self.run_dir('retrieval_v1')
        record = json.loads((run_dir / 'apertus_8b.not_applicable/run.json').read_text())
        self.assertEqual(record['status'], 'not_applicable')
        self.assertIn('cannot receive the whole course script', record['note'])
        self.assertFalse((run_dir / 'apertus_8b').exists())
        run = json.loads((self.root / 'runs/retrieval_v1/run_index.json').read_text())['runs'][0]
        self.assertEqual([a['name'] for a in run['answers']], ['glm_flash'])
        self.assertEqual([a['name'] for a in run['not_applicable']], ['apertus_8b'])
        self.assertIn('failed attempts 0', self.output.getvalue().splitlines()[-3])
        api = self.run_harness('retrieval_v1', '--resume', run_dir.name)
        self.assertEqual(api.call_count, 0)  # not tried again on resume

    def test_output_cut_by_the_context_window_is_not_applicable(self):
        def shrunk_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:  # server shrank the budget: cut at 6812 of 16384 tokens
                return {'model': 'fake', 'choices': [{'finish_reason': 'length', 'message': {'content': 'copied'}}],
                        'usage': {'prompt_tokens': 124260, 'completion_tokens': 6812}}
            return fake_model(base, key, payload)
        api = self.run_harness('retrieval_v1', side_effect=shrunk_for_apertus)
        self.assertEqual(api.call_count, 2)  # no rerun
        record = json.loads((self.run_dir('retrieval_v1') / 'apertus_8b.not_applicable/run.json').read_text())
        self.assertIn('after 6812 of 16384 answer tokens', record['calls'][0]['error'])

    def test_known_context_window_makes_the_model_not_applicable_even_for_a_short_answer(self):
        path = self.root / 'harnesses/retrieval_multi_agent_v1.json'
        config = json.loads(path.read_text())
        config['retrieval']['context_windows'] = {'CSCS-Inference/swiss-ai/Apertus-v1.5-8B': 131072}
        path.write_text(json.dumps(config))
        def big_prompt_for_apertus(base, key, payload):
            result = fake_model(base, key, payload)  # short plan, finish 'stop'
            if 'Apertus' in payload['model']:
                result['usage'] = {'prompt_tokens': 124260, 'completion_tokens': 300}
            return result
        api = self.run_harness('retrieval_multi_agent_v1', side_effect=big_prompt_for_apertus)
        self.assertEqual(api.call_count, 1 + 3)  # Apertus: coordinator only, then not applicable; GLM: 3 calls
        record = json.loads((self.run_dir('retrieval_multi_agent_v1') / 'apertus_8b.not_applicable/run.json').read_text())
        self.assertIn('exceed the context window of 131072', record['calls'][0]['error'])

    def test_full_harness_runs_every_component_in_order_with_the_script(self):
        config = json.loads((REAL / 'harnesses/full_harness_v1.json').read_text())
        config['exam_types'] = {'exam': 'law'}
        config['retrieval']['manifest_sha256'] = rh.sha_bytes((self.root / 'course_scripts/manifest.json').read_bytes())
        (self.root / 'harnesses/full_harness_v1.json').write_text(json.dumps(config))
        api = self.run_harness('full_harness_v1')
        self.assertEqual(api.call_count, 2 * (1 + 2 * 3))  # coordinator + (worker, critique, revision) x 2
        payloads = self.requests(api)[:7]
        systems = [p['messages'][0]['content'] for p in payloads]
        self.assertTrue(systems[0].startswith('You coordinate a team'))
        self.assertTrue(all('Additional instructions for law exams' in s for s in (systems[1], systems[3])))
        self.assertTrue(systems[2].startswith('You review a draft answer'))
        self.assertIn('Revision step', systems[3])
        for p in payloads:
            self.assertIn(SCRIPT_TEXT, p['messages'][1]['content'])
        folder = self.run_dir('full_harness_v1') / 'glm_flash'
        self.assertEqual((folder / 'answer.txt').read_text(), '### Question 1\n\nREVISED 1\n\n### Question 2\n\nREVISED 2\n')
        self.assert_no_grading_material(api)

    def test_answer_that_uses_the_whole_budget_is_still_an_ordinary_failure(self):
        def long_for_apertus(base, key, payload):
            if 'Apertus' in payload['model']:
                return {'model': 'fake', 'choices': [{'finish_reason': 'length', 'message': {'content': 'long'}}],
                        'usage': {'prompt_tokens': 1000, 'completion_tokens': 16384}}
            return fake_model(base, key, payload)
        with self.assertRaises(RuntimeError):
            self.run_harness('retrieval_v1', side_effect=long_for_apertus)
        self.assertTrue((self.run_dir('retrieval_v1') / 'apertus_8b.failed_1').exists())

    def test_only_marked_reasoning_is_removed_and_unfinished_reasoning_is_rerun(self):
        def leaking(text):
            def side_effect(base, key, payload):
                if 'Apertus' in payload['model']:
                    return reply(text)
                return fake_model(base, key, payload)
            return side_effect
        self.run_harness('retrieval_v1', side_effect=leaking(
            '<|inner_prefix|>Let me think.<|inner_suffix|>Draft.\nMore.\n<|inner_suffix|>Final answer.'))
        folder = self.run_dir('retrieval_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), 'Draft.\nMore.\nFinal answer.')
        self.assertEqual(json.loads((folder / 'run.json').read_text())['reasoning_removed_from'],
                         ['calls/01_answer.a1.json'])
        shutil.rmtree(self.root / 'runs')
        # A stray end marker without reasoning (seen for Apertus 70B): the whole answer is kept.
        self.run_harness('retrieval_v1', side_effect=leaking('Long answer text.\n<|inner_suffix|>Final answer: no.'))
        self.assertEqual((self.run_dir('retrieval_v1') / 'apertus_8b/answer.txt').read_text(),
                         'Long answer text.\nFinal answer: no.')
        shutil.rmtree(self.root / 'runs')
        with self.assertRaises(RuntimeError):  # reasoning without its end marker and nothing else: no answer
            self.run_harness('retrieval_v1', side_effect=leaking('<|inner_prefix|>Thinking that never ends'))

    def test_strip_reasoning_cases(self):
        self.assertEqual(rh.strip_reasoning('A <|inner_prefix|>x<|inner_suffix|>B <|inner_prefix|>y<|inner_suffix|>C'),
                         ('A B C', 66))
        self.assertEqual(rh.strip_reasoning('Answer.<|inner_prefix|>unfinished')[0], 'Answer.')

    def test_answer_in_the_reasoning_field_is_used_only_with_the_end_token(self):
        def in_reasoning(text):
            def side_effect(base, key, payload):
                if 'Apertus' in payload['model']:
                    return {'model': 'fake', 'choices': [{'finish_reason': 'stop', 'message': {
                        'content': '', 'reasoning': text}}], 'usage': reply('')['usage']}
                return fake_model(base, key, payload)
            return side_effect
        self.run_harness('retrieval_v1', side_effect=in_reasoning('Answer text.<|im_end|>'))
        folder = self.run_dir('retrieval_v1') / 'apertus_8b'
        self.assertEqual((folder / 'answer.txt').read_text(), 'Answer text.')
        self.assertEqual(json.loads((folder / 'run.json').read_text())['answers_from_reasoning_field'],
                         ['calls/01_answer.a1.json'])
        shutil.rmtree(self.root / 'runs')
        with self.assertRaises(RuntimeError):  # ordinary reasoning without an answer is not used
            self.run_harness('retrieval_v1', side_effect=in_reasoning('Let me think about the question first.'))


class CourseScriptUnitTests(unittest.TestCase):
    def test_cleaning_removes_headers_and_joins_hyphenated_words(self):
        page = ('Sample running header Prof. Example\n82\nDer Bo-\nden und der Natur-\nund '
                'Heimatschutz.\n175 175\n§ 35 : Ziele ____________ 82')
        self.assertEqual(rh.course_scripts.clean_page(page), 'Der Boden und der Natur- und Heimatschutz.')

    def test_split_words_are_rejoined_only_when_one_part_is_rare(self):
        text = 'Die Pflanz en wachsen. Pflanzen und Pflanzen. in dem Hof, in dem Haus, in dem Garten, indem.'
        (_, repaired), = rh.course_scripts.repair_split_words([(1, text)])
        self.assertTrue(repaired.startswith('Die Pflanzen wachsen.'))
        self.assertIn('in dem Hof', repaired)

    def test_context_length_error_is_recognised(self):
        class Response:
            ok, status_code = False, 400
            text = '{"error":{"message":"This model\'s maximum context length is 131072 tokens."}}'
            def __enter__(self): return self
            def __exit__(self, *args): return False
        with patch.object(ga.requests, 'post', return_value=Response()):
            with self.assertRaisesRegex(RuntimeError, 'context length exceeded'):
                ga.stream_api('https://api.swissai.svc.cscs.ch/v1', 'k', {'model': 'm', 'messages': []})


if __name__ == '__main__':
    unittest.main()
