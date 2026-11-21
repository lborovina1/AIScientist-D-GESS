"""Offline validation tests using invented criteria, not exam data."""
import copy
import json
import os
import base64
import tempfile
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_rubric
from generate_rubric import read_json, validate, supporting_material, user_content


class RubricValidationTests(unittest.TestCase):
    def setUp(self):
        self.profile = {'exam_id': 'TEST', 'total_points': 2, 'questions': [
            {'problem_id': '1', 'part_id': '1.a', 'max_points': 2}]}
        self.data = {'exam_id': 'TEST', 'review_flags': [], 'items': [{
            'rubric_item': '1.a.c1', 'rubric_name': 'Invented criterion',
            'problem_id': '1', 'part_id': '1.a', 'max_points': 2,
            'score_mode': 'allowed', 'allowed_points': [0, 1, 2], 'dependencies': [],
            'difficulty_level': 'basic', 'course_specific': False,
            'description': 'Invented content', 'levels': [
                {'points': n, 'descriptor': f'Invented level {n}'} for n in (0, 1, 2)],
            'accepted_alternatives': 'Equivalent examples',
            'common_errors': 'Missing content', 'notes': ''}]}

    def test_valid(self):
        validate(self.data, self.profile)

    def test_missing_question(self):
        self.data['items'] = []
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_wrong_question_total(self):
        self.profile['questions'][0]['max_points'] = 4
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_duplicate_criterion(self):
        self.data['items'].append(copy.deepcopy(self.data['items'][0]))
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_missing_score_level(self):
        self.data['items'][0]['levels'].pop()
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_invalid_score_grid(self):
        self.data['items'][0]['allowed_points'] = [0, 0.3, 2]
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_unknown_flag_question(self):
        self.data['review_flags'] = [{'part_id': '99', 'detail': 'Test'}]
        with self.assertRaises(ValueError):
            validate(self.data, self.profile)

    def test_invalid_difficulty_level(self):
        for value in ('easy', None):
            self.data['items'][0]['difficulty_level'] = value
            with self.assertRaises(ValueError):
                validate(self.data, self.profile)

    def test_course_specific_must_be_boolean(self):
        for value in ('false', 0, None):
            self.data['items'][0]['course_specific'] = value
            with self.assertRaises(ValueError):
                validate(self.data, self.profile)

    def test_missing_metadata_fields(self):
        for field in ('difficulty_level', 'course_specific'):
            item = copy.deepcopy(self.data['items'][0])
            del item[field]
            with self.assertRaises(ValueError):
                validate({**self.data, 'items': [item]}, self.profile)

    def test_export_does_not_create_grading_prompts_or_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            toolkit = root / 'toolkit'
            example = toolkit / 'examples/minimal_exam'
            example.mkdir(parents=True)
            (example / 'exam_config.json').write_text('{}')
            output = root / 'export'
            output.mkdir()
            profile = {**self.profile, 'exam_title': 'Invented test exam'}
            with patch.object(generate_rubric, 'SimpleDocTemplate'):
                generate_rubric.export(self.data, profile, output, toolkit,
                                      'Invented question', 'Invented reference')
            self.assertTrue((output / 'rubric_manifest.json').is_file())
            self.assertTrue((output / 'exam_config.json').is_file())
            self.assertFalse((output / 'Prompts/prompt.txt').exists())
            self.assertFalse((output / 'Prompts/prompt.template.txt').exists())
            self.assertFalse((output / 'review_flags.json').exists())
            self.assertFalse((output / 'provenance.json').exists())

    def test_fenced_json(self):
        self.assertEqual(read_json(' ```json\n{"value": 2}\n``` '), {'value': 2})

    def test_fenced_json_remains_strict(self):
        for text in ('```json\n{"a":1,"a":2}\n```',
                     '```json\n{"a":1\n```',
                     'Explanation\n```json\n{}\n```'):
            with self.assertRaises(ValueError):
                read_json(text)

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            read_json('{"exam_id":"A","exam_id":"B"}')


class SupportingMaterialTests(unittest.TestCase):
    def test_text_only_is_unchanged(self):
        self.assertIsInstance(user_content({}, 'Question', 'Answer', '', []), str)

    def test_local_images_are_embedded_not_linked(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder)
            # Tiny valid PNG, invented test input; no exam data or API calls.
            raw = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aO1sAAAAASUVORK5CYII=')
            (inputs / 'figure.png').write_bytes(raw)
            (inputs / 'paper.txt').write_text('Required paper definitions')
            profile = {'supporting_text': 'paper.txt', 'images': [
                {'path': 'figure.png', 'description': 'Invented figure'}]}
            paper, images = supporting_material(profile, inputs)
            content = user_content(profile, 'Question', 'Answer', paper, images)
            self.assertIn('Required paper definitions', content[0]['text'])
            self.assertEqual(content[1]['text'], 'ATTACHED IMAGE: Invented figure')
            url = content[2]['image_url']['url']
            self.assertTrue(url.startswith('data:image/png;base64,'))
            self.assertEqual(base64.b64decode(url.split(',', 1)[1]), raw)

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / 'Inputs'
            inputs.mkdir()
            (root / 'outside.txt').write_text('Not an input')
            with self.assertRaises(ValueError):
                supporting_material({'supporting_text': '../outside.txt'}, inputs)

    def test_non_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder)
            (inputs / 'fake.png').write_text('Not an image')
            with self.assertRaises(ValueError):
                supporting_material({'images': [{'path': 'fake.png', 'description': 'Fake'}]}, inputs)



class BatchGenerationTests(unittest.TestCase):
    def setUp(self):
        self.profile = {'exam_id': 'BATCH_TEST', 'exam_title': 'Invented exam',
                        'total_points': 6, 'questions': [
                            {'problem_id': str(n), 'part_id': str(n),
                             'max_points': 2, 'question_text': f'Question {n}'}
                            for n in (1, 2, 3)]}
        self.request = {'model': 'invented-model', 'max_tokens': 32000,
                        'messages': [{'role': 'system', 'content': 'Same quality rules'}],
                        'stream': False}

    def answer(self, profile):
        return {'exam_id': profile['exam_id'], 'review_flags': [], 'items': [
            {'rubric_item': p['part_id'] + '.c1', 'rubric_name': 'Invented criterion',
             'problem_id': p['problem_id'], 'part_id': p['part_id'],
             'max_points': 2, 'score_mode': 'allowed', 'allowed_points': [0, 1, 2],
             'dependencies': [], 'difficulty_level': 'basic', 'course_specific': False,
             'description': 'Invented content',
             'levels': [{'points': n, 'descriptor': f'Invented level {n}'} for n in (0, 1, 2)],
             'accepted_alternatives': 'Equivalent content', 'common_errors': 'Missing content',
             'notes': ''} for p in profile['questions']]}

    def reply(self, request, output, base, key):
        content = request['messages'][1]['content']
        self.assertIn('FULL QUESTIONS', content)
        self.assertIn('FULL REFERENCE', content)
        self.assertEqual(request['messages'][0], self.request['messages'][0])
        self.assertEqual(request['model'], self.request['model'])
        self.assertEqual(request['max_tokens'], 32000)
        scoped = read_json(content.split('EXAM PROFILE\n', 1)[1].split('\n\nQUESTION TEXT', 1)[0])
        return json.dumps(self.answer(scoped))

    def run_batches(self, folder, resume=False):
        return generate_rubric.generate_batches(
            self.request, self.profile, 'FULL QUESTIONS', 'FULL REFERENCE', '', [],
            Path(folder), 'https://unused.invalid', 'invented-key', 2, resume)

    def test_batch_partition_preserves_parts_and_original_profile(self):
        original = copy.deepcopy(self.profile)
        batches = list(generate_rubric.batch_profiles(self.profile, 2))
        self.assertEqual([b['total_points'] for b in batches], [4, 2])
        self.assertEqual([p['part_id'] for b in batches for p in b['questions']], ['1', '2', '3'])
        self.assertEqual(self.profile, original)

    def test_merge_keeps_full_context_and_original_total(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(generate_rubric, 'request_rubric', side_effect=self.reply) as call:
                result = self.run_batches(folder)
            validate(result, self.profile)
            self.assertEqual(call.call_count, 2)
            self.assertEqual([x['part_id'] for x in result['items']], ['1', '2', '3'])

    def test_resume_reuses_successful_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            count = 0
            def fail_second(*args):
                nonlocal count
                count += 1
                if count == 2:
                    raise RuntimeError('Invented service failure')
                return self.reply(*args)
            with patch.object(generate_rubric, 'request_rubric', side_effect=fail_second):
                with self.assertRaises(RuntimeError):
                    self.run_batches(folder)
            with patch.object(generate_rubric, 'request_rubric', side_effect=self.reply) as call:
                result = self.run_batches(folder, resume=True)
            self.assertEqual(call.call_count, 1)
            validate(result, self.profile)

    def test_out_of_scope_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(generate_rubric, 'request_rubric',
                              return_value=json.dumps(self.answer(self.profile))) as call:
                with self.assertRaises(ValueError):
                    self.run_batches(folder)
            self.assertEqual(call.call_count, 1)

    def test_default_generation_still_uses_one_request(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'prompts').mkdir()
            (root / 'prompts/01_rubric_generation_prompt.txt').write_text('Same quality rules')
            inputs = root / 'exam/Inputs'
            inputs.mkdir(parents=True)
            (inputs / 'questions.txt').write_text('Question 1 Question 2 Question 3')
            (inputs / 'reference_solution.txt').write_text('Invented reference')
            profile = root / 'exam/exam_profile.json'
            profile.write_text(json.dumps(self.profile))
            toolkit = root / 'toolkit'
            (toolkit / 'examples/minimal_exam').mkdir(parents=True)
            (toolkit / 'examples/minimal_exam/exam_config.json').write_text('{}')
            argv = ['generate_rubric.py', '--exam', str(profile), '--generate',
                    '--toolkit', str(toolkit), '--output-dir', str(root / 'output')]
            with patch.object(generate_rubric, 'ROOT', root), \
                 patch.object(sys, 'argv', argv), \
                 patch.object(generate_rubric, 'load_dotenv'), \
                 patch.dict(os.environ, {'SWISSAI_API_KEY': 'invented-key',
                                        'SWISSAI_BASE_URL': 'https://api.swissai.svc.cscs.ch/v1'}), \
                 patch.object(generate_rubric, 'export'), \
                 patch.object(generate_rubric, 'generate_batches') as batches, \
                 patch.object(generate_rubric, 'request_rubric',
                              return_value=json.dumps(self.answer(self.profile))) as single:
                generate_rubric.main()
            single.assert_called_once()
            batches.assert_not_called()


class ApiErrorLoggingTests(unittest.TestCase):
    def test_error_body_is_saved_with_key_redacted(self):
        response = type('Response', (), {'status_code': 500,
                                        'text': 'Backend error dummy-test-secret'})()
        with tempfile.TemporaryDirectory() as folder:
            path = generate_rubric.save_api_error(response, Path(folder),
                                                  'dummy-test-secret')
            data = read_json(path.read_text())
            self.assertEqual(data['status_code'], 500)
            self.assertEqual(data['body'], 'Backend error [REDACTED]')
            self.assertNotIn('dummy-test-secret', path.read_text())
            self.assertFalse(data['body_truncated'])


class ToolkitLocationTests(unittest.TestCase):
    def test_default_is_project_grading_toolkit(self):
        root = Path('/invented/project')
        with patch.object(generate_rubric, 'ROOT', root):
            self.assertEqual(generate_rubric.default_toolkit(), root / 'grading_toolkit')

    def test_project_toolkit_keeps_files_the_pipeline_needs(self):
        # exam_common.py: grade validation (grade_answers.py); config template: generate_rubric.export.
        toolkit = generate_rubric.default_toolkit()
        for name in ('exam_common.py', 'examples/minimal_exam/exam_config.json'):
            self.assertTrue((toolkit / name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
