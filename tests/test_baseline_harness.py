"""Offline solver tests: question isolation, seven-model runs and safe PDF export."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline_harness as h
from pypdf import PdfReader

ENV = {'SWISSAI_API_KEY': 'invented-secret', 'SWISSAI_BASE_URL': 'https://api.swissai.svc.cscs.ch/v1'}


def complete():
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': '1. Invented answer: Zürich, égalité, <example> & reasoning.'}}], 'usage': {'total_tokens': 12}}


class HarnessTests(unittest.TestCase):
    def workspace(self, root):
        w = root / 'exam';(w/'Inputs').mkdir(parents=True)
        (w/'Inputs/questions.txt').write_text('1. Invented question?')
        (w/'exam_profile.json').write_text(json.dumps({'exam_title':'Invented course','exam_language':'English', 'review_guidance':['FORBIDDEN_REFERENCE_SENTINEL']}))
        for file in ('Inputs/reference_solution.txt','rubric.json','Inputs/supporting_material.txt'):
            (w/file).write_text('FORBIDDEN_REFERENCE_SENTINEL')
        return w

    def invoke(self, args):
        with patch.dict(os.environ,ENV),patch.object(h,'load_dotenv'),patch.object(sys,'argv',['baseline_harness.py',*map(str,args)]),contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            h.main()

    def test_one_exam_calls_seven_models_and_never_sends_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root);out=root/'records'
            # This also fails if the harness tries reading any other exam file.
            original=Path.read_text
            def guarded(path,*a,**kw):
                if path.is_relative_to(w) and path not in (w/'Inputs/questions.txt', w/'exam_profile.json'):raise AssertionError('Read non-question input')
                return original(path,*a,**kw)
            with patch.object(Path,'read_text',guarded),patch.object(h,'api',return_value=complete()) as api:
                self.invoke(['--exam',w,'--output-dir',out])
            self.assertEqual(api.call_count,7)
            self.assertEqual([call.args[2] for call in api.call_args_list],['POST']*7)
            for call,(_,model) in zip(api.call_args_list,h.MODELS):
                payload=call.kwargs['json'];self.assertEqual(payload['model'],model)
                self.assertIn('1. Invented question?',payload['messages'][1]['content'])
                self.assertIn('Course: Invented course',payload['messages'][0]['content'])
                self.assertNotIn('{{',payload['messages'][0]['content'])
                self.assertNotIn('# PROMPT',payload['messages'][0]['content'])
                self.assertNotIn('FORBIDDEN_REFERENCE_SENTINEL',json.dumps(payload))
            plan=json.loads((out/'models.json').read_text())
            self.assertEqual([i['answer_id'] for i in plan],list(range(1,8)))
            for n in range(1,8):
                p=w/'RawExams'/f'Exam{n:03d}.pdf'
                self.assertIn('Invented answer',PdfReader(p).pages[0].extract_text())
            self.assertNotIn(ENV['SWISSAI_API_KEY'],''.join(p.read_text() for p in out.rglob('*.json')))

    def test_check_has_no_network_and_no_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root);out=root/'records'
            with patch.object(h,'api') as api:self.invoke(['--exam',w,'--output-dir',out,'--check'])
            api.assert_not_called();self.assertFalse(out.exists());self.assertFalse((w/'RawExams').exists())

    def test_existing_answer_stops_before_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root);(w/'RawExams').mkdir();p=w/'RawExams/Exam004.pdf';p.write_bytes(b'keep')
            with patch.object(h,'api') as api,self.assertRaises(SystemExit):self.invoke(['--exam',w,'--output-dir',root/'records'])
            api.assert_not_called();self.assertEqual(p.read_bytes(),b'keep')

    def test_incomplete_model_not_exported_but_other_models_continue(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root);out=root/'records';bad=complete();bad['choices'][0]['finish_reason']='length'
            with patch.object(h,'api',side_effect=[bad]+[complete() for _ in range(6)]) as api,self.assertRaises(RuntimeError):
                self.invoke(['--exam',w,'--output-dir',out,'--first-id',8])
            self.assertEqual(api.call_count,7);self.assertFalse((w/'RawExams/Exam008.pdf').exists())
            self.assertEqual(len(list((w/'RawExams').glob('*.pdf'))),6)
            self.assertEqual(json.loads((out/'apertus_8b/run.json').read_text())['status'],'failed')

    def test_failed_request_no_pdf_and_no_key_in_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(h,'api',side_effect=RuntimeError('failure '+ENV['SWISSAI_API_KEY'])):
                record=h.run_model(ENV['SWISSAI_BASE_URL'],ENV['SWISSAI_API_KEY'],'test','question',10,root/'record',root/'Exam001.pdf',root/'questions.txt')
            self.assertEqual(record['status'],'failed');self.assertNotIn(ENV['SWISSAI_API_KEY'],record['error']);self.assertFalse((root/'Exam001.pdf').exists())

    def test_pdf_export_failure_leaves_no_scoring_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'Exam001.pdf'
            with patch.object(h.SimpleDocTemplate,'build',side_effect=ValueError('failed')),self.assertRaises(ValueError):h.answer_pdf('answer',p)
            self.assertFalse(p.exists());self.assertFalse(p.with_suffix('.pdf.tmp').exists())

    def test_off_platform_endpoint_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root)
            with patch.dict(ENV,{'SWISSAI_BASE_URL':'https://example.org/v1'}),patch.object(h,'api') as api,self.assertRaises(SystemExit):
                self.invoke(['--exam',w,'--check'])
            api.assert_not_called()

    def test_glm_low_reasoning_and_same_token_cap(self):
        for _,model in h.MODELS:
            p=h.make_request(model,'question',8192);self.assertEqual(p['max_tokens'],8192)
            if model.endswith('GLM-5.3-Flash'):self.assertEqual(p['reasoning_effort'],'low')
            else:self.assertNotIn('reasoning_effort',p)

    def test_system_prompt_is_loaded_from_file(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'prompt.txt'
            p.write_text('# Hidden header\nUse these instructions. {{COURSE_NAME}} / {{EXAM_LANGUAGE}}')
            with patch.object(h,'ANSWER_PROMPT',p):
                prompt=h.answering_prompt('Course X','German')
                payload=h.make_request(h.MODELS[0][1],'Question',8192,prompt)
            self.assertEqual(payload['messages'][0],{'role':'system','content':'Use these instructions. Course X / German'})
            self.assertEqual(payload['messages'][1]['role'],'user')

    def test_paper_and_images_are_attached_without_reference_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);w=self.workspace(root);out=root/'records'
            profile=json.loads((w/'exam_profile.json').read_text())
            profile.update(supporting_text='supporting_material.txt',images=[{'path':'images/page_06.png','description':'FORBIDDEN_REFERENCE_SENTINEL'}])
            (w/'exam_profile.json').write_text(json.dumps(profile))
            description='page_06.png: The image shows two labelled node types connected by lines.'
            (w/'Inputs/supporting_material.txt').write_text('Student-provided paper and figure captions.\n'+description)
            (w/'Inputs/images').mkdir();raw=b'\x89PNG\r\n\x1a\n' + b'invented';(w/'Inputs/images/page_06.png').write_bytes(raw)
            with patch.object(h,'api',return_value=complete()) as api:
                self.invoke(['--exam',w,'--output-dir',out])
            import base64
            for call, (name,model) in zip(api.call_args_list,h.MODELS):
                payload=call.kwargs['json'];content=payload['messages'][1]['content']
                self.assertNotIn('FORBIDDEN_REFERENCE_SENTINEL',json.dumps(payload))
                self.assertIn(description,content if isinstance(content,str) else content[0]['text'])
                if model in h.TEXT_INPUT_MODELS:
                    self.assertIsInstance(content,str);self.assertIn('Input limitation:',content)
                    self.assertIn('Student-provided paper',content)
                else:
                    self.assertIn('Student-provided paper',content[0]['text'])
                    image=next(i for i in content if i['type']=='image_url')
                    self.assertEqual(base64.b64decode(image['image_url']['url'].split(',')[1]),raw)
                record=json.loads((out/name/'run.json').read_text())
                self.assertEqual(record['images_sent'],0 if model in h.TEXT_INPUT_MODELS else 1)

    def test_transcribed_paper_page_image_is_not_loaded_or_sent(self):
        with tempfile.TemporaryDirectory() as folder:
            w=self.workspace(Path(folder).resolve());p=w/'exam_profile.json';profile=json.loads(p.read_text())
            profile.update(supporting_text='supporting_material.txt',images=[
                {'path':'images/page_01.png','solver_input':False}])
            p.write_text(json.dumps(profile))
            # The excluded image need not even be opened; all models retain the paper text.
            system,paper,images,sources=h.student_materials(w)
            self.assertEqual(images,[])
            self.assertNotIn(str(w/'Inputs/images/page_01.png'),sources)
            for _,model in h.MODELS:
                content=h.make_request(model,'Question',8192,system,paper,images)['messages'][1]['content']
                self.assertIsInstance(content,str);self.assertIn(paper,content)

    def test_held_out_calls_require_explicit_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve();w=self.workspace(root);p=w/'exam_profile.json'
            profile=json.loads(p.read_text());profile['split']='held_out';p.write_text(json.dumps(profile))
            with patch.object(h,'api') as api,self.assertRaises(SystemExit):
                self.invoke(['--exam',w,'--output-dir',root/'records'])
            api.assert_not_called();self.assertFalse((root/'records').exists())
            with patch.object(h,'api') as api:
                self.invoke(['--exam',w,'--output-dir',root/'preview','--check'])
            api.assert_not_called()
            with patch.object(h,'api',return_value=complete()) as api:
                self.invoke(['--exam',w,'--output-dir',root/'final','--allow-held-out'])
            self.assertEqual(api.call_count,7)

    def test_gemma_uses_descriptions_instead_of_image_attachments(self):
        model='CSCS-Inference/google/gemma-4-31B-it'
        paper='Paper text. Caption and neutral diagram description.'
        images=[('page_06.png','image/png','invented-base64')]
        for layout,note in (('v1','cannot receive the original images'),('v2','no original images')):
            payload=h.make_request(model,'Question',8192,paper=paper,images=images,layout=layout)
            content=payload['messages'][1]['content']
            self.assertIsInstance(content,str)
            self.assertIn(paper,content)
            self.assertIn(note,content)
        self.assertNotIn('image_url',json.dumps(payload))

    def test_source_material_precedes_questions_for_every_model(self):
        for _,model in h.MODELS:
            p=h.make_request(model,'Question 1: First?\nQuestion 2: Second?',8192,
                             paper='Student paper.',images=[('page_06.png','image/png','abc')],layout='v2')
            content=p['messages'][1]['content']
            if isinstance(content,str):
                self.assertLess(content.index('Student paper.'),content.index('EXAM QUESTIONS'))
                last=content
            else:
                self.assertIn('Student paper.',content[0]['text'])
                self.assertEqual(content[-2]['type'],'image_url')
                last=content[-1]['text']
            self.assertTrue(last.endswith('do not ask for the questions again.'))
            self.assertIn('Question 1: First?',last)
            self.assertIn('Question 2: Second?',last)

    def test_default_layout_v1_puts_questions_first_and_is_recorded(self):
        for _,model in h.MODELS:
            p=h.make_request(model,'Question 1?',8192,paper='Student paper.',images=[('page_06.png','image/png','abc')])
            content=p['messages'][1]['content']
            text=content if isinstance(content,str) else content[0]['text']
            self.assertTrue(text.startswith('<exam_questions>\nQuestion 1?\n</exam_questions>\n\n<provided_paper>\nStudent paper.'))
            if not isinstance(content,str):
                self.assertEqual([c['type'] for c in content],['text','text','image_url'])
        with self.assertRaises(ValueError):
            h.make_request(h.MODELS[0][1],'Question',8192,layout='v3')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(h,'api',return_value=complete()),patch.object(h,'answer_pdf'):
                record=h.run_model('https://api.swissai.svc.cscs.ch/v1','k',h.MODELS[0][1],'1. Q?',8192,
                                   root/'r',root/'Exam001.pdf',root/'q.txt')
            self.assertEqual(record['input_layout'],'questions_then_paper_tagged_v1')

    def test_non_answer_is_saved_but_not_exported_as_complete(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);reply=complete()
            reply['choices'][0]['message']['content']='Please provide the exam questions.'
            with patch.object(h,'api',return_value=reply):
                rec=h.run_model(ENV['SWISSAI_BASE_URL'],ENV['SWISSAI_API_KEY'],'test',
                    'Question 1: Network?\nQuestion 2: Status?',8192,root/'record',root/'Exam003.pdf',root/'questions.txt')
            self.assertEqual(rec['status'],'invalid_response')
            self.assertFalse((root/'Exam003.pdf').exists())
            self.assertTrue((root/'record/answer.txt').exists())
            self.assertTrue(rec['validation_warnings'])

    def test_unrelated_response_without_network_answer_labels_is_flagged(self):
        self.assertTrue(h.response_warnings('A paragraph about Sartre.', 'Question 1: Network?\nQuestion 2: Status?'))
        self.assertFalse(h.response_warnings('1. A network explanation.\n2. A status explanation.', 'Question 1: Network?\nQuestion 2: Status?'))
        self.assertTrue(h.response_warnings('repeat '*200,'Question 1: Network?'))

    def test_reference_cannot_be_selected_as_supporting_paper(self):
        with tempfile.TemporaryDirectory() as folder:
            w=self.workspace(Path(folder));p=w/'exam_profile.json';profile=json.loads(p.read_text())
            profile['supporting_text']='reference_solution.txt';p.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):h.student_materials(w)

    def test_image_path_cannot_escape_student_image_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            w=self.workspace(Path(folder));p=w/'exam_profile.json';profile=json.loads(p.read_text())
            profile['images']=[{'path':'../rubric.json'}];p.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):h.student_materials(w)

    def test_unresolved_prompt_placeholder_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'prompt.txt';p.write_text('Answer {{UNKNOWN}}')
            with patch.object(h,'ANSWER_PROMPT',p),self.assertRaises(ValueError):h.answering_prompt()


if __name__=='__main__':unittest.main()
