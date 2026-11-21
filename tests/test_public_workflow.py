"""Tests for publication boundaries and the data-free held-out workflow."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import baseline_harness as bh
import check_public_release as release
import grade_answers as ga
import held_out_experiment as he
import test_grade_answers as fixture


class PublicWorkflowTests(unittest.TestCase):
    def test_release_rejects_private_paths_and_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            paths=[root/'data/private.txt',root/'.env',root/'README.md']
            for p in paths:p.parent.mkdir(parents=True,exist_ok=True);p.write_text('placeholder')
            with patch.object(release,'ROOT',root):
                self.assertEqual(set(release.check(paths)),{'data/private.txt','.env'})

    def test_generic_harness_prompt_hashes(self):
        import run_harness as rh
        root=Path(__file__).resolve().parents[1]
        for path in (root/'harnesses').glob('*.json'):
            config=json.loads(path.read_text())
            self.assertEqual(set(config['components']),set(rh.SWITCHES))
            self.assertEqual(config['exam_types'],{})
            for entry in config['prompts'].values():
                self.assertEqual(he.digest(root/entry['file']),entry['sha256'])
            if config['components']['retrieval']:
                self.assertIsNone(config['retrieval']['manifest_sha256'])

    def test_held_out_freeze_rejects_changed_inputs_and_unknown_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();fixture.build(root)
            (root/'held_out').mkdir();(root/'workspaces/exam').rename(root/'held_out/exam')
            version_path=root/'rubric_versions/rubric_v1.json'
            version=json.loads(version_path.read_text());version['held_out']=version.pop('development')
            version_path.write_text(json.dumps(version))
            (root/'requirements.txt').write_text('')
            with patch.object(ga,'ROOT',root), patch.object(he,'harness_config',return_value={'components':{'retrieval':False}}):
                he.freeze('validation',['exam'],['baseline_v1'],[bh.MODELS[0][0]],root)
                path=he.plan_path('validation',root);plan=he.load_plan(path,root)
                he.validate_job(plan,root/'held_out/exam','baseline_v1',[bh.MODELS[0][0]],root)
                with self.assertRaises(ValueError):he.validate_job(plan,root/'held_out/exam','baseline_v1',['unknown'],root)
                (root/'held_out/exam/Inputs/questions.txt').write_text('Changed invented input')
                with self.assertRaisesRegex(ValueError,'Frozen input changed'):he.load_plan(path,root)

    def test_course_cleaning_requires_no_private_corpus(self):
        import course_scripts as c
        self.assertEqual(c.clean_page('Prof. Example\n12\nAn in-\nvented paragraph.'),'An invented paragraph.')


if __name__=='__main__':unittest.main()
