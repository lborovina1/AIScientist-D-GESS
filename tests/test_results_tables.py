"""Offline end-to-end test: fake grading -> tidy tables -> figures."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_results_table as tables
import plot_results
import test_grade_answers as fixture  # invented exam, run index and rubric versions


def read(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


class ResultTableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        fixture.build(self.root)
        harness = json.loads((self.root / 'harnesses/baseline_v1.json').read_text())
        harness['label'] = 'Baseline'
        (self.root / 'harnesses/baseline_v1.json').write_text(json.dumps(harness))
        # Copy the real toolkit validator so the builder re-validates grades exactly as in the project.
        toolkit = self.root / 'grading_toolkit'
        toolkit.mkdir()
        (toolkit / 'exam_common.py').write_bytes((fixture.g.ROOT / 'grading_toolkit/exam_common.py').read_bytes())
        case = fixture.GraderTests()
        case.root = self.root
        case.invoke('--answers', '1', return_value=fixture.reply(scores=(2, 0.5)))  # answer 2 left ungraded

    def tearDown(self):
        self.tmp.cleanup()

    def test_scores_criteria_and_versions(self):
        scores, criteria, versions = tables.build(self.root, include_labelled=False)
        graded, missing = scores
        self.assertEqual((graded['status'], missing['status']), ('graded', 'missing'))
        self.assertEqual(graded['points'], 2.5)
        self.assertEqual(graded['max_points'], 3.5)
        self.assertAlmostEqual(graded['percent'], 100 * 2.5 / 3.5, places=3)
        self.assertAlmostEqual(graded['eth_grade'], 1 + 5 * 2.5 / 3.5, places=3)
        self.assertEqual(missing['points'], '')  # never filled in as zero
        self.assertEqual((graded['harness_label'], graded['component_self_check']), ('Baseline', False))
        self.assertEqual(graded['answer_word_count'], 9)
        self.assertEqual((graded['grading_unit'], graded['grader_requests'], graded['grader_prompt_tokens'],
                          graded['grader_reasoning_tokens']), ('question', 1, 10, 3))
        self.assertEqual(missing['grader_requests'], '')  # nothing recorded for an ungraded answer
        self.assertEqual([c['rubric_item'] for c in criteria], ['1.c1', '1.c2'])
        self.assertEqual(criteria[1]['difficulty_level'], 'advanced')
        self.assertEqual(versions[0]['graded_answers'], 1)

    def test_tampered_grade_is_rejected(self):
        path = next(self.root.glob('results/*/*/*/*/evals/Exam001.json'))
        grade = json.loads(path.read_text())
        grade['grades'][0]['awarded_points'] = 1.7
        path.write_text(json.dumps(grade))
        with self.assertRaises(Exception):
            tables.build(self.root, include_labelled=False)

    def test_labelled_folders_are_skipped_by_default(self):
        case = fixture.GraderTests()
        case.root = self.root
        case.invoke('--answers', '2', '--label', 'pilot', return_value=fixture.reply())
        self.assertEqual(len(tables.build(self.root, include_labelled=False)[0]), 2)
        self.assertEqual(len(tables.build(self.root, include_labelled=True)[0]), 3)

    def test_cli_writes_tables_and_figures(self):
        out_tables, out_figures = self.root / 'results/tables', self.root / 'results/figures'
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, 'argv', ['build_results_table.py', '--root', str(self.root)]):
                tables.main()
            with patch.object(sys, 'argv', ['plot_results.py', '--tables', str(out_tables), '--out', str(out_figures)]):
                plot_results.main()
        self.assertEqual(len(read(out_tables / 'scores.csv')), 2)
        for stem in ('fig1_leaderboard_baseline_v1', 'fig2_heatmap_baseline_v1'):
            for ext in ('png', 'pdf'):
                self.assertGreater((out_figures / ext / f'{stem}.{ext}').stat().st_size, 1000, stem)
        self.assertEqual(list(out_figures.glob('*.png')) + list(out_figures.glob('*.pdf')), [])  # only in png/, pdf/


if __name__ == '__main__':
    unittest.main()
