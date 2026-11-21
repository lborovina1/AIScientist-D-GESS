"""Publication checks must inspect the index, not just the current working tree."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_public_release as release


class ReleaseIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        subprocess.run(['git', 'init', '-q', str(self.root)], check=True)

    def stage(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        subprocess.run(['git', 'add', '--', name], cwd=self.root, check=True)
        return path

    def test_staged_credential_is_found_after_working_copy_is_cleaned(self):
        path = self.stage('notes.md', 'sk-' + 'x' * 32)
        path.write_text('Cleaned working copy')
        with patch.object(release, 'ROOT', self.root):
            self.assertEqual(release.check([path]), [])
            self.assertEqual(release.check_index(), ['notes.md'])
        path.unlink()
        with patch.object(release, 'ROOT', self.root):
            self.assertEqual(release.check_index(), ['notes.md'])

    def test_forced_staged_private_files_are_rejected(self):
        self.stage('results/summary.csv', 'invented output')
        with patch.object(release, 'ROOT', self.root):
            self.assertEqual(release.check_index(), ['results/summary.csv'])

    def test_placeholder_env_example_is_allowed(self):
        self.stage('.env.example', 'SWISSAI_API_KEY=REPLACE_ME\n')
        with patch.object(release, 'ROOT', self.root):
            self.assertEqual(release.check_index(), [])


if __name__ == '__main__':
    unittest.main()
