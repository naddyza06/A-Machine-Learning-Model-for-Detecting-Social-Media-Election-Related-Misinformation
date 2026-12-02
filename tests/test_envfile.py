"""The collectors read API keys from a VS Code style .env file."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_youtube as cy


class EnvFileTests(unittest.TestCase):
    def test_reads_env_without_overriding(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / '.env'
            p.write_text('# comment\nYT_API_KEY="abc123"\nX_BEARER_TOKEN=\nOTHER_KEY_TEST=keep\n', encoding='utf-8')
            old = {k: os.environ.pop(k, None) for k in ('YT_API_KEY', 'OTHER_KEY_TEST')}
            os.environ['OTHER_KEY_TEST'] = 'already'
            try:
                cy.load_env_file(p)
                self.assertEqual(os.environ['YT_API_KEY'], 'abc123')
                self.assertEqual(os.environ['OTHER_KEY_TEST'], 'already')
                self.assertNotIn('X_BEARER_TOKEN', {k for k, v in os.environ.items() if v == ''})
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None)
                    if v is not None:
                        os.environ[k] = v

    def test_missing_file_is_fine(self):
        cy.load_env_file('/nonexistent/.env')


if __name__ == '__main__':
    unittest.main()
