"""Synthetic software checks for cv_compare.py and make_practice_data.py (no research claims)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv_compare
import make_practice_data
import model


class AddonTests(unittest.TestCase):
    def test_practice_data_is_marked_and_cv_never_reads_test(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            df = make_practice_data.build(240)
            self.assertTrue(df.record_id.str.startswith('PRACTICE_').all())
            self.assertTrue(df.verification_source_url.str.contains('example.invalid').all())
            df.to_csv(root / 'p.csv', index=False)
            model.prepare(root / 'p.csv', root / 'prep')
            model.split(root / 'prep/modelling_ready.csv', root / 'splits')
            (root / 'splits/test.csv').unlink()  # CV must work without the sealed test file
            summary = cv_compare.run(root / 'splits', root / 'cv', k=5)
            self.assertEqual(len(summary), 4)
            rep = json.loads((root / 'cv/cv_report.json').read_text())
            self.assertEqual(rep['k'], 5)
            folds = model.csv(root / 'cv/cv_folds.csv')
            self.assertEqual(sorted(folds.fold.unique()), ['1', '2', '3', '4', '5'])
            with self.assertRaises(ValueError):
                cv_compare.run(root / 'splits', root / 'cv', k=5)  # refuses to overwrite


if __name__ == '__main__':
    unittest.main()
