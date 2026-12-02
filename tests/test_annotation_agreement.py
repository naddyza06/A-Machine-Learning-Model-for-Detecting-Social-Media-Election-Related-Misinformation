import unittest
from annotation_agreement import calculate


class AgreementTests(unittest.TestCase):
    def test_manual_example(self):
        combinations = [('misinformation', 'misinformation')]*9 + [('misinformation', 'non_misinformation')] + [('non_misinformation', 'misinformation')]*3 + [('non_misinformation', 'non_misinformation')]*7
        rows = [dict(record_id=str(i), annotator_a=a, annotator_b=b) for i, (a, b) in enumerate(combinations)]
        report, matrix, disagreements = calculate(rows)
        self.assertAlmostEqual(report['raw_agreement'], .8)
        self.assertAlmostEqual(report['cohen_kappa'], .6)
        self.assertEqual(len(disagreements), 4)

    def test_incomplete_and_undefined(self):
        rows = [dict(record_id='1', annotator_a='exclude', annotator_b='exclude'), dict(record_id='2', annotator_a='', annotator_b='exclude')]
        report, _, _ = calculate(rows)
        self.assertIsNone(report['cohen_kappa'])
        self.assertEqual(report['incomplete_record_ids'], ['2'])

    def test_invalid_records(self):
        row = dict(record_id='1', annotator_a='exclude', annotator_b='exclude')
        with self.assertRaises(ValueError):
            calculate([row, row])
        with self.assertRaises(ValueError):
            calculate([dict(row, annotator_a='fake')])


if __name__ == '__main__':
    unittest.main()
