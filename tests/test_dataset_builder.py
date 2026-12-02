"""End-to-end synthetic check: collector-shaped batches -> merge -> pairs -> agreement -> export -> model.prepare."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import annotation_agreement
import collect_youtube as cy
import collect_x as cx
import dataset_builder as db
import make_practice_data
import model


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class BuilderTests(unittest.TestCase):
    def test_full_flow(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            practice = make_practice_data.build(120)
            yt, xp = [], []
            for i, r in practice.iterrows():
                base = {k: '' for k in cy.RAW_FIELDS}
                base.update(original_text=r.text, session_id='S1', posted_at='2024-05-01', zu_hint_score='0.1')
                if i % 2:
                    base.update(record_id=f'YTC{i:05d}', source_id='SRC_YOUTUBE', record_type='comment')
                    yt.append(base)
                else:
                    base.update(record_id=f'XP{i:05d}', source_id='SRC_X', record_type='post')
                    xp.append(base)
            write(root / 'raw/yt_batch01.csv', cy.RAW_FIELDS, yt)
            write(root / 'raw/yt_batch02.csv', cy.RAW_FIELDS, [dict(yt[0], session_id='S2')])  # cross-batch duplicate
            write(root / 'raw/x_batch01.csv', cx.RAW_FIELDS, xp)
            write(root / 'raw/x_log_batch01.csv', ['session_id'], [{'session_id': 'S1'}])  # logs are ignored
            db.merge(root / 'raw', root / 'all.csv', root / 'worklist.csv')
            merged = db.read(root / 'all.csv')
            self.assertEqual(len(merged), 120)
            self.assertEqual(next(r for r in merged if r['record_id'] == yt[0]['record_id'])['also_found_in_sessions'], 'S2')

            ids = [r['record_id'] for r in merged]
            by_text = {r.text: r.label for _, r in practice.iterrows()}
            screen = [{'record_id': i, 'screening_outcome': 'include' if n < 118 else 'exclude', 'language': 'isiZulu'} for n, i in enumerate(ids)]
            write(root / 'screening.csv', ['record_id', 'screening_outcome', 'language'], screen)
            ev = [{'record_id': i, 'evidence_url': 'https://example.invalid/e', 'interpretation': 'practice', 'accessed_at': '2026-10-01'} for i in ids if i != ids[5]]
            write(root / 'evidence.csv', ['record_id', 'evidence_url', 'interpretation', 'accessed_at'], ev)
            text = {r['record_id']: r['original_text'] for r in merged}
            fields = ['record_id', 'annotator_id', 'independent_label', 'evidence_url', 'rationale', 'adjudicated_label', 'adjudicator']
            a, b = [], []
            for n, i in enumerate(ids):
                gold = by_text[text[i]]
                a.append({'record_id': i, 'annotator_id': 'A', 'independent_label': gold, 'rationale': 'r'})
                other = gold if n % 10 else ('non_misinformation' if gold == 'misinformation' else 'misinformation')
                b.append({'record_id': i, 'annotator_id': 'B', 'independent_label': other, 'rationale': 'r',
                          'adjudicated_label': gold if (n % 10 == 0 and n != 20) else '', 'adjudicator': 'SUP' if n % 10 == 0 else ''})
            write(root / 'ann/annotator_A.csv', fields, a)
            write(root / 'ann/annotator_B.csv', fields, b)

            db.pairs(root / 'ann/annotator_A.csv', root / 'ann/annotator_B.csv', root / 'paired.csv')
            report, _, disagreements = annotation_agreement.calculate(db.read(root / 'paired.csv'))
            self.assertEqual(report['complete_pairs'], 120)
            self.assertEqual(len(disagreements), 12)
            self.assertAlmostEqual(report['raw_agreement'], 0.9)

            db.export(root / 'all.csv', root / 'screening.csv', root / 'evidence.csv', root / 'ann', root / 'final.csv')
            final = db.read(root / 'final.csv')
            problems = {r['record_id']: r['problem'] for r in db.read(root / 'final_not_ready.csv')}
            self.assertIn('no evidence URL', problems[ids[5]])
            self.assertIn('disagree', problems[ids[20]])
            self.assertEqual(len(final), 118 - len(problems))
            self.assertEqual({r['source'] for r in final}, {'youtube_comment', 'x_post'})
            prepared = model.prepare(root / 'final.csv', root / 'prepared')
            self.assertEqual(len(prepared), len(final))


if __name__ == '__main__':
    unittest.main()
