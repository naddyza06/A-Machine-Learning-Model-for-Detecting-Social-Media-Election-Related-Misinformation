"""Tests for the version-2 helpers (artificial rows only)."""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset_builder  # noqa: E402
import make_annotation_files  # noqa: E402
import real411_leads  # noqa: E402
import start_v2  # noqa: E402


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def quiet(fn, *a, **k):
    with redirect_stdout(io.StringIO()) as buf:
        fn(*a, **k)
    return buf.getvalue()


class V2Helpers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_real411_window_and_no_overwrite(self):
        src = self.d / 'archive.csv'
        write(src, ['Complaint ID', 'Title', 'Platform', 'Date Submitted', 'Status / Online Harm'], [
            {'Complaint ID': '1', 'Title': 'in', 'Platform': 'X', 'Date Submitted': '2024-05-31T13:26:49.000Z', 'Status / Online Harm': 'A'},
            {'Complaint ID': '2', 'Title': 'early', 'Platform': 'X', 'Date Submitted': '2024-01-17T12:08:24.000Z', 'Status / Online Harm': 'B'},
            {'Complaint ID': '3', 'Title': 'late', 'Platform': 'X', 'Date Submitted': '2026-07-22T09:41:39.000Z', 'Status / Online Harm': 'B'},
            {'Complaint ID': '4', 'Title': 'edge', 'Platform': 'X', 'Date Submitted': '2024-07-31T23:00:00.000Z', 'Status / Online Harm': 'A'}])
        out = self.d / 'leads.csv'
        quiet(real411_leads.build, src, out, '2024-02-01', '2024-07-31')
        rows = read(out)
        self.assertEqual([r['complaint_id'] for r in rows], ['1', '4'])
        self.assertIn('use_as', rows[0])
        self.assertEqual(rows[0]['case_page_url'], 'https://elections.real411.org.za/r411-complaints/1')
        with self.assertRaises(ValueError):
            real411_leads.build(src, out, '2024-02-01', '2024-07-31')

    def _worklist(self):
        wl = self.d / 'wl.csv'
        write(wl, ['record_id', 'record_type', 'zu_hint_score', 'original_text'], [
            {'record_id': 'V1', 'record_type': 'video', 'zu_hint_score': '9', 'original_text': 'video text'},
            {'record_id': 'C1', 'record_type': 'comment', 'zu_hint_score': '1', 'original_text': 'comment one'},
            {'record_id': 'C2', 'record_type': 'reply', 'zu_hint_score': '2', 'original_text': 'new reply'}])
        old = self.d / 'old_screen.csv'
        write(old, ['record_id', 'screening_outcome', 'reason_code', 'language', 'reviewer_id', 'review_date', 'protocol_version'], [
            {'record_id': 'V1', 'screening_outcome': 'include', 'reason_code': '', 'language': 'isiZulu', 'reviewer_id': 'R', 'review_date': '2026-10-08', 'protocol_version': 'v1'},
            {'record_id': 'C1', 'screening_outcome': 'exclude', 'reason_code': 'opinion_only', 'language': 'isiZulu', 'reviewer_id': 'R', 'review_date': '2026-10-08', 'protocol_version': 'v1'}])
        ev = self.d / 'old_ev.csv'
        write(ev, ['evidence_id', 'record_id', 'proposition', 'evidence_url'], [
            {'evidence_id': 'E1', 'record_id': 'C1', 'proposition': 'p', 'evidence_url': 'https://example.org/a'}])
        return wl, old, ev

    def test_start_v2_carries_comment_decisions_not_video(self):
        wl, old, ev = self._worklist()
        so, eo = self.d / 's2.csv', self.d / 'e2.csv'
        quiet(start_v2.start, wl, old, ev, so, eo)
        rows = {r['record_id']: r for r in read(so)}
        self.assertEqual(rows['C1']['screening_outcome'], 'exclude')
        self.assertEqual(rows['C1']['v1_outcome'], 'exclude')
        self.assertEqual(rows['V1']['screening_outcome'], '')      # video: decide yourself
        self.assertEqual(rows['V1']['v1_outcome'], 'include')
        self.assertEqual(rows['C2']['screening_outcome'], '')      # new record
        self.assertEqual(read(so)[-1]['record_id'], 'V1')          # videos sorted last
        self.assertIn('claim_group_id', read(eo)[0])
        with self.assertRaises(ValueError):
            start_v2.start(wl, old, ev, so, eo)

    def test_start_v2_fresh_start_has_no_v1_columns(self):
        wl, _, _ = self._worklist()
        so, eo = self.d / 's2.csv', self.d / 'e2.csv'
        out = quiet(start_v2.start, wl, self.d / 'none.csv', self.d / 'none_ev.csv', so, eo)
        rows = read(so)
        self.assertNotIn('v1_outcome', rows[0])
        self.assertTrue(all(r['screening_outcome'] == '' for r in rows))
        self.assertEqual(read(eo), [])
        self.assertIn('every candidate starts with no decision (1 of them are video records)', out)

    def test_annotation_files_blind_carry_and_append(self):
        raw = self.d / 'raw.csv'
        write(raw, ['record_id', 'original_text', 'context_notes', 'original_post_url', 'posted_at'], [
            {'record_id': 'C1', 'original_text': 'one'}, {'record_id': 'C2', 'original_text': 'two'}])
        screen = self.d / 's.csv'
        write(screen, ['record_id', 'screening_outcome'], [{'record_id': 'C1', 'screening_outcome': 'include'},
                                                          {'record_id': 'C2', 'screening_outcome': 'exclude'}])
        ev = self.d / 'e.csv'
        write(ev, ['record_id', 'proposition', 'evidence_url', 'passage_or_locator', 'interpretation', 'accessed_at'], [
            {'record_id': 'C1', 'proposition': 'claim', 'evidence_url': 'https://example.org', 'passage_or_locator': 'para 2',
             'interpretation': 'SECRET VERDICT', 'accessed_at': '2026-11-16'}])
        old = self.d / 'round1'
        write(old / 'annotator_A.csv', ['record_id', 'independent_label', 'rationale'], [
            {'record_id': 'C1', 'independent_label': 'misinformation', 'rationale': 'r1'}])
        out = self.d / 'ann'
        quiet(make_annotation_files.make, raw, screen, ev, out, 'Annotator A', 'Annotator B', old)
        a, b = read(out / 'annotator_A.csv'), read(out / 'annotator_B.csv')
        self.assertEqual(a[0]['independent_label'], 'misinformation')
        self.assertEqual(a[0]['label_round'], 'round1_carried')
        self.assertEqual(b[0]['independent_label'], '')
        self.assertEqual(b[0]['annotator_id'], 'Annotator B')
        self.assertNotIn('SECRET VERDICT', (out / 'annotator_B.csv').read_text(encoding='utf-8-sig'))
        # B labels C1, then C2 becomes included: rerun appends C2 and keeps B's label.
        b[0]['independent_label'] = 'ambiguous_unverifiable'
        write(out / 'annotator_B.csv', list(b[0]), b)
        write(screen, ['record_id', 'screening_outcome'], [{'record_id': 'C1', 'screening_outcome': 'include'},
                                                          {'record_id': 'C2', 'screening_outcome': 'include'}])
        quiet(make_annotation_files.make, raw, screen, ev, out, 'Annotator A', 'Annotator B', old)
        b = read(out / 'annotator_B.csv')
        self.assertEqual([r['record_id'] for r in b], ['C1', 'C2'])
        self.assertEqual(b[0]['independent_label'], 'ambiguous_unverifiable')

    def test_export_takes_claim_group_from_logs(self):
        raw = self.d / 'raw.csv'
        write(raw, ['record_id', 'original_text', 'language', 'source_id', 'record_type', 'claim_group_id'], [
            {'record_id': f'C{i}', 'original_text': f'umbhalo {i}', 'language': 'isiZulu', 'source_id': 'SRC_YOUTUBE',
             'record_type': 'comment', 'claim_group_id': ''} for i in range(3)])
        screen = self.d / 's.csv'
        write(screen, ['record_id', 'screening_outcome', 'claim_group_id'], [
            {'record_id': 'C0', 'screening_outcome': 'include', 'claim_group_id': 'CG_S'},
            {'record_id': 'C1', 'screening_outcome': 'include', 'claim_group_id': 'CG_S'},
            {'record_id': 'C2', 'screening_outcome': 'include', 'claim_group_id': ''}])
        ev = self.d / 'e.csv'
        write(ev, ['record_id', 'evidence_url', 'interpretation', 'claim_group_id'], [
            {'record_id': 'C0', 'evidence_url': 'https://example.org/0', 'interpretation': 'x', 'claim_group_id': ''},
            {'record_id': 'C1', 'evidence_url': 'https://example.org/1', 'interpretation': 'x', 'claim_group_id': 'CG_E'},
            {'record_id': 'C2', 'evidence_url': 'https://example.org/2', 'interpretation': 'x', 'claim_group_id': 'CG_E'}])
        ann = self.d / 'ann'
        for letter in 'AB':
            write(ann / f'annotator_{letter}.csv', ['record_id', 'independent_label', 'annotator_id'], [
                {'record_id': f'C{i}', 'independent_label': 'misinformation', 'annotator_id': letter} for i in range(3)])
        out = self.d / 'final.csv'
        text = quiet(dataset_builder.export, raw, screen, ev, ann, out)
        groups = {r['record_id']: r['claim_group_id'] for r in read(out)}
        self.assertEqual(groups, {'C0': 'CG_S', 'C1': 'CG_E', 'C2': 'CG_E'})
        self.assertIn('C1', text)  # conflict reported


if __name__ == '__main__':
    unittest.main()
