"""Create the two blind annotator files for version 2 (Guide Step 6).

Writes data/annotation_v2/annotator_A.csv and annotator_B.csv with one row per
record whose screening_outcome is include in data/screening_log_v2.csv. Each
row shows the post, the claim to check and the evidence passages, but NOT the
reviewer's interpretation, so each annotator still makes their own call.

Safe to run again after you include more records: rows already in a file are
never changed; only newly included records are added at the bottom.

--carry-from data/annotation copies each annotator's OWN round-1 labels
(annotator_A.csv into A, annotator_B.csv into B) for records that are still
included. Those rows are marked label_round = round1_carried. Say in your
methods chapter that these labels were made in round 1.

Usage (VS Code terminal):
  .\\.venv\\Scripts\\python.exe make_annotation_files.py --a-id "Annotator A" --b-id "Annotator B" --carry-from data/annotation
"""
import argparse
import csv
import sys
from pathlib import Path

FIELDS = ['record_id', 'original_text', 'context_notes', 'claim_to_check', 'evidence_passages', 'evidence_url',
          'independent_label', 'rationale', 'uncertainty', 'annotator_id', 'evidence_access_date',
          'adjudicated_label', 'adjudicator', 'decision_date', 'original_post_url', 'posted_at', 'label_round']
CARRIED = ('independent_label', 'rationale', 'uncertainty', 'adjudicated_label', 'adjudicator', 'decision_date')


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline='', encoding='utf-8-sig') as f:
        return [{k.strip(): (v or '').strip() for k, v in r.items() if k} for r in csv.DictReader(f)]


def make(raw, screening, evidence, out_dir, a_id, b_id, carry_from=None):
    raw_rows = {r['record_id']: r for r in read(raw)}
    if not raw_rows:
        raise ValueError(f'{raw} is missing or empty.')
    screen = {}
    for r in read(screening):
        screen[r['record_id']] = r
    if not screen:
        raise ValueError(f'{screening} is missing or empty. Run start_v2.py and screen first.')
    included = [rid for rid, s in screen.items() if s.get('screening_outcome', '').lower() == 'include']
    ev = {}
    for r in read(evidence):
        ev.setdefault(r['record_id'], []).append(r)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for letter, ann_id in (('A', a_id), ('B', b_id)):
        path = out_dir / f'annotator_{letter}.csv'
        existing = read(path)
        have = {r['record_id'] for r in existing}
        old = {r['record_id']: r for r in read(Path(carry_from) / f'annotator_{letter}.csv')} if carry_from else {}
        added, carried, missing_raw = [], 0, []
        for rid in included:
            if rid in have:
                continue
            r = raw_rows.get(rid)
            if not r:
                missing_raw.append(rid)
                continue
            evs = ev.get(rid, [])
            row = {k: '' for k in FIELDS}
            row.update({'record_id': rid, 'original_text': r.get('original_text', ''),
                        'context_notes': r.get('context_notes', ''),
                        'claim_to_check': next((e['proposition'] for e in evs if e.get('proposition')), ''),
                        'evidence_passages': ' || '.join(e['passage_or_locator'] for e in evs if e.get('passage_or_locator')),
                        'evidence_url': next((e['evidence_url'] for e in evs if e.get('evidence_url')), ''),
                        'evidence_access_date': next((e['accessed_at'] for e in evs if e.get('accessed_at')), ''),
                        'annotator_id': ann_id, 'original_post_url': r.get('original_post_url', ''),
                        'posted_at': r.get('posted_at', ''), 'label_round': 'round2'})
            prev = old.get(rid)
            if prev and prev.get('independent_label'):
                for k in CARRIED:
                    row[k] = prev.get(k, '')
                row['label_round'] = 'round1_carried'
                carried += 1
            added.append(row)
        rows = existing + added
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        carried_txt = f' ({carried} with carried round-1 labels)' if carry_from else ''
        report.append(f'{path}: {len(existing)} existing rows kept, {len(added)} added{carried_txt}, '
                      f'{len(rows)} in total. Annotator: {ann_id}')
        if missing_raw:
            report.append(f'  WARNING: {len(missing_raw)} included record(s) not found in {raw}: {", ".join(missing_raw[:5])}')
    print(f'{len(included)} records are marked include in {screening}.')
    print('\n'.join(report))
    no_evidence = [rid for rid in included if rid not in ev]
    if no_evidence:
        print(f'Note: {len(no_evidence)} included record(s) have no row in {evidence} yet: {", ".join(no_evidence[:10])}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--raw', default='data/raw_records_all_v2.csv')
    p.add_argument('--screening', default='data/screening_log_v2.csv')
    p.add_argument('--evidence', default='data/evidence_log_v2.csv')
    p.add_argument('--out-dir', default='data/annotation_v2')
    p.add_argument('--a-id', required=True, help='Annotator A, e.g. "Annotator A"')
    p.add_argument('--b-id', required=True, help='Annotator B, e.g. "Annotator B"')
    p.add_argument('--carry-from', help='Folder with round-1 annotator_A.csv and annotator_B.csv (optional)')
    a = p.parse_args(argv)
    try:
        make(a.raw, a.screening, a.evidence, a.out_dir, a.a_id, a.b_id, a.carry_from)
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
    except PermissionError as e:
        sys.exit(f'ERROR: Windows will not let me write {e.filename}. Close that file in Excel, then run this again.')


if __name__ == '__main__':
    main()
