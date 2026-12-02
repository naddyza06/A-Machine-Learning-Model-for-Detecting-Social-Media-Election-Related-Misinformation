"""Create the version-2 screening and evidence logs (Guide Steps 5 and 6).

Makes two NEW files. If version-1 files exist they are never changed (they
stay as the audit trail); on a fresh start there are none and every
candidate simply starts blank:

  data/screening_log_v2.csv  one row per candidate in screening_worklist_v2.csv.
      Comments and replies you already screened in version 1 get your v1
      decision copied in, ready for you to confirm or change. Video records
      get NO decision: in version 2 the modelling unit is a comment or reply,
      so you decide them yourself (normally exclude, reason video_record).
      Your v1 outcome is shown for every row in v1_outcome / v1_reason_code.
  data/evidence_log_v2.csv   every v1 evidence row copied across, with two new
      columns: claim_group_id and rule_or_date_checked.

Usage (VS Code terminal):
  .\\.venv\\Scripts\\python.exe start_v2.py
"""
import argparse
import csv
import sys
from pathlib import Path

SCREEN_FIELDS = ['record_id', 'record_type', 'zu_hint_score', 'original_text', 'context_notes', 'original_post_url',
                 'posted_at', 'same_text_as', 'v1_outcome', 'v1_reason_code', 'claim_group_id', 'screening_outcome',
                 'reason_code', 'reason_notes', 'language', 'reviewer_id', 'review_date', 'protocol_version']
EVIDENCE_FIELDS = ['evidence_id', 'record_id', 'claim_group_id', 'proposition', 'rule_or_date_checked', 'evidence_url',
                   'evidence_title', 'publisher', 'published_at', 'accessed_at', 'passage_or_locator', 'interpretation',
                   'limitations', 'reviewer_id']
CARRY = ('screening_outcome', 'reason_code', 'language', 'reviewer_id', 'review_date', 'protocol_version')


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    with p.open(newline='', encoding='utf-8-sig') as f:
        return [{k.strip(): (v or '').strip() for k, v in r.items() if k} for r in csv.DictReader(f)]


def write(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def start(worklist, old_screening, old_evidence, screening_out, evidence_out):
    for out in (screening_out, evidence_out):
        if Path(out).exists():
            raise ValueError(f'{out} already exists. It may already hold your decisions, so it is never overwritten. '
                             f'Rename it first if you really want to start again.')
    candidates = read(worklist)
    if not candidates:
        raise ValueError(f'{worklist} is missing or empty. Run the merge step (Step 4) first.')
    v1 = {}
    for r in read(old_screening):
        v1[r['record_id']] = r  # last v1 decision wins, as in dataset_builder.py export
    rows, carried, videos, new, new_videos = [], 0, 0, 0, 0
    for c in candidates:
        rid = c['record_id']
        old = v1.get(rid, {})
        row = {k: c.get(k, '') for k in SCREEN_FIELDS}
        row['v1_outcome'], row['v1_reason_code'] = old.get('screening_outcome', ''), old.get('reason_code', '')
        if not old:
            new += 1
            new_videos += c.get('record_type', '') == 'video'
        elif c.get('record_type', '') == 'video':
            videos += 1
        else:
            for k in CARRY:
                row[k] = old.get(k, '')
            row['reason_notes'] = ('v1 decision carried forward. ' + old.get('reason_notes', '')).strip()
            carried += 1
        rows.append(row)
    rows.sort(key=lambda r: (r['record_type'] == 'video', -float(r['zu_hint_score'] or 0)))
    old_ev = read(old_evidence)
    fields = SCREEN_FIELDS if v1 else [f for f in SCREEN_FIELDS if not f.startswith('v1_')]
    write(screening_out, fields, rows)
    write(evidence_out, EVIDENCE_FIELDS, old_ev)
    kinds = {}
    for r in rows:
        kinds[r['record_type'] or 'unknown'] = kinds.get(r['record_type'] or 'unknown', 0) + 1
    print(f'{screening_out}: {len(rows)} candidates {kinds}')
    if v1:
        print(f'  {carried} comment/reply decisions carried forward from {old_screening} (confirm or change them)')
        print(f'  {videos} version-1 video records left for you to decide (version 2 unit = comments and replies)')
        print(f'  {new} new records with no decision yet ({new_videos} of them are videos)')
    else:
        print(f'  every candidate starts with no decision ({new_videos} of them are video records)')
    if old_ev:
        print(f'{evidence_out}: {len(old_ev)} evidence rows copied from {old_evidence}; new columns claim_group_id, rule_or_date_checked')
    else:
        print(f'{evidence_out}: created with headings only; you add one row per piece of evidence')
    if v1 or old_ev:
        print('Version-1 files were not changed.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--worklist', default='data/screening_worklist_v2.csv')
    p.add_argument('--old-screening', default='data/screening_log.csv')
    p.add_argument('--old-evidence', default='data/evidence_log.csv')
    p.add_argument('--screening-out', default='data/screening_log_v2.csv')
    p.add_argument('--evidence-out', default='data/evidence_log_v2.csv')
    a = p.parse_args(argv)
    try:
        start(a.worklist, a.old_screening, a.old_evidence, a.screening_out, a.evidence_out)
    except ValueError as e:
        sys.exit(f'ERROR: {e}')
    except PermissionError as e:
        sys.exit(f'ERROR: Windows will not let me write {e.filename}. Close that file in Excel, then run this again.')


if __name__ == '__main__':
    main()
