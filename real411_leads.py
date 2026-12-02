"""Turn the Real411 complaint archive into a worksheet of evidence leads (Guide Step 3).

The archive holds complaint METADATA (ID, title, platform, date, outcome). The
titles are Real411's English summaries, not social media posts, so they never
go into the training data. This script keeps the complaints inside the study
window, fills in each complaint's case-page link, and adds blank columns for
what you record from each case page.

Usage (VS Code terminal):
  .\\.venv\\Scripts\\python.exe real411_leads.py
  .\\.venv\\Scripts\\python.exe real411_leads.py --from 2024-02-01 --to 2024-07-31
"""
import argparse
import csv
import sys
from collections import Counter
from datetime import date
from pathlib import Path

FILL_IN = ['relevant_to_2024_election', 'case_page_url', 'original_post_url', 'original_wording',
           'original_language', 'ruling_or_evidence_url', 'retrieval_date', 'use_as',
           'linked_claim_group_id', 'reviewer_id', 'notes']
OUT_FIELDS = ['complaint_id', 'title', 'platform', 'date_submitted', 'status'] + FILL_IN
USE_AS = 'original_isizulu_post | evidence_lead | not_relevant'
CASE_URL = 'https://elections.real411.org.za/r411-complaints/{}'


def build(input_path, output, date_from, date_to):
    out = Path(output)
    if out.exists():
        raise ValueError(f'{out} already exists. Rename it or choose another --output (keep earlier versions).')
    with open(input_path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    need = {'Complaint ID', 'Title', 'Platform', 'Date Submitted', 'Status / Online Harm'}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f'{input_path} does not look like the Real411 archive (needs columns {sorted(need)}).')
    kept = []
    for r in rows:
        day = (r['Date Submitted'] or '')[:10]
        if date_from <= day <= date_to:
            kept.append({'complaint_id': r['Complaint ID'].strip(), 'title': r['Title'].strip(),
                         'platform': r['Platform'].strip(), 'date_submitted': day,
                         'status': r['Status / Online Harm'].strip(), **{k: '' for k in FILL_IN}})
            kept[-1]['case_page_url'] = CASE_URL.format(kept[-1]['complaint_id'])
    kept.sort(key=lambda r: (r['date_submitted'], r['complaint_id']))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        w.writerows(kept)
    print(f'{len(rows)} complaints in the archive; {len(kept)} submitted {date_from} to {date_to} -> {out}')
    for status, n in Counter(r['status'] for r in kept).most_common():
        print(f'  {n:4d}  {status}')
    print(f'Fill in one row per useful complaint. use_as must be one of: {USE_AS}')
    print('Remember: a "Not upheld" outcome is NOT proof that a post was true.')
    return kept


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', default='data/external/disinformation-archive-2024.csv')
    p.add_argument('--output', default='data/external/real411_leads_2024.csv')
    p.add_argument('--from', dest='date_from', default='2024-02-01', help='YYYY-MM-DD, inclusive')
    p.add_argument('--to', dest='date_to', default='2024-07-31', help='YYYY-MM-DD, inclusive')
    a = p.parse_args(argv)
    for d in (a.date_from, a.date_to):
        date.fromisoformat(d)
    try:
        build(a.input, a.output, a.date_from, a.date_to)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f'ERROR: {e}')
    except PermissionError as e:
        sys.exit(f'ERROR: Windows will not let me write {e.filename}. Close that file in Excel, then run this again.')


if __name__ == '__main__':
    main()
