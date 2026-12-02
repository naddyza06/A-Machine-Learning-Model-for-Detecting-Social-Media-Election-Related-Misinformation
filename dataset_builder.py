"""Glue between collection, annotation and modelling. Four commands:

merge    Combine every raw batch CSV in a folder (YouTube, X, Meta Content
         Library, manual capture) into one de-duplicated candidate file and a
         screening worklist sorted by zu_hint_score.
pairs    Build data/paired_annotations.csv from two annotators' separate logs,
         ready for annotation_agreement.py.
hash     Print the SHA-256 fingerprint of a file (works in any terminal).
export   Join raw records + screening + evidence + adjudicated labels into
         data/election_posts_final.csv (the file model.py reads), and report
         every record that is not ready and why.

Usage:
  .\\.venv\\Scripts\\python.exe dataset_builder.py merge --raw-dir data/raw --output data/raw_records_all.csv --worklist data/screening_worklist.csv
  .\\.venv\\Scripts\\python.exe dataset_builder.py pairs --a data/annotation/annotator_A.csv --b data/annotation/annotator_B.csv --output data/paired_annotations.csv
  .\\.venv\\Scripts\\python.exe dataset_builder.py export --raw data/raw_records_all.csv --screening data/screening_log.csv `
      --evidence data/evidence_log.csv --annotations data/annotation --output data/election_posts_final.csv
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

BINARY = ('misinformation', 'non_misinformation')
LANGS = ('isizulu', 'isizulu-english', 'mixed_isizulu', 'zu')
FINAL_FIELDS = ['record_id', 'text', 'label', 'language', 'source', 'verification_source_url', 'label_rationale',
                'claim_group_id', 'topic', 'posted_at', 'verified_at', 'annotator_1', 'annotator_2', 'adjudicator']
SOURCE_NAMES = {('SRC_YOUTUBE', 'video'): 'youtube_video', ('SRC_YOUTUBE', 'comment'): 'youtube_comment',
                ('SRC_YOUTUBE', 'reply'): 'youtube_comment', ('SRC_X', 'post'): 'x_post', ('SRC_X', 'reply'): 'x_post',
                ('SRC_X', 'quote'): 'x_post'}


def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return [{k.strip(): (v or '').strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def write(path, fields, rows):
    path = Path(path)
    if path.exists():
        raise ValueError(f'{path} already exists. Choose a new filename (keep earlier versions).')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def merge(raw_dir, output, worklist):
    files = sorted(p for p in Path(raw_dir).glob('*.csv') if '_log' not in p.stem)
    if not files:
        raise ValueError(f'No batch CSVs in {raw_dir}. Put collector outputs there (log files are ignored).')
    fields, rows, seen, dupes = [], {}, {}, 0
    for f in files:
        for r in read(f):
            for k in r:
                if k not in fields:
                    fields.append(k)
            rid = r.get('record_id', '')
            if not rid or not r.get('original_text'):
                continue
            if rid in rows:
                dupes += 1
                also = set(filter(None, rows[rid].get('also_found_in_sessions', '').split('|')))
                also.add(r.get('session_id', ''))
                also.discard(rows[rid].get('session_id', ''))
                rows[rid]['also_found_in_sessions'] = '|'.join(sorted(filter(None, also)))
                continue
            r['batch_file'] = f.name
            rows[rid] = r
    if 'batch_file' not in fields:
        fields.append('batch_file')
    # Same text posted under different IDs (copy-paste campaigns) is kept but flagged for claim grouping.
    by_text = {}
    for r in rows.values():
        key = re.sub(r'\s+', ' ', r['original_text'].lower()).strip()
        by_text.setdefault(key, []).append(r['record_id'])
    for ids in by_text.values():
        for rid in ids:
            rows[rid]['same_text_as'] = '|'.join(i for i in ids if i != rid)
    if 'same_text_as' not in fields:
        fields.append('same_text_as')
    ordered = sorted(rows.values(), key=lambda r: -float(r.get('zu_hint_score') or 0))
    write(output, fields, ordered)
    wl_fields = ['record_id', 'zu_hint_score', 'record_type', 'original_text', 'context_notes', 'original_post_url',
                 'posted_at', 'same_text_as', 'claim_group_id', 'screening_outcome', 'reason_code', 'reason_notes', 'reviewer_id',
                 'review_date', 'protocol_version', 'language']
    write(worklist, wl_fields, ordered)
    print(f'{len(files)} batch files -> {len(rows)} unique candidates ({dupes} cross-batch duplicates merged). '
          f'Worklist sorted by zu_hint_score: {worklist}')


def pairs(a_path, b_path, output):
    a = {r['record_id']: r for r in read(a_path)}
    b = {r['record_id']: r for r in read(b_path)}
    ids = sorted(set(a) & set(b))
    rows = [{'record_id': i, 'annotator_a': a[i].get('independent_label', ''), 'annotator_b': b[i].get('independent_label', '')} for i in ids]
    write(output, ['record_id', 'annotator_a', 'annotator_b'], rows)
    print(f'{len(ids)} records labelled by both annotators; {len(set(a) ^ set(b))} labelled by only one.')


def export(raw, screening, evidence, annotation_dir, output, problems_out=None):
    raw_rows = {r['record_id']: r for r in read(raw)}
    screen = {}
    for r in read(screening):
        screen[r['record_id']] = r  # last decision wins (later rows are later reviews)
    ev, ev_group = {}, {}
    for r in read(evidence):
        ev.setdefault(r['record_id'], r)
        if r.get('claim_group_id'):
            ev_group.setdefault(r['record_id'], r['claim_group_id'])
    ann = {}
    for f in sorted(Path(annotation_dir).glob('*.csv')):
        for r in read(f):
            ann.setdefault(r['record_id'], []).append(r)
    out, problems, group_conflicts = [], [], []
    for rid, s in screen.items():
        if s.get('screening_outcome', '').lower() != 'include':
            continue
        why = []
        r = raw_rows.get(rid)
        if not r:
            problems.append({'record_id': rid, 'problem': 'included in screening but missing from raw records'})
            continue
        rows = ann.get(rid, [])
        adjudicated = [x['adjudicated_label'] for x in rows if x.get('adjudicated_label')]
        independent = [x['independent_label'] for x in rows if x.get('independent_label')]
        if len(set(adjudicated)) > 1:
            why.append('conflicting adjudicated labels')
            label = ''
        elif adjudicated:
            label = adjudicated[0]
        elif len(independent) >= 2 and len(set(independent)) == 1:
            label = independent[0]  # both annotators agreed; no adjudication needed
        elif len(independent) >= 2:
            label = ''
            why.append('annotators disagree and no adjudicated_label yet')
        else:
            label = ''
            why.append(f'only {len(independent)} independent label(s); needs two or an adjudicated label')
        if label and label not in BINARY:
            why.append(f'final label is {label}: kept in audit, not exported to the model')
        lang = (r.get('language') or s.get('language') or '').strip()
        if lang.lower() not in LANGS:
            why.append(f'language "{lang}" not set to isiZulu / isiZulu-English / mixed_isiZulu / zu')
        e = ev.get(rid, {})
        url = e.get('evidence_url') or next((x.get('evidence_url') for x in rows if x.get('evidence_url')), '')
        if not re.match(r'^https?://\S+$', url or ''):
            why.append('no evidence URL in evidence_log or annotation log')
        adj_row = next((x for x in rows if x.get('adjudicated_label')), None)
        rationale = (adj_row or {}).get('rationale') or e.get('interpretation') or next((x.get('rationale') for x in rows if x.get('rationale')), '')
        if not rationale:
            why.append('no rationale')
        if why:
            problems.append({'record_id': rid, 'problem': '; '.join(why)})
            continue
        # claim_group_id: evidence log first (most informed), then screening log, then the raw record.
        candidates = [ev_group.get(rid, ''), s.get('claim_group_id', ''), r.get('claim_group_id', '')]
        group = next((g for g in candidates if g), '')
        if len(set(g for g in candidates if g)) > 1:
            group_conflicts.append(rid)
        annotators = [x.get('annotator_id', '') for x in rows if x.get('independent_label')]
        out.append({'record_id': rid, 'text': r['original_text'], 'label': label, 'language': lang,
                    'source': SOURCE_NAMES.get((r.get('source_id'), r.get('record_type')), r.get('source_id', '').lower() or 'unknown'),
                    'verification_source_url': url, 'label_rationale': rationale, 'claim_group_id': group,
                    'topic': r.get('topic', ''), 'posted_at': r.get('posted_at', ''), 'verified_at': e.get('accessed_at', ''),
                    'annotator_1': annotators[0] if annotators else '', 'annotator_2': annotators[1] if len(annotators) > 1 else '',
                    'adjudicator': (adj_row or {}).get('adjudicator', '')})
    write(output, FINAL_FIELDS, out)
    problems_out = problems_out or str(Path(output).with_name(Path(output).stem + '_not_ready.csv'))
    write(problems_out, ['record_id', 'problem'], problems)
    counts = {}
    for r in out:
        counts[r['label']] = counts.get(r['label'], 0) + 1
    print(f'Exported {len(out)} records {counts} -> {output}. {len(problems)} included records not ready -> {problems_out}')
    if group_conflicts:
        print(f'Note: {len(group_conflicts)} record(s) have different claim_group_id values in the evidence and screening logs; '
              f'the evidence-log value was used: {", ".join(group_conflicts[:10])}')
    if any(r['text'].startswith(('=', '+', '-', '@')) for r in out):
        print('Note: some texts start with = + - or @. Open the CSV in Excel via Data > From Text/CSV so they stay text.')


def file_hash(path):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()
    print(f'SHA256  {h}  {path}')
    print('Copy this into protocol.md with today\'s date and the dataset version name.')
    return h


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('merge'); m.add_argument('--raw-dir', required=True); m.add_argument('--output', required=True); m.add_argument('--worklist', required=True)
    q = sub.add_parser('pairs'); q.add_argument('--a', required=True); q.add_argument('--b', required=True); q.add_argument('--output', required=True)
    h = sub.add_parser('hash'); h.add_argument('file')
    e = sub.add_parser('export')
    for k in ('raw', 'screening', 'evidence', 'annotations', 'output'):
        e.add_argument('--' + k, required=True)
    a = p.parse_args()
    try:
        if a.cmd == 'merge':
            merge(a.raw_dir, a.output, a.worklist)
        elif a.cmd == 'hash':
            file_hash(a.file)
        elif a.cmd == 'pairs':
            pairs(a.a, a.b, a.output)
        else:
            export(a.raw, a.screening, a.evidence, a.annotations, a.output)
    except (ValueError, FileNotFoundError, KeyError) as err:
        sys.exit(f'ERROR: {err}')


if __name__ == '__main__':
    main()
