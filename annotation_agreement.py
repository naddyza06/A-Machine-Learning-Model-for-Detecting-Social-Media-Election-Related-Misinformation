"""Calculate unweighted agreement from original paired annotations."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = ('misinformation', 'non_misinformation', 'ambiguous_unverifiable', 'exclude')


def calculate(rows):
    seen, complete, incomplete = set(), [], []
    for row in rows:
        row = {k: (row.get(k) or '').strip() for k in ('record_id', 'annotator_a', 'annotator_b')}
        rid = row['record_id']
        if not rid or rid in seen:
            raise ValueError('Blank or duplicate record_id: ' + repr(rid))
        seen.add(rid)
        for key in ('annotator_a', 'annotator_b'):
            if row[key] and row[key] not in LABELS:
                raise ValueError(f'Unknown label for {rid}: {row[key]}')
        (complete if row['annotator_a'] and row['annotator_b'] else incomplete).append(row)
    if not complete:
        raise ValueError('No complete annotation pairs.')
    n = len(complete)
    a = Counter(r['annotator_a'] for r in complete)
    b = Counter(r['annotator_b'] for r in complete)
    matches = sum(r['annotator_a'] == r['annotator_b'] for r in complete)
    expected_numerator = sum(a[label] * b[label] for label in LABELS)
    pe = expected_numerator / (n * n)
    kappa = None if expected_numerator == n*n else (matches/n - pe)/(1-pe)
    matrix = Counter((r['annotator_a'], r['annotator_b']) for r in complete)
    report = dict(total_rows=len(rows), complete_pairs=n, incomplete_pairs=len(incomplete),
                  incomplete_record_ids=[r['record_id'] for r in incomplete],
                  outcomes=list(LABELS), matches=matches, raw_agreement=matches/n,
                  expected_agreement=pe, cohen_kappa=kappa,
                  annotator_a_counts={k: a[k] for k in LABELS},
                  annotator_b_counts={k: b[k] for k in LABELS},
                  note='Kappa undefined: expected agreement is 1.' if kappa is None else
                  'Original complete pairs only; unweighted four-outcome agreement.')
    return report, matrix, [r for r in complete if r['annotator_a'] != r['annotator_b']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'record_id', 'annotator_a', 'annotator_b'} <= set(reader.fieldnames or []):
            parser.error('Input requires record_id, annotator_a, annotator_b.')
        rows = list(reader)
    try:
        report, matrix, disagreements = calculate(rows)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'agreement.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output/'pair_matrix.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['annotator_a / annotator_b', *LABELS])
        for label in LABELS:
            writer.writerow([label, *(matrix[label, other] for other in LABELS)])
    with (args.output/'disagreements.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['record_id', 'annotator_a', 'annotator_b'])
        writer.writeheader()
        writer.writerows(disagreements)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
