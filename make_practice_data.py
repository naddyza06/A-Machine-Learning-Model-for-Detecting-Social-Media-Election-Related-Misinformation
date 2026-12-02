"""Create an ARTIFICIAL practice dataset for rehearsing the pipeline.

The rows are random pseudo-words, not isiZulu and not real election claims.
Every record_id starts with PRACTICE_ and every URL uses the reserved
example.invalid domain, so practice rows can never be mistaken for research
data. Never copy these rows into data/election_posts_final.csv and never
report their scores in the dissertation.

Usage:
  .\\.venv\\Scripts\\python.exe make_practice_data.py --output practice/practice_posts.csv
"""
import argparse
import random
import string
from pathlib import Path

import pandas as pd


def word(rng):
    # Pseudo-words shaped like agglutinative tokens (prefix + stem + suffix) so
    # character n-grams have something to find. They carry no meaning.
    return rng.choice(['uku', 'ama', 'aba', 'isi', 'ngo', 'ka', 'li']) + ''.join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 6))) + rng.choice(['a', 'o', 'e', 'ile', 'ayo'])


def build(n=400, seed=7):
    rng = random.Random(seed)
    # Weak, noisy class cues: each class prefers a few markers, but both classes
    # use both sets, so the models should score well but not perfectly.
    cue = {'misinformation': ['xakxa', 'bhubhu', 'qhaqha'], 'non_misinformation': ['thuthu', 'lolozi', 'mnene']}
    rows = []
    for g in range(n // 2):
        label = 'misinformation' if rng.random() < 0.4 else 'non_misinformation'  # imbalanced on purpose
        base = [word(rng) for _ in range(rng.randint(8, 16))]
        for variant in range(2):  # two paraphrases of each "claim" share a claim_group_id
            toks = base[:] if variant == 0 else [w if rng.random() > .3 else word(rng) for w in base]
            own, other = cue[label], cue['non_misinformation' if label == 'misinformation' else 'misinformation']
            toks += rng.sample(own, 1) if rng.random() < .75 else rng.sample(other, 1)
            if rng.random() < .2:
                toks.append('https://example.invalid/x @someone')
            rng.shuffle(toks)
            rows.append({'record_id': f'PRACTICE_{len(rows):05d}', 'text': ' '.join(toks), 'label': label,
                         'language': rng.choice(['isiZulu', 'isiZulu-English']),
                         'source': rng.choice(['youtube_comment', 'youtube_video', 'facebook_post']),
                         'verification_source_url': 'https://example.invalid/practice-evidence',
                         'label_rationale': 'ARTIFICIAL PRACTICE ROW - not research data',
                         'claim_group_id': f'PRACTICE_CG{g:04d}', 'topic': rng.choice(['registration', 'voting_day', 'results']),
                         'posted_at': '', 'verified_at': '', 'annotator_1': '', 'annotator_2': '', 'adjudicator': ''})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', required=True)
    p.add_argument('--rows', type=int, default=400)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'ERROR: {out} already exists.')
    out.parent.mkdir(parents=True, exist_ok=True)
    df = build(a.rows)
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'Wrote {len(df)} ARTIFICIAL practice rows to {out}: {df.label.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
