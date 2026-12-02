"""Grouped, stratified 5-fold cross-validation of the four classical models.

Purpose: the proposal promises that "k-fold cross-validation (k=5) will ensure
consistent results across splits". This script provides that consistency check.

What it uses: train.csv + validation.csv only (the development data).
What it never touches: test.csv. The held-out test set stays sealed.

Every fold keeps whole claim groups (split_group_id) together, so a repost of
the same claim can never be in both the training and the scoring fold.
The four pipelines are identical to model.py (same cleaning, features and
classifier settings). It does NOT change which model model.py froze; it tells
you whether that ranking is stable or a lucky single split.

Usage:
  .\\.venv\\Scripts\\python.exe cv_compare.py --splits runs/research_001/splits --output runs/research_001/cv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

import model  # same folder: reuses pipeline(), scores(), csv(), fresh(), LABELS


def candidates(seed):
    """Must stay identical to the dictionary inside model.train()."""
    return {
        'multinomial_nb': MultinomialNB(),
        'logistic_regression': LogisticRegression(max_iter=3000, class_weight='balanced', random_state=seed),
        'linear_svm': LinearSVC(class_weight='balanced', random_state=seed, dual='auto'),
        'random_forest': RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', random_state=seed, n_jobs=1),
    }


def run(splits, output, k=5, seed=42):
    splits = Path(splits)
    tr, va = model.csv(splits / 'train.csv'), model.csv(splits / 'validation.csv')
    model.audit_splits([tr, va])
    dev = pd.concat([tr, va], ignore_index=True)
    groups = dev.split_group_id.nunique()
    per_class = dev.label.value_counts()
    if groups < k or per_class.min() < k:
        raise ValueError(f'Need at least {k} claim groups and {k} records per class for {k}-fold CV '
                         f'(have {groups} groups, class counts {per_class.to_dict()}).')
    out = model.fresh(output)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    rows = []
    for fold, (a, b) in enumerate(cv.split(dev.text, dev.label, dev.split_group_id), 1):
        fit, score = dev.iloc[a], dev.iloc[b]
        assert not set(fit.split_group_id) & set(score.split_group_id)
        if set(score.label) != set(model.LABELS):
            print(f'Fold {fold}: scoring fold lacks a class; its per-class scores are unreliable.', flush=True)
        for name, clf in candidates(seed).items():
            print(f'Fold {fold}/{k}: {name}', flush=True)
            m = model.pipeline(clf).fit(fit.text, fit.label)
            rows.append({'fold': fold, 'model': name, 'fit_rows': len(fit), 'score_rows': len(score),
                         'score_classes': score.label.value_counts().to_dict(), **model.scores(score.label, m.predict(score.text))})
    folds = pd.DataFrame(rows)
    folds.to_csv(out / 'cv_folds.csv', index=False)
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'macro_f1', 'weighted_f1', 'misinformation_precision', 'misinformation_recall']
    summary = folds.groupby('model')[metrics].agg(['mean', 'std'])
    summary.columns = [f'{m}_{s}' for m, s in summary.columns]
    summary = summary.sort_values(['macro_f1_mean', 'misinformation_recall_mean'], ascending=False).reset_index()
    summary.to_csv(out / 'cv_summary.csv', index=False)
    # How often does each model win a fold? A model that wins most folds is a stable choice.
    # Ties count as a win for every tied model.
    best = folds.groupby('fold').macro_f1.transform('max')
    wins = folds[(folds.macro_f1 - best).abs() < 1e-12].model.value_counts().to_dict()
    frozen = None
    sel = splits.parent / 'models' / 'selection.json'
    if sel.exists():
        frozen = json.loads(sel.read_text(encoding='utf-8'))['winner']
    model.write_json(out / 'cv_report.json', {
        'k': k, 'seed': seed, 'data': 'train + validation only; test.csv not read',
        'strategy': 'StratifiedGroupKFold on split_group_id',
        'development_rows': len(dev), 'development_groups': int(groups),
        'cv_ranking_by_mean_macro_f1': summary.model.tolist(),
        'fold_wins': wins,
        'model_frozen_by_model_py': frozen,
        'agrees_with_frozen_model': (summary.model.iloc[0] == frozen) if frozen else None,
        'note': 'Report mean +/- SD. If the CV leader differs from the frozen model, report both honestly; '
                'do not re-select after seeing test results.'})
    print(summary[['model', 'macro_f1_mean', 'macro_f1_std']].to_string(index=False))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--splits', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    try:
        run(a.splits, a.output, a.folds, a.seed)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f'ERROR: {e}')


if __name__ == '__main__':
    main()
