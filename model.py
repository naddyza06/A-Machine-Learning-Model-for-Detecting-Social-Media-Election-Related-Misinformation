"""Reproducible isiZulu text-classification research workflow. Run --help."""
import argparse
import hashlib
import json
import platform
import re
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABELS = ['misinformation', 'non_misinformation']
REQUIRED = ['record_id', 'text', 'label', 'language', 'source', 'verification_source_url', 'label_rationale']

def clean(text):
    text = unicodedata.normalize('NFKC', str(text))
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text).replace('#', '')
    return re.sub(r'\s+', ' ', text).strip().lower()

class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return [clean(x) for x in X]

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).fillna('')

def fresh(path):
    p = Path(path)
    if p.exists() and any(p.iterdir()):
        raise ValueError(f'Output directory is not empty: {p}. Use a new run directory.')
    p.mkdir(parents=True, exist_ok=True)
    return p

def prepare(input_path, output, threshold=.92):
    if not 0 < threshold <= 1:
        raise ValueError('Near-duplicate similarity must be in (0, 1].')
    df = csv(input_path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}. See data/dataset_template.csv.')
    if df.record_id.str.strip().eq('').any() or df.record_id.duplicated().any():
        raise ValueError('record_id must be nonblank and unique.')
    for c in REQUIRED:
        df[c] = df[c].str.strip()
    if df.record_id.duplicated().any():
        raise ValueError('record_id values collide after whitespace removal.')
    df.label = df.label.str.lower().str.replace('-', '_', regex=False).str.replace(' ', '_', regex=False)
    df['clean_text'] = df.text.map(clean)
    reasons = []
    for _, row in df.iterrows():
        r = []
        if row.label not in LABELS: r.append('not_binary_label')
        if len(row.clean_text) <= 5: r.append('empty_or_short_text')
        if row.language.lower() not in ['isizulu', 'isizulu-english', 'mixed_isizulu', 'zu']: r.append('language_outside_scope')
        if not row.source: r.append('missing_source')
        if not re.match(r'^https?://\S+$', row.verification_source_url): r.append('missing_or_invalid_evidence_url')
        if not row.label_rationale: r.append('missing_label_rationale')
        reasons.append('|'.join(r))
    df['exclusion_reason'] = reasons
    conflicts = df[df.label.isin(LABELS)].groupby('clean_text').label.nunique()
    conflict_texts = set(conflicts[conflicts > 1].index)
    mask = df.clean_text.isin(conflict_texts)
    df.loc[mask, 'exclusion_reason'] = df.loc[mask, 'exclusion_reason'].map(lambda s: (s+'|conflicting_duplicate_labels').strip('|'))
    duplicate = df.exclusion_reason.eq('') & df[df.exclusion_reason.eq('')].clean_text.duplicated().reindex(df.index, fill_value=False)
    df.loc[duplicate, 'exclusion_reason'] = 'exact_duplicate'
    out = fresh(output)
    df[df.exclusion_reason.ne('')].to_csv(out/'excluded_records.csv', index=False, encoding='utf-8-sig')
    good = df[df.exclusion_reason.eq('')].copy().reset_index(drop=True)
    good = good.drop(columns='exclusion_reason')
    if set(good.label) != set(LABELS) or good.label.value_counts().min() < 10:
        write_json(out/'preparation_failure.json', {'input_rows':len(df), 'retained_rows':len(good)})
        raise ValueError('Need at least 10 retained records per class for technical splitting; this is not a research sample-size justification. Review excluded_records.csv.')
    parent = list(range(len(good)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a,b):
        parent[find(b)] = find(a)
    if 'claim_group_id' in good:
        for _, inds in good[good.claim_group_id.ne('')].groupby('claim_group_id').groups.items():
            inds = list(inds)
            for j in inds[1:]: union(inds[0],j)
    vectors = HashingVectorizer(analyzer='char', ngram_range=(5,5), n_features=2**18, alternate_sign=False).transform(good.clean_text)
    nn = NearestNeighbors(metric='cosine', algorithm='brute', n_jobs=1).fit(vectors)
    pairs = []
    for start in range(0,len(good),128):
        distances, neighbors = nn.radius_neighbors(vectors[start:start+128], radius=1-threshold, return_distance=True)
        for offset, (ds, js) in enumerate(zip(distances,neighbors)):
            i=start+offset
            for d,j in zip(ds,js):
                if j>i:
                    union(i,int(j))
                    pairs.append({'record_id_a':good.record_id[i], 'record_id_b':good.record_id[j], 'similarity':1-float(d), 'labels_differ':good.label[i]!=good.label[j]})
    good['split_group_id'] = [f'G{find(i):06d}' for i in range(len(good))]
    good.to_csv(out/'modelling_ready.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pairs,columns=['record_id_a','record_id_b','similarity','labels_differ']).to_csv(out/'near_duplicate_review.csv',index=False)
    write_json(out/'preparation_summary.json', {'input_sha256':sha(input_path), 'input_rows':len(df), 'retained_rows':len(good), 'excluded_rows':len(df)-len(good), 'exclusion_reason_counts':df[df.exclusion_reason.ne('')].exclusion_reason.value_counts().to_dict(), 'class_counts':good.label.value_counts().to_dict(), 'group_count':good.split_group_id.nunique(), 'near_duplicate_pairs':len(pairs), 'similarity_threshold':threshold, 'note':'Evidence URLs are syntax checked, not fact-checked; automated similarity is not semantic duplicate detection.'})
    return good

def grouped_partition(df, fraction, seed):
    best = None
    if df.split_group_id.nunique() < 3:
        raise ValueError('Too few independent claim groups. Inspect near_duplicate_review.csv and claim_group_id.')
    for a,b in GroupShuffleSplit(n_splits=300, test_size=fraction, random_state=seed).split(df,df.label,df.split_group_id):
        left,right=df.iloc[a],df.iloc[b]
        if set(left.label)!=set(LABELS) or set(right.label)!=set(LABELS): continue
        score=abs(len(right)/len(df)-fraction)
        score+=sum(abs((right.label==c).sum()/max(1,(df.label==c).sum())-fraction) for c in LABELS)
        if best is None or score<best[0]: best=(score,left.copy(),right.copy())
    if best is None:
        raise ValueError('Cannot create disjoint groups with both labels in each partition. More independent groups are needed.')
    return best[1],best[2]

def split(input_path, output, seed=42):
    df=csv(input_path)
    if 'split_group_id' not in df: raise ValueError('Run prepare first.')
    train,hold=grouped_partition(df,.30,seed)
    val,test=grouped_partition(hold,.50,seed+1)
    frames={'train':train,'validation':val,'test':test}
    audit_splits(list(frames.values()))
    out=fresh(output)
    for name,f in frames.items(): f.to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    write_json(out/'split_summary.json', {'seed':seed,'strategy':'group-disjoint candidate stratification; best of 300 by size/class deviation, never model score','target_ratios':[.7,.15,.15], 'actual':{n:{'rows':len(f),'fraction':len(f)/len(df),'classes':f.label.value_counts().to_dict(),'groups':f.split_group_id.nunique()} for n,f in frames.items()},'files_sha256':{n:sha(out/f'{n}.csv') for n in frames}})

def audit_splits(frames):
    for f in frames:
        if set(f.label)!=set(LABELS): raise ValueError('Each split must contain both classes.')
        if f.text.map(clean).str.len().le(5).any(): raise ValueError('Invalid text in split.')
        if f.record_id.duplicated().any(): raise ValueError('Duplicate IDs within split.')
    for i,a in enumerate(frames):
        for b in frames[i+1:]:
            for c in ['record_id','split_group_id']:
                if set(a[c]) & set(b[c]): raise ValueError(f'Leakage between splits: {c}')
            if set(a.text.map(clean)) & set(b.text.map(clean)): raise ValueError('Duplicate-text leakage between splits.')

def pipeline(classifier):
    return Pipeline([('clean',TextCleaner()),('features',FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=50000)),
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,max_features=100000))
    ])),('classifier',classifier)])

def scores(y,p):
    report=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)
    return {'accuracy':accuracy_score(y,p), 'precision_macro':report['macro avg']['precision'], 'recall_macro':report['macro avg']['recall'], 'macro_f1':report['macro avg']['f1-score'], 'weighted_f1':report['weighted avg']['f1-score'], 'misinformation_precision':report[LABELS[0]]['precision'], 'misinformation_recall':report[LABELS[0]]['recall']}

def train(splits, output, seed=42):
    splits=Path(splits)
    tr,va=csv(splits/'train.csv'),csv(splits/'validation.csv')
    audit_splits([tr,va])
    out=fresh(output)
    models={'multinomial_nb':MultinomialNB(), 'logistic_regression':LogisticRegression(max_iter=3000,class_weight='balanced',random_state=seed), 'linear_svm':LinearSVC(class_weight='balanced',random_state=seed,dual='auto'), 'random_forest':RandomForestClassifier(n_estimators=300,class_weight='balanced_subsample',random_state=seed,n_jobs=1)}
    rows=[]
    fitted={}
    for name,clf in models.items():
        print(f'Training {name}...',flush=True)
        m=pipeline(clf).fit(tr.text,tr.label)
        rows.append({'model':name,**scores(va.label,m.predict(va.text))})
        fitted[name]=m
    # Explicit tie-break: macro F1, misinformation recall, then model name.
    comparison=pd.DataFrame(rows).sort_values(['macro_f1','misinformation_recall','model'],ascending=[False,False,True])
    comparison.to_csv(out/'model_comparison.csv',index=False)
    winner=comparison.iloc[0]['model']
    dummy=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(tr),1)),tr.label)
    write_json(out/'majority_baseline.json',scores(va.label,dummy.predict(np.zeros((len(va),1)))))
    curve=[]
    for fraction in [.25,.5,.75,1.0]:
        if fraction==1: subset=tr
        else:
            try: _,subset=grouped_partition(tr,fraction,seed)
            except ValueError: continue
        m=clone(fitted[winner]).fit(subset.text,subset.label)
        curve.append({'requested_fraction':fraction,'training_rows':len(subset),'training_macro_f1':scores(subset.label,m.predict(subset.text))['macro_f1'],'validation_macro_f1':scores(va.label,m.predict(va.text))['macro_f1']})
    pd.DataFrame(curve).to_csv(out/'learning_curve.csv',index=False)
    # Frozen research artifact remains train-only, matching validation selection.
    joblib.dump(fitted[winner],out/'best_model.joblib')
    write_json(out/'selection.json',{'winner':winner,'seed':seed,'fit_partition':'train only; no refit after selection','selection_rule':'validation macro F1 descending, misinformation recall descending, model name ascending','train_sha256':sha(splits/'train.csv'),'validation_sha256':sha(splits/'validation.csv'),'model_sha256':sha(out/'best_model.joblib'),'python':platform.python_version(),'versions':{'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__,'joblib':joblib.__version__},'classifier_parameters':fitted[winner].named_steps['classifier'].get_params(),'status':'selected; test evaluation pending'})

def evaluate(splits, model_dir, output):
    splits,model_dir=Path(splits),Path(model_dir)
    selection=json.loads((model_dir/'selection.json').read_text(encoding='utf-8'))
    for part in ['train','validation']:
        if sha(splits/f'{part}.csv')!=selection[f'{part}_sha256']: raise ValueError('Split changed after selection.')
    if sha(model_dir/'best_model.joblib')!=selection['model_sha256']: raise ValueError('Selected model changed.')
    tr,va,te=[csv(splits/f'{n}.csv') for n in ['train','validation','test']]
    audit_splits([tr,va,te])
    out=fresh(output)
    model=joblib.load(model_dir/'best_model.joblib')
    pred=model.predict(te.text)
    write_json(out/'test_metrics.json',{'model':selection['winner'],**scores(te.label,pred)})
    (out/'classification_report.txt').write_text(classification_report(te.label,pred,labels=LABELS,zero_division=0),encoding='utf-8')
    pd.DataFrame(confusion_matrix(te.label,pred,labels=LABELS),index=['actual_'+c for c in LABELS],columns=['predicted_'+c for c in LABELS]).to_csv(out/'confusion_matrix.csv')
    te['predicted_label']=pred
    te['is_correct']=te.label==te.predicted_label
    te['error_type']=np.where(te.is_correct,'correct',np.where(te.label==LABELS[0],'false_negative','false_positive'))
    for col in ['review_category','review_notes','reviewer','review_date']: te[col]=''
    te.to_csv(out/'test_predictions.csv',index=False,encoding='utf-8-sig')
    te[~te.is_correct].to_csv(out/'error_analysis.csv',index=False,encoding='utf-8-sig')
    rng=np.random.default_rng(selection['seed'])
    groups=te.split_group_id.unique()
    positions={g:np.flatnonzero(te.split_group_id.to_numpy()==g) for g in groups}
    boot=[]
    for _ in range(500):
        idx=np.concatenate([positions[g] for g in rng.choice(groups,len(groups),replace=True)])
        if set(te.label.iloc[idx])==set(LABELS): boot.append(f1_score(te.label.iloc[idx],pred[idx],labels=LABELS,average='macro',zero_division=0))
    write_json(out/'uncertainty.json',{'method':'claim-group bootstrap percentile interval; conditional on fixed fitted model','resamples_requested':500,'resamples_with_both_classes':len(boot),'macro_f1_95_percent_interval':np.quantile(boot,[.025,.975]).tolist() if len(boot)>=100 else None,'note':'Does not quantify collection bias, label uncertainty, or training variability.'})
    subgroup=[]
    for column in ['language','source']:
        for value,f in te.groupby(column):
            subgroup.append({'dimension':column,'value':value,'n':len(f),'classes_present':f.label.nunique(),'accuracy':accuracy_score(f.label,f.predicted_label),'macro_f1_fixed_two_labels':f1_score(f.label,f.predicted_label,labels=LABELS,average='macro',zero_division=0),'interpretation':'descriptive only; small or single-class groups unstable'})
    pd.DataFrame(subgroup).to_csv(out/'subgroup_metrics.csv',index=False)
    write_json(out/'evaluation_manifest.json',{'test_sha256':sha(splits/'test.csv'),'model_sha256':sha(model_dir/'best_model.joblib'),'test_rows':len(te),'test_groups':len(groups),'status':'evaluated; do not tune against these test results'})

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--similarity',type=float,default=.92)
    p=sub.add_parser('split'); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('train'); p.add_argument('--splits',required=True); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('evaluate'); p.add_argument('--splits',required=True); p.add_argument('--model-dir',required=True); p.add_argument('--output',required=True)
    p=sub.add_parser('predict'); p.add_argument('--model',required=True); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--text'); g.add_argument('--input'); p.add_argument('--output')
    a=parser.parse_args()
    if a.command=='prepare': prepare(a.input,a.output,a.similarity)
    elif a.command=='split': split(a.input,a.output,a.seed)
    elif a.command=='train': train(a.splits,a.output,a.seed)
    elif a.command=='evaluate': evaluate(a.splits,a.model_dir,a.output)
    else:
        m=joblib.load(a.model)
        if a.text is not None:
            if len(clean(a.text))<=5: raise ValueError('Text is empty or too short after cleaning.')
            print(json.dumps({'predicted_label':m.predict([a.text])[0],'interpretation':'Research model prediction; requires evidence-based human verification.'}))
        else:
            if not a.output: raise ValueError('Batch prediction requires --output.')
            df=csv(a.input)
            if 'text' not in df: raise ValueError('Input must contain text.')
            if Path(a.output).exists(): raise ValueError('Prediction output already exists.')
            valid=df.text.map(clean).str.len()>5
            df['predicted_label']=''
            if valid.any(): df.loc[valid,'predicted_label']=m.predict(df.loc[valid,'text'])
            df['status']=np.where(valid,'human_verification_required','invalid_short_text')
            df.to_csv(a.output,index=False,encoding='utf-8-sig')

if __name__=='__main__':
    # Stable import path for portable joblib artifacts.
    from model import main as imported_main
    try: imported_main()
    except (ValueError, FileNotFoundError, KeyError) as e:
        sys.exit(f'ERROR: {e}')
