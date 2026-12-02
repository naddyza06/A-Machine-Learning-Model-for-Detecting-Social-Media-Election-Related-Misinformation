"""Synthetic software checks only; no research performance claims."""
import json
import random
import string
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import model
import pandas as pd
import joblib

class WorkflowTests(unittest.TestCase):
    def fixture(self, path):
        rng=random.Random(21)
        rows=[]
        for i in range(120):
            tokens=[''.join(rng.choices(string.ascii_lowercase,k=9)) for _ in range(18)]
            label=model.LABELS[i%2]
            rows.append(dict(record_id=f'SYNTHETIC_{i}',text=' '.join(tokens)+(' signalalpha' if i%2==0 else 'signalbeta'),label=label,language='isiZulu',source='synthetic_test_fixture',verification_source_url='https://example.invalid/synthetic',label_rationale='Artificial software fixture; not isiZulu research data',claim_group_id=f'C{i//2}'))
        pd.DataFrame(rows).to_csv(path,index=False)

    def test_end_to_end_and_guardrails(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); raw=root/'raw.csv'; self.fixture(raw)
            good=model.prepare(raw,root/'prepared')
            self.assertEqual(len(good),120)
            model.split(root/'prepared/modelling_ready.csv',root/'splits')
            model.train(root/'splits',root/'models')
            self.assertFalse((root/'evaluation').exists())
            model.evaluate(root/'splits',root/'models',root/'evaluation')
            self.assertTrue((root/'evaluation/test_metrics.json').exists())
            m=joblib.load(root/'models/best_model.joblib')
            self.assertEqual(m.predict(['@somebody #Example https://example.org hello text'])[0],m.predict(['example hello text'])[0])
            cli=subprocess.run([sys.executable,str(Path(model.__file__)),'predict','--model',str(root/'models/best_model.joblib'),'--text','A synthetic post for prediction'],capture_output=True,text=True)
            self.assertEqual(cli.returncode,0,cli.stderr)
            self.assertIn(json.loads(cli.stdout)['predicted_label'],model.LABELS)
            with self.assertRaises(ValueError): model.evaluate(root/'splits',root/'models',root/'evaluation')
            train=model.csv(root/'splits/train.csv')
            with self.assertRaises(ValueError): model.audit_splits([train,train])
            # Hash verification prevents switching training partitions after selection.
            with (root/'splits/train.csv').open('a') as f: f.write('\n')
            with self.assertRaises(ValueError): model.evaluate(root/'splits',root/'models',root/'other_evaluation')

    def test_exclusions_and_conflicts(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); raw=root/'raw.csv'; self.fixture(raw)
            df=model.csv(raw)
            extra=df.iloc[[0,1,2,3]].copy()
            extra.record_id=['extra_a','extra_b','extra_c','extra_d']
            extra.loc[extra.index[0],'label']=model.LABELS[1]
            extra.loc[extra.index[1],'text']='https://example.org'
            extra.loc[extra.index[2],'label']='ambiguous'
            pd.concat([df,extra]).to_csv(raw,index=False)
            good=model.prepare(raw,root/'prepared')
            excluded=model.csv(root/'prepared/excluded_records.csv')
            self.assertEqual(len(good),119)
            self.assertEqual(len(excluded),5)
            self.assertEqual(excluded.exclusion_reason.str.contains('conflicting_duplicate_labels').sum(),2)

    def test_near_duplicates_stay_together(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); raw=root/'raw.csv'; self.fixture(raw)
            df=model.csv(raw); extra=df.iloc[[0]].copy()
            extra.record_id='near_copy'; extra.claim_group_id='different_claim'; extra.text=extra.text+' added'
            pd.concat([df,extra]).to_csv(raw,index=False)
            good=model.prepare(raw,root/'prepared')
            self.assertEqual(good.loc[good.record_id=='SYNTHETIC_0','split_group_id'].iloc[0],good.loc[good.record_id=='near_copy','split_group_id'].iloc[0])

if __name__=='__main__': unittest.main(verbosity=2)
