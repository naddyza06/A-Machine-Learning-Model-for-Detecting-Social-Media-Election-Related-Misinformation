"""Fine-tune AfroXLMR (the transformer candidate) on the SAME splits as model.py.

Designed for Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).
It uses exactly the train/validation/test files that model.py created, so the
transformer and the four classical models are compared on identical records.

Two separate commands, mirroring model.py:
  train     fits on train.csv, picks the best epoch on validation.csv (macro F1),
            saves that checkpoint. Never reads test.csv.
  evaluate  scores the saved checkpoint ONCE on test.csv and writes the same
            output files as model.py evaluate.

Usage (Colab cell, after uploading the pack folder and the run's splits):
  !python train_afroxlmr.py train --splits runs/research_001/splits --output runs/research_001/afroxlmr
  !python train_afroxlmr.py evaluate --splits runs/research_001/splits --model-dir runs/research_001/afroxlmr --output runs/research_001/afroxlmr_evaluation

Model: Davlan/afro-xlmr-base (Alabi et al., 2022, COLING), an XLM-R model
adapted to 17 African languages including isiZulu.
"""
import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import model  # reuse LABELS, csv(), fresh(), sha(), scores(), audit_splits(), write_json()

LABEL2ID = {l: i for i, l in enumerate(model.LABELS)}


def light_clean(text):
    """Same URL/handle/hashtag handling as model.clean, but KEEPS capitalisation:
    AfroXLMR's tokenizer is case-sensitive and was pre-trained on cased text."""
    text = unicodedata.normalize('NFKC', str(text))
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text).replace('#', '')
    return re.sub(r'\s+', ' ', text).strip()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batches(tok, texts, labels, max_len, batch_size, shuffle, seed):
    enc = tok([light_clean(t) for t in texts], truncation=True, max_length=max_len)
    items = [{'input_ids': enc['input_ids'][i], 'attention_mask': enc['attention_mask'][i],
              **({'labels': LABEL2ID[labels[i]]} if labels is not None else {})} for i in range(len(texts))]

    def collate(rows):
        width = max(len(r['input_ids']) for r in rows)
        pad = tok.pad_token_id
        out = {'input_ids': torch.tensor([r['input_ids'] + [pad] * (width - len(r['input_ids'])) for r in rows]),
               'attention_mask': torch.tensor([r['attention_mask'] + [0] * (width - len(r['attention_mask'])) for r in rows])}
        if 'labels' in rows[0]:
            out['labels'] = torch.tensor([r['labels'] for r in rows])
        return out
    g = torch.Generator().manual_seed(seed)
    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


@torch.no_grad()
def predict(net, loader, device):
    net.eval()
    preds = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != 'labels'}
        preds += net(**b).logits.argmax(-1).tolist()
    return [model.LABELS[i] for i in preds]


def train(splits, output, model_name, epochs, lr, batch_size, max_len, seed, patience):
    splits = Path(splits)
    tr, va = model.csv(splits / 'train.csv'), model.csv(splits / 'validation.csv')
    model.audit_splits([tr, va])
    out = model.fresh(output)
    set_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print('WARNING: no GPU found. This will be very slow. In Colab: Runtime > Change runtime type > GPU.', flush=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    net = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=dict(enumerate(model.LABELS)), label2id=LABEL2ID).to(device)

    lengths = [len(x) for x in tok([light_clean(t) for t in tr.text])['input_ids']]
    truncated = float(np.mean([n > max_len for n in lengths]))
    print(f'Token lengths: median {int(np.median(lengths))}, 95th pct {int(np.percentile(lengths, 95))}; '
          f'{truncated:.1%} of training texts exceed max_length={max_len}', flush=True)

    train_dl = batches(tok, tr.text.tolist(), tr.label.tolist(), max_len, batch_size, True, seed)
    val_dl = batches(tok, va.text.tolist(), None, max_len, batch_size * 2, False, seed)
    # Class weights = inverse frequency, the transformer equivalent of class_weight='balanced'.
    counts = tr.label.value_counts()
    weights = torch.tensor([len(tr) / (2 * counts[l]) for l in model.LABELS], dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(train_dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    history, best, best_state, since_best = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        t0, total = time.time(), 0.0
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop('labels')
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(net(**b).logits.float(), labels)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        val = model.scores(va.label, predict(net, val_dl, device))
        history.append({'epoch': epoch, 'train_loss': total / len(train_dl), 'seconds': round(time.time() - t0, 1), **val})
        print(f'Epoch {epoch}: loss {total / len(train_dl):.4f}, validation macro F1 {val["macro_f1"]:.4f}', flush=True)
        if val['macro_f1'] > best:
            best, since_best = val['macro_f1'], 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_epoch = epoch
        else:
            since_best += 1
            if since_best >= patience:
                print(f'Early stop: no validation improvement for {patience} epochs.', flush=True)
                break
    net.load_state_dict(best_state)
    ckpt = out / 'checkpoint'
    net.save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)
    model.write_json(out / 'selection.json', {
        'winner': 'afroxlmr', 'base_model': model_name, 'best_epoch': best_epoch, 'validation_macro_f1': best,
        'validation_scores': next(h for h in history if h['epoch'] == best_epoch),
        'hyperparameters': {'epochs_max': epochs, 'learning_rate': lr, 'batch_size': batch_size, 'max_length': max_len,
                            'weight_decay': 0.01, 'warmup_ratio': 0.1, 'patience': patience, 'seed': seed,
                            'class_weights': dict(zip(model.LABELS, weights.tolist())), 'mixed_precision': use_amp},
        'token_length': {'median': int(np.median(lengths)), 'p95': int(np.percentile(lengths, 95)), 'share_truncated': truncated},
        'fit_partition': 'train only; epoch chosen on validation macro F1',
        'train_sha256': model.sha(splits / 'train.csv'), 'validation_sha256': model.sha(splits / 'validation.csv'),
        'device': device, 'torch': torch.__version__, 'transformers': __import__('transformers').__version__,
        'seed': seed, 'status': 'selected; test evaluation pending'})
    print(f'Saved best epoch {best_epoch} (validation macro F1 {best:.4f}) to {ckpt}')


def evaluate(splits, model_dir, output, batch_size, max_len):
    splits, model_dir = Path(splits), Path(model_dir)
    sel = json.loads((model_dir / 'selection.json').read_text(encoding='utf-8'))
    for part in ['train', 'validation']:
        if model.sha(splits / f'{part}.csv') != sel[f'{part}_sha256']:
            raise ValueError('Split changed after the transformer was trained.')
    tr, va, te = [model.csv(splits / f'{n}.csv') for n in ['train', 'validation', 'test']]
    model.audit_splits([tr, va, te])
    out = model.fresh(output)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(model_dir / 'checkpoint')
    net = AutoModelForSequenceClassification.from_pretrained(model_dir / 'checkpoint').to(device)
    pred = np.array(predict(net, batches(tok, te.text.tolist(), None, max_len, batch_size, False, 0), device))
    model.write_json(out / 'test_metrics.json', {'model': 'afroxlmr', **model.scores(te.label, pred)})
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    (out / 'classification_report.txt').write_text(classification_report(te.label, pred, labels=model.LABELS, zero_division=0), encoding='utf-8')
    pd.DataFrame(confusion_matrix(te.label, pred, labels=model.LABELS), index=['actual_' + c for c in model.LABELS],
                 columns=['predicted_' + c for c in model.LABELS]).to_csv(out / 'confusion_matrix.csv')
    te['predicted_label'] = pred
    te['is_correct'] = te.label == te.predicted_label
    te['error_type'] = np.where(te.is_correct, 'correct', np.where(te.label == model.LABELS[0], 'false_negative', 'false_positive'))
    for col in ['review_category', 'review_notes', 'reviewer', 'review_date']:
        te[col] = ''
    te.to_csv(out / 'test_predictions.csv', index=False, encoding='utf-8-sig')
    te[~te.is_correct].to_csv(out / 'error_analysis.csv', index=False, encoding='utf-8-sig')
    rng = np.random.default_rng(sel['seed'])
    groups = te.split_group_id.unique()
    pos = {g: np.flatnonzero(te.split_group_id.to_numpy() == g) for g in groups}
    boot = []
    for _ in range(500):
        idx = np.concatenate([pos[g] for g in rng.choice(groups, len(groups), replace=True)])
        if set(te.label.iloc[idx]) == set(model.LABELS):
            boot.append(f1_score(te.label.iloc[idx], pred[idx], labels=model.LABELS, average='macro', zero_division=0))
    model.write_json(out / 'uncertainty.json', {'method': 'claim-group bootstrap percentile interval; conditional on fixed fitted model',
                                                'resamples_requested': 500, 'resamples_with_both_classes': len(boot),
                                                'macro_f1_95_percent_interval': np.quantile(boot, [.025, .975]).tolist() if len(boot) >= 100 else None})
    model.write_json(out / 'evaluation_manifest.json', {'test_sha256': model.sha(splits / 'test.csv'), 'test_rows': len(te),
                                                        'status': 'evaluated; do not tune against these test results'})
    print(json.dumps(model.scores(te.label, pred), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--splits', required=True)
    t.add_argument('--output', required=True)
    t.add_argument('--model-name', default='Davlan/afro-xlmr-base')
    t.add_argument('--epochs', type=int, default=6)
    t.add_argument('--lr', type=float, default=2e-5)
    t.add_argument('--batch-size', type=int, default=16)
    t.add_argument('--max-length', type=int, default=128)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--patience', type=int, default=2)
    e = sub.add_parser('evaluate')
    e.add_argument('--splits', required=True)
    e.add_argument('--model-dir', required=True)
    e.add_argument('--output', required=True)
    e.add_argument('--batch-size', type=int, default=32)
    e.add_argument('--max-length', type=int, default=128)
    a = p.parse_args()
    try:
        if a.command == 'train':
            train(a.splits, a.output, a.model_name, a.epochs, a.lr, a.batch_size, a.max_length, a.seed, a.patience)
        else:
            evaluate(a.splits, a.model_dir, a.output, a.batch_size, a.max_length)
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f'ERROR: {err}')


if __name__ == '__main__':
    main()
