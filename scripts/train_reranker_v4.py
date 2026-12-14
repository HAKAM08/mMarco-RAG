"""Train a custom joint BiGRU reranker using ONLY mMARCO V2 train/validation.

Start from the trained-from-scratch V3-control encoder. No pretrained model
weights or held-out test data. The only training negatives in this V4 baseline
are the dataset's explicitly annotated negative passages, not mined unjudged ones.

python scripts/train_reranker_v4.py --smoke-test --epochs 1
python scripts/train_reranker_v4.py --epochs 2 --batch-size 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.reranker_v4 import JointBiGRUReranker, pair_ids, pad_pairs  # noqa: E402


TOKENIZER_PATH = ROOT / 'models/v2/tokenizer.json'
TRAIN_PATH = ROOT / 'data/processed/v2/train.jsonl'
VALID_PATH = ROOT / 'data/processed/v2/validation.jsonl'
SOURCE_CKPT = ROOT / 'checkpoints/v3/control_best.pt'


def read_triplets(path: Path, max_rows: int = 0):
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ('query', 'positive', 'negative'):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f'Bad {field!r} in {path}')
            rows.append(row)
            if max_rows and len(rows) >= max_rows:
                break
    if not rows:
        raise ValueError(f'No examples in {path}')
    return rows


def tokenize_texts(tokenizer: Tokenizer, rows: list[dict]) -> dict[str, list[int]]:
    texts = list(dict.fromkeys(row[field] for row in rows for field in ('query', 'positive', 'negative')))
    result = {}
    for start in range(0, len(texts), 1024):
        batch = texts[start:start+1024]
        encoded = tokenizer.encode_batch(batch, add_special_tokens=False)
        for text, item in zip(batch, encoded):
            if not item.ids:
                raise ValueError('Tokenizer produced empty IDs')
            result[text] = item.ids
    return result


def batch_collate(batch, token_map, sep_id: int, pad_id: int, max_query: int, max_pair: int):
    positives = [pair_ids(token_map[r['query']], token_map[r['positive']], sep_id, max_query, max_pair)
                 for r in batch]
    negatives = [pair_ids(token_map[r['query']], token_map[r['negative']], sep_id, max_query, max_pair)
                 for r in batch]
    return pad_pairs(positives, pad_id), pad_pairs(negatives, pad_id)


def epoch(model, loader, optimizer):
    training = optimizer is not None
    model.train(training)
    total_loss = total_good = total = 0
    for pos, neg in loader:
        with torch.set_grad_enabled(training):
            pos_scores = model(*pos)
            neg_scores = model(*neg)
            loss = F.softplus(neg_scores - pos_scores).mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        n = len(pos_scores)
        total_loss += float(loss.item()) * n
        total_good += int((pos_scores > neg_scores).sum().item())
        total += n
    return total_loss / total, total_good / total


def main():
    parser = argparse.ArgumentParser(description='Custom CPU reranker V4')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=0.0002)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--max-query', type=int, default=48)
    parser.add_argument('--max-pair', type=int, default=192)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.patience < 1:
        parser.error('Invalid training hyperparameters')
    if args.max_query < 1 or args.max_pair < 3:
        parser.error('Invalid token length configuration')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    pad_id = tokenizer.token_to_id('[PAD]')
    sep_id = tokenizer.token_to_id('[UNK]')  # Unused in byte-level BPE; separator only in this V4 model.
    if pad_id is None or sep_id is None:
        raise ValueError('Tokenizer missing required special IDs')
    source = torch.load(SOURCE_CKPT, map_location='cpu', weights_only=True)
    digest = hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest()
    if source.get('tokenizer_sha256') != digest:
        raise ValueError('The tokenizer does not match the V3 source checkpoint')
    model_args = source['model_args']
    if model_args['vocab_size'] != tokenizer.get_vocab_size() or model_args['pad_id'] != pad_id:
        raise ValueError('Vocab/padding config mismatch')
    model = JointBiGRUReranker(vocab_size=model_args['vocab_size'], pad_id=pad_id,
                               embedding_dim=model_args['embedding_dim'], hidden_dim=model_args['hidden_dim'],
                               dropout=model_args['dropout'])
    copied = model.init_from_encoder_state(source['state_dict'])
    limit_train = 64 if args.smoke_test else 0
    limit_val = 32 if args.smoke_test else 0
    train_rows = read_triplets(TRAIN_PATH, limit_train)
    val_rows = read_triplets(VALID_PATH, limit_val)
    print(f'Device: CPU | Train: {len(train_rows)} | Validation: {len(val_rows)}')
    print(f'Initialization: {SOURCE_CKPT.relative_to(ROOT)} (custom-trained from scratch) | copied tensors: {copied}')
    print('Labels: explicit positives/negatives only; unjudged mined candidates NOT used')
    print('Building token ID caches...')
    train_tokens = tokenize_texts(tokenizer, train_rows)
    val_tokens = tokenize_texts(tokenizer, val_rows)
    def make_loader(rows, token_map, shuffle):
        return DataLoader(rows, batch_size=args.batch_size, shuffle=shuffle, num_workers=0,
                          collate_fn=lambda batch: batch_collate(batch, token_map, sep_id, pad_id,
                                                                  args.max_query, args.max_pair))
    train_loader = make_loader(train_rows, train_tokens, True)
    val_loader = make_loader(val_rows, val_tokens, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    output = ROOT / 'checkpoints/v4_reranker' / ('smoke.pt' if args.smoke_test else 'best.pt')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit(f'Refusing to overwrite existing experiment: {output}')
    best = float('inf')
    misses = 0
    for ep in range(1, args.epochs+1):
        train_loss, train_accuracy = epoch(model, train_loader, optimizer)
        val_loss, val_accuracy = epoch(model, val_loader, None)
        print(f'Epoch {ep}/{args.epochs} | train_loss={train_loss:.4f} | train_pairwise={train_accuracy:.3f} | '
              f'val_loss={val_loss:.4f} | val_pairwise={val_accuracy:.3f}', flush=True)
        if val_loss < best - 1e-4:
            best, misses = val_loss, 0
            cfg = {'vocab_size': model_args['vocab_size'], 'pad_id': pad_id,
                   'embedding_dim': model_args['embedding_dim'], 'hidden_dim': model_args['hidden_dim'],
                   'dropout': model_args['dropout']}
            torch.save({'state_dict': model.state_dict(), 'model_args': cfg,
                        'best_epoch': ep, 'best_validation_loss': best,
                        'tokenizer_sha256': digest, 'max_query': args.max_query,
                        'max_pair': args.max_pair, 'sep_id': sep_id,
                        'source_checkpoint': str(SOURCE_CKPT.relative_to(ROOT)),
                        'training_labels': 'annotated triplets only', 'seed': args.seed}, output)
            print(f'  Saved: {output.relative_to(ROOT)}', flush=True)
        else:
            misses += 1
            if misses >= args.patience:
                print('Early stopping')
                break
    print('Held-out test.jsonl was NOT opened. Run evaluate_reranker_v4.py on validation next.')


if __name__ == '__main__':
    main()
