"""Measure BM25 top-20 -> custom cross-encoder reranker on validation ONLY.

The default query selection and BM25 scores match evaluate_retrieval_v2.py.
Tests a pure neural rerank plus several candidate-level rank blends with BM25.
Do not report the blend chosen on validation as an unbiased test score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src.model.reranker_v4 import JointBiGRUReranker, pair_ids, pad_pairs  # noqa: E402


def merge_rankings(bm25_scores: np.ndarray, candidates: list[np.ndarray],
                   neural_logits: list[np.ndarray], alpha: float) -> np.ndarray:
    """Rank-mix inside the BM25 pool. 0=BM25 ranking, 1=neural reranking."""
    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be in [0,1]')
    if len(candidates) != len(neural_logits) or len(candidates) != len(bm25_scores):
        raise ValueError('Mismatched query dimensions')
    result = np.full(bm25_scores.shape, -1e9, dtype=np.float32)
    for qi, (ids, logits) in enumerate(zip(candidates, neural_logits)):
        ids = np.asarray(ids, dtype=np.int64)
        logits = np.asarray(logits, dtype=np.float32)
        if len(ids) != len(logits) or not len(ids):
            raise ValueError('Invalid pool/logits')
        # ids are already ordered by BM25, with stable tie-breaking.
        bm25_rank = np.arange(len(ids), dtype=np.float32)
        sorted_neural = np.argsort(-logits, kind='stable')
        neural_rank = np.empty(len(ids), dtype=np.float32)
        neural_rank[sorted_neural] = np.arange(len(ids), dtype=np.float32)
        combined = -(1.0 - alpha) * bm25_rank - alpha * neural_rank
        result[qi, ids] = combined
    return result


def tokenize_texts(tokenizer: Tokenizer, texts: list[str]):
    mapping = {}
    for start in range(0, len(texts), 1024):
        chunk = texts[start:start+1024]
        batch = tokenizer.encode_batch(chunk, add_special_tokens=False)
        for text, tok in zip(chunk, batch):
            if not tok.ids:
                raise ValueError('Tokenizer produced empty tokens')
            mapping[text] = tok.ids
    return mapping


def reranker_scores(model, queries, passages, pools, tok_map, sep_id, pad_id,
                    max_query, max_pair, batch_size):
    per_query_logits = [[0.0] * len(ids) for ids in pools]
    indices = [(qi, rank, passages[int(doc_id)])
               for qi, ids in enumerate(pools) for rank, doc_id in enumerate(ids)]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            segment = indices[start:start+batch_size]
            pairs = [pair_ids(tok_map[queries[qi]], tok_map[passage], sep_id,
                              max_query, max_pair) for qi, _, passage in segment]
            scores = model(*pad_pairs(pairs, pad_id)).tolist()
            for (qi, rank, _), value in zip(segment, scores):
                per_query_logits[qi][rank] = float(value)
            if (start // batch_size + 1) % 30 == 0 or start + batch_size >= len(indices):
                print(f'  Scored {min(start+batch_size, len(indices))}/{len(indices)} pairs', flush=True)
    return [np.array(s, dtype=np.float32) for s in per_query_logits]


def main():
    from tokenizers import Tokenizer
    from evaluate_retrieval_v2 import bm25_matrix, compute_metrics, load_rows
    parser = argparse.ArgumentParser(description='BM25 + custom V4 reranker validation')
    parser.add_argument('--max-queries', type=int, default=300, help='0 uses all validation queries')
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.max_queries < 0 or args.batch_size < 1 or args.top_k < 5:
        parser.error('Check --max-queries, --batch-size, --top-k (at least 5)')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = load_rows(ROOT / 'data/processed/v2/validation.jsonl')
    by_q: dict[str, set[str]] = defaultdict(set)
    all_passages: set[str] = set()
    for row in rows:
        by_q[row['query']].add(row['positive'])
        all_passages.update((row['positive'], row['negative']))
    passages = sorted(all_passages)
    queries = sorted(by_q)
    if args.max_queries and len(queries) > args.max_queries:
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    id_by_passage = {p: i for i, p in enumerate(passages)}
    relevance = [{id_by_passage[p] for p in by_q[q]} for q in queries]
    print(f'VALIDATION ONLY | Queries={len(queries)} | Passages={len(passages)} | BM25 pool={args.top_k}')
    print('Computing BM25...')
    bm25 = bm25_matrix(queries, passages)
    pools = [np.argsort(-scores, kind='stable')[:args.top_k] for scores in bm25]
    bm25_metrics = compute_metrics(bm25, relevance)
    print('BM25: ' + ' | '.join(f'{k}={v:.4f}' for k,v in bm25_metrics.items()))
    oracle = sum(min(5, len(set(int(x) for x in pool) & gold)) / len(gold)
                 for pool, gold in zip(pools, relevance)) / len(relevance)
    print(f'Oracle Recall@5 from BM25 top-{args.top_k}: {oracle:.4f} (NOT a real model score)')

    tokenizer_path = ROOT / 'models/v2/tokenizer.json'
    checkpoint_path = ROOT / 'checkpoints/v4_reranker/best.pt'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['tokenizer_sha256'] != hashlib.sha256(tokenizer_path.read_bytes()).hexdigest():
        raise ValueError('Tokenizer hash mismatch')
    sep_id, pad_id = checkpoint['sep_id'], checkpoint['model_args']['pad_id']
    if (sep_id != tokenizer.token_to_id('[UNK]') or
            pad_id != tokenizer.token_to_id('[PAD]') or
            checkpoint['model_args']['vocab_size'] != tokenizer.get_vocab_size()):
        raise ValueError('Tokenizer special IDs/vocabulary mismatch')
    model = JointBiGRUReranker(**checkpoint['model_args'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    required_passages = sorted({passages[int(i)] for ids in pools for i in ids})
    texts = list(queries) + required_passages
    print(f'Tokenizing {len(texts)} query/passage texts...')
    tokens = tokenize_texts(tokenizer, texts)
    print('Scoring BM25 candidate pairs with the neural reranker...')
    logits = reranker_scores(model, queries, passages, pools, tokens, sep_id, pad_id,
                             checkpoint['max_query'], checkpoint['max_pair'], args.batch_size)
    scores = {}
    for alpha in (0.0, 0.1, 0.25, 0.5, 1.0):
        blended = merge_rankings(bm25, pools, logits, alpha)
        metrics = compute_metrics(blended, relevance)
        name = f'BM25_plus_reranker_rank_alpha_{alpha:g}'
        scores[name] = metrics
        print(f'{name}: ' + ' | '.join(f'{k}={v:.4f}' for k,v in metrics.items()))
    # Sanity check: with alpha 0, exact original BM25 top 5 must be recovered.
    if any(abs(scores['BM25_plus_reranker_rank_alpha_0'][key] - bm25_metrics[key]) > 1e-6
           for key in bm25_metrics):
        raise AssertionError('Rank-mix at alpha=0 does not reproduce BM25 baseline')
    output = ROOT / 'reports/v4/reranker_validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {'split': 'validation', 'queries': len(queries), 'candidate_passages': len(passages),
               'bm25_pool_size': args.top_k, 'checkpoint': str(checkpoint_path.relative_to(ROOT)),
               'baseline': bm25_metrics, 'oracle_recall_at_5': round(oracle, 4),
               'candidate_rank_mixtures': scores,
               'caution': 'Validation exploratory blends; do not choose and report an alpha on this set as an unbiased test result. Annotated relevance is incomplete.'}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {output.relative_to(ROOT)}')
    print('Held-out test.jsonl was NOT read.')


if __name__ == '__main__':
    main()
