"""Validation-only feasibility check for a BM25 -> neural reranker.

Place in scripts/check_bm25_reranker_v4.py and run from the project root:
    python scripts/check_bm25_reranker_v4.py
    python scripts/check_bm25_reranker_v4.py --max-queries 0

Uses the SAME BM25 implementation and deterministic 300-query sample as
scripts/evaluate_retrieval_v2.py. Does not open the held-out test split.
Does not train, save, overwrite, or load a neural checkpoint.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_retrieval_v2 import bm25_matrix, compute_metrics, load_rows  # noqa: E402


def candidate_metrics(ranks: list[np.ndarray], relevant: list[set[int]], k: int) -> dict[str, float]:
    """BM25 recall/Hit and the *annotated-label* Recall@5 reranking ceiling.

    The oracle is NOT achievable by an actual model without knowing labels.
    It reports only whether known positives occur within the top-K pool.
    """
    if k < 1:
        raise ValueError('k must be >= 1')
    if len(ranks) != len(relevant) or not ranks:
        raise ValueError('Invalid rankings or relevance list')
    total_recall_k = 0.0
    total_hit_k = 0.0
    total_oracle_recall_5 = 0.0
    queries_with_more_than_one_positive = 0
    for rank, gold in zip(ranks, relevant):
        if not gold:
            raise ValueError('Query has no positive label')
        chosen = set(int(p) for p in rank[:k])
        n_found = len(gold & chosen)
        total_recall_k += n_found / len(gold)
        total_hit_k += float(n_found > 0)
        # A perfect reranker could place up to five known positives first,
        # but cannot recover positives excluded from its top-K candidate pool.
        total_oracle_recall_5 += min(5, n_found) / len(gold)
        queries_with_more_than_one_positive += int(len(gold) > 1)
    n = len(ranks)
    return {
        f'BM25_Recall@{k}': round(total_recall_k / n, 4),
        f'BM25_Hit@{k}': round(total_hit_k / n, 4),
        f'Oracle_reranked_Recall@5_from_top_{k}': round(total_oracle_recall_5 / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Validation-only candidate recall check for neural reranking')
    parser.add_argument('--max-queries', type=int, default=300, help='0 evaluates all validation questions')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--top-k', type=int, nargs='+', default=[5, 10, 20, 50, 100])
    args = parser.parse_args()
    if args.max_queries < 0 or not args.top_k or any(k < 1 for k in args.top_k):
        parser.error('max-queries must be >=0 and all top-k values must be >=1')

    rows = load_rows(ROOT / 'data' / 'processed' / 'v2' / 'validation.jsonl')
    gold_by_query: dict[str, set[str]] = defaultdict(set)
    candidate_passages: set[str] = set()
    for row in rows:
        gold_by_query[row['query']].add(row['positive'])
        candidate_passages.add(row['positive'])
        candidate_passages.add(row['negative'])
    passages = sorted(candidate_passages)
    passage_to_id = {passage: i for i, passage in enumerate(passages)}
    queries = sorted(gold_by_query)
    if args.max_queries and len(queries) > args.max_queries:
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    relevant = [{passage_to_id[p] for p in gold_by_query[q]} for q in queries]
    print(f'VALIDATION ONLY | Queries: {len(queries)} | Candidate passages: {len(passages)}')
    print('Building BM25 scores with the existing V2 evaluator...')
    scores = bm25_matrix(queries, passages)
    # Same stable ordering as compute_metrics in the V2 evaluation script.
    ranked = [np.argsort(-row, kind='stable') for row in scores]

    baseline = compute_metrics(scores, relevant)
    print('BM25 baseline (should match your existing evaluation on 300 queries):')
    print('  ' + ' | '.join(f'{key}={val:.4f}' for key, val in baseline.items()))
    print('\nCandidate pool feasibility for a future neural reranker:')
    results = {}
    for k in sorted(set(args.top_k)):
        metrics = candidate_metrics(ranked, relevant, k)
        results[str(k)] = metrics
        print(f'  BM25 top-{k:3d}: Recall@{k}={metrics[f"BM25_Recall@{k}"]:.4f} | '
              f'Hit@{k}={metrics[f"BM25_Hit@{k}"]:.4f} | '
              f'Best possible reranked Recall@5={metrics[f"Oracle_reranked_Recall@5_from_top_{k}"]:.4f}')

    output = ROOT / 'reports' / 'v4' / 'bm25_reranker_feasibility_validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'split': 'validation', 'seed': args.seed, 'queries': len(queries),
        'candidate_passages': len(passages), 'baseline': baseline,
        'pool_results': results,
        'caveats': [
            'Oracle scores are unattainable upper bounds based on known positive labels, not actual model results.',
            'mMARCO annotations are incomplete: an unlabelled passage may be relevant.',
            'The candidate corpus is the V2 validation passage collection, not a full deployment corpus.',
            'No held-out test examples or pretrained models were used.',
        ],
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {output.relative_to(ROOT)}')
    print('V2 test.jsonl was NOT opened. No model weights were modified.')


if __name__ == '__main__':
    main()
