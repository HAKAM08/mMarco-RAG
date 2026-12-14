"""Measure whether scratch-trained BiGRU V2 adds anything to BM25 retrieval.

Use only the V2 validation split. Does NOT access the held-out test set.
Run in the project root:
    python scripts/analyze_complementarity_v2.py
    python scripts/analyze_complementarity_v2.py --max-queries 0

Requires scripts/evaluate_retrieval_v2.py and the saved V2 checkpoint/tokenizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from evaluate_retrieval_v2 import (  # existing V2 benchmark: same ranking code
    ROOT, BiGRUEncoderV2, bm25_matrix, compute_metrics,
    encode_batch_texts, load_rows,
)


def ranks_for_each_query(scores: np.ndarray) -> np.ndarray:
    """Return 1-based document ranks, preserving stable tie ordering."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order, dtype=np.int32)
    ranks[np.arange(scores.shape[0])[:, None], order] = np.arange(1, scores.shape[1] + 1)
    return ranks


def reciprocal_rank_fusion(
    lexical_scores: np.ndarray, neural_scores: np.ndarray,
    lexical_weight: float = 0.85, k: int = 60,
) -> np.ndarray:
    """Weighted reciprocal rank fusion; rank-scale invariant."""
    if lexical_scores.shape != neural_scores.shape:
        raise ValueError("BM25 and neural score matrices have different shapes")
    if not 0 <= lexical_weight <= 1 or k < 1:
        raise ValueError("Use weight in [0,1] and k >= 1")
    bm_rank = ranks_for_each_query(lexical_scores)
    nn_rank = ranks_for_each_query(neural_scores)
    return (lexical_weight / (k + bm_rank) +
            (1 - lexical_weight) / (k + nn_rank)).astype(np.float32)


def top_k_hit(scores: np.ndarray, relevant: list[set[int]], k: int = 5) -> list[bool]:
    return [bool(gold.intersection(np.argsort(-row, kind="stable")[:k]))
            for row, gold in zip(scores, relevant)]


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 complementarity and hybrid retrieval diagnostic")
    parser.add_argument("--max-queries", type=int, default=300, help="0 means all validation questions")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bm25-weight", type=float, default=0.85)
    parser.add_argument("--rrf-k", type=int, default=60)
    args = parser.parse_args()
    if args.max_queries < 0 or args.batch_size < 1:
        parser.error("--max-queries >= 0 and --batch-size >= 1 required")
    if not 0 <= args.bm25_weight <= 1 or args.rrf_k < 1:
        parser.error("--bm25-weight in [0,1], --rrf-k >= 1 required")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = load_rows(ROOT / "data/processed/v2/validation.jsonl")
    tokenizer_path = ROOT / "models/v2/tokenizer.json"
    checkpoint = torch.load(ROOT / "checkpoints/v2/best_encoder.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("tokenizer_sha256") != hashlib.sha256(tokenizer_path.read_bytes()).hexdigest():
        raise RuntimeError("Checkpoint/tokenizer mismatch; don't run with incompatible files")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = BiGRUEncoderV2(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    pad_id = tokenizer.token_to_id("[PAD]")
    unk_id = tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise RuntimeError("Missing special tokens")

    relevant_texts = defaultdict(set)
    candidate_texts = set()
    for row in rows:
        relevant_texts[row["query"]].add(row["positive"])
        candidate_texts.update((row["positive"], row["negative"]))
    queries = sorted(relevant_texts)
    passages = sorted(candidate_texts)
    if args.max_queries and len(queries) > args.max_queries:
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    id_by_passage = {p: i for i, p in enumerate(passages)}
    gold = [{id_by_passage[p] for p in relevant_texts[q]} for q in queries]
    print(f"Validation only | Questions={len(queries)} | Passages={len(passages)}")

    print("Encoding questions and passages with V2...")
    q_vecs = encode_batch_texts(queries, tokenizer, model, pad_id, unk_id, checkpoint["max_length"], args.batch_size)
    p_vecs = encode_batch_texts(passages, tokenizer, model, pad_id, unk_id, checkpoint["max_length"], args.batch_size)
    neural_scores = (q_vecs @ p_vecs.T).numpy()
    del q_vecs, p_vecs
    print("Computing BM25...")
    bm25_scores = bm25_matrix(queries, passages)
    hybrid_scores = reciprocal_rank_fusion(bm25_scores, neural_scores, args.bm25_weight, args.rrf_k)

    results = {}
    for label, scores in (("BiGRU_V2", neural_scores), ("BM25", bm25_scores), ("Hybrid_RRF", hybrid_scores)):
        metrics = compute_metrics(scores, gold)
        results[label] = metrics
        print(f"\n{label}: " + " | ".join(f"{key}={value:.4f}" for key, value in metrics.items()))

    bm_hit = top_k_hit(bm25_scores, gold)
    nn_hit = top_k_hit(neural_scores, gold)
    both = sum(b and n for b, n in zip(bm_hit, nn_hit))
    bm_only = sum(b and not n for b, n in zip(bm_hit, nn_hit))
    neural_only = sum(n and not b for b, n in zip(bm_hit, nn_hit))
    neither = sum(not b and not n for b, n in zip(bm_hit, nn_hit))
    print("\nRecall@5 complementarity (question counts):")
    print(f"  Both: {both} | BM25 only: {bm_only} | BiGRU only: {neural_only} | Neither: {neither}")
    print(f"  Possible oracle union coverage: {(both + bm_only + neural_only) / len(queries):.4f}")
    print("  Oracle union is NOT a deployable score; it's an upper bound on complementarity.")

    out = ROOT / "reports/v2/hybrid_validation_diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": "validation", "queries": len(queries), "passages": len(passages),
        "bm25_weight": args.bm25_weight, "rrf_k": args.rrf_k,
        "metrics": results,
        "complementarity_at_5": {
            "both": both, "bm25_only": bm_only, "neural_only": neural_only,
            "neither": neither,
        },
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out.relative_to(ROOT)}")
    print("Held-out V2 test.jsonl was NOT accessed.")


if __name__ == "__main__":
    main()
