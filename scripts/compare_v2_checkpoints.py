"""Same-benchmark comparison of the V2 original and extended checkpoints.

Only validation files are used. Does not read V2 test data.
Run: python scripts/compare_v2_checkpoints.py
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
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_retrieval_v2 import (  # noqa: E402
    BiGRUEncoderV2, bm25_matrix, compute_metrics, encode_batch_texts, load_rows,
)


def get_embeddings(checkpoint_path, tokenizer, tokenizer_path, queries, passages, batch_size):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if ckpt["tokenizer_sha256"] != digest:
        raise ValueError(f"Tokenizer mismatch: {checkpoint_path}")
    if ckpt["model_args"]["vocab_size"] != tokenizer.get_vocab_size():
        raise ValueError(f"Vocabulary mismatch: {checkpoint_path}")
    model = BiGRUEncoderV2(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    pad_id = tokenizer.token_to_id("[PAD]")
    unk_id = tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise ValueError("Tokenizer needs [PAD] and [UNK]")
    print(f"  Encoding queries with {checkpoint_path.parent.name}...")
    q = encode_batch_texts(queries, tokenizer, model, pad_id, unk_id,
                           ckpt["max_length"], batch_size)
    print(f"  Encoding passages with {checkpoint_path.parent.name}...")
    p = encode_batch_texts(passages, tokenizer, model, pad_id, unk_id,
                           ckpt["max_length"], batch_size)
    return (q @ p.T).numpy()


def main():
    parser = argparse.ArgumentParser(description="Compare V2 checkpoints using identical validation ranking task")
    parser.add_argument("--max-queries", type=int, default=300,
                        help="0 = all validation questions")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_queries < 0 or args.batch_size < 1:
        parser.error("max-queries>=0 and batch-size>=1 required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = load_rows(ROOT / "data" / "processed" / "v2" / "validation.jsonl")
    gold_by_question = defaultdict(set)
    passage_set = set()
    for r in rows:
        gold_by_question[r["query"]].add(r["positive"])
        passage_set.update([r["positive"], r["negative"]])
    passages = sorted(passage_set)
    queries = sorted(gold_by_question)
    if args.max_queries and len(queries) > args.max_queries:
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    pid = {p: i for i, p in enumerate(passages)}
    relevance = [{pid[p] for p in gold_by_question[q]} for q in queries]
    print(f"Validation: {len(queries)} identical questions | {len(passages)} passages")
    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ckpt_paths = {
        "V2_original": ROOT / "checkpoints" / "v2" / "best_encoder.pt",
        "V2_extended": ROOT / "checkpoints" / "v2_extension" / "best_encoder.pt",
    }
    report = {"split": "validation", "queries": len(queries),
              "candidate_passages": len(passages), "seed": args.seed, "metrics": {}}
    for label, path in ckpt_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        scores = get_embeddings(path, tokenizer, tokenizer_path, queries, passages, args.batch_size)
        metrics = compute_metrics(scores, relevance)
        report["metrics"][label] = metrics
        print(f"\n{label}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
    print("\nBM25")
    bm25 = compute_metrics(bm25_matrix(queries, passages), relevance)
    report["metrics"]["BM25"] = bm25
    for k, v in bm25.items():
        print(f"  {k}: {v:.4f}")
    out = ROOT / "reports" / "v2_extension" / "validation_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out.relative_to(ROOT)}")
    print("V2 test.jsonl was NOT read. This comparison is for development, not final testing.")


if __name__ == "__main__":
    main()
