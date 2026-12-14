"""Compare V2 extended, V3 control, V3 mined, and BM25 on identical validation retrieval.

No held-out test access. Reuses the exact V2 retrieval evaluator for metric consistency.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tokenizers import Tokenizer
from compare_v2_checkpoints import get_embeddings  # noqa: E402
from evaluate_retrieval_v2 import bm25_matrix, compute_metrics, load_rows  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-queries", type=int, default=300, help="0 uses all validation questions")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_queries < 0 or args.batch_size < 1:
        parser.error("Invalid max-queries or batch-size")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = load_rows(ROOT / "data" / "processed" / "v2" / "validation.jsonl")
    by_query = defaultdict(set)
    passage_set = set()
    for row in rows:
        by_query[row["query"]].add(row["positive"])
        passage_set.update((row["positive"], row["negative"]))
    passages = sorted(passage_set)
    queries = sorted(by_query)
    if args.max_queries and args.max_queries < len(queries):
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    lookup = {p: i for i, p in enumerate(passages)}
    relevant = [{lookup[p] for p in by_query[q]} for q in queries]
    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoints = {
        "V2_extended": ROOT / "checkpoints" / "v2_extension" / "encoder_v2_extended_final.pt",
        "V3_control": ROOT / "checkpoints" / "v3" / "control_best.pt",
        "V3_mined": ROOT / "checkpoints" / "v3" / "mined_best.pt",
    }
    if not checkpoints["V2_extended"].is_file():
        checkpoints["V2_extended"] = ROOT / "checkpoints" / "v2_extension" / "best_encoder.pt"
    print(f"VALIDATION ONLY | {len(queries)} identical questions | {len(passages)} candidate passages")
    output = {"split": "validation", "seed": args.seed, "queries": len(queries),
              "passages": len(passages), "metrics": {},
              "note": "Unjudged mined negatives may include relevant passages; evaluation labels are incomplete."}
    for name, path in checkpoints.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint {path}. Finish both training variants before comparison")
        print(f"\nEncoding {name}...", flush=True)
        scores = get_embeddings(path, tokenizer, tokenizer_path, queries, passages, args.batch_size)
        metrics = compute_metrics(scores, relevant)
        output["metrics"][name] = metrics
        print(f"{name}: " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    print("\nComputing BM25...")
    output["metrics"]["BM25"] = compute_metrics(bm25_matrix(queries, passages), relevant)
    print("BM25: " + " | ".join(f"{k}={v:.4f}" for k, v in output["metrics"]["BM25"].items()))
    path = ROOT / "reports" / "v3" / "retrieval_comparison.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {path.relative_to(ROOT)}")
    print("Held-out test set was NOT opened.")


if __name__ == "__main__":
    main()
