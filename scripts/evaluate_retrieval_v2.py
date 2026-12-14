"""Evaluate scratch-trained mMARCO-French V2 embeddings vs BM25.

Run from the root of agent-recherche-documentaire (with its .venv active):
    python scripts/evaluate_retrieval_v2.py
    python scripts/evaluate_retrieval_v2.py --max-queries 0

The default evaluation uses validation only. The held-out test file is deliberately
protected behind --confirm-final-test and should be used only after finalizing
model and hyperparameters.

The candidate collection comprises ALL distinct positive and negative passages
in the selected split, even when --max-queries reduces the evaluated queries.
All retrieval metrics use only annotated positives as relevance judgments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.encoder_v2 import BiGRUEncoderV2  # noqa: E402


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Could not find {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if any(not isinstance(row.get(field), str) or not row[field] for field in ("query", "positive", "negative")):
                raise ValueError(f"Invalid triplet on line {line_num}: {path}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def lexical_tokens(text: str) -> list[str]:
    return re.findall(r"\b\w+(?:['’]\w+)*\b", text.lower(), flags=re.UNICODE)


def bm25_matrix(queries: list[str], passages: list[str]) -> np.ndarray:
    """BM25 with an inverted index, with no external pretrained models."""
    n = len(passages)
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = np.zeros(n, dtype=np.float64)
    for i, passage in enumerate(passages):
        counts = Counter(lexical_tokens(passage))
        lengths[i] = sum(counts.values())
        for term, count in counts.items():
            postings[term].append((i, count))
    avg_len = max(float(lengths.mean()), 1e-8)
    k1, b = 1.5, 0.75
    norm = k1 * (1.0 - b + b * lengths / avg_len)
    precomputed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for term, docs in postings.items():
        ids = np.fromiter((x[0] for x in docs), dtype=np.int64)
        tf = np.fromiter((x[1] for x in docs), dtype=np.float64)
        idf = math.log1p((n - len(docs) + 0.5) / (len(docs) + 0.5))
        weight = idf * (tf * (k1 + 1)) / (tf + norm[ids])
        precomputed[term] = (ids, weight.astype(np.float32))
    scores = np.zeros((len(queries), n), dtype=np.float32)
    for qi, question in enumerate(queries):
        for term in set(lexical_tokens(question)):
            posting = precomputed.get(term)
            if posting is not None:
                ids, weights = posting
                scores[qi, ids] += weights
    return scores


def encode_batch_texts(texts: list[str], tokenizer: Tokenizer, model: BiGRUEncoderV2,
                       pad_id: int, unk_id: int, max_length: int,
                       batch_size: int) -> torch.Tensor:
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer.encode_batch(batch, add_special_tokens=False)
            sequences = [e.ids[:max_length] or [unk_id] for e in encoded]
            lengths = torch.tensor([len(x) for x in sequences], dtype=torch.long)
            padded = torch.full((len(sequences), int(lengths.max())), pad_id, dtype=torch.long)
            for i, ids in enumerate(sequences):
                padded[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            vectors.append(model(padded, lengths))
            if len(texts) > batch_size and ((start // batch_size + 1) % 20 == 0 or start + batch_size >= len(texts)):
                print(f"  Encoded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    return torch.cat(vectors, dim=0)


def compute_metrics(scores: np.ndarray, relevant: list[set[int]]) -> dict[str, float]:
    if scores.shape[0] != len(relevant):
        raise ValueError("Mismatch between number of queries and ground truth")
    if any(not refs for refs in relevant):
        raise ValueError("Every query must have at least one positive passage")
    result = {"Recall@1": 0.0, "Recall@5": 0.0, "MRR@10": 0.0, "nDCG@10": 0.0}
    for row, gold in zip(scores, relevant):
        # Stable ordering for tied scores makes exact repeat runs deterministic.
        ranking = np.argsort(-row, kind="stable")[:10].tolist()
        result["Recall@1"] += len(gold.intersection(ranking[:1])) / len(gold)
        result["Recall@5"] += len(gold.intersection(ranking[:5])) / len(gold)
        first = next((rank for rank, doc_id in enumerate(ranking, 1) if doc_id in gold), None)
        if first is not None:
            result["MRR@10"] += 1.0 / first
        dcg = sum(1.0 / math.log2(rank + 1) for rank, doc_id in enumerate(ranking, 1) if doc_id in gold)
        ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), 10) + 1))
        result["nDCG@10"] += dcg / ideal
    return {name: round(value / len(relevant), 4) for name, value in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom V2 BiGRU vs BM25")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--confirm-final-test", action="store_true", help="Explicitly permit opening the held-out test set")
    parser.add_argument("--max-queries", type=int, default=300,
                        help="Evaluate a reproducible sample of this many queries (0 = all queries); keep all candidate passages")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=2)
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_test:
        parser.error("Test set is held out. Use validation for development; explicitly add --confirm-final-test only for final evaluation.")
    if args.max_queries < 0 or args.batch_size < 1 or args.examples < 0:
        parser.error("max-queries, batch-size and examples must be non-negative (batch-size >= 1).")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    ckpt_path = ROOT / "checkpoints" / "v2" / "best_encoder.pt"
    rows = load_rows(ROOT / "data" / "processed" / "v2" / f"{args.split}.jsonl")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if checkpoint.get("tokenizer_sha256") != hashlib.sha256(tokenizer_path.read_bytes()).hexdigest():
        raise RuntimeError("Tokenizer does not match checkpoint; restore the original tokenizer or retrain the model")
    if checkpoint["model_args"]["vocab_size"] != tokenizer.get_vocab_size():
        raise RuntimeError("Vocabulary size mismatch")
    model = BiGRUEncoderV2(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    pad_id = tokenizer.token_to_id("[PAD]")
    unk_id = tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise RuntimeError("Tokenizer must contain [PAD] and [UNK]")

    gold_by_question: dict[str, set[str]] = defaultdict(set)
    passages_set: set[str] = set()
    for row in rows:
        gold_by_question[row["query"]].add(row["positive"])
        passages_set.add(row["positive"])
        passages_set.add(row["negative"])
    passages = sorted(passages_set)
    queries = sorted(gold_by_question)
    if args.max_queries and len(queries) > args.max_queries:
        queries = sorted(random.Random(args.seed).sample(queries, args.max_queries))
    passage_id = {p: i for i, p in enumerate(passages)}
    relevance = [{passage_id[p] for p in gold_by_question[q]} for q in queries]
    print(f"Split: {args.split} | Rows: {len(rows)} | Evaluated queries: {len(queries)} | Candidate passages: {len(passages)}")
    print(f"Checkpoint: {ckpt_path.relative_to(ROOT)} | Best epoch: {checkpoint.get('best_epoch')} | max_length: {checkpoint['max_length']}")

    print("Encoding questions...")
    query_emb = encode_batch_texts(queries, tokenizer, model, pad_id, unk_id, checkpoint["max_length"], args.batch_size)
    print("Encoding passages...")
    passage_emb = encode_batch_texts(passages, tokenizer, model, pad_id, unk_id, checkpoint["max_length"], args.batch_size)
    neural = (query_emb @ passage_emb.T).numpy()
    print("Computing BM25 scores...")
    bm25 = bm25_matrix(queries, passages)
    neural_metrics = compute_metrics(neural, relevance)
    bm25_metrics = compute_metrics(bm25, relevance)
    print("\nCustom BiGRU V2")
    for name, value in neural_metrics.items():
        print(f"  {name}: {value:.4f}")
    print("\nBM25 baseline")
    for name, value in bm25_metrics.items():
        print(f"  {name}: {value:.4f}")

    for i in range(min(args.examples, len(queries))):
        print(f"\nExample {i + 1}: {queries[i][:160]}")
        positive = next(iter(gold_by_question[queries[i]]))
        print(f"  Annotated relevant: {positive[:150]}")
        for label, score_row in (("V2", neural[i]), ("BM25", bm25[i])):
            top_ids = np.argsort(-score_row, kind="stable")[:3]
            print(f"  {label} top 3:")
            for rank, doc_id in enumerate(top_ids, 1):
                tag = "[annotated relevant]" if int(doc_id) in relevance[i] else ""
                print(f"    {rank}. {tag} {passages[int(doc_id)][:120]}")

    output = ROOT / "reports" / "v2" / f"{args.split}_retrieval_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"split": args.split, "queries": len(queries), "candidate_passages": len(passages),
              "checkpoint_best_epoch": checkpoint.get("best_epoch"), "model": neural_metrics,
              "bm25": bm25_metrics, "note": "Development retrieval benchmark; annotated positives may be incomplete."}
    with output.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved: {output.relative_to(ROOT)}")
    print("Caution: this uses annotated positives only; missing relevance labels can bias the results.")
    if args.split == "validation":
        print("Held-out V2 test data was NOT read.")


if __name__ == "__main__":
    main()
