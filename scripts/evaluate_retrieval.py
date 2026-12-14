"""Evaluate a scratch-trained BiGRU encoder against BM25 on held-out mMARCO triplets.

Run from the project root:
    python scripts/evaluate_retrieval.py

Uses only locally saved data and the checkpoint. This is a *development* retrieval
benchmark, not a final independent MS MARCO benchmark. Labels can be incomplete.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.encoder import BiGRUEncoder  # noqa: E402
from src.training.train import tokenize  # noqa: E402

DATA = ROOT / "data" / "processed"
CHECKPOINT = ROOT / "checkpoints" / "best_encoder.pt"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise RuntimeError(f"No examples in {path}")
    return rows


def encode_texts(
    texts: list[str], model: BiGRUEncoder, vocab: dict[str, int],
    max_length: int, batch_size: int = 32,
) -> torch.Tensor:
    vectors = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            token_lists = [
                [vocab.get(token, 1) for token in tokenize(text)[:max_length]] or [1]
                for text in batch
            ]
            lengths = torch.tensor([len(ids) for ids in token_lists], dtype=torch.long)
            ids = torch.zeros((len(batch), int(lengths.max())), dtype=torch.long)
            for i, tokens in enumerate(token_lists):
                ids[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            vectors.append(model(ids, lengths))
    return torch.cat(vectors, dim=0)


def bm25_scores(queries: list[str], passages: list[str]) -> torch.Tensor:
    """Small standard BM25 baseline; no pretrained model or extra package needed."""
    docs = [Counter(tokenize(text)) for text in passages]
    lengths = [sum(d.values()) for d in docs]
    avg_len = max(sum(lengths) / max(len(docs), 1), 1e-10)
    df = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    idf = {t: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for t, freq in df.items()}
    k1, b = 1.5, 0.75
    matrix = torch.zeros((len(queries), n), dtype=torch.float32)
    for qi, question in enumerate(queries):
        qterms = set(tokenize(question))
        for di, doc in enumerate(docs):
            norm = k1 * (1 - b + b * lengths[di] / avg_len)
            matrix[qi, di] = sum(
                idf.get(token, 0.0) * (doc[token] * (k1 + 1)) / (doc[token] + norm)
                for token in qterms if doc[token] > 0
            )
    return matrix


def evaluate(scores: torch.Tensor, relevant: list[set[int]]) -> dict[str, float]:
    kmax = min(10, scores.shape[1])
    top = torch.topk(scores, k=kmax, dim=1).indices.tolist()
    total = {"Recall@1": 0.0, "Recall@5": 0.0, "MRR@10": 0.0, "nDCG@10": 0.0}
    for ranking, gold in zip(top, relevant):
        for k in (1, 5):
            total[f"Recall@{k}"] += len(gold.intersection(ranking[:k])) / len(gold)
        first = next((rank + 1 for rank, idx in enumerate(ranking) if idx in gold), None)
        total["MRR@10"] += 1 / first if first is not None else 0.0
        dcg = sum(1 / math.log2(rank + 2) for rank, idx in enumerate(ranking) if idx in gold)
        ideal_dcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(gold), kmax)))
        total["nDCG@10"] += dcg / ideal_dcg
    return {name: value / len(relevant) for name, value in total.items()}


def main() -> None:
    rows = load_rows(DATA / "validation.jsonl")
    with (DATA / "vocab.json").open("r", encoding="utf-8") as handle:
        vocab = json.load(handle)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT}")

    # Ground truth: all annotated positives for a given question.
    positive_by_query: dict[str, set[str]] = {}
    candidate_texts: set[str] = set()
    for row in rows:
        positive_by_query.setdefault(row["query"], set()).add(row["positive"])
        candidate_texts.add(row["positive"])
        candidate_texts.add(row["negative"])

    passages = sorted(candidate_texts)
    queries = sorted(positive_by_query)
    passage_to_id = {text: i for i, text in enumerate(passages)}
    relevant = [{passage_to_id[p] for p in positive_by_query[q]} for q in queries]

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["vocab_size"] != len(vocab):
        raise ValueError("Checkpoint and vocabulary sizes differ. Retrain or restore matching files.")
    model = BiGRUEncoder(
        vocab_size=len(vocab),
        embedding_dim=checkpoint.get("embedding_dim", 64),
        hidden_dim=checkpoint.get("hidden_dim", 64),
        output_dim=checkpoint.get("output_dim", 128),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    print(f"Queries: {len(queries)} | Unique candidate passages: {len(passages)}")
    print(f"Checkpoint pairwise accuracy: {checkpoint.get('best_val_pairwise_accuracy', 'unknown')}")
    print("Encoding text with custom BiGRU...")
    q_vec = encode_texts(queries, model, vocab, checkpoint["max_length"])
    p_vec = encode_texts(passages, model, vocab, checkpoint["max_length"])
    embedding_scores = q_vec @ p_vec.T  # Both are L2-normalized by model.forward.

    print("Computing BM25 baseline...")
    baseline_scores = bm25_scores(queries, passages)
    for name, scores in (("Custom BiGRU", embedding_scores), ("BM25 baseline", baseline_scores)):
        metrics = evaluate(scores, relevant)
        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")

    print("\nImportant: This is a small validation-set ranking experiment.")
    print("mMARCO labels may be incomplete and some annotated negatives may also answer questions.")
    print("Report it as a development benchmark, not final independent test performance.")


if __name__ == "__main__":
    main()
