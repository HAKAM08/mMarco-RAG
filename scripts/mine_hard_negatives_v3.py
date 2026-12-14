"""Mine conservative BM25 hard-negative CANDIDATES for V3, TRAIN ONLY.

No pretrained models or internet. Never reads validation or held-out test files.
This does not overwrite the original V2 triplets, tokenizer or checkpoints.

Run from the project root:
  python scripts/mine_hard_negatives_v3.py --max-queries 100   # safe smoke test
  python scripts/mine_hard_negatives_v3.py                      # all training queries

Candidates are UNJUDGED for the current query, not guaranteed negatives.
Review reports/v3/manual_review_samples.jsonl before using them in training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "v2" / "train.jsonl"
OUTPUT_DIR = ROOT / "data" / "processed" / "v3"
REPORT_DIR = ROOT / "reports" / "v3"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def lexical_tokens(text: str) -> list[str]:
    # Matches the lexical tokenizer used in evaluate_retrieval_v2.py.
    return re.findall(r"\b\w+(?:['’]\w+)*\b", text.lower(), flags=re.UNICODE)


def read_train(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing training data: {path}")
    result: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("query", "positive", "negative")
            ):
                raise ValueError(f"Malformed triplet in {path} line {line_no}")
            if normalize(row["positive"]) == normalize(row["negative"]):
                raise ValueError(f"Identical positive/negative in {path} line {line_no}")
            result.append({key: row[key] for key in ("query", "positive", "negative")})
    if not result:
        raise ValueError("The training file contains no triplets")
    return result


def prepare_candidates(rows: list[dict[str, str]]):
    """Use only passages explicitly marked negative somewhere in training.

    Remove *all* passages that are known positive for any training query.
    This is deliberately conservative, though not proof of irrelevance to
    every other question.
    """
    known_global_positive = {normalize(row["positive"]) for row in rows}
    negatives_by_sig: dict[str, str] = {}
    positives_by_query: dict[str, set[str]] = defaultdict(set)
    explicit_negatives_by_query: dict[str, set[str]] = defaultdict(set)
    queries_by_sig: dict[str, str] = {}

    for row in rows:
        q, p, n = (normalize(row[key]) for key in ("query", "positive", "negative"))
        queries_by_sig.setdefault(q, row["query"])
        positives_by_query[q].add(p)
        explicit_negatives_by_query[q].add(n)
        if n not in known_global_positive:
            negatives_by_sig.setdefault(n, row["negative"])

    candidates = [negatives_by_sig[sig] for sig in sorted(negatives_by_sig)]
    candidate_signatures = [normalize(text) for text in candidates]
    if not candidates:
        raise ValueError("No eligible candidate passages after removing known positives")
    return (candidates, candidate_signatures, queries_by_sig,
            positives_by_query, explicit_negatives_by_query, known_global_positive)


class BM25Index:
    """Memory-conscious sparse inverted BM25 index, same k1/b as V2 benchmark."""

    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        if not passages:
            raise ValueError("Passage collection cannot be empty")
        vectorizer = CountVectorizer(
            tokenizer=lexical_tokens, token_pattern=None, lowercase=False,
            dtype=np.float32,
        )
        matrix = vectorizer.fit_transform(passages).tocsr()
        self.vocab = vectorizer.vocabulary_
        doc_length = np.asarray(matrix.sum(axis=1)).reshape(-1)
        mean_length = max(float(doc_length.mean()), 1e-8)
        df = np.asarray(matrix.getnnz(axis=0)).reshape(-1)
        n = len(passages)
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        doc_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(matrix.indptr))
        tfs = matrix.data
        norms = k1 * (1 - b + b * doc_length[doc_ids] / mean_length)
        matrix.data = (idf[matrix.indices] * (tfs * (k1 + 1)) /
                       (tfs + norms)).astype(np.float32)
        self.inverted = matrix.tocsc()
        self.n = n
        self.workspace = np.zeros(n, dtype=np.float32)

    def top_ranked(self, query: str, window: int) -> list[tuple[int, float, int]]:
        self.workspace.fill(0.0)
        for term in set(lexical_tokens(query)):
            col = self.vocab.get(term)
            if col is None:
                continue
            start, end = self.inverted.indptr[col:col + 2]
            ids = self.inverted.indices[start:end]
            values = self.inverted.data[start:end]
            self.workspace[ids] += values
        nonzero = np.flatnonzero(self.workspace > 0)
        if len(nonzero) == 0:
            return []
        if len(nonzero) > window:
            # Selection avoids sorting the entire corpus for every question.
            keep = np.argpartition(-self.workspace[nonzero], window - 1)[:window]
            nonzero = nonzero[keep]
        order = np.lexsort((nonzero, -self.workspace[nonzero]))
        indices = nonzero[order]
        return [(int(i), float(self.workspace[i]), rank)
                for rank, i in enumerate(indices, start=1)]


def is_too_similar(candidate: str, gold_positives: list[str], cutoff: float) -> bool:
    words = set(lexical_tokens(candidate))
    for text in gold_positives:
        # Reject near-duplicate passages and long containment copies.
        if len(candidate) >= 60 and len(text) >= 60 and (candidate in text or text in candidate):
            return True
        gold_words = set(lexical_tokens(text))
        union = len(words | gold_words)
        if union and len(words & gold_words) / union >= cutoff:
            return True
    return False


def mine_query(query: str, ranked: list[tuple[int, float, int]],
               passages: list[str], signatures: list[str],
               query_positives: set[str], query_negatives: set[str],
               per_query: int, jaccard_cutoff: float) -> list[dict]:
    # The original explicitly labeled negative remains in every training row;
    # these mined examples must be *additional* candidates.
    positives = sorted(query_positives)
    required_overlap = min(2, len(set(lexical_tokens(query))))
    q_terms = set(lexical_tokens(query))
    found = []
    for doc_id, score, rank in ranked:
        sig = signatures[doc_id]
        if sig in query_positives or sig in query_negatives:
            continue
        if len(q_terms & set(lexical_tokens(passages[doc_id]))) < required_overlap:
            continue
        if is_too_similar(sig, positives, jaccard_cutoff):
            continue
        found.append({"text": passages[doc_id], "bm25_rank": rank,
                      "bm25_score": round(score, 5),
                      "source": "other_training_queries_annotated_negative",
                      "relevance_for_this_question": "UNJUDGED"})
        if len(found) == per_query:
            break
    return found


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Training-only BM25 hard-negative candidate mining for V3")
    parser.add_argument("--max-queries", type=int, default=0,
                        help="0=all queries; positive N=smoke test on N distinct training queries")
    parser.add_argument("--per-query", type=int, default=1, help="Additional candidates per distinct query")
    parser.add_argument("--candidate-window", type=int, default=100,
                        help="Consider top N lexical candidates per query")
    parser.add_argument("--max-positive-jaccard", type=float, default=0.75,
                        help="Exclude candidates with high token-set overlap to known positives")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.max_queries < 0 or args.per_query < 1 or args.candidate_window < args.per_query
            or not 0 < args.max_positive_jaccard <= 1):
        parser.error("Check --max-queries, --per-query, --candidate-window, --max-positive-jaccard")

    rows = read_train(TRAIN_PATH)
    (passages, signatures, q_by_sig, pos_by_q, neg_by_q,
     global_positives) = prepare_candidates(rows)
    queries = sorted(q_by_sig)
    smoke = args.max_queries > 0
    if smoke:
        queries = sorted(random.Random(args.seed).sample(queries, min(args.max_queries, len(queries))))
    print(f"TRAIN ONLY | Triplets={len(rows)} | Distinct queries to mine={len(queries)}")
    print(f"BM25 candidate collection: {len(passages)} unique labeled-negative passages")
    print(f"Excluded all {len(global_positives)} globally known positive passage signatures")
    print("Building CPU BM25 inverted index (no network, no embeddings)...", flush=True)
    index = BM25Index(passages)
    print("Mining unjudged candidates; no validation/test access...", flush=True)
    mined: dict[str, list[dict]] = {}
    for count, q_sig in enumerate(queries, start=1):
        ranking = index.top_ranked(q_by_sig[q_sig], args.candidate_window)
        mined[q_sig] = mine_query(q_by_sig[q_sig], ranking, passages, signatures,
                                  pos_by_q[q_sig], neg_by_q[q_sig], args.per_query,
                                  args.max_positive_jaccard)
        if count % 2000 == 0 or count == len(queries):
            successes = sum(bool(items) for items in mined.values())
            print(f"  Processed {count}/{len(queries)} queries | with candidates={successes}", flush=True)

    # For a smoke run, write only mined subset rows to a separate smoke filename.
    output = []
    for row in rows:
        q_sig = normalize(row["query"])
        if smoke and q_sig not in mined:
            continue
        candidates = mined.get(q_sig, [])
        # The first candidate is for future V3 trainer compatibility;
        # all top candidates remain available in the rich field.
        output.append({**row, "hard_negative": candidates[0]["text"] if candidates else None,
                       "hard_negative_candidates": candidates})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if smoke else ""
    train_out = OUTPUT_DIR / f"train_mined{suffix}.jsonl"
    report_out = REPORT_DIR / f"mining_report{suffix}.json"
    review_out = REPORT_DIR / f"manual_review_samples{suffix}.jsonl"
    save_jsonl(train_out, output)
    reviewed = [row for row in output if row["hard_negative"]]
    preview = random.Random(args.seed).sample(reviewed, min(len(reviewed), 30))
    save_jsonl(review_out, [{"query": row["query"], "positive": row["positive"],
                             "explicit_negative": row["negative"],
                             "mined_candidate_UNJUDGED": row["hard_negative"]}
                            for row in preview])
    successful_queries = sum(bool(items) for items in mined.values())
    stats = {
        "split_accessed": "train_only", "smoke": smoke, "seed": args.seed,
        "train_sha256": hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest(),
        "train_triplets": len(rows), "processed_distinct_questions": len(queries),
        "candidate_corpus_size": len(passages),
        "questions_with_mined_candidate": successful_queries,
        "question_coverage": round(successful_queries / len(queries), 4),
        "output_triplets": len(output),
        "output_rows_with_hard_negative": sum(bool(row["hard_negative"]) for row in output),
        "candidate_window": args.candidate_window,
        "candidates_per_query": args.per_query,
        "max_positive_jaccard": args.max_positive_jaccard,
        "warning": "Candidates are UNJUDGED for their new query. Review before training."
    }
    report_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved V3 training candidates: {train_out.relative_to(ROOT)}")
    print(f"Manual review sample: {review_out.relative_to(ROOT)}")
    print(f"Statistics: {report_out.relative_to(ROOT)}")
    print(f"Queries with at least one mined candidate: {successful_queries}/{len(queries)}")
    print("IMPORTANT: Mined candidates are unjudged, not certified negatives.")
    print("No V2 files, checkpoints, validation or held-out test data were modified/accessed.")


if __name__ == "__main__":
    main()
