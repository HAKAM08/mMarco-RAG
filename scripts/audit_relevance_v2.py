"""Audit mMARCO-French V2 retrieval labels before changing the neural model.

Reads TRAIN and VALIDATION only (never test), does not modify any file.
Copy to scripts/audit_relevance_v2.py and run from the project root:
    python scripts/audit_relevance_v2.py
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("data/processed/v2")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def audit(name: str) -> None:
    path = DATA / f"{name}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run from the project root")

    positives: dict[str, set[str]] = defaultdict(set)
    negatives: dict[str, set[str]] = defaultdict(set)
    q_counts: Counter[str] = Counter()
    p_to_questions: dict[str, set[str]] = defaultdict(set)
    total = 0
    invalid = 0

    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if any(not isinstance(row.get(key), str) or not row[key].strip()
                   for key in ("query", "positive", "negative")):
                invalid += 1
                continue
            q, p, n = (normalize(row[k]) for k in ("query", "positive", "negative"))
            if p == n:
                invalid += 1
                continue
            total += 1
            q_counts[q] += 1
            positives[q].add(p)
            negatives[q].add(n)
            p_to_questions[p].add(q)

    multi_positive = {q: p for q, p in positives.items() if len(p) > 1}
    conflicts = {q: positives[q] & negatives[q] for q in positives
                 if positives[q] & negatives[q]}
    reused = sum(len(qs) > 1 for qs in p_to_questions.values())
    all_candidates = set().union(*positives.values(), *negatives.values()) if positives else set()

    print(f"\n=== {name.upper()} (no test access) ===")
    print(f"Valid triplets: {total} | Invalid: {invalid}")
    print(f"Unique questions: {len(positives)} | Unique candidate passages: {len(all_candidates)}")
    print(f"Questions with >1 annotated positive passage: {len(multi_positive)}")
    print(f"Maximum positives for one question: {max(map(len, positives.values()), default=0)}")
    print(f"Questions with both positive and negative labels for the SAME passage: {len(conflicts)}")
    print(f"Positive passages linked to multiple questions: {reused}")
    print(f"Note: if a question has multiple positives, Recall@5 (fraction of positives retrieved)\n"
          f"      can differ from Hit@5 (at least one positive retrieved).")
    if conflicts:
        print("Example conflicting questions (first 3):")
        for q in list(sorted(conflicts))[:3]:
            print("  ", q[:160])


if __name__ == "__main__":
    audit("train")
    audit("validation")
