"""Export representative unjudged candidate examples as an Excel-friendly review CSV.

Manual review is recommended BEFORE interpreting mined candidates as negatives.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def safe_excel_cell(value: str) -> str:
    # Avoid Excel interpreting dataset text as a spreadsheet formula.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("--count must be >= 1")
    path = ROOT / "reports" / "v3" / "manual_review_samples.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    samples = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not samples:
        raise ValueError("No samples found")
    rng = random.Random(args.seed)
    rng.shuffle(samples)
    samples = samples[:args.count]
    out = ROOT / "reports" / "v3" / "review_candidates.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    headers = ["query", "positive", "explicit_negative", "mined_candidate_UNJUDGED", "review_label", "review_notes"]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in samples:
            writer.writerow({**{key: safe_excel_cell(row.get(key, "")) for key in headers[:4]},
                             "review_label": "", "review_notes": ""})
    print(f"Exported {len(samples)} examples to: {out.relative_to(ROOT)}")
    print("Fill review_label with irrelevant / relevant / uncertain; unjudged is NOT ground truth.")
    print("Keep this CSV for methodological documentation; the V3 trainer does not automatically trust these labels.")


if __name__ == "__main__":
    main()
