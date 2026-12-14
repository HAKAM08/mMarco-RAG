"""Create leakage-checked V2 splits from mMARCO French triplets.

Usage (from project root):
    python scripts/prepare_mmarco_v2.py

Creates data/processed/v2/{train,validation,test}.jsonl and split_metadata.json.
Does not touch the V1 data, V1 checkpoints, or the raw V2 collection.
All neural network weights/tokenizers will be trained separately from scratch.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

FIELDS = ("query", "positive", "negative")
SEED = 42


def clean(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return unicodedata.normalize("NFC", " ".join(value.split()))


def sig(value: str) -> str:
    return clean(value).casefold()


def read_triplets(path: Path) -> tuple[list[dict[str, str]], dict[str, int]]:
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    stats = {"total_lines": 0, "empty_or_invalid": 0, "duplicate_triplets": 0}

    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            stats["total_lines"] += 1
            if not line.strip():
                stats["empty_or_invalid"] += 1
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Broken JSON on line {line_number}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Expected a JSON object on line {line_number}")

            item = {field: clean(raw.get(field)) for field in FIELDS}
            if not all(item.values()) or sig(item["positive"]) == sig(item["negative"]):
                stats["empty_or_invalid"] += 1
                continue

            key = tuple(sig(item[field]) for field in FIELDS)
            if key in seen:
                stats["duplicate_triplets"] += 1
                continue
            seen.add(key)
            items.append(item)

    return items, stats


def build_groups(rows: list[dict[str, str]]) -> list[list[int]]:
    """Union rows if a question is reused or a passage repeats in either role."""
    parent = list(range(len(rows)))
    sizes = [1] * len(rows)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a == b:
            return
        if sizes[a] < sizes[b]:
            a, b = b, a
        parent[b] = a
        sizes[a] += sizes[b]

    owners: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        keys = (
            ("question", sig(row["query"])),
            ("passage", sig(row["positive"])),
            ("passage", sig(row["negative"])),
        )
        for key in keys:
            previous = owners.setdefault(key, i)
            union(i, previous)

    connected: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        connected[find(i)].append(i)
    return list(connected.values())


def split_groups(groups: list[list[int]], n: int, seed: int) -> dict[str, list[int]]:
    """Greedy group-wise approximate 80/10/10 split with a minimum-size safeguard."""
    rng = random.Random(seed)
    shuffled = groups[:]
    rng.shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)

    keys = ("train", "validation", "test")
    targets = {"train": 0.8 * n, "validation": 0.1 * n, "test": 0.1 * n}
    result: dict[str, list[int]] = {k: [] for k in keys}
    counts = {k: 0 for k in keys}

    for group in shuffled:
        if len(group) > min(targets["validation"], targets["test"]):
            choice = "train"
        else:
            # Allocate groups to the most under-filled split, relative to its target.
            choice = max(keys, key=lambda k: (targets[k] - counts[k]) / targets[k])
        result[choice].extend(group)
        counts[choice] += len(group)

    if min(counts["validation"], counts["test"]) < max(50, round(n * 0.05)):
        raise ValueError(
            f"Too few independent groups for validation/test: {counts}. "
            "No output written. Use a larger or differently sampled dataset."
        )
    if counts["train"] < round(n * 0.60):
        raise ValueError(f"Training split too small: {counts}. No output written.")

    for subset in result.values():
        rng.shuffle(subset)
    return result


def verify_no_overlap(splits: dict[str, list[dict[str, str]]]) -> None:
    seen_q: dict[str, set[str]] = {}
    seen_p: dict[str, set[str]] = {}
    for name, rows in splits.items():
        seen_q[name] = {sig(row["query"]) for row in rows}
        seen_p[name] = {
            sig(row[field])
            for row in rows
            for field in ("positive", "negative")
        }
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if seen_q[a] & seen_q[b]:
                raise AssertionError(f"Shared questions between {a} and {b}")
            if seen_p[a] & seen_p[b]:
                raise AssertionError(f"Shared passages between {a} and {b}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare independent mMARCO V2 splits")
    parser.add_argument("--input", type=Path,
                        default=Path("data/raw/mmarco_french_v2.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/processed/v2"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output} — refusing to overwrite")

    rows, stats = read_triplets(args.input)
    if len(rows) < 500:
        raise SystemExit(f"Only {len(rows)} valid triplets; need at least 500")

    groups = build_groups(rows)
    biggest = max(map(len, groups))
    print(f"Input lines: {stats['total_lines']} | Valid unique triplets: {len(rows)}")
    print(f"Discarded invalid: {stats['empty_or_invalid']} | Duplicates: {stats['duplicate_triplets']}")
    print(f"Independent groups: {len(groups)} | Largest group: {biggest}")

    try:
        indices = split_groups(groups, len(rows), args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    splits = {k: [rows[i] for i in ids] for k, ids in indices.items()}
    verify_no_overlap(splits)
    print("Proposed sizes:", ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print("Shared questions across splits: 0")
    print("Shared passages across splits: 0")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(tempfile.mkdtemp(prefix=".v2_split_tmp_", dir=args.output.parent))
    try:
        for subset, subset_rows in splits.items():
            with (temp_path / f"{subset}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                for row in subset_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        metadata = {
            "input": str(args.input),
            "seed": args.seed,
            "total_lines": stats["total_lines"],
            "valid_unique_triplets": len(rows),
            "invalid_rows": stats["empty_or_invalid"],
            "duplicate_triplets": stats["duplicate_triplets"],
            "connected_groups": len(groups),
            "largest_group": biggest,
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "leakage_check": "zero shared normalized exact questions/passages across splits",
            "warning": "Near-duplicates and incomplete relevance labels may still affect evaluation",
        }
        (temp_path / "split_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if args.output.exists():
            raise RuntimeError(f"Output appeared during preparation: {args.output}")
        temp_path.rename(args.output)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path)

    print(f"Saved new V2 files to: {args.output}")
    print("V1 data and all checkpoints untouched.")


if __name__ == "__main__":
    main()
