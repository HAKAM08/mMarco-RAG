"""Rebuild leakage-resistant train/validation files from the original mMARCO sample.

Run at project root: python scripts/rebuild_mmarco_splits.py
No pretrained models are used.
"""

import json
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
VALIDATION_RATIO = 0.10
MIN_FREQUENCY = 2
MAX_VOCAB = 20_000

RAW_FILE = Path("data/raw/mmarco_french_sample.jsonl")
OUT_DIR = Path("data/processed")
BACKUP_DIR = OUT_DIR / "backup_before_group_split"


def clean(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def signature(text: str) -> str:
    return clean(text).casefold()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+(?:['’]\w+)*\b", text.lower(), flags=re.UNICODE)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    if not RAW_FILE.is_file():
        raise SystemExit(f"Original sample not found: {RAW_FILE}")
    for name in ("train.jsonl", "validation.jsonl", "vocab.json"):
        if not (OUT_DIR / name).is_file():
            raise SystemExit(f"Expected prepared file missing: {OUT_DIR / name}")
    if BACKUP_DIR.exists():
        raise SystemExit(f"Backup already exists: {BACKUP_DIR}. Nothing changed.")

    rows = []
    seen = set()
    with RAW_FILE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            example = json.loads(line)
            row = {key: clean(example.get(key, ""))
                   for key in ("query", "positive", "negative")}
            if not all(row.values()):
                continue
            if signature(row["positive"]) == signature(row["negative"]):
                continue
            dedupe_key = tuple(signature(row[k]) for k in ("query", "positive", "negative"))
            if dedupe_key not in seen:
                seen.add(dedupe_key)
                rows.append(row)

    n = len(rows)
    if n < 500:
        raise SystemExit(f"Only {n} valid examples. Collect a larger sample first.")

    # Union-find: connect rows sharing the same question OR a passage
    # (whether a passage appears as positive or negative).
    parent = list(range(n))
    size = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    first_seen = {}
    for i, row in enumerate(rows):
        keys = [
            ("q", signature(row["query"])),
            ("p", signature(row["positive"])),
            ("p", signature(row["negative"])),
        ]
        for key in keys:
            previous = first_seen.setdefault(key, i)
            union(i, previous)

    groups_by_root = defaultdict(list)
    for i in range(n):
        groups_by_root[find(i)].append(i)
    groups = list(groups_by_root.values())

    rng = random.Random(SEED)
    rng.shuffle(groups)
    target = round(n * VALIDATION_RATIO)

    selected_groups = []
    val_count = 0
    for group in groups:
        if val_count + len(group) <= target:
            selected_groups.append(group)
            val_count += len(group)

    # If slightly overshooting yields a closer target, permit it.
    selected_ids = {i for group in selected_groups for i in group}
    if val_count < target:
        options = [g for g in groups if g[0] not in selected_ids]
        options = [g for g in options if abs(target - (val_count + len(g))) < abs(target - val_count)
                   and val_count + len(g) <= n // 4]
        if options:
            group = min(options, key=lambda g: abs(target - (val_count + len(g))))
            selected_ids.update(group)
            val_count += len(group)

    training = [row for i, row in enumerate(rows) if i not in selected_ids]
    validation = [row for i, row in enumerate(rows) if i in selected_ids]
    rng.shuffle(training)
    rng.shuffle(validation)

    biggest = max(map(len, groups))
    print(f"Valid triplets: {n} | Connected groups: {len(groups)}")
    print(f"Largest group: {biggest} | Target validation: {target}")
    print(f"Proposed train: {len(training)} | validation: {len(validation)}")

    min_validation = max(50, round(n * 0.05))
    if len(validation) < min_validation or len(training) < round(n * 0.60):
        raise SystemExit(
            "Not enough independent groups for a reliable split; NO FILES WERE CHANGED.\n"
            "We need a larger, better-shuffled dataset or a separate retrieval benchmark."
        )

    train_q = {signature(r["query"]) for r in training}
    val_q = {signature(r["query"]) for r in validation}
    train_p = {signature(r[k]) for r in training for k in ("positive", "negative")}
    val_p = {signature(r[k]) for r in validation for k in ("positive", "negative")}
    assert not train_q.intersection(val_q), "Question overlap detected"
    assert not train_p.intersection(val_p), "Passage overlap detected"

    counts = Counter()
    for row in training:
        for field in ("query", "positive", "negative"):
            counts.update(tokenize(row[field]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, frequency in counts.most_common():
        if frequency < MIN_FREQUENCY or len(vocab) >= MAX_VOCAB:
            break
        vocab[word] = len(vocab)

    # Only mutate existing files after every check has passed.
    BACKUP_DIR.mkdir(parents=True)
    for name in ("train.jsonl", "validation.jsonl", "vocab.json"):
        shutil.copy2(OUT_DIR / name, BACKUP_DIR / name)
    write_jsonl(OUT_DIR / "train.jsonl", training)
    write_jsonl(OUT_DIR / "validation.jsonl", validation)
    with (OUT_DIR / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    print(f"New vocabulary: {len(vocab)} tokens")
    print("Shared questions: 0 | Shared passages: 0")
    print(f"Previous files backed up under: {BACKUP_DIR}")
    print("Now run: python scripts/check_data.py")


if __name__ == "__main__":
    main()
