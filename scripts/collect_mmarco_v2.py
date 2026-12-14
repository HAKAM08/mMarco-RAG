"""Collect a diverse French mMARCO training sample for embedding-model V2.

Run from the project root:
    python scripts/collect_mmarco_v2.py --size 20000 --max-shards 12

- Does not load or use pretrained models.
- Streams Parquet rather than downloading the full multilingual dataset.
- Never overwrites V1 files.
- Writes to a temporary file and publishes only after the target count is reached.
- Samples from shuffled training shards with an in-memory shuffle buffer.
"""

import argparse
import json
import random
import unicodedata
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url

REPO_ID = "unicamp-dl/mmarco"
REVISION = "refs/convert/parquet"
FIELDS = ("query", "positive", "negative")


def norm(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return unicodedata.normalize("NFC", " ".join(text.split()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample French mMARCO training triplets")
    parser.add_argument("--size", type=int, default=20000)
    parser.add_argument("--max-shards", type=int, default=12)
    parser.add_argument("--shuffle-buffer", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/raw/mmarco_french_v2.jsonl"),
    )
    args = parser.parse_args()
    if args.size < 1 or args.max_shards < 1 or args.shuffle_buffer < 1:
        parser.error("--size, --max-shards, and --shuffle-buffer must be positive")

    output = args.output
    tmp = output.with_suffix(output.suffix + ".partial")
    meta = output.with_suffix(".metadata.json")
    if output.exists() or tmp.exists() or meta.exists():
        raise SystemExit(f"Output/partial/metadata already exists for {output}; refusing to overwrite")

    print("Discovering French training Parquet shards...")
    repo_files = HfApi().list_repo_files(
        repo_id=REPO_ID, repo_type="dataset", revision=REVISION
    )
    french_files = sorted(
        path for path in repo_files
        if path.startswith("french/")
        and "train" in path.lower()
        and path.lower().endswith(".parquet")
    )
    if not french_files:
        raise RuntimeError("No French train Parquet shards found in converted revision")

    rng = random.Random(args.seed)
    rng.shuffle(french_files)
    selected = french_files[: args.max_shards]
    print(f"Selected {len(selected)} of {len(french_files)} French training shards")

    urls = [
        hf_hub_url(
            repo_id=REPO_ID, filename=path,
            repo_type="dataset", revision=REVISION
        )
        for path in selected
    ]
    stream = load_dataset(
        "parquet", data_files={"train": urls},
        split="train", streaming=True
    )
    # Shuffle before iteration: mixes selected shards + nearby examples.
    stream = stream.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

    seen = set()
    count = 0
    scanned = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for example in stream:
                scanned += 1
                record = {field: norm(example.get(field)) for field in FIELDS}
                if not all(record.values()):
                    continue
                if record["positive"].casefold() == record["negative"].casefold():
                    continue
                key = tuple(record[field].casefold() for field in FIELDS)
                if key in seen:
                    continue
                seen.add(key)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count % 2000 == 0:
                    print(f"Collected {count}/{args.size} unique triplets")
                if count >= args.size:
                    break
        if count < args.size:
            raise RuntimeError(
                f"Only {count} distinct triplets from {len(selected)} shards; "
                "increase --max-shards or lower --size"
            )
        tmp.replace(output)
        meta.write_text(
            json.dumps(
                {
                    "source": REPO_ID,
                    "revision": REVISION,
                    "seed": args.seed,
                    "size": count,
                    "scanned_rows": scanned,
                    "selected_shards": selected,
                    "sampling": "stream shuffle with buffered sampling",
                    "usage": "training/development only; independent test set needed",
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Success: {count} triplets saved to {output}")
    print(f"Metadata saved to {meta}")
    print("V1 files and checkpoints were not modified.")


if __name__ == "__main__":
    main()
