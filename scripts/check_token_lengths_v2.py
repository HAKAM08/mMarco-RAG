"""Show the truncation tradeoff for the V2 tokenizer (train/validation only)."""

import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "models" / "v2" / "tokenizer.json"
PATHS = {
    "train": ROOT / "data" / "processed" / "v2" / "train.jsonl",
    "validation": ROOT / "data" / "processed" / "v2" / "validation.jsonl",
}
LENGTHS = (128, 160, 192, 256)


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    for name, path in PATHS.items():
        n, over = 0, {limit: 0 for limit in LENGTHS}
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for field in ("query", "positive", "negative"):
                    ids = tokenizer.encode(row[field], add_special_tokens=False).ids
                    n += 1
                    for limit in LENGTHS:
                        over[limit] += len(ids) > limit
        if n == 0:
            raise ValueError(f"No text in {path}")
        print(f"{name}: {n} texts")
        for limit in LENGTHS:
            print(f"  over {limit:>3} tokens: {100 * over[limit] / n:5.2f}%")
    print("No V2 test data was accessed.")


if __name__ == "__main__":
    main()
