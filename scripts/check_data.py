"""Lightweight checks on the prepared dataset before training."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"


def load(name):
    with (DATA_DIR / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


train = load("train.jsonl")
val = load("validation.jsonl")
with (DATA_DIR / "vocab.json").open(encoding="utf-8") as f:
    vocab = json.load(f)

train_queries = {r["query"] for r in train}
val_queries = {r["query"] for r in val}
train_passages = {r[k] for r in train for k in ("positive", "negative")}
val_passages = {r[k] for r in val for k in ("positive", "negative")}

print(f"Train examples: {len(train)} | Validation examples: {len(val)} | Vocab size: {len(vocab)}")
print("Shared queries across splits:", len(train_queries & val_queries))
print("Shared passages across splits:", len(train_passages & val_passages))
print("Positive==negative:", sum(r["positive"] == r["negative"] for r in train + val))
print("Vocab tokens:", list(vocab)[:12])
print("Example question:", train[0]["query"])
if train_queries & val_queries:
    raise SystemExit("ERROR: train/validation share questions; fix preprocessing")
if train_passages & val_passages:
    print("WARNING: shared passages make validation optimistic; fix before final evaluation")
