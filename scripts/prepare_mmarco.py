
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

# Configuration
SEED = 42
VALIDATION_RATIO = 0.10
MIN_FREQUENCY = 2
MAX_VOCAB = 20000

INPUT = Path("data/raw/mmarco_french_sample.jsonl")
OUTPUT = Path("data/processed")

random.seed(SEED)


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.strip().split())


def tokenize(text):
    return re.findall(
        r"\b\w+(?:['’]\w+)*\b",
        text.lower(),
        flags=re.UNICODE
    )


def save_jsonl(records, path):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# 1. Load and clean dataset
records = []
seen = set()

with INPUT.open("r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        record = {
            field: clean_text(row[field])
            for field in ("query", "positive", "negative")
        }

        if not all(record.values()):
            continue

        if record["positive"] == record["negative"]:
            continue

        key = tuple(record.values())

        if key not in seen:
            seen.add(key)
            records.append(record)

print("Valid unique triplets:", len(records))

# 2. Split by question to avoid sharing questions
# between training and validation
queries = sorted(set(r["query"] for r in records))
random.shuffle(queries)

if len(queries) < 2:
    raise ValueError("Not enough unique questions")

n_val = max(1, round(len(queries) * VALIDATION_RATIO))
val_queries = set(queries[:n_val])

train = [
    r for r in records
    if r["query"] not in val_queries
]

validation = [
    r for r in records
    if r["query"] in val_queries
]

# 3. Build vocabulary using TRAINING data only
frequencies = Counter()

for record in train:
    for field in ("query", "positive", "negative"):
        frequencies.update(tokenize(record[field]))

vocab = {
    "<PAD>": 0,
    "<UNK>": 1,
}

for word, frequency in frequencies.most_common():
    if frequency < MIN_FREQUENCY:
        break

    if len(vocab) >= MAX_VOCAB:
        break

    vocab[word] = len(vocab)

# 4. Save prepared data
OUTPUT.mkdir(parents=True, exist_ok=True)

save_jsonl(train, OUTPUT / "train.jsonl")
save_jsonl(validation, OUTPUT / "validation.jsonl")

with (OUTPUT / "vocab.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

# 5. Summary
print("Training triplets:", len(train))
print("Validation triplets:", len(validation))
print("Vocabulary size:", len(vocab))
print("Example tokens:", tokenize(train[0]["query"]))
print("Preprocessing completed!")
