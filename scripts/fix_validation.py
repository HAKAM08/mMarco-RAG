
import json
from pathlib import Path

DATA_DIR = Path("data/processed")

train_path = DATA_DIR / "train.jsonl"
val_path = DATA_DIR / "validation.jsonl"
backup_path = DATA_DIR / "validation_before_fix.jsonl"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


train = load_jsonl(train_path)
validation = load_jsonl(val_path)

# Identify passages already present during training
train_passages = {
    row[field]
    for row in train
    for field in ("positive", "negative")
}

# Keep validation examples with unseen passages
clean_validation = [
    row for row in validation
    if row["positive"] not in train_passages
    and row["negative"] not in train_passages
]

print("Original validation:", len(validation))
print("Clean validation:", len(clean_validation))
print("Removed examples:", len(validation) - len(clean_validation))

# Avoid overwriting validation with an extremely small set
if len(clean_validation) < 50:
    raise SystemExit(
        "Too few validation examples remain. "
        "We need a larger or group-aware dataset split."
    )

# Preserve the original validation file
if backup_path.exists():
    raise SystemExit(
        f"Backup already exists: {backup_path}. "
        "No files were changed."
    )

val_path.rename(backup_path)

with val_path.open("w", encoding="utf-8") as f:
    for row in clean_validation:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Validation cleaned successfully!")
