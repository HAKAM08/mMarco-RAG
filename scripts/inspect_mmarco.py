
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url
from pathlib import Path
import json

# Configuration
REPO_ID = "unicamp-dl/mmarco"
REVISION = "refs/convert/parquet"
SAMPLE_SIZE = 2000

OUTPUT = Path("data/raw/mmarco_french_sample.jsonl")

print("Searching for French mMARCO Parquet files...")

# List the files in the converted dataset
api = HfApi()
files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    revision=REVISION,
)

# Select only French training Parquet files
french_files = sorted([
    path for path in files
    if path.startswith("french/")
    and path.endswith(".parquet")
    and "train" in path.lower()
])

if not french_files:
    print("French files found:",
          [p for p in files if p.startswith("french/")][:20])
    raise RuntimeError("No French training Parquet files found")

# Use only the first shard for our small sample
selected_file = french_files[0]
print("Selected file:", selected_file)

url = hf_hub_url(
    repo_id=REPO_ID,
    filename=selected_file,
    repo_type="dataset",
    revision=REVISION,
)

# Stream a specific Parquet file
dataset = load_dataset(
    "parquet",
    data_files={"train": url},
    split="train",
    streaming=True,
)

print("Dataset columns:", dataset.column_names)

# Save 2000 valid examples
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

seen = set()
count = 0

with OUTPUT.open("w", encoding="utf-8") as f:
    for example in dataset:
        query = str(example.get("query") or "").strip()
        positive = str(example.get("positive") or "").strip()
        negative = str(example.get("negative") or "").strip()

        if not query or not positive or not negative:
            continue

        if positive == negative:
            continue

        key = (query, positive, negative)

        if key in seen:
            continue

        seen.add(key)

        record = {
            "query": query,
            "positive": positive,
            "negative": negative
        }

        f.write(json.dumps(record, ensure_ascii=False) + "\n")

        count += 1

        if count <= 3:
            print(f"\n--- Example {count} ---")
            print("Question:", query)
            print("Positive:", positive[:200])
            print("Negative:", negative[:200])

        if count >= SAMPLE_SIZE:
            break

print(f"\nSaved {count} examples")
print("Output:", OUTPUT)


