"""Train a fresh byte-level BPE tokenizer on PFA mMARCO V2 *training* data only.

Run from the project root:
    python scripts/train_tokenizer_v2.py

Dependency:
    python -m pip install "tokenizers>=0.20,<1"
"""

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "v2" / "train.jsonl"
VAL_PATH = ROOT / "data" / "processed" / "v2" / "validation.jsonl"
OUTPUT_DIR = ROOT / "models" / "v2"
VOCAB_SIZE = 8_000
MIN_FREQUENCY = 2
MAX_LENGTH = 128
FIELDS = ("query", "positive", "negative")


def iter_texts(path):
    """Yield text fields one at a time without holding the full dataset in memory."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in FIELDS:
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Invalid {field!r} on line {line_number} of {path}")
                yield value


def count_examples(path):
    with path.open("r", encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def summarize(tokenizer, path, unknown_id):
    total_texts = 0
    total_tokens = 0
    unknown_tokens = 0
    truncated_texts = 0
    for text in iter_texts(path):
        ids = tokenizer.encode(text).ids
        total_texts += 1
        total_tokens += len(ids)
        unknown_tokens += sum(token_id == unknown_id for token_id in ids)
        truncated_texts += len(ids) > MAX_LENGTH
    return {
        "texts": total_texts,
        "mean_tokens_per_text": round(total_tokens / max(total_texts, 1), 2),
        "unknown_token_pct": round(100 * unknown_tokens / max(total_tokens, 1), 3),
        "texts_over_128_pct": round(100 * truncated_texts / max(total_texts, 1), 2),
    }


def main():
    if not TRAIN_PATH.is_file() or not VAL_PATH.is_file():
        raise SystemExit("Missing V2 train/validation data: run prepare_mmarco_v2.py first")

    n_train = count_examples(TRAIN_PATH)
    n_val = count_examples(VAL_PATH)
    print(f"Training examples: {n_train} | Validation examples: {n_val}")
    print("Training Byte-level BPE from scratch (training split only)...")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=["[PAD]", "[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(iter_texts(TRAIN_PATH), trainer=trainer, length=n_train * len(FIELDS))

    sample = "La caféine pendant la grossesse : quelle quantité ?"
    decoded = tokenizer.decode(tokenizer.encode(sample).ids)
    if decoded != sample:
        raise RuntimeError(f"Tokenizer round-trip check failed: {decoded!r}")

    unknown_id = tokenizer.token_to_id("[UNK]")
    pad_id = tokenizer.token_to_id("[PAD]")
    if unknown_id is None or pad_id is None:
        raise RuntimeError("Missing required special tokens")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer_path = OUTPUT_DIR / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    report = {
        "source": "mMARCO-French V2 training split only",
        "training_examples": n_train,
        "validation_examples": n_val,
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_id": pad_id,
        "unk_id": unknown_id,
        "max_length_for_future_encoder": MAX_LENGTH,
        "train": summarize(tokenizer, TRAIN_PATH, unknown_id),
        "validation": summarize(tokenizer, VAL_PATH, unknown_id),
    }
    stats_path = OUTPUT_DIR / "tokenizer_stats.json"
    stats_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nTokenizer saved:", tokenizer_path)
    print("Statistics saved:", stats_path)
    print("Vocabulary size:", report["vocab_size"])
    print("PAD ID:", pad_id, "| UNK ID:", unknown_id)
    print("Example tokens:", tokenizer.encode(sample).tokens)
    print("Train diagnostics:", report["train"])
    print("Validation diagnostics:", report["validation"])
    print("No V2 test examples were used.")


if __name__ == "__main__":
    main()
