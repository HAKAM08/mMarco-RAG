"""Controlled continuation of the scratch-trained V2 encoder.

Runs on V2 train/validation only; never opens data/processed/v2/test.jsonl.
Keeps checkpoints/v2/best_encoder.pt unchanged.

From project root:
    python scripts/continue_v2_training.py --epochs 4 --batch-size 16
    python scripts/continue_v2_training.py --epochs 1 --max-train 64 --max-val 32 --smoke-test
"""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.encoder_v2 import BiGRUEncoderV2  # noqa: E402
from src.training.train_v2 import Triplets, load_jsonl, make_collator, run_epoch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue scratch-trained V2 at a lower learning rate")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0 or args.temperature <= 0 or args.patience < 1:
        parser.error("epochs>=1, batch-size>=2, learning-rate>0, temperature>0, patience>=1 required")
    if args.max_train is not None and args.max_train < 1:
        parser.error("max-train must be positive")
    if args.max_val is not None and args.max_val < 1:
        parser.error("max-val must be positive")
    if not args.smoke_test and (args.max_train is not None or args.max_val is not None):
        parser.error("Limited subsets are allowed only with --smoke-test")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    original_path = ROOT / "checkpoints" / "v2" / "best_encoder.pt"
    if not tokenizer_path.is_file() or not original_path.is_file():
        raise FileNotFoundError("Expected models/v2/tokenizer.json and checkpoints/v2/best_encoder.pt")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    checkpoint = torch.load(original_path, map_location="cpu", weights_only=True)
    actual_digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if checkpoint["tokenizer_sha256"] != actual_digest:
        raise ValueError("Tokenizer/checkpoint SHA256 mismatch")
    if checkpoint["model_args"]["vocab_size"] != tokenizer.get_vocab_size():
        raise ValueError("Vocabulary size mismatch")
    pad_id, unk_id = tokenizer.token_to_id("[PAD]"), tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise ValueError("Tokenizer must contain [PAD] and [UNK]")

    rows_dir = ROOT / "data" / "processed" / "v2"
    train = load_jsonl(rows_dir / "train.jsonl", args.max_train)
    val = load_jsonl(rows_dir / "validation.jsonl", args.max_val)
    collator = make_collator(tokenizer, checkpoint["max_length"], pad_id, unk_id)
    loader_train = DataLoader(Triplets(train), batch_size=args.batch_size,
                              shuffle=True, num_workers=0, collate_fn=collator)
    loader_val = DataLoader(Triplets(val), batch_size=args.batch_size,
                            shuffle=False, num_workers=0, collate_fn=collator)
    model = BiGRUEncoderV2(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)

    out_dir = ROOT / "checkpoints" / "v2_extension"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("smoke_test.pt" if args.smoke_test else "best_encoder.pt")
    if out_path.exists():
        raise SystemExit(f"Refusing to overwrite existing checkpoint: {out_path}. Move it if you want a new run.")
    # Preserve the exact source weights as a fallback if additional training hurts validation.
    shutil.copy2(original_path, out_path)
    initial_loss, initial_acc = run_epoch(model, loader_val, None, args.temperature)
    print(f"Device: CPU | Train: {len(train)} | Validation: {len(val)}")
    print(f"Source checkpoint: {original_path.relative_to(ROOT)} (epoch {checkpoint.get('best_epoch')})")
    print(f"Validation before continuation: loss={initial_loss:.4f}, pairwise={initial_acc:.3f}")
    print(f"New optimizer: AdamW lr={args.learning_rate} (optimizer state not restored)")
    print(f"Separate output: {out_path.relative_to(ROOT)}")
    best_loss, bad_epochs = initial_loss, 0
    saved_improvement = False
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loader_train, optimizer, args.temperature)
        val_loss, val_acc = run_epoch(model, loader_val, None, args.temperature)
        print(f"Extra epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} train_pairwise={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_pairwise={val_acc:.3f}", flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, bad_epochs, saved_improvement = val_loss, 0, True
            updated = dict(checkpoint)
            updated.update({
                "state_dict": model.state_dict(),
                "best_epoch": int(checkpoint.get("best_epoch", 0)) + epoch,
                "best_val_loss": val_loss,
                "best_val_pairwise_accuracy": val_acc,
                "source_checkpoint": "checkpoints/v2/best_encoder.pt",
                "continuation_learning_rate": args.learning_rate,
                "continuation_extra_epoch": epoch,
            })
            torch.save(updated, out_path)
            print("  Saved new best extended checkpoint", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {bad_epochs} non-improving epoch(s)")
                break
    if not saved_improvement:
        print("No validation-loss improvement; the copied original checkpoint remains the best.")
    print("V2 original weights and held-out test.jsonl were not modified/accessed.")


if __name__ == "__main__":
    main()
