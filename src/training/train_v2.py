"""Train our own mMARCO-French V2 neural embeddings from random initialization.

From project root, for a quick safe run:
  python -m src.training.train_v2 --epochs 1 --max-train 64 --max-val 32 --smoke-test

Actual training (CPU):
  python -m src.training.train_v2 --epochs 4 --batch-size 16 --max-length 192

Uses V2 train and validation only. Does not access V2 test data.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer

from src.model.encoder_v2 import BiGRUEncoderV2

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("query", "positive", "negative")


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if any(not isinstance(item.get(field), str) or not item[field].strip() for field in FIELDS):
                raise ValueError(f"Invalid triplet at {path}:{number}")
            rows.append({field: item[field] for field in FIELDS})
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No usable triplets in {path}")
    return rows


class Triplets(Dataset):
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.rows[index]


def make_collator(tokenizer: Tokenizer, max_length: int, pad_id: int, unk_id: int):
    def encode_texts(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
        sequences = [enc.ids[:max_length] or [unk_id] for enc in encodings]
        lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
        ids = torch.full((len(sequences), int(lengths.max())), pad_id, dtype=torch.long)
        for i, seq in enumerate(sequences):
            ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return ids, lengths

    def collate(rows: list[dict[str, str]]):
        encoded = tuple(encode_texts([r[field] for r in rows]) for field in FIELDS)
        return encoded, rows

    return collate


def batch_loss(
    q: torch.Tensor, p: torch.Tensor, n: torch.Tensor,
    rows: list[dict[str, str]], temperature: float,
) -> tuple[torch.Tensor, int]:
    """InfoNCE across batch positives and triplet hard negatives.

    Masks exact duplicate positives and additional positives for identical questions
    so they are not accidentally used as negatives. Other unlabeled false negatives
    remain possible, especially with mMARCO's incomplete judgments.
    """
    batch_size = len(rows)
    scores = (q @ torch.cat((p, n), dim=0).T) / temperature
    mask = torch.zeros((batch_size, batch_size * 2), dtype=torch.bool, device=scores.device)
    for i, row in enumerate(rows):
        for j, other in enumerate(rows):
            if j != i and (other["positive"] == row["positive"] or other["query"] == row["query"]):
                mask[i, j] = True
            if other["negative"] == row["positive"]:
                mask[i, batch_size + j] = True
    # The current row's annotated negative remains a negative unless exactly equal to its positive.
    scores = scores.masked_fill(mask, -1e4)
    labels = torch.arange(batch_size, device=scores.device)
    loss = F.cross_entropy(scores, labels)
    correct = (torch.sum(q * p, dim=1) > torch.sum(q * n, dim=1)).sum().item()
    return loss, correct


def run_epoch(model, loader, optimizer, temperature: float) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    for (query, positive, negative), rows in loader:
        with torch.set_grad_enabled(training):
            q = model(*query)
            p = model(*positive)
            n = model(*negative)
            loss, batch_correct = batch_loss(q, p, n, rows, temperature)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        batch_size = len(rows)
        total_loss += float(loss.item()) * batch_size
        correct += batch_correct
        seen += batch_size
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser(description="Train scratch BiGRU V2 from mMARCO-French")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.max_length < 2 or args.temperature <= 0:
        parser.error("Invalid epochs/batch-size/max-length/temperature")
    if args.max_train is not None and args.max_train < 1:
        parser.error("--max-train must be positive")
    if args.max_val is not None and args.max_val < 1:
        parser.error("--max-val must be positive")
    if args.patience < 1:
        parser.error("--patience must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True

    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError("V2 tokenizer missing; run scripts/train_tokenizer_v2.py")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id, unk_id = tokenizer.token_to_id("[PAD]"), tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise RuntimeError("Tokenizer must have [PAD] and [UNK]")
    tokenizer_digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    data_dir = ROOT / "data" / "processed" / "v2"
    train = load_jsonl(data_dir / "train.jsonl", args.max_train)
    val = load_jsonl(data_dir / "validation.jsonl", args.max_val)
    collate = make_collator(tokenizer, args.max_length, pad_id, unk_id)
    loader_train = DataLoader(Triplets(train), batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate)
    loader_val = DataLoader(Triplets(val), batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate)

    model_args = dict(vocab_size=tokenizer.get_vocab_size(), pad_id=pad_id,
                      embedding_dim=64, hidden_dim=64, output_dim=128, dropout=args.dropout)
    model = BiGRUEncoderV2(**model_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    output_dir = ROOT / "checkpoints" / "v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / ("smoke_test.pt" if args.smoke_test else "best_encoder.pt")

    print(f"Device: CPU | Train: {len(train)} | Validation: {len(val)}")
    print(f"Tokenizer vocabulary: {tokenizer.get_vocab_size()} | max_length: {args.max_length}")
    print(f"Trainable parameters: {sum(t.numel() for t in model.parameters()):,}")
    initial_loss, initial_accuracy = run_epoch(model, loader_val, None, args.temperature)
    print(f"Before training: val_loss={initial_loss:.4f} pairwise_accuracy={initial_accuracy:.3f}")
    best_loss, patience_counter = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loader_train, optimizer, args.temperature)
        val_loss, val_acc = run_epoch(model, loader_val, None, args.temperature)
        print(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} train_pairwise={train_acc:.3f} "
              f"| val_loss={val_loss:.4f} val_pairwise={val_acc:.3f}", flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, patience_counter = val_loss, 0
            torch.save({"state_dict": model.state_dict(), "model_args": model_args,
                        "max_length": args.max_length, "seed": args.seed,
                        "tokenizer_sha256": tokenizer_digest,
                        "best_epoch": epoch, "best_val_loss": best_loss,
                        "best_val_pairwise_accuracy": val_acc}, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path.relative_to(ROOT)}", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping: validation loss did not improve for {args.patience} epochs")
                break
    print("Note: pairwise is a development diagnostic; use held-out retrieval Recall@K/MRR next.")
    print("V2 test.jsonl was not accessed.")


if __name__ == "__main__":
    main()
