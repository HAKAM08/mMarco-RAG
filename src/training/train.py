"""Train a from-scratch French question/passage encoder using mMARCO triplets.

Run from project root:
    python -m src.training.train --epochs 1 --max-train 128 --max-val 64
    python -m src.training.train --epochs 5
"""

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.model.encoder import BiGRUEncoder

ROOT = Path(__file__).resolve().parents[2]
TOKEN_PATTERN = re.compile(r"\b\w+(?:['’]\w+)*\b", re.UNICODE)


def tokenize(text: str) -> list[str]:
    # Same normalization/token pattern used for vocab.json in prepare_mmarco.py.
    normalized = unicodedata.normalize("NFC", text).lower()
    return TOKEN_PATTERN.findall(normalized)


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_mmarco.py first.")
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            for field in ("query", "positive", "negative"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(f"Invalid {field!r} on line {line_number} of {path}")
            rows.append(item)
    if not rows:
        raise ValueError(f"No valid rows found in {path}")
    return rows


class TripletDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, str]:
        return self.rows[index]


def make_collate(vocab: dict[str, int], max_length: int):
    pad_id = vocab["<PAD>"]
    unk_id = vocab["<UNK>"]

    def encode(text: str) -> list[int]:
        ids = [vocab.get(word, unk_id) for word in tokenize(text)[:max_length]]
        return ids if ids else [unk_id]

    def pad(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        sequences = [encode(text) for text in texts]
        lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
        result = torch.full((len(sequences), int(lengths.max())), pad_id, dtype=torch.long)
        for i, sequence in enumerate(sequences):
            result[i, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return result, lengths

    def collate(rows: list[dict[str, str]]):
        return tuple(pad([row[field] for row in rows]) for field in ("query", "positive", "negative"))

    return collate


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    temperature: float,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0

    for query, positive, negative in loader:
        with torch.set_grad_enabled(training):
            q = model(*query)
            p = model(*positive)
            n = model(*negative)
            similarity_pos = F.cosine_similarity(q, p)
            similarity_neg = F.cosine_similarity(q, n)
            # Two candidates: index 0 is the annotated positive.
            logits = torch.stack((similarity_pos, similarity_neg), dim=1) / temperature
            targets = torch.zeros(logits.shape[0], dtype=torch.long)
            loss = F.cross_entropy(logits, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        correct += (similarity_pos > similarity_neg).sum().item()
        count += batch_size

    return total_loss / count, correct / count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a scratch-trained French text embedding model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--max-train", type=int, default=None, help="Quick smoke-test limit")
    parser.add_argument("--max-val", type=int, default=None, help="Quick smoke-test limit")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--smoke-test", action="store_true", help="Don't overwrite the main checkpoint")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 1 or args.temperature <= 0:
        parser.error("epochs, batch-size, max-length and temperature must be positive")

    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    data_dir = ROOT / "data" / "processed"
    with (data_dir / "vocab.json").open("r", encoding="utf-8") as file:
        vocab = json.load(file)
    if vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("vocab.json must map <PAD> to 0 and <UNK> to 1")
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "validation.jsonl")
    if args.max_train is not None:
        train_rows = train_rows[: args.max_train]
    if args.max_val is not None:
        val_rows = val_rows[: args.max_val]
    if not train_rows or not val_rows:
        raise ValueError("Training and validation subsets must be nonempty")

    collate = make_collate(vocab, args.max_length)
    train_loader = DataLoader(
        TripletDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Safe default on Windows.
        collate_fn=collate,
    )
    val_loader = DataLoader(
        TripletDataset(val_rows),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    model = BiGRUEncoder(vocab_size=len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / ("smoke_test.pt" if args.smoke_test else "best_encoder.pt")
    best_accuracy, best_loss = -1.0, float("inf")

    print(f"Device: CPU | Train: {len(train_rows)} | Validation: {len(val_rows)}")
    print(f"Vocabulary: {len(vocab)} | Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Random-initialization baseline before training.
    initial_loss, initial_acc = run_epoch(model, val_loader, None, args.temperature)
    print(f"Before training: val_loss={initial_loss:.4f} pairwise_accuracy={initial_acc:.3f}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, args.temperature)
        val_loss, val_acc = run_epoch(model, val_loader, None, args.temperature)
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.3f} | val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )
        if val_acc > best_accuracy or (val_acc == best_accuracy and val_loss < best_loss):
            best_accuracy, best_loss = val_acc, val_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "vocab_size": len(vocab),
                    "max_length": args.max_length,
                    "embedding_dim": 64,
                    "hidden_dim": 64,
                    "output_dim": 128,
                    "seed": 42,
                    "best_val_pairwise_accuracy": best_accuracy,
                },
                checkpoint_path,
            )
            print(f"  Saved checkpoint: {checkpoint_path.relative_to(ROOT)}")

    print(f"Best validation pairwise accuracy: {best_accuracy:.3f}")
    print("NOTE: This is a prototype triplet metric, not Recall@K or end-to-end RAG accuracy.")


if __name__ == "__main__":
    main()
