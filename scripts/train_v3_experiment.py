"""Controlled V3 training: same V2-extended starting weights, with/without mined candidates.

Only V2 training/validation and V3 TRAIN-mined files are read. NEVER reads test.
Runs from project root, e.g.:
  python scripts/train_v3_experiment.py --variant control --smoke-test --max-train 64 --max-val 32 --epochs 1
  python scripts/train_v3_experiment.py --variant mined --smoke-test --max-train 64 --max-val 32 --epochs 1
  python scripts/train_v3_experiment.py --variant control --epochs 2 --batch-size 16
  python scripts/train_v3_experiment.py --variant mined --epochs 2 --batch-size 16

CAUTION: mined passages are unjudged for the current query (weak negatives), not ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.encoder_v2 import BiGRUEncoderV2  # noqa: E402


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def read_triplets(path: Path, limit: int | None = None) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if any(not isinstance(row.get(k), str) or not row[k].strip()
                   for k in ("query", "positive", "negative")):
                raise ValueError(f"Malformed triplet: {path}:{number}")
            if normalize(row["positive"]) == normalize(row["negative"]):
                raise ValueError(f"Identical positive and negative: {path}:{number}")
            hard = row.get("hard_negative")
            if hard is not None and (not isinstance(hard, str) or not hard.strip()):
                raise ValueError(f"Invalid mined candidate: {path}:{number}")
            if hard and normalize(hard) == normalize(row["positive"]):
                raise ValueError(f"Mined passage is a known positive: {path}:{number}")
            rows.append({k: row[k] for k in ("query", "positive", "negative")}
                        | {"hard_negative": hard})
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"No triplets found in {path}")
    return rows


def label_map(rows: list[dict]) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        labels[normalize(row["query"])].add(normalize(row["positive"]))
    return dict(labels)


def multi_positive_loss(q: torch.Tensor, p: torch.Tensor, n: torch.Tensor,
                        h: torch.Tensor | None, rows: list[dict],
                        labels: dict[str, set[str]], temperature: float,
                        mined_weight: float) -> tuple[torch.Tensor, int]:
    """All labeled positives for an identical query count as positives.

    Known positives are masked out of negative columns. Unjudged mined items have
    fractional denominator weight; all other in-batch passages retain the usual
    contrastive-label assumptions, which may still include false negatives.
    """
    if temperature <= 0 or not 0 < mined_weight <= 1:
        raise ValueError("temperature>0 and 0<mined_weight<=1 required")
    b = len(rows)
    if not (q.shape == p.shape == n.shape and q.shape[0] == b):
        raise ValueError("Embeddings and rows have mismatched shapes")
    if h is not None and h.shape != q.shape:
        raise ValueError("Hard-negative embeddings must match other embeddings")
    query_sigs = [normalize(r["query"]) for r in rows]
    p_sigs = [normalize(r["positive"]) for r in rows]
    n_sigs = [normalize(r["negative"]) for r in rows]
    h_sigs = [normalize(r["hard_negative"]) if r.get("hard_negative") else None for r in rows]
    q_labels = [labels[x] for x in query_sigs]

    # All positive passages in this batch annotated for query i, not just its own.
    mask_pos = torch.tensor([[ps in relevant for ps in p_sigs]
                             for relevant in q_labels], device=q.device, dtype=torch.bool)
    if not bool(mask_pos.diag().all()):
        raise ValueError("Each example's own positive must be in the label map")
    mask_n = torch.tensor([[ns not in relevant for ns in n_sigs]
                           for relevant in q_labels], device=q.device, dtype=torch.bool)
    base = torch.cat((q @ p.T, q @ n.T), dim=1) / temperature
    allowed = torch.cat((torch.ones_like(mask_pos), mask_n), dim=1)
    if h is not None:
        mask_h = torch.tensor([[bool(hs) and hs not in relevant for hs in h_sigs]
                               for relevant in q_labels], device=q.device, dtype=torch.bool)
        h_logits = (q @ h.T) / temperature + math.log(mined_weight)
        logits = torch.cat((base, h_logits), dim=1)
        allowed = torch.cat((allowed, mask_h), dim=1)
    else:
        logits = base
    denominator = torch.logsumexp(logits.masked_fill(~allowed, float("-inf")), dim=1)
    numerator = torch.logsumexp(logits[:, :b].masked_fill(~mask_pos, float("-inf")), dim=1)
    loss = (denominator - numerator).mean()
    own_correct = int(((q * p).sum(dim=-1) > (q * n).sum(dim=-1)).sum().item())
    return loss, own_correct


class RowDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collator(tokenizer, pad_id: int, unk_id: int, max_length: int, use_mined: bool):
    def encode(texts):
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        seqs = [item.ids[:max_length] or [unk_id] for item in encoded]
        lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
        ids = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
        for index, seq in enumerate(seqs):
            ids[index, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return ids, lengths

    def collate(rows):
        q, p, n = (encode([r[k] for r in rows]) for k in ("query", "positive", "negative"))
        h = None
        if use_mined:
            # For missing mined items, reuse a known negative for encoding, but mask it
            # completely in the mining portion of the loss.
            h = encode([r.get("hard_negative") or r["negative"] for r in rows])
        return (q, p, n, h), rows
    return collate


def epoch(model, loader, optimizer, labels, temperature, mined_weight):
    training = optimizer is not None
    model.train(training)
    total, correct, seen = 0.0, 0, 0
    for (q_ids, p_ids, n_ids, h_ids), rows in loader:
        with torch.set_grad_enabled(training):
            q = model(*q_ids)
            p = model(*p_ids)
            n = model(*n_ids)
            h = model(*h_ids) if h_ids is not None else None
            loss, hits = multi_positive_loss(q, p, n, h, rows, labels, temperature, mined_weight)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += float(loss.item()) * len(rows)
        correct += hits
        seen += len(rows)
    return total / seen, correct / seen


def main():
    parser = argparse.ArgumentParser(description="Controlled V3 negative-mining experiment")
    parser.add_argument("--variant", choices=["control", "mined"], required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--mined-weight", type=float, default=0.25,
                        help="Relative loss weight for unjudged mined candidates; only mined variant")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0 or args.temperature <= 0 or args.patience < 1:
        parser.error("Invalid training hyperparameters")
    if not 0 < args.mined_weight <= 1:
        parser.error("--mined-weight must be in (0,1]")
    if args.smoke_test:
        if args.max_train is None:
            args.max_train = 64
        if args.max_val is None:
            args.max_val = 32
    elif args.max_train is not None or args.max_val is not None:
        parser.error("--max-train and --max-val are only allowed in --smoke-test mode")
    if args.max_train is not None and args.max_train < 1 or args.max_val is not None and args.max_val < 1:
        parser.error("Smoke dataset sizes must be positive")

    from tokenizers import Tokenizer  # installed in user's .venv; import here to allow loss unit tests
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    ckpt_path = ROOT / "checkpoints" / "v2_extension" / "encoder_v2_extended_final.pt"
    if not ckpt_path.is_file():
        ckpt_path = ROOT / "checkpoints" / "v2_extension" / "best_encoder.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError("Missing V2 Extended checkpoint")
    tokenizer_path = ROOT / "models" / "v2" / "tokenizer.json"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != checkpoint["tokenizer_sha256"]:
        raise ValueError("BPE tokenizer hash mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != checkpoint["model_args"]["vocab_size"]:
        raise ValueError("Vocabulary size mismatch")
    pad_id, unk_id = tokenizer.token_to_id("[PAD]"), tokenizer.token_to_id("[UNK]")
    if pad_id is None or unk_id is None:
        raise ValueError("Tokenizer needs [PAD] and [UNK]")

    v2_dir = ROOT / "data" / "processed" / "v2"
    mined_path = ROOT / "data" / "processed" / "v3" / "train_mined.jsonl"
    train_rows = read_triplets(v2_dir / "train.jsonl", args.max_train)
    mined_rows = read_triplets(mined_path, args.max_train)
    if len(train_rows) != len(mined_rows) or any(
        any(a[k] != b[k] for k in ("query", "positive", "negative"))
        for a, b in zip(train_rows, mined_rows)
    ):
        raise ValueError("V3 mining must preserve every V2 training triplet in identical order")
    train_rows = mined_rows
    val_rows = read_triplets(v2_dir / "validation.jsonl", args.max_val)
    if args.variant == "mined":
        mined_count = sum(bool(r.get("hard_negative")) for r in train_rows)
        if not mined_count:
            raise ValueError("No mined candidates are available")
    else:
        mined_count = 0
    train_labels = label_map(train_rows)
    val_labels = label_map(val_rows)
    collate_train = make_collator(tokenizer, pad_id, unk_id, checkpoint["max_length"], args.variant == "mined")
    collate_val = make_collator(tokenizer, pad_id, unk_id, checkpoint["max_length"], False)
    loader_train = DataLoader(RowDataset(train_rows), shuffle=True, batch_size=args.batch_size,
                              collate_fn=collate_train, num_workers=0)
    loader_val = DataLoader(RowDataset(val_rows), shuffle=False, batch_size=args.batch_size,
                            collate_fn=collate_val, num_workers=0)

    model = BiGRUEncoderV2(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    out_dir = ROOT / "checkpoints" / "v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"{args.variant}_{'smoke' if args.smoke_test else 'best'}.pt"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite: {output}. Rename or move existing run before rerunning.")

    print(f"Variant: {args.variant} | Device: CPU | Train: {len(train_rows)} | Validation: {len(val_rows)}")
    print(f"Starting checkpoint: {ckpt_path.relative_to(ROOT)} | trained from scratch originally")
    print(f"Unjudged mined candidates used: {mined_count} | mined weight: {args.mined_weight if mined_count else 0}")
    print("Same training triplets/seed as control; only the added mined candidates differ")
    print("Validation is always computed WITHOUT mined candidates, to keep comparisons consistent")
    best_loss = float("inf")
    bad_epochs = 0
    for ep in range(1, args.epochs + 1):
        train_loss, train_acc = epoch(model, loader_train, optimizer, train_labels, args.temperature, args.mined_weight)
        val_loss, val_acc = epoch(model, loader_val, None, val_labels, args.temperature, args.mined_weight)
        print(f"Epoch {ep}/{args.epochs} | train_loss={train_loss:.4f} | train_pairwise={train_acc:.3f} "
              f"| val_loss={val_loss:.4f} | val_pairwise={val_acc:.3f}", flush=True)
        if val_loss < best_loss - 1e-4:
            best_loss, bad_epochs = val_loss, 0
            updated = dict(checkpoint)
            updated.update({"state_dict": model.state_dict(), "best_epoch": ep,
                            "best_val_loss": val_loss, "best_val_pairwise_accuracy": val_acc,
                            "v3_variant": args.variant,
                            "source_checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
                            "v3_mined_weight": args.mined_weight if mined_count else 0.0,
                            "v3_mined_candidates_used": mined_count,
                            "v3_seed": args.seed, "v3_learning_rate": args.learning_rate,
                            "v3_train_sha256": hashlib.sha256(mined_path.read_bytes()).hexdigest()})
            torch.save(updated, output)
            print(f"  Saved: {output.relative_to(ROOT)}", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping triggered")
                break
    print("Held-out V2 test split was never accessed. Do not compare training loss across variants directly.")
    print("Next: evaluate BOTH saved variants on the same validation retrieval benchmark.")


if __name__ == "__main__":
    main()
