"""Pinned Phase 5A inputs and CPU-only experiment utilities."""
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts.benchmark_retrieval_phase1a import DEFAULT, ROOT, TOKENIZER, VALIDATION, file_digest, metrics, stable_rank
from scripts.train_v3_experiment import label_map, normalize, read_triplets
from src.model.encoder_v2 import BiGRUEncoderV2

TRAIN = ROOT / "data/processed/v2/train.jsonl"
FIELDS = ("query", "positive", "negative")


def split_overlap(train, validation):
    return {
        "queries": len({normalize(row["query"]) for row in train}
                       & {normalize(row["query"]) for row in validation}),
        "passages": len({normalize(row[key]) for row in train for key in FIELDS[1:]}
                        & {normalize(row[key]) for row in validation for key in FIELDS[1:]}),
    }


def read_split(path):
    path = Path(path).resolve()
    if path not in (TRAIN.absolute(), VALIDATION.absolute()):
        raise ValueError("Only the pinned V2 training and validation files are authorized")
    return read_triplets(path)


def data():
    train, validation = (read_split(path) for path in (TRAIN, VALIDATION))
    overlap = split_overlap(train, validation)
    if len(train) != 16000 or len(validation) != 2000 or any(overlap.values()):
        raise ValueError(f"Unexpected split counts or cross-split overlap: {overlap}")
    return train, validation


def load_model(path=DEFAULT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["tokenizer_sha256"] != file_digest(TOKENIZER):
        raise ValueError("Checkpoint tokenizer fingerprint mismatch")
    model = BiGRUEncoderV2(**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    return model, saved


class Tokens:
    def __init__(self, max_length):
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        self.pad = self.tokenizer.token_to_id("[PAD]")
        self.unk = self.tokenizer.token_to_id("[UNK]")
        self.max_length = max_length
        self.cache = {}

    def add(self, texts):
        missing = list(dict.fromkeys(text for text in texts if text not in self.cache))
        for start in range(0, len(missing), 1024):
            group = missing[start:start + 1024]
            encoded = self.tokenizer.encode_batch(group, add_special_tokens=False)
            for text, seq in zip(group, encoded, strict=True):
                self.cache[text] = torch.tensor(seq.ids[:self.max_length] or [self.unk], dtype=torch.long)

    def batch(self, texts):
        self.add(texts)
        ids = [self.cache[text] for text in texts]
        lengths = torch.tensor([len(seq) for seq in ids], dtype=torch.long)
        return torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=self.pad), lengths

    def triplets(self, rows):
        return [self.batch([row[key] for row in rows]) for key in FIELDS]


@torch.inference_mode()
def embed(model, tokens, texts, batch_size=64):
    model.eval()
    return torch.cat([model(*tokens.batch(texts[start:start + batch_size]))
                      for start in range(0, len(texts), batch_size)]).numpy()


def rank(query, passages, ids, depth=50):
    indexes = stable_rank(query @ passages.T, depth)
    return np.asarray(ids)[indexes].tolist()


def masks(rows, labels):
    """V3 relevance masks and candidate signatures, with the historic P|N layout."""
    count = len(rows)
    if count == 0:
        raise ValueError("Contrastive batch is empty")
    p = [normalize(row["positive"]) for row in rows]
    n = [normalize(row["negative"]) for row in rows]
    relevant = [labels.get(normalize(row["query"]), set()) for row in rows]
    positives = torch.tensor([[text in gold for text in p] + [False] * count for gold in relevant])
    allowed = torch.tensor([[True] * count + [text not in gold for text in n] for gold in relevant])
    if not positives[:, :count].diag().all():
        raise ValueError("Each anchor must have its own annotated positive")
    return positives, allowed, p + n


def passage_weights(allowed, signatures):
    """Sum eligible weights to one per passage per anchor."""
    groups = {}
    for index, text in enumerate(signatures):
        groups.setdefault(text, []).append(index)
    weights = torch.zeros(allowed.shape, device=allowed.device)
    for columns in groups.values():
        if len(columns) > 1:
            counts = allowed[:, columns].sum(dim=1).clamp(min=1)
            weights[:, columns] = -counts.float().log()[:, None]
    return weights


def deduplicated_loss(q, p, n, positives, allowed, signatures, temperature):
    if (q.ndim != 2 or q.shape != p.shape or q.shape != n.shape or q.shape[0] == 0
            or positives.shape != (len(q), 2 * len(q)) or allowed.shape != positives.shape
            or len(signatures) != 2 * len(q) or not positives.any(dim=1).all()
            or (positives & ~allowed).any() or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid contrastive embeddings, masks or temperature")
    logits = torch.cat((q @ p.T, q @ n.T), dim=1) / temperature
    logits = logits + passage_weights(allowed, signatures).to(logits.dtype)
    log_all = torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), dim=1)
    log_positive = torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1)
    return (log_all - log_positive).mean()


def batch_order(size, seed, epoch):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
