"""Offline sequence-length evaluation helpers."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np

from scripts.benchmark_retrieval_phase1a import ROOT, DEFAULT, TOKENIZER, VALIDATION, file_digest
from scripts.v5_common import TRAIN
from src.document_agent.provenance import EmbeddingManifest

PROTOCOL = ROOT / "reports/phase5b/protocol.json"


def protocol():
    plan = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for key, path in (("initialization", DEFAULT), ("training", TRAIN),
                      ("validation", VALIDATION), ("tokenizer", TOKENIZER)):
        if file_digest(path) != plan[key + "_sha256"]:
            raise ValueError(f"Phase 5B input fingerprint changed: {key}")
    return plan


def manifest(saved, checkpoint_sha, cap):
    args = saved["model_args"]
    return EmbeddingManifest(
        architecture="BiGRUEncoderV2", model_version="1", checkpoint_sha256=checkpoint_sha,
        tokenizer_sha256=saved["tokenizer_sha256"], vocabulary_size=args["vocab_size"],
        max_sequence_length=cap, dimensions=args["output_dim"], token_embedding_width=args["embedding_dim"],
        hidden_width=args["hidden_dim"], dropout=args["dropout"], pad_id=args["pad_id"], unk_id=1,
    )


def research_manifest(saved):
    content = sha256()
    for name, tensor in sorted(saved["state_dict"].items()):
        content.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        content.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return replace(manifest(saved, content.hexdigest(), saved["max_length"]),
                   model_version="phase5b-weight-digest-v1")


BANDS = {
    "within_192": lambda n: n <= 192,
    "over_192": lambda n: n > 192,
    "193_to_256": lambda n: 192 < n <= 256,
    "over_256": lambda n: n > 256,
}


def band_gold(gold, lengths):
    return {name: {pid for pid in gold if predicate(lengths[pid])}
            for name, predicate in BANDS.items()}


def recall5(ranking, gold):
    return len(set(ranking[:5]) & gold) / len(gold)


def delta_summary(delta, seed=42):
    values = np.asarray(delta)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (2000, len(values)), replace=True).mean(axis=1)
    return {"queries": len(values), "mean": float(values.mean()), "wins": int(sum(values > 0)),
            "losses": int(sum(values < 0)), "ties": int(sum(values == 0)),
            "paired_query_bootstrap_95": np.quantile(samples, [.025, .975]).tolist()}
