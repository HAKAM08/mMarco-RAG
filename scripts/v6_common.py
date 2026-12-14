"""Shared model factories and identities for the Phase 6 research scripts."""
from dataclasses import asdict
from hashlib import sha256
import json

import torch

from scripts.acquire_mmarco_v5c import sha
from scripts.benchmark_retrieval_phase1a import TOKENIZER
from src.document_agent.provenance import EmbeddingManifest
from src.model.encoder_v2 import BiGRUEncoderV2
from src.model.transformer_v6 import TransformerEncoderV6

MODELS = {"bigru": BiGRUEncoderV2, "transformer": TransformerEncoderV6,
          "transformer-compact": TransformerEncoderV6}
CONFIGS = {
    "bigru": dict(vocab_size=8000, pad_id=0, embedding_dim=64, hidden_dim=64, output_dim=128, dropout=.2),
    "transformer": dict(vocab_size=8000, pad_id=0, max_length=192, width=128, layers=2, heads=4,
                        feedforward=256, output_dim=128, dropout=.2),
}
CONFIGS["transformer-compact"] = CONFIGS["transformer"] | {"width": 64, "feedforward": 128}


def weight_digest(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def embedding_record(architecture, config, weights, tokenizer_sha):
    transformer = MODELS[architecture] is TransformerEncoderV6
    return EmbeddingManifest(
        architecture=MODELS[architecture].__name__, model_version="v6-research-weights-v1",
        checkpoint_sha256=weight_digest(weights), tokenizer_sha256=tokenizer_sha,
        vocabulary_size=config["vocab_size"], max_sequence_length=192, dimensions=config["output_dim"],
        token_embedding_width=config["width"] if transformer else config["embedding_dim"],
        hidden_width=config["width"] if transformer else config["hidden_dim"], dropout=config["dropout"],
        pad_id=config["pad_id"], unk_id=1,
    ).record()


def load_v6(path, *, initialization="random"):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    architecture = saved["architecture"]
    if (architecture not in CONFIGS or saved["max_length"] != 192 or saved["tokenizer_sha256"] != sha(TOKENIZER)
            or saved["model_args"] != CONFIGS[architecture] or saved.get("initialization") != initialization):
        raise ValueError("Incompatible Phase 6 checkpoint configuration")
    record = embedding_record(architecture, saved["model_args"], saved["state_dict"], saved["tokenizer_sha256"])
    if record != saved["embedding"]:
        raise ValueError("Checkpoint embedding identity mismatch")
    model = MODELS[architecture](**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved
