"""Measure the untrained attention pooling diagnostic and architecture sizes."""
import argparse
from pathlib import Path

import torch

from scripts.attention_embedding_v5b import AttentionBiGRU
from scripts.benchmark_retrieval_phase1a import write_result
from scripts.v5_common import Tokens, load_model, read_split, VALIDATION
from scripts.v5b_common import protocol
from src.model.encoder_v2 import BiGRUEncoderV2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol()
    baseline, checkpoint = load_model()
    config = checkpoint["model_args"]
    attention = AttentionBiGRU(**config)
    missing, unexpected = attention.load_state_dict(baseline.state_dict(), strict=False)
    if set(missing) != {"scorer.weight", "scorer.bias"} or unexpected:
        raise ValueError("Shared weights mismatch")
    baseline.eval()
    attention.eval()
    batch = Tokens(192).batch([row["positive"] for row in read_split(VALIDATION)[:64]])
    with torch.inference_mode():
        vectors, weights = attention.encode_with_attention(*batch)
        difference = (vectors - baseline(*batch)).abs().max().item()
        valid = torch.arange(weights.shape[1])[None, :] < batch[1][:, None]
        entropy = -(weights * weights.clamp_min(1e-30).log()).sum(dim=1)
    sizes = {}
    for name, model in (("mean", baseline), ("attention", attention),
                        ("hidden128", BiGRUEncoderV2(**(config | {"hidden_dim": 128}))),
                        ("token128", BiGRUEncoderV2(**(config | {"embedding_dim": 128}))),
                        ("output256", BiGRUEncoderV2(**(config | {"output_dim": 256})))):
        sizes[name] = sum(p.numel() for p in model.parameters())
    write_result(args.output, {
        "trainable_parameters": sizes, "uniform_initialization_max_abs_vector_difference": difference,
        "max_pad_attention": weights[~valid].max().item(),
        "max_entropy_difference_from_log_length": (entropy - batch[1].float().log()).abs().max().item(),
        "sample": "first 64 pinned validation positives", "attention_training": "deferred",
    })


if __name__ == "__main__":
    main()
