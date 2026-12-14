"""Measure identical CPU passage batches across Phase 6C architectures."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from scripts.acquire_mmarco_v5c import publish_json, workdir
from scripts.benchmark_retrieval_phase1a import ROOT, validation_fixture
from scripts.train_embedding_v5c import checked_paths
from scripts.v5_common import Tokens
from scripts.v6_common import load_v6
from scripts.verify_mmarco_v5c import records


@torch.inference_mode()
def measure(models, texts):
    tokens = Tokens(192)
    started = perf_counter()
    tokens.add(texts)
    tokenization_seconds = perf_counter() - started
    selected = {}
    for label, lower, upper in (("short", 1, 64), ("medium", 65, 128), ("long", 129, 192)):
        group = [text for text in texts if lower <= len(tokens.cache[text]) <= upper][:128]
        if group:
            selected[label] = group
    results = {}
    for label, group in selected.items():
        results[label] = {}
        for size in (1, 16, 64):
            batches = [tokens.batch(group[i:i + size]) for i in range(0, len(group), size)]
            timings = {}
            for name, model in models.items():
                model(*batches[0])
                samples = []
                for _ in range(3):
                    started = perf_counter()
                    for batch in batches:
                        model(*batch)
                    samples.append(perf_counter() - started)
                rate = len(group) / median(samples)
                timings[name] = {"seconds": samples, "passages_per_second": rate,
                                 "estimated_index_seconds": {n: n / rate for n in (1000, 10000, 100000)}}
            results[label][size] = {"passages": len(group), "models": timings}
    return {"tokenization_seconds": tokenization_seconds, "tokenized_passages": len(texts),
            "weights_bytes": {name: sum(p.numel() * p.element_size() for p in model.parameters())
                              for name, model in models.items()},
            "forward_only": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-run", default="full-transformer-compact-d100-s44")
    args = parser.parse_args()
    torch.set_num_threads(2)
    _, dev, _ = checked_paths(workdir("frozen-pools"), "D100")
    _, texts, *_ = validation_fixture(list(records(dev)), 42, 0)
    runs = {"bigru": "full-bigru-d100", "transformer": "full-transformer-d100",
            "transformer-compact": args.compact_run}
    models = {}
    for architecture, run in runs.items():
        checkpoint = ROOT / "checkpoints/v6" / run / "endpoint.pt"
        if checkpoint.resolve().parent.parent != ROOT / "checkpoints/v6":
            parser.error("Invalid research run path")
        model, saved = load_v6(checkpoint)
        if saved["architecture"] != architecture:
            raise ValueError("Unexpected benchmark architecture")
        models[architecture] = model
    publish_json(args.output, measure(models, texts))


if __name__ == "__main__":
    main()
