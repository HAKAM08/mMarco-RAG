"""Inference-only and fixed-endpoint benchmark on pinned validation data."""
import argparse
from hashlib import sha256
import itertools
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_retrieval_phase1a import (
    DEFAULT, ROOT, VALIDATION, duration_stats, environment, file_digest, peak_process_memory,
    validation_fixture, write_result,
)
from scripts.benchmark_retrieval_phase2 import complementarity
from scripts.evaluate_embedding_v5 import document_scores, serialized_rankings, study_fixture
from scripts.v5_common import Tokens, embed, load_model, metrics, rank, read_split
from scripts.v5b_common import BANDS, band_gold, delta_summary, manifest, protocol, recall5, research_manifest
from src.document_agent.bm25 import LexicalCache


def subset_scores(ranks, gold, lengths):
    output = {}
    for name in BANDS:
        matching = [(row, labels, band_gold(labels, lengths)[name]) for row, labels in zip(ranks, gold, strict=True)]
        matching = [(row, labels, band) for row, labels, band in matching if band]
        output[name] = {"queries": len(matching), "metrics": metrics([x[0] for x in matching], [x[1] for x in matching])
                        if matching else None,
                        "band_gold_recall_at_5": mean(recall5(row, band) for row, _, band in matching)
                        if matching else None}
    return output


def compare(before, after, gold, lengths):
    changes = [recall5(b, g) - recall5(a, g) for a, b, g in zip(before, after, gold, strict=True)]
    result = {"overall": delta_summary(changes), "subsets": {}}
    for name in BANDS:
        restricted = [(a, b, band_gold(g, lengths)[name], delta)
                      for a, b, g, delta in zip(before, after, gold, changes, strict=True)]
        restricted = [(a, b, g, d) for a, b, g, d in restricted if g]
        result["subsets"][name] = {
            "all_gold": delta_summary([d for _, _, _, d in restricted]),
            "band_gold": delta_summary([recall5(b, g) - recall5(a, g) for a, b, g, _ in restricted]),
        }
    return result


def encode_run(path, cap, queries, corpus, ids, sample, synthetic, *, loader=load_model, verified_manifest=False):
    model, saved = loader(path)
    if path.name == "endpoint.pt" and saved["max_length"] != cap:
        raise ValueError("Endpoint cap does not match frozen configuration")
    tokens = Tokens(cap)
    start = perf_counter()
    passages = embed(model, tokens, corpus)
    passage_seconds = perf_counter() - start
    vectors = embed(model, tokens, queries)
    latencies = []
    with torch.inference_mode():
        for text in sample[:5]:
            model(*tokens.batch([text]))
        for text in sample[::5]:
            tokens.cache.pop(text, None)
            start = perf_counter()
            model(*tokens.batch([text]))
            latencies.append(perf_counter() - start)
    fingerprint = file_digest(path)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5):
        raise ValueError("Invalid query normalization")
    space = (saved["embedding"] if verified_manifest else
             (research_manifest(saved) if path.name == "endpoint.pt" else manifest(saved, fingerprint, cap)).record())
    if path.name == "endpoint.pt" and space != saved.get("embedding"):
        raise ValueError("Endpoint embedding identity failed verification")
    diagnostics = {
        "checkpoint": path.relative_to(ROOT).as_posix(), "embedding": space,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_file_sha256": fingerprint,
        "passage_encode_including_tokenization_seconds": passage_seconds,
        "passages_per_second": len(corpus) / passage_seconds,
        "query_encode_including_tokenization": duration_stats(latencies),
        "query_vector_sha256": sha256(vectors.tobytes()).hexdigest(),
        "passage_vector_sha256": sha256(passages.tobytes()).hexdigest(),
        "checkpoint_bytes": path.stat().st_size,
    }
    if synthetic:
        diagnostics["synthetic"] = document_scores(model, tokens, synthetic[0], synthetic[1])
    return rank(vectors, passages, ids), diagnostics


def run(stage, run_prefix=""):
    plan = protocol()
    validation = read_split(VALIDATION)
    historical, corpus, ids, hist_gold, fixture = validation_fixture(validation, 42, 300)
    groups = {"historical_300": list(range(len(historical)))}
    queries, gold = historical, hist_gold
    if stage == "final":
        queries, _, _, gold, _ = validation_fixture(validation, 42, 0)
        sampled = set(historical)
        groups = {"historical_300": [i for i, q in enumerate(queries) if q in sampled],
                  "supplementary_1654": [i for i, q in enumerate(queries) if q not in sampled]}
    tokenizer = Tokens(384).tokenizer
    lengths = {pid: len(seq.ids) for pid, seq in zip(ids, tokenizer.encode_batch(corpus, add_special_tokens=False))}
    paths = {"V3 Control L192": (DEFAULT, 192), "V3 Control L256": (DEFAULT, 256)}
    synthetic = None
    if stage == "final":
        synthetic = study_fixture()
        paths.update({"V3 Mined": (ROOT / "checkpoints/v3/mined_best.pt", 192),
                      "V5-A": (ROOT / "checkpoints/v5/matched-a/best.pt", 192),
                      "V5-B": (ROOT / "checkpoints/v5/matched-b/best.pt", 192)})
        for seed, cap in itertools.product(plan["training"]["seeds"], plan["training"]["caps"]):
            path = ROOT / f"checkpoints/v5b/{run_prefix}seed{seed}-l{cap}/endpoint.pt"
            saved = torch.load(path, weights_only=True, map_location="cpu")
            if (saved["progress"]["step"] != plan["training"]["fixed_updates"]
                    or saved["config"]["seed"] != seed or saved["config"]["sequence_cap"] != cap):
                raise ValueError("Endpoint differs from frozen training budget")
            paths[f"seed{seed}-l{cap}"] = (path, cap)
    ranks, descriptors = {}, {}
    for name, (path, cap) in paths.items():
        ranks[name], descriptors[name] = encode_run(path, cap, queries, corpus, ids, historical, synthetic)
        print(f"Scored {name}", flush=True)
    if stage == "final":
        chunks = [{"chunk_id": pid, "text": text} for pid, text in zip(ids, corpus)]
        cache = LexicalCache()
        for level in ("L0", "L1"):
            index = cache.index(chunks, config=level)
            ranks["BM25 " + level] = [[row["chunk_id"] for row, _ in index.search(q, chunks, 50)] for q in queries]
    evaluation = {}
    for group, indices in groups.items():
        labels = [gold[i] for i in indices]
        ordered = {name: [rows[i] for i in indices] for name, rows in ranks.items()}
        result = {"metrics": {name: metrics(rows, labels) for name, rows in ordered.items()},
                  "subsets": {name: subset_scores(rows, labels, lengths) for name, rows in ordered.items()},
                  "inference_comparison": compare(ordered["V3 Control L192"], ordered["V3 Control L256"], labels, lengths),
                  "per_query": [{"id": sha256(queries[i].encode()).hexdigest(), "gold": sorted(gold[i]),
                                 "ranks": {name: ranks[name][i][:10] for name in ordered}}
                                for i in indices]}
        if stage == "final":
            result["pairs"] = {}
            for seed in plan["training"]["seeds"]:
                a, b = (ordered[f"seed{seed}-l{cap}"] for cap in (192, 256))
                result["pairs"][seed] = compare(a, b, labels, lengths)
            result["seed_aggregate"] = {}
            for cap in (192, 256):
                summaries = [result["metrics"][f"seed{seed}-l{cap}"] for seed in plan["training"]["seeds"]]
                result["seed_aggregate"][cap] = {key: {"mean": mean(row[key] for row in summaries),
                                                       "sample_std": stdev(row[key] for row in summaries)}
                                                  for key in summaries[0]}
            deltas = [result["pairs"][seed]["overall"]["mean"] for seed in plan["training"]["seeds"]]
            average_query_deltas = [
                mean(recall5(ordered[f"seed{s}-l256"][j], g) - recall5(ordered[f"seed{s}-l192"][j], g)
                     for s in plan["training"]["seeds"]) for j, g in enumerate(labels)]
            result["paired_seed_aggregate"] = {"mean": mean(deltas), "sample_std": stdev(deltas),
                                               "fixed_seeds_query_bootstrap": delta_summary(average_query_deltas)}
            result["paired_band_aggregate"] = {}
            for name in BANDS:
                band = [band_gold(g, lengths)[name] for g in labels]
                indices_in_band = [i for i, judged in enumerate(band) if judged]
                if not indices_in_band:
                    continue
                restricted = [mean(recall5(ordered[f"seed{s}-l256"][i], band[i])
                                   - recall5(ordered[f"seed{s}-l192"][i], band[i])
                                   for s in plan["training"]["seeds"]) for i in indices_in_band]
                seed_deltas = [result["pairs"][seed]["subsets"][name]["band_gold"]["mean"]
                               for seed in plan["training"]["seeds"]]
                result["paired_band_aggregate"][name] = {
                    "band_gold": delta_summary(restricted),
                    "all_gold": delta_summary([average_query_deltas[i] for i in indices_in_band]),
                    "band_gold_sample_seed_std": stdev(seed_deltas),
                }
            lexical = serialized_rankings(ordered["BM25 L0"])
            result["complementarity"] = {
                name: {k: complementarity(lexical, serialized_rankings(rows), labels, k)
                       for k in (5, 10, 20, 50)} for name, rows in ordered.items() if not name.startswith("BM25")}
        evaluation[group] = result
    return {"status": "complete", "stage": stage, "fixture": fixture, "software": environment(),
            "process_peak_memory": peak_process_memory(), "models": descriptors, "evaluation": evaluation,
            "synthetic_fixture_sha256": synthetic[2] if synthetic else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inference", "final"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-prefix", default="")
    args = parser.parse_args()
    if args.run_prefix and not all(char.isascii() and (char.isalnum() or char in "_-") for char in args.run_prefix):
        parser.error("Run prefix must contain only letters, digits, underscores or hyphens")
    torch.set_num_threads(2)
    write_result(args.output, run(args.stage, args.run_prefix))


if __name__ == "__main__":
    main()
