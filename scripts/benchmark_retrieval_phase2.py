"""Offline Phase 2 experiment over the fixed repository validation file."""
from __future__ import annotations

import argparse
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from datetime import datetime, timezone

import numpy as np
import torch

from benchmark_retrieval_phase1a import (
    ROOT, VALIDATION, digest, duration_stats, environment, file_digest,
    load_rows, metrics, peak_process_memory, stable_rank, validation_fixture, write_result,
)
from src.document_agent.bm25 import BM25Index, LEXICAL_CONFIGS, LexicalCache, rank_bm25, rank_vectors
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.hybrid import reciprocal_rank_fusion
from src.document_agent.store import LocalStore, compatible_chunks

DEPTHS = (5, 10, 20, 50, 100)
GRID = tuple(product((0.50, 0.70, 0.85, 0.95), (10, 30, 60), (10, 20, 50, 100)))
SEED = 42
REFERENCE = ROOT / "reports/phase1b/validation_20261202T235529Z_94bec746.json"


def timed(call, samples):
    start = perf_counter()
    value = call()
    samples.append(perf_counter() - start)
    return value


def ids(ranked):
    return [row["chunk_id"] for row, _ in ranked]


def quality(rankings, gold):
    return metrics([ids(r) for r in rankings], gold)


def recall(rank, gold, k=5):
    return len(set(ids(rank[:k])) & gold) / len(gold)


def paired(reference, candidate, gold, *, bootstrap=False):
    before = np.array([recall(r, g) for r, g in zip(reference, gold)])
    after = np.array([recall(r, g) for r, g in zip(candidate, gold)])
    delta = after - before
    result = {"improved": int(sum(delta > 0)), "worsened": int(sum(delta < 0)),
              "unchanged": int(sum(delta == 0)), "delta_recall_at_5": float(delta.mean()),
              "per_query_recall_at_5": after.tolist()}
    if bootstrap:
        rng = np.random.default_rng(SEED)
        replicates = [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)]
        result["paired_bootstrap_95"] = np.quantile(replicates, (0.025, 0.975)).tolist()
    return result


def complementarity(lexical, dense, gold, k):
    rows = []
    for lr, dr, relevant in zip(lexical, dense, gold):
        l, d = set(ids(lr[:k])), set(ids(dr[:k]))
        lg, dg = l & relevant, d & relevant
        union = lg | dg
        rows.append((len(lg) / len(relevant), len(dg) / len(relevant),
                     bool(lg), bool(dg), len(lg - dg), len(dg - lg),
                     len(l | d), bool(union), len(union) / len(relevant),
                     min(5, len(union)) / len(relevant)))
    l, d, lh, dh, ul, ud, size, hit, coverage, oracle = map(np.array, zip(*rows))
    return {"lexical_recall": l.mean(), "dense_recall": d.mean(),
            "lexical_hit": lh.mean(), "dense_hit": dh.mean(),
            "lexical_only": int(sum(lh & ~dh)), "dense_only": int(sum(dh & ~lh)),
            "both": int(sum(lh & dh)), "neither": int(sum(~lh & ~dh)),
            "unique_lexical_gold": int(sum(ul)), "unique_dense_gold": int(sum(ud)),
            "mean_union_size": size.mean(), "oracle_union_hit": hit.mean(),
            "oracle_union_recall": coverage.mean(), "oracle_recall_at_5": oracle.mean()}


def fused_ranks(lexical, dense, config, samples=None):
    weight, constant, depth = config
    result = []
    for l, d in zip(lexical, dense):
        start = perf_counter()
        fused = reciprocal_rank_fusion(
            l, d, lexical_weight=weight, dense_weight=1-weight, constant=constant,
            lexical_depth=depth, dense_depth=depth, top_k=10)
        if samples is not None:
            samples.append(perf_counter() - start)
        result.append([(row, score) for row, score, _ in fused])
    return result


def evaluate_v4(embedder, queries, passages, pids, gold):
    from benchmark_retrieval_phase1a import (
        RERANKER, JointBiGRUReranker, bm25_matrix, merge_rankings, reranker_scores, tokenize_texts,
    )

    saved = torch.load(RERANKER, map_location="cpu", weights_only=True)
    if saved["tokenizer_sha256"] != embedder.manifest.tokenizer_sha256:
        raise ValueError("V4 tokenizer mismatch")
    model = JointBiGRUReranker(**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    lexical = bm25_matrix(queries, passages)
    pools = list(stable_rank(lexical, 20))
    tokens = tokenize_texts(embedder.tokenizer, queries + sorted({passages[i] for r in pools for i in r}))
    start = perf_counter()
    logits = reranker_scores(model, queries, passages, pools, tokens, saved["sep_id"],
                             saved["model_args"]["pad_id"], saved["max_query"], saved["max_pair"], 32)
    seconds = perf_counter() - start
    return {"checkpoint_sha256": file_digest(RERANKER), "pool": 20, "batch": 32,
            "pairs": 20*len(queries), "logit_seconds": seconds,
            "metrics": {str(alpha): metrics(
                [[pids[i] for i in r] for r in stable_rank(merge_rankings(lexical, pools, logits, alpha), 10)],
                gold) for alpha in (0.0, 0.1, 1.0)}}


def dense_matrix_rank(embedder, passages, queries, chunks):
    query_vectors = np.asarray(embedder.encode(queries), dtype=np.float64)
    passage_vectors = np.asarray(passages, dtype=np.float64)
    # Float64 accumulates dot products of float32 operands. The serving scorer
    # uses Python float accumulation and sorts tied scores by ordinal chunk ID.
    scores = query_vectors @ passage_vectors.T
    order = stable_rank(scores, 100)
    return [[(chunks[int(i)], float(row[i])) for i in rank] for row, rank in zip(scores, order)]


def local_timings(store, queries):
    cache = LexicalCache()
    before, after, snapshot_times, lookup_times = [], [], [], []
    original_components = []
    for q in queries:
        timed(lambda: rank_bm25(q, store.all_chunks(include_embeddings=False), 10), before)
    cache.search(queries[0], store.all_chunks(include_embeddings=False), 10)
    for q in queries:
        start = perf_counter()
        chunks = timed(lambda: store.all_chunks(include_embeddings=False), snapshot_times)
        index = timed(lambda: cache.index(chunks), lookup_times)
        breakdown = {}
        index.search(q, chunks, 10, timing=breakdown)
        original_components.append(breakdown)
        after.append(perf_counter() - start)
    return {"local_e2e_original": duration_stats(before), "local_e2e_cached": duration_stats(after),
            "local_snapshot": duration_stats(snapshot_times), "cache_lookup": duration_stats(lookup_times),
            "scoring_median_ms": float(np.median([s["scoring_ms"] for s in original_components])),
            "sorting_median_ms": float(np.median([s["sorting_ms"] for s in original_components]))}


def run(report, with_v4):
    data = load_rows(VALIDATION)
    qs, passages, pids, gold, fixture = validation_fixture(data, SEED, 300)
    all_qs, _, _, all_gold, _ = validation_fixture(data, SEED, 0)
    development_set = set(qs)
    holdback = [(q, g) for q, g in zip(all_qs, all_gold) if q not in development_set]
    extra_qs, extra_gold = map(list, zip(*holdback))
    report["dataset"] = fixture | {"file_sha256": file_digest(VALIDATION),
                                   "reference_artifact_sha256": file_digest(REFERENCE)}
    report["development_query_ids"] = [digest(q) for q in qs]
    chunks = [dict(chunk_id=pid, text=text, document_id="fixture", filename="validation",
                   page=i+1, chunk_index=0)
              for i, (pid, text) in enumerate(zip(pids, passages))]
    print("Historical parity and lexical variants", flush=True)
    original_times, warm_times, cold = [], [], []
    original = [timed(lambda: rank_bm25(q, chunks, 100), original_times) for q in qs]
    cache = LexicalCache()
    cold_index = timed(lambda: cache.index(chunks), cold)
    l0 = [timed(lambda: cache.search(q, chunks, 100), warm_times) for q in qs]
    assert original == l0, "L0 ordered results or exact scores changed"
    report["bm25_per_query_recall_at_5"] = [recall(rank, g) for rank, g in zip(l0, gold)]
    ref = json.loads(REFERENCE.read_bytes())
    assert all(ref["application"]["BM25"]["metrics"][k] == v for k, v in quality(l0, gold).items())
    reconstruction = []
    timed(lambda: cache.index([dict(r, generation_id="replacement") for r in chunks]), reconstruction)
    report["bm25_optimization"] = {
        "exact_parity_queries_at_100": len(qs), "original": duration_stats(original_times),
        "warm_snapshot_preloaded": duration_stats(warm_times),
        "cold_ms": cold[0] * 1000, "rebuild_ms": reconstruction[0] * 1000,
        "cold_components_ms": cold_index.build_ms, "estimated_index_bytes": cold_index.bytes,
    }
    lexical = {"L0": l0}
    lexical_summary = report["lexical"] = {"L0": {"metrics": quality(l0, gold)}}
    for config in LEXICAL_CONFIGS[1:]:
        index = BM25Index(chunks, config)
        samples = []
        lexical[config] = [timed(lambda: index.search(q, chunks, 100), samples) for q in qs]
        lexical_summary[config] = {"metrics": quality(lexical[config], gold),
                                   "build_ms": index.build_ms, "search": duration_stats(samples),
                                   "paired": paired(l0, lexical[config], gold)}

    print("Compatible dense snapshot and candidate depths", flush=True)
    embedder = CustomEmbedder(ROOT)
    manifest = embedder.manifest
    report["embedding_manifest"] = manifest.record()
    vectors = embedder.encode(passages)
    with TemporaryDirectory() as folder:
        store = LocalStore(Path(folder) / "pfa.json")
        store.put_document("fixture", [dict(row, embedding=v) for row, v in zip(chunks, vectors)], manifest)
        snapshot = sorted(store.dense_chunks(manifest), key=lambda row: row["chunk_id"])
        assert ids([(r, 0) for r in snapshot]) == pids
        report["bm25_optimization"].update(local_timings(store, qs[::10]))
    # Both offline rankings use the same canonical fixture passage rows. The
    # encoded corpus has already passed validation in the versioned snapshot.
    dense = dense_matrix_rank(embedder, vectors, qs, chunks)
    assert all(ref["application"]["V3 Control"]["metrics"][k] == v for k, v in quality(dense, gold).items())
    report["dense"] = {"metrics": quality(dense, gold)}
    for weight, control in ((1, l0), (0, dense)):
        assert [ids(r) for r in fused_ranks(l0, dense, (weight, 10, 100))] == [
            ids(r[:10]) for r in control]
    # A separate bounded real scorer run measures depth costs independently of
    # the batched offline score matrix and reuses each encoded query.
    timing_queries = qs[::25]
    encoded = embedder.encode(timing_queries)
    report["depth_latency"] = {}
    for k in DEPTHS:
        lex_ms, dense_ms = [], []
        for index, (q, vector) in enumerate(zip(timing_queries, encoded)):
            timed(lambda: cold_index.search(q, chunks, k), lex_ms)
            actual = timed(lambda: rank_vectors(vector, snapshot, k), dense_ms)
            assert ids(actual) == ids(dense[index * 25][:k])
        report["depth_latency"][str(k)] = {"lexical": duration_stats(lex_ms), "dense": duration_stats(dense_ms)}
    report["complementarity"] = {name: {str(k): complementarity(ranks, dense, gold, k)
                                        for k in DEPTHS} for name, ranks in lexical.items()}

    print("Fixed RRF grid and supplementary development check", flush=True)
    grid_rows = []
    for config in GRID:
        start = perf_counter()
        samples = []
        candidate = fused_ranks(l0, dense, config, samples)
        grid_rows.append({"config": list(config), "metrics": quality(candidate, gold),
                          "fusion_batch_seconds": perf_counter()-start,
                          "fusion_only": duration_stats(samples),
                          "candidate_coverage": report["complementarity"]["L0"][str(config[2])],
                          "paired": paired(l0, candidate, gold)})
    report["grid"] = grid_rows
    selected = max(grid_rows, key=lambda r: tuple(r["metrics"][key]
                                                for key in ("Recall@5", "MRR@10", "nDCG@10")))
    frozen = tuple(selected["config"])
    report["selection"] = {"config": frozen, "metrics": selected["metrics"],
                           "paired": paired(l0, fused_ranks(l0, dense, frozen), gold, bootstrap=True)}
    extra_lex = [cold_index.search(q, chunks, 100) for q in extra_qs]
    extra_dense = dense_matrix_rank(embedder, vectors, extra_qs, chunks)
    extra_fused = fused_ranks(extra_lex, extra_dense, frozen)
    # Apply the best independent lexical variant once on the same supplementary cohort.
    lexical_winner = max(lexical_summary, key=lambda name: tuple(lexical_summary[name]["metrics"][key]
                                            for key in ("Recall@5", "MRR@10", "nDCG@10")))
    variant_index = BM25Index(chunks, lexical_winner)
    extra_variant = [variant_index.search(q, chunks, 100) for q in extra_qs]
    report["supplementary"] = {"questions": len(extra_qs), "query_ids": [digest(q) for q in extra_qs],
                               "bm25": quality(extra_lex, extra_gold),
                               "bm25_per_query_recall_at_5": [recall(r, g) for r, g in zip(extra_lex, extra_gold)],
                               "lexical_variant": {"config": lexical_winner, "metrics": quality(extra_variant, extra_gold),
                                                   "paired": paired(extra_lex, extra_variant, extra_gold, bootstrap=True)},
                               "selected": quality(extra_fused, extra_gold),
                               "paired": paired(extra_lex, extra_fused, extra_gold, bootstrap=True)}
    # Time the complete compute path (snapshot already acquired) on 12 questions.
    samples = []
    cache.index(snapshot)
    for q in timing_queries:
        start = perf_counter()
        vector = embedder.encode([q])[0]
        manifest.validate(vector)
        l = cache.search(q, snapshot, frozen[2])
        d = rank_vectors(vector, compatible_chunks(snapshot, manifest), frozen[2])
        fused_ranks([l], [d], frozen)
        samples.append(perf_counter()-start)
    report["selected_e2e_preloaded"] = duration_stats(samples)
    if with_v4:
        print("Limited historical V4 comparison", flush=True)
        report["historical_v4"] = evaluate_v4(embedder, qs, passages, pids, gold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-v4", action="store_true")
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "42":
        raise SystemExit("Set PYTHONHASHSEED=42 before running this benchmark")
    torch.set_num_threads(4)
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    output = ROOT / "reports/phase2" / f"validation_{run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"run_id": run_id, "started_utc": started.isoformat(), "status": "running",
              "seed": SEED, "candidate_depths": DEPTHS, "fixed_grid": GRID,
              "timing": "perf_counter, serial warm cache, local JSON E2E on 30 queries, depth costs on 12",
              "environment": environment(), "with_v4": args.with_v4}
    try:
        run(report, args.with_v4)
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["peak_process_memory"] = peak_process_memory()
        write_result(output, report)
        print(output, flush=True)


if __name__ == "__main__":
    main()
