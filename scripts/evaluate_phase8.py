"""Evaluate allowlisted models against frozen development and synthetic fixtures."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.acquire_mmarco_v5c import workdir
from scripts.benchmark_retrieval_phase1a import ROOT, metrics, peak_process_memory, validation_fixture
from scripts.evaluate_embedding_v5 import study_fixture
from scripts.evaluate_rag_phase3 import coverage
from scripts.evaluate_rag_phase4 import controlled_answer
from scripts.train_embedding_v5c import checked_paths
from scripts.verify_mmarco_v5c import records
from src.document_agent.bm25 import BM25Index
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.hybrid import reciprocal_rank_fusion
from src.document_agent.model_registry import ModelRegistry
from src.document_agent.research_routing import LEXICAL_WEIGHT, needs_expansion


def evaluate(rows, queries, gold=None, cases=None):
    registry = ModelRegistry(ROOT, lru_cache(maxsize=1)(lambda: CustomEmbedder(ROOT)))
    names = ("v3-control", "v7-bigru", "v7-compact")
    profiles, matrices, query_vectors, encode_ms = {}, {}, {}, {}
    for name in names:
        t = perf_counter()
        registry.encode(name, [queries[0]])
        cold = perf_counter() - t
        t = perf_counter()
        matrices[name] = np.asarray(registry.encode(name, [row["text"] for row in rows]), dtype=np.float32)
        profiles[name] = {"cold_seconds": cold, "passages_per_second": len(rows) / (perf_counter() - t)}
        query_vectors[name], encode_ms[name] = [], []
        for query in queries:
            t = perf_counter()
            query_vectors[name].append(np.asarray(registry.encode(name, [query])[0], dtype=np.float32))
            encode_ms[name].append((perf_counter() - t) * 1000)
    lexical = {key: BM25Index(rows, key) for key in ("L0", "L1")}
    rankings, timings, unions = defaultdict(list), defaultdict(list), defaultdict(list)
    route_usage, evidence = defaultdict(int), defaultdict(int)
    controlled = defaultdict(list)
    for i, query in enumerate(queries):
        branches = {}
        for key, index in lexical.items():
            t = perf_counter()
            branches[key] = index.search(query, rows, 20)
            timings[key].append((perf_counter() - t) * 1000)
        for name in names:
            t = perf_counter()
            scores = matrices[name] @ query_vectors[name][i]
            order = np.argsort(-scores, kind="stable")[:20]
            branches[name] = [(rows[j], float(scores[j])) for j in order]
            timings[name].append((perf_counter() - t) * 1000 + encode_ms[name][i])
        for name, items in branches.items():
            rankings[name].append([row for row, _ in items])
        for key in lexical:
            for name in names[1:]:
                left, right = branches[key], branches[name]
                if gold:
                    union = {row["chunk_id"] for row, _ in left + right}
                    unions[f"{key}+{name}"].append(len(union & gold[i]) / len(gold[i]))
                    lset = {row["chunk_id"] for row, _ in left[:5]}
                    dset = {row["chunk_id"] for row, _ in right[:5]}
                    evidence[f"{key}+{name}:lexical_exclusive@5"] += len((lset-dset) & gold[i])
                    evidence[f"{key}+{name}:dense_exclusive@5"] += len((dset-lset) & gold[i])
                for weight in (.5, .85, .95):
                    t = perf_counter()
                    fused = reciprocal_rank_fusion(left, right, lexical_weight=weight,
                                                   dense_weight=1-weight, constant=10,
                                                   lexical_depth=20, dense_depth=20, top_k=10)
                    strategy = f"{key}+{name}:{weight}"
                    rankings[strategy].append([row for row, _, _ in fused])
                    timings[strategy].append(timings[key][-1] + timings[name][-1] + (perf_counter()-t)*1000)
                t = perf_counter()
                keys = {row["chunk_id"] for row, _ in left[:5]}
                expanded = left[:5] + [item for item in right if item[0]["chunk_id"] not in keys]
                strategy = f"{key}+{name}:lexical_first"
                rankings[strategy].append([row for row, _ in expanded[:10]])
                timings[strategy].append(timings[key][-1] + timings[name][-1] + (perf_counter()-t)*1000)
        t = perf_counter()
        expand, reason = needs_expansion(query, branches["L0"])
        routing_ms = (perf_counter()-t)*1000
        route_usage[reason] += 1
        for name in names[1:]:
            branch = f"L0+{name}:{LEXICAL_WEIGHT}" if expand else "L0"
            rankings[f"adaptive:{name}"].append(rankings[branch][-1])
            timings[f"adaptive:{name}"].append(timings[branch][-1] + routing_ms)
        t = perf_counter()
        fused = reciprocal_rank_fusion(branches[names[1]], branches[names[2]], lexical_weight=.5,
                                       dense_weight=.5, constant=10, lexical_depth=20, dense_depth=20, top_k=20)
        all_branches = reciprocal_rank_fusion(branches["L0"], [(row, score) for row, score, _ in fused],
                                              lexical_weight=LEXICAL_WEIGHT, dense_weight=1-LEXICAL_WEIGHT,
                                              constant=10, lexical_depth=20, dense_depth=20, top_k=10)
        rankings["all_branches"].append([row for row, _, _ in all_branches])
        timings["all_branches"].append(sum(timings[n][-1] for n in ("L0", *names[1:])) + (perf_counter()-t)*1000)
        if cases:
            case = cases[i]
            labels = [label | {"evidence_group": label.get("evidence_group", str(j))}
                      for j, label in enumerate(case["evidence"])]
            adaptive = rankings["adaptive:v7-compact"][-1]
            chosen = {row["chunk_id"] for row in adaptive}
            extra = [row for row, _ in branches["L1"] if row["chunk_id"] not in chosen]
            recovery = needs_expansion(query, [(row, 0.) for row in adaptive])[0]
            for design, ranked in {
                "A_fixed_L0": rankings["L0"][-1],
                "B_fixed_compact_hybrid": rankings["L0+v7-compact:0.95"][-1],
                "C_adaptive_compact": adaptive,
                "D_adaptive_compact_with_recovery": adaptive + extra if recovery else adaptive,
            }.items():
                outcome = controlled_answer(case, labels, [(row, 0.) for row in ranked], len(rows))
                outcome.update(question_id=case["question_id"], retrieval_rounds=1 + int(recovery and design.startswith("D")))
                controlled[design].append(outcome)
    results = {}
    for name, ranked in rankings.items():
        ms = timings[name]
        result = {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
        if gold:
            result.update(metrics([[row["chunk_id"] for row in order] for order in ranked], gold))
        else:
            for k in (1, 3, 5, 10):
                rates = [coverage(order[:k], [label | {"evidence_group": label.get("evidence_group", str(i))}
                                              for i, label in enumerate(case["evidence"])], "text")
                         for order, case in zip(ranked, cases, strict=True) if case["evidence"]]
                result[f"evidence_group_recall@{k}"] = float(np.mean(rates))
        results[name] = result
    controlled_results = {}
    for design, outcomes in controlled.items():
        def average(key, subset):
            values = [item[key] for item in subset if item[key] is not None]
            return float(np.mean(values)) if values else None

        unsupported = [row for row in outcomes if not row["answerable"]]
        controlled_results[design] = {
            **{key: average(key, outcomes) for key in ("claim_citation_coverage", "citation_precision",
                                                      "citation_completeness", "retrieval_rounds")},
            "unsupported_abstention": float(np.mean([r["answer_status"] == "insufficient_evidence" for r in unsupported])),
            "all_citation_identifiers_valid": all(r["citation_identifiers_valid"] for r in outcomes),
            "median_scripted_answer_ms": float(np.median([r["timings"]["total_ms"] for r in outcomes])),
            "cases": outcomes,
        }
    return {"queries": len(queries), "passages": len(rows), "profiles": profiles, "ranked": results,
            "oracle_union_recall_at_depth_20_each": {name: float(np.mean(values)) for name, values in unions.items()},
            "route_reasons": dict(route_usage), "exclusive_relevant_passages": dict(evidence),
            "controlled_rag": controlled_results,
            "controlled_note": "Scripted label-aware provider. No contextual queries or model reformulation in this fixture.",
            "peak_process_memory": peak_process_memory(),
            "latency_note": "Hybrid sums warm branch and fusion times. Cold loads are measured separately."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=("synthetic", "development"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.fixture == "synthetic":
        rows, cases, fingerprint = study_fixture()
        rows = [row | {"chunk_id": f"p{i:08d}"} for i, row in enumerate(rows)]
        result = evaluate(rows, [case["question"] for case in cases], cases=cases)
        result["phase4_pinned_question_sha256"] = fingerprint
    else:
        _, dev, _ = checked_paths(workdir("frozen-pools"), "D100")
        queries, texts, ids, gold, summary = validation_fixture(list(records(dev)), 42, 0)
        result = evaluate([{"text": text, "chunk_id": pid} for text, pid in zip(texts, ids)],
                          queries, gold=gold)
        result["fixture"] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
