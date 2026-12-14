"""Compare frozen V5 checkpoints on historical and supplementary validation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_retrieval_phase1a import (
    DEFAULT, ROOT, VALIDATION, duration_stats, environment, file_digest, peak_process_memory,
    validation_fixture, write_result,
)
from scripts.benchmark_retrieval_phase2 import complementarity, paired
from scripts.evaluate_rag_phase3 import coverage, load_dataset
from scripts.evaluate_rag_phase4 import pilot
from scripts.train_embedding_v5 import describe
from scripts.v5_common import Tokens, embed, load_model, metrics, rank, read_split
from src.document_agent.bm25 import LexicalCache
from src.document_agent.embedding import CustomEmbedder


def study_fixture():
    old_rows, old_questions = load_dataset()
    with TemporaryDirectory(prefix="phase5a-fixture-") as directory:
        pilot_rows, draft = pilot(Path(directory))
    pinned = ROOT / "reports/phase4/pilot-final/pilot.json"
    original = json.loads(pinned.read_text(encoding="utf-8"))["questions"]
    if draft != original:
        raise ValueError("Regenerated Phase 4 fixture does not match pinned draft questions and source digests")
    return old_rows + pilot_rows, old_questions + original, file_digest(pinned)


def document_scores(model, tokens, rows, questions):
    ids = list(range(len(rows)))
    ranks = rank(embed(model, tokens, [q["question"] for q in questions]),
                 embed(model, tokens, [row["text"] for row in rows]), ids, 10)
    cases = []
    for question, order in zip(questions, ranks, strict=True):
        labels = [row | {"evidence_group": row.get("evidence_group", str(i))}
                  for i, row in enumerate(question["evidence"])]
        selected = [rows[index] for index in order]
        cases.append({"question_id": question["question_id"], "ranks": order,
                      "coverage": {k: coverage(selected[:k], labels, "text") for k in (1, 3, 5, 10)}})
    return {"evidence_group_recall": {k: float(np.mean([case["coverage"][k] for case in cases
                                                        if case["coverage"][k] is not None]))
                                      for k in (1, 3, 5, 10)}, "cases": cases}


def serialized_rankings(ranks):
    return [[({"chunk_id": pid}, 0.) for pid in ranking] for ranking in ranks]


def compare(before, after, gold, queries):
    summary = paired(serialized_rankings(before), serialized_rankings(after), gold, bootstrap=True)
    baseline_hits = [bool(set(row[:5]) & relevant) for row, relevant in zip(before, gold, strict=True)]
    candidate_hits = [bool(set(row[:5]) & relevant) for row, relevant in zip(after, gold, strict=True)]
    summary["control_misses_recovered_at_5"] = sum(not old and new for old, new in zip(baseline_hits, candidate_hits))
    summary["control_hits_lost_at_5"] = sum(old and not new for old, new in zip(baseline_hits, candidate_hits))
    summary["query_rows"] = [
        {"query_sha256": sha256(query.encode("utf-8")).hexdigest(), "gold_ids": sorted(relevant),
         "control": baseline[:10], "candidate": candidate[:10]}
        for query, relevant, baseline, candidate in zip(queries, gold, before, after, strict=True)
    ]
    return summary


def scores_for(model_path, tokens, queries, corpus, ids, pilot_inputs, selection_queries):
    model, saved = load_model(model_path)
    tokens.add(corpus + queries)
    start = perf_counter()
    passages = embed(model, tokens, corpus)
    indexing_time = perf_counter() - start
    query_vectors = embed(model, tokens, queries)
    serving = CustomEmbedder(ROOT, model_path)
    serving.encode(selection_queries[:5])
    latencies = []
    for question in selection_queries[::5]:
        start = perf_counter()
        serving.encode([question])
        latencies.append(perf_counter() - start)
    rows, questions, _ = pilot_inputs
    return rank(query_vectors, passages, ids), {
        "checkpoint": model_path.relative_to(ROOT).as_posix(),
        "sha256": file_digest(model_path), "bytes": model_path.stat().st_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "query_encode_latency": duration_stats(latencies),
        "query_latency_sample_size": len(latencies),
        "passage_inference_only_per_second": len(corpus) / indexing_time,
        "vector_norms": describe(np.linalg.norm(query_vectors, axis=1)),
        "document_domain": document_scores(model, tokens, rows, questions),
        "step": saved.get("progress", {}).get("step"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    validation = read_split(VALIDATION)
    selection, corpus, ids, _, selection_identity = validation_fixture(validation, 42, 300)
    queries, _, _, gold, fixture_identity = validation_fixture(validation, 42, 0)
    selected = set(selection)
    groups = {"historical_300": [i for i, query in enumerate(queries) if query in selected],
              "supplementary_1654": [i for i, query in enumerate(queries) if query not in selected]}
    chunks = [{"chunk_id": pid, "text": text} for pid, text in zip(ids, corpus, strict=True)]
    cache = LexicalCache()
    paths = {"V3 Control": DEFAULT, "V3 Mined": ROOT / "checkpoints/v3/mined_best.pt"}
    research_root = ROOT / "checkpoints/v5"
    for run in args.runs:
        path = (research_root / run / "best.pt").resolve()
        if path.parent.parent != research_root.resolve() or not path.is_file():
            raise ValueError("Candidate must be a saved V5 run")
        paths[run] = path
    rankings, descriptors = {}, {}
    for config in ("L0", "L1"):
        index = cache.index(chunks, config=config)
        rankings["BM25 " + config] = [
            [row["chunk_id"] for row, _ in index.search(query, chunks, 50)] for query in queries]
    pilot_inputs = study_fixture()
    tokens = Tokens(192)
    for name, path in paths.items():
        rankings[name], descriptors[name] = scores_for(path, tokens, queries, corpus, ids, pilot_inputs, selection)
        print(f"Scored {name}", flush=True)
    results = {}
    for group, indices in groups.items():
        subset = {name: [rankings[name][i] for i in indices] for name in rankings}
        labels = [gold[i] for i in indices]
        group_queries = [queries[i] for i in indices]
        base = subset["V3 Control"]
        lexical = serialized_rankings(subset["BM25 L0"])
        results[group] = {
            "metrics": {name: metrics(ranks, labels) for name, ranks in subset.items()},
            "versus_control": {name: compare(base, subset[name], labels, group_queries)
                               for name in ("V3 Mined", *args.runs)},
            "head_to_head": compare(subset[args.runs[0]], subset[args.runs[1]], labels, group_queries)
                            if len(args.runs) == 2 else None,
            "bm25_complementarity": {name: {depth: complementarity(lexical, serialized_rankings(subset[name]),
                                                                  labels, depth) for depth in (5, 10, 20, 50)}
                                     for name in ("V3 Control", *args.runs)},
        }
    report = {"status": "complete", "software": environment(), "validation_sha256": file_digest(VALIDATION),
              "historical_fixture": selection_identity, "all_validation_fixture": fixture_identity,
              "phase4_draft_sha256": pilot_inputs[2], "phase4_question_count": len(pilot_inputs[1]),
              "model_descriptors": descriptors, "evaluation": results, "memory": peak_process_memory()}
    write_result(args.output, report)


if __name__ == "__main__":
    main()
