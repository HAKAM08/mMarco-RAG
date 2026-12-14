"""Compare fixed endpoints on separately labeled development protocols."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from scripts.acquire_mmarco_v5c import publish_json, research_file, sha, workdir
from scripts.benchmark_retrieval_phase1a import DEFAULT, ROOT, VALIDATION, environment, metrics, peak_process_memory, validation_fixture
from scripts.benchmark_retrieval_phase2 import complementarity
from scripts.evaluate_embedding_v5 import compare, serialized_rankings, study_fixture
from scripts.evaluate_embedding_v5b import encode_run
from scripts.train_embedding_v5 import evaluate
from scripts.v5_common import Tokens, load_model, read_split
from scripts.v5b_common import delta_summary
from scripts.verify_mmarco_v5c import records
from src.document_agent.bm25 import LexicalCache, tokenize


def evaluate_group(paths, rows, groups, synthetic=None, reference_pool_pairs=None, *, encoder=encode_run):
    queries, corpus, ids, gold, identity = validation_fixture(rows, 42, 0)
    sample, *_ = validation_fixture(rows, 42, 300)
    ranks, descriptors = {}, {}
    for name, path in paths.items():
        rankings, descriptor = encoder(path, 192, queries, corpus, ids, sample, synthetic)
        ranks[name] = rankings
        descriptors[name] = descriptor
        print("Evaluated", name, len(queries), flush=True)
    chunks = [{"chunk_id": pid, "text": text} for pid, text in zip(ids, corpus)]
    cache = LexicalCache()
    for level in ("L0", "L1"):
        index = cache.index(chunks, config=level)
        ranks["BM25 " + level] = [[row["chunk_id"] for row, _ in index.search(query, chunks, 50)]
                                 for query in queries]
    results = {}
    for group, predicate in groups.items():
        idx = [i for i, query in enumerate(queries) if predicate(query)]
        current = {name: [rank[i] for i in idx] for name, rank in ranks.items()}
        labels = [gold[i] for i in idx]
        selected = [queries[i] for i in idx]
        result = {"metrics": {name: metrics(rank, labels) for name, rank in current.items()},
                  "complementarity": {}, "versus_V3": {}, "matched_scaling": {}, "qualitative_examples": {},
                  "observable_slices": {}}
        passage_by_id = dict(zip(ids, corpus))
        groups_here = {"numeric_query": [], "long_gold_passage": [], "low_lexical_overlap": []}
        for j, (query, relevant) in enumerate(zip(selected, labels)):
            terms = set(tokenize(query))
            texts = [set(tokenize(passage_by_id[pid])) for pid in relevant]
            best_overlap = max(len(terms & text) / max(1, len(terms | text)) for text in texts)
            if re.search(r"\d", query):
                groups_here["numeric_query"].append(j)
            if max(len(tokens) for tokens in texts) >= 120:
                groups_here["long_gold_passage"].append(j)
            if best_overlap < .05:
                groups_here["low_lexical_overlap"].append(j)
        for slice_name, selected_ids in groups_here.items():
            if selected_ids:
                result["observable_slices"][slice_name] = {
                    "queries": len(selected_ids),
                    "metrics": {name: metrics([ranking[j] for j in selected_ids],
                                              [labels[j] for j in selected_ids])
                                for name, ranking in current.items()},
                }
        lexical = serialized_rankings(current["BM25 L0"])
        for name, rank in current.items():
            if name.startswith("BM25"):
                continue
            result["complementarity"][name] = {
                k: complementarity(lexical, serialized_rankings(rank), labels, k) for k in (5, 10, 20, 50)}
            summary = compare(current["V3 Control"], rank, labels, selected)
            result["versus_V3"][name] = summary
            examples = []
            for row, question in zip(summary["query_rows"], selected):
                before = bool(set(row["control"][:5]) & set(row["gold_ids"]))
                after = bool(set(row["candidate"][:5]) & set(row["gold_ids"]))
                if before != after and len(examples) < 6:
                    examples.append({"query_sha256": row["query_sha256"], "recovered": after,
                                     "includes_digits": bool(re.search(r"\d", question)),
                                     "query_word_count": len(question.split())})
            result["qualitative_examples"][name] = examples
        for pool, pairs in (reference_pool_pairs or {}).items():
            deltas = list(result["matched_scaling"].get(pool, []))
            for baseline, candidate in pairs:
                deltas.append(compare(current[baseline], current[candidate], labels, selected))
            per_seed = [[len(set(b[:5]) & g)/len(g) - len(set(a[:5]) & g)/len(g)
                         for a, b, g in zip(current[left], current[right], labels)]
                        for left, right in pairs]
            result["matched_scaling"][pool] = {
                "paired": deltas, "fixed_seeds_query_bootstrap": delta_summary(np.mean(per_seed, axis=0)),
                "seed_delta_sample_sd": float(np.std(np.mean(per_seed, axis=1), ddof=1)) if len(pairs) > 1 else None,
            }
        results[group] = result
    return {"identity": identity, "results": results, "descriptors": descriptors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    directory = workdir(args.dataset)
    manifest_path = directory / "manifest.json"
    boundary = json.loads((directory / "boundary-verification.json").read_text())
    if boundary["status"] != "passed" or boundary["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Missing verified evaluation boundary")
    manifest = json.loads(manifest_path.read_text())
    dev_path = research_file(directory, "development.jsonl")
    if sha(dev_path) != manifest["datasets"]["development"]["sha256"]:
        raise ValueError("Replacement development fingerprint mismatch")
    paths = {"V3 Control": DEFAULT, "V3 Mined": ROOT / "checkpoints/v3/mined_best.pt",
             "V5-A": ROOT / "checkpoints/v5/matched-a/best.pt", "V5-B": ROOT / "checkpoints/v5/matched-b/best.pt",
             "V5B": ROOT / "checkpoints/v5b/seed46-l192/endpoint.pt"}
    pairs, candidates = {}, {}
    # The V5B checkpoint format is supported by the shared evaluator; it is a 192-token endpoint.
    for run in args.runs:
        if not re.fullmatch("[A-Za-z0-9_-]+", run):
            raise ValueError("Use research checkpoint run names")
        path = ROOT / "checkpoints/v5c" / run / "endpoint.pt"
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        pool, seed = artifact["config"]["pool"], artifact["config"]["seed"]
        if (artifact["identity"]["dataset"] != manifest["datasets"][pool]["sha256"]
                or artifact["identity"]["development"] != sha(dev_path)
                or not artifact["progress"].get("validation")):
            raise ValueError(f"Unverified candidate: {run}")
        paths[run] = path
        candidates[pool, seed, artifact["progress"]["step"]] = run
    for (pool, seed, budget), candidate in candidates.items():
        if pool != "D16" and ("D16", seed, budget) in candidates:
            pairs.setdefault(pool, []).append((candidates["D16", seed, budget], candidate))
    old = read_split(VALIDATION)
    historical = set(validation_fixture(old, 42, 300)[0])
    dev_rows = list(records(dev_path))
    baseline, _ = load_model()
    baseline_diagnostics = evaluate(baseline, Tokens(192), dev_rows,
                                    validation_fixture(dev_rows, 42, 300), 16)
    result = {"original_heldout_exclusion": "unverified_for_expanded_checkpoints",
              "expansion_baseline_diagnostics": baseline_diagnostics,
              "expansion_development": evaluate_group(paths, dev_rows,
                                                       {"all": lambda _: True}, study_fixture(), pairs),
              "historical_continuity": evaluate_group(paths, old, {
                  "historical_300": lambda q: q in historical, "supplementary_1654": lambda q: q not in historical,
              }), "software": environment(), "memory": peak_process_memory()}
    publish_json(args.output, result)


if __name__ == "__main__":
    main()
