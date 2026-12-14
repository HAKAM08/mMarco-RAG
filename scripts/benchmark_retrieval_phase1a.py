"""Run historical and application retrieval on the frozen mMARCO validation pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from check_bm25_reranker_v4 import candidate_metrics
from compare_v2_checkpoints import get_embeddings
from evaluate_reranker_v4 import merge_rankings, reranker_scores, tokenize_texts
from evaluate_retrieval_v2 import bm25_matrix, compute_metrics, load_rows
from src.document_agent.bm25 import rank_bm25, rank_vectors, tokenize
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.provenance import digest
from src.document_agent.store import LocalStore, compatible_chunks, visible_rows
from src.model.reranker_v4 import JointBiGRUReranker

VALIDATION = ROOT / "data/processed/v2/validation.jsonl"
TOKENIZER = ROOT / "models/v2/tokenizer.json"
DEFAULT = ROOT / "checkpoints/v3/control_best.pt"
RERANKER = ROOT / "checkpoints/v4_reranker/best.pt"
PREPROCESSING = {
    "version": "serving-byte-bpe-prefix-v1",
    "normalizer": "NFC",
    "case_preserved": True,
    "add_prefix_space": False,
    "add_special_tokens": False,
    "truncation": "keep prefix",
    "empty_sequence": "[UNK]",
    "padding": "dynamic right padding",
}


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def display_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name


def write_result(path, result):
    # Validate before opening the destination and reserve it exclusively.
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(payload + "\n")


def metrics(rankings, relevant):
    """Macro averages over existing ranks, with binary relevance and no padding."""
    if not relevant or len(rankings) != len(relevant) or any(not qrels for qrels in relevant):
        raise ValueError("Rankings require one nonempty relevance set per query")
    totals = dict.fromkeys(("Recall@1", "Recall@3", "Recall@5", "Recall@10",
                            "MRR@10", "nDCG@10", "Hit@5"), 0.0)
    for ranking, gold in zip(rankings, relevant):
        top = list(ranking[:10])
        if len(set(top)) != len(top):
            raise ValueError("Duplicate passage in ranking")
        for k in (1, 3, 5, 10):
            totals[f"Recall@{k}"] += len(gold.intersection(top[:k])) / len(gold)
        hits = [i for i, pid in enumerate(top, 1) if pid in gold]
        totals["Hit@5"] += bool(hits and hits[0] <= 5)
        totals["MRR@10"] += 1.0 / hits[0] if hits else 0.0
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
        totals["nDCG@10"] += sum(1 / math.log2(i + 1) for i in hits) / ideal
    return {key: round(value / len(relevant), 4) for key, value in totals.items()}


def stable_rank(scores, depth=10):
    """Historical ties preserve the sorted passage order."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :depth]


def normalized(text):
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def validation_fixture(rows, seed, max_queries):
    positives, negatives = defaultdict(set), defaultdict(set)
    for row in rows:
        positives[row["query"]].add(row["positive"])
        negatives[row["query"]].add(row["negative"])
    corpus = sorted({r[field] for r in rows for field in ("positive", "negative")})
    queries = sorted(positives)
    selected = sorted(random.Random(seed).sample(queries, max_queries)) \
        if 0 < max_queries < len(queries) else queries
    ids = {text: f"p{i:08d}" for i, text in enumerate(corpus)}
    qrels = [{ids[p] for p in positives[q]} for q in selected]
    pos_corpus = set().union(*positives.values())
    neg_corpus = set().union(*negatives.values())
    summary = {
        "rows": len(rows), "unique_exact_queries": len(queries), "sampled_queries": len(selected),
        "repeated_query_rows": len(rows) - len(queries),
        "repeated_passage_occurrences": 2 * len(rows) - len(corpus),
        "exact_duplicate_triplet_rows": len(rows) - len({
            (r["query"], r["positive"], r["negative"]) for r in rows
        }),
        "candidate_count": len(corpus), "positive_texts": len(pos_corpus),
        "negative_texts": len(neg_corpus), "texts_in_both_roles": len(pos_corpus & neg_corpus),
        "normalized_query_count": len({normalized(q) for q in queries}),
        "normalized_passage_count": len({normalized(p) for p in corpus}),
        "queries_with_exact_label_conflicts": sum(bool(positives[q] & negatives[q]) for q in queries),
        "multi_positive_queries": sum(len(gold) > 1 for gold in positives.values()),
        "sampled_multi_positive_queries": sum(len(gold) > 1 for gold in qrels),
        "ordered_corpus_sha256": digest(corpus),
        "ordered_queries_sha256": digest(selected),
        "qrels_sha256": digest([[q, sorted(gold)] for q, gold in zip(selected, qrels)]),
        "passage_ids": "p + eight-digit zero-based index of lexicographically sorted exact text",
    }
    return selected, corpus, list(ids.values()), qrels, summary


def model_identity(path, saved, embedder):
    architecture = f"{type(embedder.model).__module__}.{type(embedder.model).__name__}"
    compatibility = {
        "architecture": architecture, "checkpoint_sha256": file_digest(path),
        "tokenizer_sha256": saved["tokenizer_sha256"], "max_sequence_length": embedder.max_length,
        "dimensions": saved["model_args"]["output_dim"], "pooling": "length-masked mean",
        "normalization": "L2", "similarity": {"local": "dot product", "atlas": "cosine"},
        "preprocessing": {**PREPROCESSING, "pad_id": embedder.pad_id, "unk_id": embedder.unk_id},
    }
    return {
        "checkpoint": display_path(path), "tokenizer": display_path(TOKENIZER),
        **compatibility, "compatibility_id": digest(compatibility),
        "vocabulary_size": embedder.tokenizer.get_vocab_size(),
        "trainable_parameters": sum(p.numel() for p in embedder.model.parameters() if p.requires_grad),
        "checkpoint_metadata": {k: v for k, v in saved.items() if k != "state_dict"},
        "serving_manifest": embedder.manifest.record(),
    }


def cache_key(compatibility_id, corpus_id, batch_size):
    return digest({"compatibility_id": compatibility_id, "corpus_id": corpus_id, "batch_size": batch_size})


def duration_stats(values):
    if not values:
        return None
    return {"samples": len(values), "median_ms": round(float(np.median(values)) * 1000, 4),
            "p95_ms": round(float(np.percentile(values, 95)) * 1000, 4)}


def app_rankings(queries, chunks, warmup, embedder=None):
    def search(query):
        start = perf_counter()
        vector = embedder.encode([query])[0] if embedder is not None else None
        if embedder is not None:
            embedder.manifest.validate(vector)
        rank_start = perf_counter()
        if vector is None:
            ranked = rank_bm25(query, chunks, 10)
        else:
            ranked = rank_vectors(vector, compatible_chunks(chunks, embedder.manifest), 10)
        end = perf_counter()
        return ranked, (rank_start - start, end - rank_start, end - start)

    for query in queries[:warmup]:
        search(query)
    rankings, timings = zip(*(search(query) for query in queries))
    encoding, ranking, total = zip(*timings)
    return rankings, {"query_encoding": duration_stats(encoding) if embedder is not None else None,
                      "retrieval": duration_stats(ranking), "end_to_end": duration_stats(total)}


def score_rankings(rankings, qrels, timing):
    ids = [[chunk["chunk_id"] for chunk, _ in ranked] for ranked in rankings]
    return {"metrics": metrics(ids, qrels), "latency": timing,
            "returned_fewer_than_10": sum(len(ranking) < 10 for ranking in rankings)}, ids


def explain_cases(queries, chunks, qrels, bm25, dense, embedder, per_group):
    groups = dict.fromkeys(("bm25_only", "neural_only", "both", "neither"), 0)
    examples = {key: [] for key in groups}
    lookup = {chunk["chunk_id"]: chunk for chunk in chunks}
    lexical_df = Counter(term for chunk in chunks for term in set(tokenize(chunk["text"])))
    union_recall_ceiling = 0.0

    def evidence(chunk):
        text = chunk["text"]
        ids = embedder.tokenizer.encode(text, add_special_tokens=False).ids
        return {"passage_id": chunk["chunk_id"], "text": text, "bpe_tokens": len(ids),
                "truncated_for_dense": len(ids) > embedder.max_length}

    def top_evidence(ranked, gold):
        return [{"rank": i, "score": score, "annotated_relevant": chunk["chunk_id"] in gold,
                 **evidence(chunk)} for i, (chunk, score) in enumerate(ranked[:5], 1)]

    for query, gold, lexical_rank, vector_rank in zip(queries, qrels, bm25, dense):
        l_hits = gold & {chunk["chunk_id"] for chunk, _ in lexical_rank[:5]}
        d_hits = gold & {chunk["chunk_id"] for chunk, _ in vector_rank[:5]}
        group = "both" if l_hits and d_hits else "bm25_only" if l_hits else "neural_only" if d_hits else "neither"
        groups[group] += 1
        union_recall_ceiling += min(5, len(l_hits | d_hits)) / len(gold)
        if len(examples[group]) < per_group:
            examples[group].append({
                "query": query, "query_bpe_tokens": embedder.tokenizer.encode(
                    query, add_special_tokens=False).tokens,
                "query_token_document_frequency": {term: lexical_df[term] for term in sorted(set(tokenize(query)))},
                "gold": [evidence(lookup[pid]) for pid in sorted(gold)],
                "bm25": top_evidence(lexical_rank, gold),
                "dense": top_evidence(vector_rank, gold),
            })
    union = len(queries) - groups["neither"]
    return {"hit_at_5_counts": groups, "oracle_union_hit_count": union,
            "oracle_union_hit_rate": round(union / len(queries), 4),
            "oracle_union_recall_at_5_ceiling": round(union_recall_ceiling / len(queries), 4),
            "examples": examples}


def paired_rank_changes(historical, production):
    return {f"ordered_top_{k}_changed": sum(list(a[:k]) != list(b[:k])
                                          for a, b in zip(historical, production))
            for k in (1, 5, 10)}


def environment():
    git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, check=False)
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    from importlib.metadata import version
    return {"git_commit": git.stdout.strip() if git.returncode == 0 else None,
            "os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "tokenizers": version("tokenizers"),
            "torch_threads": torch.get_num_threads(),
            "python_hash_seed": os.getenv("PYTHONHASHSEED")}


def peak_process_memory():
    if sys.platform == "win32":
        # psutil is optional and was already present on the benchmark machine.
        try:
            import psutil
        except ImportError:
            return None
        return {"bytes": psutil.Process().memory_info().peak_wset,
                "method": "Windows peak working set for entire benchmark process"}
    if sys.platform in ("linux", "darwin"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"bytes": peak if sys.platform == "darwin" else peak * 1024,
                "method": "OS process maximum resident set for entire benchmark"}
    return None


def historical_references():
    def read(name):
        path = ROOT / "reports" / name
        return json.loads(path.read_text(encoding="utf-8"))

    v2 = read("v2/validation_retrieval_metrics.json")
    v3 = read("v3/retrieval_comparison.json")["metrics"]
    v4 = read("v4/reranker_validation.json")["candidate_rank_mixtures"]
    return {"BM25": v2["bm25"], "V2": v2["model"], "V2 Extended": v3["V2_extended"],
            "V3 Control": v3["V3_control"], "V3 Mined": v3["V3_mined"],
            "V4 rerank": v4["BM25_plus_reranker_rank_alpha_1"]}


def benchmark(args, report):
    # This path is fixed deliberately. There is no CLI option for alternate splits.
    rows = load_rows(VALIDATION)
    queries, corpus, ids, qrels, dataset = validation_fixture(rows, args.seed, args.max_queries)
    report["dataset"] = {**dataset, "path": display_path(VALIDATION), "split": "validation",
                         "file_sha256": file_digest(VALIDATION)}
    id_index = {pid: i for i, pid in enumerate(ids)}
    gold_indices = [{id_index[pid] for pid in gold} for gold in qrels]
    chunks = [{"chunk_id": pid, "text": text, "document_id": "validation-fixture",
               "filename": "validation.jsonl", "page": 1, "chunk_index": i}
              for i, (pid, text) in enumerate(zip(ids, corpus))]
    lexical = bm25_matrix(queries, corpus)
    pool_indices = stable_rank(lexical, 20)

    historical, production = report["historical"], report["application"]
    historical_ranks = {}

    def record_historical(label, scores, depth=10):
        ranks = [[ids[i] for i in ranking] for ranking in stable_rank(scores, depth)]
        measured = metrics(ranks, qrels)
        assert all(measured[k] == v for k, v in compute_metrics(scores, gold_indices).items())
        historical[label] = measured
        historical_ranks[label] = ranks

    record_historical("BM25", lexical)
    lexical_snapshot = list(visible_rows(
        (dict(chunk, generation_id="fixture-active") for chunk in chunks),
        {"validation-fixture": ("fixture-active", None)}, include_embeddings=False))
    lexical_rows, timing = app_rankings(queries, lexical_snapshot, args.warmup)
    production["BM25"], lexical_ids = score_rankings(lexical_rows, qrels, timing)
    production["BM25"]["vs_historical"] = paired_rank_changes(historical_ranks["BM25"], lexical_ids)

    # Use the same environment resolution and factory as the app, without opening its store.
    from src.document_agent.api import get_embedder

    configured = os.getenv("AGENT_EMBEDDING_CHECKPOINT", "").strip()
    active_path = (Path(configured) if configured else DEFAULT).resolve()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    historical_paths = {
        "V2": ROOT / "checkpoints/v2/best_encoder.pt",
        "V2 Extended": ROOT / "checkpoints/v2_extension/encoder_v2_extended_final.pt",
        "V3 Control": DEFAULT, "V3 Mined": ROOT / "checkpoints/v3/mined_best.pt",
    }
    if not historical_paths["V2 Extended"].is_file():
        historical_paths["V2 Extended"] = ROOT / "checkpoints/v2_extension/best_encoder.pt"
    active = get_embedder()
    active_hash = file_digest(active_path)
    active_label = next((label for label, path in historical_paths.items()
                         if file_digest(path) == active_hash), "Active application checkpoint")
    report["active_application_model"] = {"model": active_label, "checkpoint": display_path(active_path),
                                          "checkpoint_sha256": active_hash, "override": bool(configured)}
    paths = dict(historical_paths)
    paths[active_label] = active_path
    if args.active_only:
        paths = {active_label: active_path}
    for label, path in paths.items():
        print(f"Running historical and application evaluation for {label}", flush=True)
        embedder = active if label == active_label else CustomEmbedder(ROOT, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        identity = model_identity(path, saved, embedder)
        report["models"][label] = identity
        scores = get_embeddings(path, tokenizer, TOKENIZER, queries, corpus, args.historical_batch_size)
        record_historical(label, scores)
        start = perf_counter()
        vectors = embedder.encode(corpus, batch_size=args.batch_size)
        encoded = perf_counter()
        vector_chunks = [dict(chunk, embedding=vector) for chunk, vector in zip(chunks, vectors, strict=True)]
        indexed = perf_counter()
        with TemporaryDirectory() as folder:
            fixture_store = LocalStore(Path(folder) / "chunks.json")
            fixture_store.put_document("validation-fixture", vector_chunks, embedder.manifest)
            published = perf_counter()
            active_rows = fixture_store.all_chunks()
            registered = fixture_store.dense_chunks(embedder.manifest)
            if len(registered) != len(corpus):
                raise ValueError("Published fixture does not expose the complete compatible corpus")
            del registered
        norms = np.linalg.norm(np.asarray(vectors, dtype=np.float32), axis=1)
        if not np.allclose(norms, 1, atol=1e-5, rtol=0):
            raise ValueError(f"Invalid embedding norm for {label}")
        ranked, timing = app_rankings(queries, active_rows, args.warmup, embedder)
        production[label], dense_ids = score_rankings(ranked, qrels, timing)
        production[label].update({
            "vs_historical": paired_rank_changes(historical_ranks[label], dense_ids),
            "indexing": {"encoding_seconds": encoded - start, "total_seconds": indexed - start,
                         "passages_per_second": len(corpus) / (encoded - start),
                         "generation_publication_seconds": published - indexed,
                         "encoding_through_publication_seconds": published - start,
                         "vector_cache_key": cache_key(embedder.manifest.embedding_space_id,
                                                       dataset["ordered_corpus_sha256"], args.batch_size),
                         "max_norm_error": float(np.max(np.abs(norms - 1)))},
        })
        if label == active_label:
            report["complementarity"] = explain_cases(
                queries, chunks, qrels, lexical_rows, ranked, active, args.examples_per_group)
            report["dataset"]["passages_above_active_token_cap"] = sum(
                len(item.ids) > active.max_length for item in
                active.tokenizer.encode_batch(corpus, add_special_tokens=False))
        del ranked, vector_chunks, active_rows, vectors, saved, embedder

    if args.active_only:
        record_reference_deltas(args, report)
        return

    print("Running V4 on historical BM25 top 20", flush=True)
    saved = torch.load(RERANKER, map_location="cpu", weights_only=True)
    if (saved["tokenizer_sha256"] != file_digest(TOKENIZER)
            or saved["sep_id"] != tokenizer.token_to_id("[UNK]")
            or saved["model_args"]["pad_id"] != tokenizer.token_to_id("[PAD]")
            or saved["model_args"]["vocab_size"] != tokenizer.get_vocab_size()):
        raise ValueError("V4 tokenizer mismatch")
    model = JointBiGRUReranker(**saved["model_args"])
    model.load_state_dict(saved["state_dict"])
    report["models"]["V4 rerank"] = {
        "checkpoint": display_path(RERANKER), "checkpoint_sha256": file_digest(RERANKER),
        "tokenizer": display_path(TOKENIZER), "architecture": type(model).__name__,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_metadata": {k: v for k, v in saved.items() if k != "state_dict"},
    }
    pool = list(pool_indices)
    tokenized = tokenize_texts(tokenizer, queries + sorted({corpus[i] for row in pool for i in row}))
    logits = reranker_scores(model, queries, corpus, pool, tokenized, saved["sep_id"],
                             saved["model_args"]["pad_id"], saved["max_query"], saved["max_pair"],
                             args.reranker_batch_size)
    record_historical("V4 rerank", merge_rankings(lexical, pool, logits, 1.0))
    if compute_metrics(merge_rankings(lexical, pool, logits, 0.0), gold_indices) != compute_metrics(
            lexical, gold_indices):
        raise ValueError("Historical V4 alpha-zero rankings do not recover BM25")
    report["reranker_candidate_retrieval"] = candidate_metrics(pool, gold_indices, pool_indices.shape[1])
    record_reference_deltas(args, report)


def record_reference_deltas(args, report):
    historical = report["historical"]
    report["historical_references"] = {name: row for name, row in historical_references().items()
                                      if name in historical}
    report["historical_reference_comparison_applies"] = args.seed == 42 and args.max_queries == 300
    if report["historical_reference_comparison_applies"]:
        report["historical_deltas"] = {
            label: {key: round(historical[label][key] - value, 4) for key, value in stored.items()}
            for label, stored in report["historical_references"].items()
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-queries", type=int, default=300, help="0 evaluates every validation query")
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--batch-size", type=int, default=32, help="Production passage batch size")
    parser.add_argument("--historical-batch-size", type=int, default=48)
    parser.add_argument("--reranker-batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--examples-per-group", type=int, default=2)
    parser.add_argument("--active-only", action="store_true",
                        help="Compare BM25 and the serving checkpoint without rescoring other checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/phase1a")
    args = parser.parse_args()
    if min(args.max_queries, args.warmup, args.examples_per_group) < 0 or min(
            args.batch_size, args.historical_batch_size, args.reranker_batch_size) < 1:
        parser.error("Counts must be nonnegative and batch sizes must be positive")
    if not (os.getenv("PYTHONHASHSEED", "").isdigit() and os.environ["PYTHONHASHSEED"] != ""):
        parser.error("Set PYTHONHASHSEED to a fixed integer before starting Python")
    torch.set_num_threads(args.threads)
    start = datetime.now(timezone.utc)
    output = args.output_dir / f"validation_{start:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "started_at_utc": start.isoformat(), "status": "running",
              "configuration": {k: v for k, v in vars(args).items() if k != "output_dir"},
              "timing_method": "Single-query serial perf_counter on a preloaded active-generation snapshot; "
                               "dense numerical and compatibility checks included; HTTP, storage reads, "
                               "response serialization and cold starts excluded",
              "historical": {}, "application": {}, "models": {}}
    try:
        report["environment"] = environment()
        benchmark(args, report)
        report["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["peak_process_memory"] = peak_process_memory()
        write_result(output, report)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
