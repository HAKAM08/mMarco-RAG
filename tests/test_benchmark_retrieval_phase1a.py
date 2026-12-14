import json
import math

import numpy as np
import pytest

from scripts.benchmark_retrieval_phase1a import (
    app_rankings,
    cache_key,
    digest,
    metrics,
    stable_rank,
    validation_fixture,
    write_result,
)


def test_metrics_with_multiple_positives_and_an_empty_ranking():
    rankings = [["irrelevant", "a", "b"], [], ["irrelevant", "z"]]
    gold = [{"a", "b", "missing"}, {"absent"}, {"z"}]
    expected_ndcg = (
        (1 / math.log2(3) + 1 / math.log2(4))
        / (1 + 1 / math.log2(3) + 1 / math.log2(4))
        + 1 / math.log2(3)
    ) / 3
    assert metrics(rankings, gold) == {
        "Recall@1": 0,
        "Recall@3": round(5 / 9, 4),
        "Recall@5": round(5 / 9, 4),
        "Recall@10": round(5 / 9, 4),
        "MRR@10": round(1 / 3, 4),
        "nDCG@10": round(expected_ndcg, 4),
        "Hit@5": round(2 / 3, 4),
    }


def test_metrics_respect_cutoffs_and_reject_duplicate_ids():
    ranking = list(range(11))
    result = metrics([ranking], [{0, 3, 8, 10}])
    assert [result[f"Recall@{k}"] for k in (1, 3, 5, 10)] == [0.25, 0.25, 0.5, 0.75]
    assert metrics([ranking], [{10}])["MRR@10"] == 0
    assert metrics([ranking], [{4}])["Recall@5"] == metrics([ranking], [{4}])["Hit@5"]
    with pytest.raises(ValueError, match="Duplicate"):
        metrics([[1, 1]], [{1}])


def test_historical_ties_and_production_ties_use_stable_passage_order():
    assert stable_rank(np.array([[0.0, 0.0, 1.0, 0.0]]), 3).tolist() == [[2, 0, 1]]
    chunks = [{"chunk_id": pid, "text": "mot"} for pid in ("p00000001", "p00000000")]
    rankings, timing = app_rankings(["mot", "absent"], chunks, warmup=1)
    assert [chunk["chunk_id"] for chunk, _ in rankings[0]] == ["p00000000", "p00000001"]
    assert rankings[1] == []
    assert timing["query_encoding"] is None
    assert timing["end_to_end"]["samples"] == 2


def test_validation_fixture_preserves_candidates_and_multiple_qrels():
    rows = [
        {"query": "b", "positive": "alpha", "negative": "z"},
        {"query": "a", "positive": "beta", "negative": "z"},
        {"query": "b", "positive": "beta", "negative": "z"},
    ]
    queries, corpus, ids, qrels, summary = validation_fixture(rows, seed=42, max_queries=0)
    assert queries == ["a", "b"]
    assert corpus == ["alpha", "beta", "z"]
    assert qrels == [{ids[1]}, {ids[0], ids[1]}]
    assert summary["multi_positive_queries"] == 1
    assert validation_fixture(rows[::-1], 42, 0)[-1] == summary
    assert validation_fixture(rows, 42, 1)[-1]["ordered_corpus_sha256"] == summary["ordered_corpus_sha256"]


def test_serialization_preserves_utf8_and_refuses_overwrite(tmp_path):
    result_file = tmp_path / "run.json"
    result = {"status": "completed", "query": "bibliothèque", "metrics": {"Recall@5": 0.5}}
    write_result(result_file, result)
    assert json.loads(result_file.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError):
        write_result(result_file, {"status": "failed"})
    assert json.loads(result_file.read_text(encoding="utf-8")) == result
    with pytest.raises(ValueError):
        write_result(tmp_path / "invalid.json", {"score": math.nan})
    assert not (tmp_path / "invalid.json").exists()


def test_embedding_cache_identity_changes_with_every_compatibility_input():
    identity = {"checkpoint": "c1", "tokenizer": "t1", "preprocessing": "v1", "max_length": 192}
    base = cache_key(digest(identity), "corpus1", 32)
    assert base == cache_key(digest(dict(reversed(list(identity.items())))), "corpus1", 32)
    for key in identity:
        assert base != cache_key(digest({**identity, key: "changed"}), "corpus1", 32)
    assert base != cache_key(digest(identity), "corpus2", 32)
    assert base != cache_key(digest(identity), "corpus1", 48)
