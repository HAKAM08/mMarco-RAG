"""Weighted reciprocal rank fusion over two rankings of one snapshot."""
from math import isfinite


def passage_id(row):
    return (row.get("document_id") or "", row.get("generation_id") or "", row["chunk_id"])


def reciprocal_rank_fusion(lexical, dense, *, lexical_weight, dense_weight,
                           constant, lexical_depth, dense_depth, top_k):
    if (not all(isfinite(w) and w >= 0 for w in (lexical_weight, dense_weight))
            or not (lexical_weight or dense_weight) or not isfinite(constant) or constant < 0
            or min(lexical_depth, dense_depth, top_k) < 0):
        raise ValueError("Invalid reciprocal rank fusion configuration")
    candidates = {}
    for name, ranking, weight, depth in (
        ("lexical", lexical, lexical_weight, lexical_depth),
        ("dense", dense, dense_weight, dense_depth),
    ):
        if not weight:
            continue
        for rank, (row, score) in enumerate(ranking[:depth], 1):
            key = passage_id(row)
            _, parts = candidates.setdefault(key, (row, {}))
            if name not in parts:
                parts[name] = {"rank": rank, "score": score, "contribution": weight / (constant + rank)}
    fused = []
    for key, (row, parts) in candidates.items():
        score = sum(part["contribution"] for part in parts.values())
        fused.append((row, score, {"lexical": parts.get("lexical"), "dense": parts.get("dense")}, key))
    fused.sort(key=lambda result: (-result[1], result[3]))
    return [(row, score, parts) for row, score, parts, _ in fused[:top_k]]
