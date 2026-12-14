"""Allowlisted projections of historical evidence. Raw reports stay on disk."""
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal
from functools import lru_cache
from threading import Lock

from pydantic import BaseModel, Field, FiniteFloat

ROOT = Path(__file__).resolve().parents[2] / "reports"
# IDs are public within the lab. Values are server configuration, never request parameters.
ARTIFACTS = {
    "historical-validation": ("phase1a/validation_20261202T232834Z_7d9b61e0.json", "1A", "historical_validation"),
    "v6-d100": ("phase6b/full-d100-evaluation.json", "6B", "replacement_development"),
    "v6-compact-44": ("phase6c/full-s44.json", "6C", "replacement_development"),
    "v6-compact-45": ("phase6c/full-s45.json", "6C", "replacement_development"),
    "v7-bigru": ("phase7/bigru-evaluation.json", "7", "replacement_development"),
    "v7-compact": ("phase7/compact-evaluation.json", "7", "replacement_development"),
    "retrieval-development": ("phase8/development.json", "8", "replacement_development"),
    "synthetic-rag": ("phase8/synthetic.json", "8", "synthetic_document"),
    "document-intelligence": ("phase9/synthetic.json", "9", "synthetic_document"),
    "document-http": ("phase9/ollama-http-final.json", "9", "real_http"),
    "conversation-http": ("phase9/conversation-final.json", "9", "real_http"),
}
PLOTS = {
    "training-v6": "phase6b/plots/full-d100/learning-curves.png",
    "training-compact": "phase6c/plots/seed44/learning-curves.png",
    "retrieval-tradeoff": "phase8/ranked-tradeoff.png",
}
METRICS = {"Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10", "nDCG@10",
           "median_ms", "p50_ms", "p95_ms", "evidence_group_recall@5", "evidence_group_recall@10"}
FINGERPRINT = r"^[a-f0-9]{64}$"
MAX_ARTIFACT_BYTES = 80_000_000
projection_lock = Lock()


class ModelRow(BaseModel):
    label: str = Field(max_length=120)
    architecture: Literal["BiGRUEncoderV2", "TransformerEncoderV6"] | None = None
    seed: int | None = None
    parameters: int | None = Field(default=None, gt=0)
    checkpoint_sha256: str | None = Field(default=None, pattern=FINGERPRINT)
    tokenizer_sha256: str | None = Field(default=None, pattern=FINGERPRINT)
    embedding_space_id: str | None = Field(default=None, pattern=FINGERPRINT)
    dimensions: int | None = Field(default=None, gt=0)
    cap: int | None = Field(default=None, gt=0)
    training_steps: int | None = Field(default=None, ge=0)
    unique_examples: int | None = Field(default=None, ge=0)
    checkpoint_bytes: int | None = Field(default=None, ge=0)
    passages_per_second: FiniteFloat | None = Field(default=None, ge=0)
    query_median_ms: FiniteFloat | None = Field(default=None, ge=0)
    status: Literal["serving", "experimental", "historical"] = "historical"
    metrics: dict[str, FiniteFloat]


def metrics(data, keys=METRICS):
    return {key: data[key] for key in sorted(keys) if key in data and type(data[key]) in (int, float)}


def fingerprint_fields(data):
    import re

    allowed = {"ordered_corpus_sha256", "ordered_queries_sha256", "qrels_sha256", "dataset_sha256"}
    return {key: value for key, value in data.items() if key in allowed and isinstance(value, str)
            and re.fullmatch(FINGERPRINT, value)}


def display(json_data, artifact):
    if artifact == "historical-validation":
        return {"rankings": {key: metrics(json_data["historical"][key]) for key in ("BM25", "V3 Control", "V4 rerank")},
                "identity": fingerprint_fields(json_data["dataset"])}
    if "primary" in json_data:
        primary = json_data["primary"]
        results = primary["results"]["replacement_development"]["metrics"]
        descriptors = primary["descriptors"]
        config = json_data.get("configuration", {})
        selected = {
            "V3 Control": ("V3 Control", None, "serving"),
            "bigru endpoint": ("BiGRU V6", config.get("init_seed"), "historical"),
            "transformer endpoint": ("Transformer complet V6", config.get("init_seed"), "experimental"),
            "transformer-compact endpoint": ("Transformer compact V6", config.get("init_seed"), "historical"),
        }
        if artifact.startswith("v7-"):
            name = "BiGRU V7" if artifact == "v7-bigru" else "Transformer compact V7"
            selected = {
                f"{arm} {seed}": (f"{name} · {label}", seed, "experimental" if arm == "control" else "historical")
                for arm, label in (("control", "supervisé"), ("kd", "distillé")) for seed in (44, 45)
            }
        rows = []
        for key, (label, seed, status) in selected.items():
            if key not in results:
                continue
            desc = descriptors[key]
            emb = desc["embedding"]
            endpoint = json_data.get("inventory", {}).get(key, {}).get("endpoint.pt", {})
            exposure = json_data.get("exposure", {}).get(str(seed), json_data.get("ordered_exposure", {}))
            row = ModelRow(label=label, seed=seed, status=status, architecture=emb["architecture"],
                           parameters=desc["parameters"], checkpoint_sha256=desc["checkpoint_file_sha256"],
                           tokenizer_sha256=emb["tokenizer_sha256"], embedding_space_id=emb["embedding_space_id"],
                           dimensions=emb["dimensions"], cap=emb["max_sequence_length"],
                           training_steps=endpoint.get("step", config.get("steps")) if seed else None,
                           unique_examples=exposure.get("unique_rows") if seed else None,
                           checkpoint_bytes=desc.get("checkpoint_bytes"),
                           passages_per_second=desc.get("passages_per_second"),
                           query_median_ms=desc.get("query_encode_including_tokenization", {}).get("median_ms"),
                           metrics=metrics(results[key]))
            if not row.metrics:
                raise ValueError("Missing ranked metrics")
            rows.append(row.model_dump())
        if not rows:
            raise ValueError("Missing model rows")
        averages = {}
        if artifact.startswith("v7-"):
            averages = {label: metrics({name: summary["mean"] for name, summary in json_data["summary"][arm].items()})
                        for arm, label in (("control", "Supervisé · moyenne des graines 44 et 45"),
                                           ("kd", "Distillé · moyenne des graines 44 et 45"))}
        return {"identity": fingerprint_fields(primary["identity"]), "models": rows, "seed_averages": averages,
                "training_pool": "D100" if config.get("pool") == "D100" or artifact.startswith("v7-") else None}
    if artifact in {"retrieval-development", "synthetic-rag"}:
        keys = ("L0", "L1", "v3-control", "v7-bigru", "v7-compact", "L1+v7-compact:0.85",
                "adaptive:v7-compact", "all_branches")
        ranked = {k: metrics(json_data["ranked"][k]) for k in keys if k in json_data["ranked"]}
        if not ranked or not all(ranked.values()):
            raise ValueError("Missing retrieval results")
        controlled = {k: metrics(json_data.get("controlled_rag", {}).get(k, {}), {
            "claim_citation_coverage", "citation_precision", "citation_completeness", "unsupported_abstention",
            "retrieval_rounds", "median_scripted_answer_ms",
        }) for k in ("A_fixed_L0", "B_fixed_compact_hybrid", "C_adaptive_compact", "D_adaptive_compact_with_recovery")
                      if k in json_data.get("controlled_rag", {})}
        return {"rankings": ranked, "identity": fingerprint_fields(json_data.get("fixture", {})),
                "controlled": controlled}
    if artifact == "document-intelligence":
        return {"designs": {key: metrics(json_data["designs"][key], {
            "chunks", "token_truncated_chunks", "span_retention",
        }) | metrics(json_data["designs"][key]["retrieval"]["L0"], {"evidence_at_5", "evidence_at_10"})
            for key in ("A_legacy", "B_extraction", "C_chunking", "D_extraction_chunking")},
            "ocr": [metrics(row, {"page", "cer", "wer", "milliseconds", "numerical_token_recall",
                                  "accent_character_recall"}) | {"preset": row["preset"]}
                    for row in json_data["ocr"]["pairs"][:12] if row["preset"] in ("none", "contrast")]}
    flags = json_data["checks"]
    if not flags or not all(type(flag) is bool for flag in flags.values()):
        raise ValueError("Invalid HTTP checks")
    return {"checks_passed": sum(flags.values()), "checks_total": len(flags)}


@lru_cache(maxsize=24)
def project_file(path, size, modified, artifact):
    raw = path.read_bytes()
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("Artifact too large")
    data = display(json.loads(raw), artifact)
    # Reject non-finite numeric input even in non-model projections.
    json.dumps(data, allow_nan=False)
    failed = "checks_total" in data and data["checks_total"] != data["checks_passed"]
    return {"status": "failed" if failed else "complete", "artifact_sha256": sha256(raw).hexdigest(), **data}


def experiment_index(root=ROOT):
    rows = []
    for key, (filename, phase, kind) in ARTIFACTS.items():
        base = {"id": key, "phase": phase, "evaluation_type": kind}
        try:
            path = (root / filename).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Artifact outside registry")
            stat = path.stat()
            if stat.st_size > MAX_ARTIFACT_BYTES:
                raise ValueError("Artifact too large")
            with projection_lock:
                base.update(project_file(path, stat.st_size, stat.st_mtime_ns, key))
        except FileNotFoundError:
            base.update(status="unavailable", reason="missing")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            base.update(status="unavailable", reason="invalid")
        rows.append(base)
    return rows


def chart_bytes(identifier):
    path = (ROOT / PLOTS[identifier]).resolve()
    if not path.is_relative_to(ROOT.resolve()) or path.stat().st_size > 4_000_000:
        raise ValueError("Invalid chart path or size")
    PNG = b"\x89PNG\r\n\x1a\n"
    raw = path.read_bytes()
    if not raw.startswith(PNG):
        raise ValueError("Invalid chart format")
    return raw
