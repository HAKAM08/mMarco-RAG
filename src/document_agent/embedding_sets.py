"""Publish complete experimental vectors beside immutable document generations."""
from threading import BoundedSemaphore
from time import time

from .model_registry import MODELS
from .observability import runtime_metrics
from .store import now
from .workspace_records import WorkspaceRecords

REINDEX_LIMIT = 2000
REINDEX_DEADLINE = 600
reindex_slot = BoundedSemaphore(1)
RESEARCH_MODELS = ("v7-bigru", "v7-compact", "v6-full")


def set_key(document_id, generation_id, model_id):
    return f"{document_id}:{generation_id}:{MODELS[model_id].manifest.embedding_space_id}"


def compatible_sets(workspace, snapshot, model_id):
    manifest = MODELS[model_id].manifest
    records = WorkspaceRecords(workspace, "embedding_sets")
    pairs = {(row["document_id"], row["generation_id"]) for row in snapshot if row.get("generation_id")}
    keys = {pair: set_key(*pair, model_id) for pair in pairs}
    published = records.get_many(keys.values())
    compatible = []
    for row in snapshot:
        record = published.get(keys.get((row["document_id"], row.get("generation_id"))))
        if not record or record["status"] != "published" or record["manifest"] != manifest.record():
            continue
        vector = record["vectors"].get(row["chunk_id"])
        if vector is not None:
            try:
                manifest.validate(vector)
            except ValueError:
                continue
            compatible.append(dict(row, embedding=vector))
    return compatible


def run_reindex(records, key, rows, registry, model_id, job_id):
    try:
        with runtime_metrics.operation("reindex") as metric:
            metric["outcome"] = perform_reindex(records, key, rows, registry, model_id, job_id)
    finally:
        reindex_slot.release()


def perform_reindex(records, key, rows, registry, model_id, job_id):
    current = None
    try:
        vectors = {}
        for offset in range(0, len(rows), 32):
            current = records.get(key)
            if not current or current["job_id"] != job_id or current["status"] != "running":
                return "cancelled"
            if current.get("deadline", float("inf")) < time():
                raise TimeoutError("Reindex deadline exceeded")
            batch = rows[offset:offset + 32]
            outputs = registry.encode(model_id, [row["text"] for row in batch])
            vectors.update({row["chunk_id"]: vector for row, vector in zip(batch, outputs, strict=True)})
            complete = offset + len(batch) == len(rows)
            fields = {"completed_chunks": len(vectors), "updated_at": now()}
            if complete:
                if len(vectors) != len(rows):
                    raise ValueError("Duplicate chunk identifiers")
                fields.update(status="published", vectors=vectors)
            if not records.put(key, current | fields, current["revision"]):
                return "cancelled"
        return "ok"
    except Exception:
        if current and current["status"] == "running":
            records.put(key, current | {"status": "failed", "updated_at": now()}, current["revision"])
        return "failed"


def public_status(record):
    visible = {key: value for key, value in record.items()
               if key not in {"vectors", "owner_id", "revision", "id", "deadline"}}
    if record["status"] == "running" and record.get("deadline", 0) < time():
        visible["status"] = "interrupted"
    return visible
