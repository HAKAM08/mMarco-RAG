"""Immutable document generations, with one authoritative catalog pointer per document."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from uuid import UUID, uuid4

from pymongo.errors import DuplicateKeyError, PyMongoError

from .bm25 import rank_vectors
from .provenance import EmbeddingManifest

logger = logging.getLogger(__name__)
ATLAS_COVERAGE_LIMIT = 1000


class StorageConflict(RuntimeError):
    """A newer document revision won the compare-and-swap."""


class ActivationUncertain(RuntimeError):
    def __init__(self, document_id: str, generation_id: str, operation_id: str):
        self.document_id = document_id
        self.generation_id = generation_id
        self.operation_id = operation_id
        super().__init__("Publication acknowledgement could not be verified")


@dataclass(frozen=True)
class PendingGeneration:
    document_id: str
    generation_id: str
    revision: int
    owner_id: str | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def checked_chunks(document_id: str, chunks: list[dict], manifest: EmbeddingManifest) -> None:
    if not chunks:
        raise ValueError("Document has no searchable chunks")
    ids = set()
    locations = set()
    space = manifest.embedding_space_id
    for row in chunks:
        chunk_id = row.get("chunk_id")
        page, index = row.get("page"), row.get("chunk_index")
        if (row.get("document_id") != document_id or not isinstance(chunk_id, str)
                or not chunk_id or chunk_id in ids or type(page) is not int or page < 1
                or type(index) is not int or index < 0 or (page, index) in locations
                or not isinstance(row.get("text"), str) or not row["text"].strip()
                or not isinstance(row.get("filename"), str) or not row["filename"].strip()
                or row["filename"] != chunks[0]["filename"]):
            raise ValueError("Invalid or duplicate document chunk metadata")
        if row.get("embedding_space_id") != space:
            raise ValueError("Chunk embedding manifest does not match")
        manifest.validate(row.get("embedding"))
        ids.add(chunk_id)
        locations.add((page, index))


def prepare_rows(pending: PendingGeneration, chunks: list[dict],
                 manifest: EmbeddingManifest) -> list[dict]:
    timestamp = now()
    space = manifest.embedding_space_id
    rows = []
    for chunk in chunks:
        if ("generation_id" in chunk and chunk["generation_id"] != pending.generation_id
                or "embedding_space_id" in chunk and chunk["embedding_space_id"] != space):
            raise ValueError("Chunk generation or space does not match replacement")
        rows.append(dict(chunk, generation_id=pending.generation_id, embedding_space_id=space,
                         embedded_at=timestamp))
        if pending.owner_id is not None:
            if chunk.get("owner_id", pending.owner_id) != pending.owner_id:
                raise ValueError("Invalid chunk owner")
            rows[-1]["owner_id"] = pending.owner_id
    checked_chunks(pending.document_id, rows, manifest)
    return rows


def compatible_chunks(chunks: list[dict], manifest: EmbeddingManifest) -> list[dict]:
    """Select numerically valid rows from an already captured active snapshot."""
    space = manifest.embedding_space_id
    compatible = []
    for row in chunks:
        if not row.get("generation_id") or row.get("embedding_space_id") != space:
            continue
        try:
            manifest.validate(row.get("embedding"))
        except ValueError:
            continue
        compatible.append(row)
    return compatible


class GenerationStore:
    owner_id = None

    def owned(self, owner_id: str):
        if UUID(owner_id).hex != owner_id or self.owner_id is not None:
            raise ValueError("Invalid workspace scope")
        scoped = copy(self)
        scoped.owner_id = owner_id
        return scoped

    def begin(self, document_id: str) -> PendingGeneration:
        revision = self._document(document_id).get("revision", 0)
        pending = PendingGeneration(document_id, uuid4().hex, revision, self.owner_id)
        self._reserve(pending)
        return pending

    def abandon(self, pending: PendingGeneration) -> None:
        if pending.owner_id != self.owner_id:
            raise ValueError("Invalid generation owner")
        # Only incomplete staging can be marked failed. Ready data may have been published.
        try:
            self._fail_staging(pending.generation_id)
        except Exception as exc:
            logger.warning("Unable to record staging failure generation=%s error=%s",
                           pending.generation_id, type(exc).__name__)

    def put_document(self, document_id: str, chunks: list[dict], manifest: EmbeddingManifest,
                     *, pending: PendingGeneration | None = None) -> int:
        pending = pending or self.begin(document_id)
        if pending.document_id != document_id or pending.owner_id != self.owner_id:
            raise ValueError("Replacement belongs to a different document")
        try:
            rows = prepare_rows(pending, chunks, manifest)
            self._stage(pending, rows, manifest)
        except Exception:
            self.abandon(pending)
            raise
        self._activate(pending, pending.generation_id, rows[0]["filename"], manifest.embedding_space_id)
        return len(rows)

    def reconcile_activation(self, document_id: str, generation_id: str) -> bool:
        return any(entry["generation_id"] == generation_id
                   for entry in self._document(document_id).get("activations", []))

    def activation_receipt(self, document_id: str, operation_id: str) -> dict | None:
        return next((entry for entry in self._document(document_id).get("activations", [])
                     if entry["operation_id"] == operation_id), None)

    def rollback(self, document_id: str, generation_id: str, revision: int,
                 manifest: EmbeddingManifest) -> None:
        document = self._document(document_id)
        if document.get("revision") != revision:
            raise StorageConflict("Document revision changed")
        if document.get("active_generation_id") == generation_id:
            raise ValueError("Generation is already active")
        if not any(row["generation_id"] == generation_id for row in document.get("activations", [])):
            raise ValueError("Rollback target was never activated for this document")
        self._verify_generation(document_id, generation_id, manifest)
        self._activate(PendingGeneration(document_id, uuid4().hex, revision, self.owner_id), generation_id,
                       self._generation(generation_id)["filename"], manifest.embedding_space_id)

    def _verify_generation(self, document_id: str, generation_id: str,
                           manifest: EmbeddingManifest, *, require_ready: bool = True) -> None:
        meta = self._generation(generation_id)
        rows = self._generation_rows(generation_id)
        if (meta.get("document_id") != document_id
                or meta.get("owner_id") != self.owner_id
                or meta.get("embedding_space_id") != manifest.embedding_space_id
                or self._registered_manifest(manifest.embedding_space_id) != manifest.record()
                or (require_ready and meta.get("status") != "ready")
                or meta.get("expected_chunk_count") != len(rows)
                or any(row.get("generation_id") != generation_id
                       or row.get("owner_id") != self.owner_id for row in rows)):
            raise ValueError("Generation is incomplete or incompatible")
        checked_chunks(document_id, rows, manifest)

    def _activate(self, pending: PendingGeneration, target: str, filename: str, space: str) -> None:
        meta = self._generation(target)
        if (pending.owner_id != self.owner_id or meta.get("owner_id") != self.owner_id
                or meta.get("status") != "ready" or meta.get("document_id") != pending.document_id
                or meta.get("embedding_space_id") != space):
            raise ValueError("Only a sealed compatible generation can be activated")
        receipt = {"operation_id": pending.generation_id, "generation_id": target, "activated_at": now(),
                   "expected_chunk_count": meta["expected_chunk_count"]}
        if self.owner_id is not None:
            receipt["owner_id"] = self.owner_id
        try:
            if self._cas(pending, target, filename, space, receipt):
                return
        except (PyMongoError, OSError) as exc:
            try:
                if self._receipt_exists(pending):
                    return
            except (PyMongoError, OSError):
                pass
            raise ActivationUncertain(pending.document_id, target, pending.generation_id) from exc
        try:
            committed = self._receipt_exists(pending)
        except (PyMongoError, OSError) as exc:
            raise ActivationUncertain(pending.document_id, target, pending.generation_id) from exc
        if not committed:
            raise StorageConflict("Document revision changed")

    def dense_chunks(self, manifest: EmbeddingManifest, document_id=None):
        if self._registered_manifest(manifest.embedding_space_id) != manifest.record():
            return []
        return compatible_chunks(self.all_chunks(document_id), manifest)

    def compatible_snapshot(self, chunks, manifest: EmbeddingManifest):
        """Filter a caller's already captured visibility snapshot without reopening it."""
        if self._registered_manifest(manifest.embedding_space_id) != manifest.record():
            return []
        return compatible_chunks([row for row in chunks if row.get("owner_id") == self.owner_id], manifest)

    def _receipt_exists(self, pending: PendingGeneration) -> bool:
        return self.activation_receipt(pending.document_id, pending.generation_id) is not None

    def list_documents(self) -> list[dict]:
        grouped = {}
        for row in self.all_chunks(include_embeddings=False):
            doc_id = row["document_id"]
            doc = grouped.setdefault(doc_id, {
                "document_id": doc_id, "filename": row["filename"], "chunks": 0,
                "active_generation_id": row.get("generation_id"),
                "embedding_space_id": row.get("embedding_space_id") if row.get("generation_id") else None,
                "embedding_provenance": "versioned" if row.get("generation_id") else "unknown",
            })
            doc["chunks"] += 1
            if "processing" in row:
                doc["processing"] = row["processing"]
        return sorted(grouped.values(), key=lambda row: (row["filename"], row["document_id"]))

    def inventory(self, manifest: EmbeddingManifest) -> list[dict]:
        space = manifest.embedding_space_id
        documents = self.list_documents()
        registered = self._registered_manifest(space) == manifest.record()
        for row in documents:
            found = row["embedding_space_id"]
            row["dense_compatibility"] = ("unknown" if found is None or (found == space and not registered)
                                          else "compatible" if found == space else "incompatible")
        return documents

    def retention_status(self, document_id: str, generation_id: str) -> str:
        """Read-only classification. Phase 1B retains all generations."""
        if self._document(document_id).get("active_generation_id") == generation_id:
            return "active"
        if self.reconcile_activation(document_id, generation_id):
            return "retained_for_reads_and_rollback"
        return "never_published_or_unresolved"


def visible_rows(rows, pointers, document_id=None, include_embeddings=True):
    for row in rows:
        doc_id = row["document_id"]
        if document_id is not None and doc_id != document_id:
            continue
        generation = row.get("generation_id")
        active_generation, space = pointers.get(doc_id, (None, None))
        if generation != active_generation:
            continue
        if row.get("embedding_space_id") == space and include_embeddings:
            yield row
        else:
            yield {key: value for key, value in row.items() if key != "embedding"
                   and (key != "embedding_space_id" or row[key] == space)}


class LocalStore(GenerationStore):
    def __init__(self, filepath: Path):
        self.filepath = Path(filepath)

    def owned(self, owner_id: str):
        scoped = super().owned(owner_id)
        scoped.filepath = self.filepath.parent / "workspaces" / owner_id / self.filepath.name
        return scoped

    def _read(self) -> dict:
        try:
            with self.filepath.open(encoding="utf-8") as file:
                state = json.load(file)
        except FileNotFoundError:
            state = []
        if isinstance(state, list):
            return {"schema_version": 1, "documents": {}, "generations": {}, "manifests": {},
                    "legacy": state}
        return state

    @contextmanager
    def _locked(self):
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.filepath.with_suffix(self.filepath.suffix + ".lock")
        with lock_path.open("a+b") as lock:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            # Closing the handle releases the OS lock, including on process interruption.
            yield

    @contextmanager
    def _edit(self):
        with self._locked():
            state = self._read()
            yield state
            fd, tmp = tempfile.mkstemp(prefix="pfa_", suffix=".json", dir=self.filepath.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    # Legacy JSON written by the old store could contain NaN.
                    # Preserve those rows as-is; versioned vectors are validated.
                    json.dump(state, out, ensure_ascii=False)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, self.filepath)
                if os.name != "nt":
                    directory = os.open(self.filepath.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def _document(self, doc_id):
        row = self._read()["documents"].get(doc_id, {})
        return row if row.get("owner_id") == self.owner_id else {}

    def _generation(self, generation):
        row = self._read()["generations"].get(generation, {})
        return row if row.get("owner_id") == self.owner_id else {}

    def _generation_rows(self, generation):
        return self._generation(generation).get("rows", [])

    def _registered_manifest(self, space):
        return self._read()["manifests"].get(space)

    def _reserve(self, pending):
        with self._edit() as state:
            if pending.generation_id in state["generations"]:
                raise StorageConflict("Duplicate generation identifier")
            state["generations"][pending.generation_id] = generation_metadata(pending)

    def _fail_staging(self, generation):
        with self._edit() as state:
            meta = state["generations"].get(generation, {})
            if meta.get("status") == "staging" and meta.get("owner_id") == self.owner_id:
                meta["status"] = "failed"

    def _stage(self, pending, rows, manifest):
        with self._edit() as state:
            meta = state["generations"][pending.generation_id]
            if (meta["status"] != "staging" or meta.get("owner_id") != pending.owner_id
                    or pending.owner_id != self.owner_id or meta["document_id"] != pending.document_id
                    or meta["base_revision"] != pending.revision):
                raise StorageConflict("Generation is already sealed")
            record = manifest.record()
            space = record["embedding_space_id"]
            if state["manifests"].setdefault(space, record) != record:
                raise ValueError("Manifest registry mismatch")
            meta.update(staged_metadata(rows, space), rows=rows, status="ready")

    def _cas(self, pending, target, filename, space, receipt):
        with self._edit() as state:
            current = state["documents"].get(pending.document_id, {})
            if (current and current.get("owner_id") != self.owner_id) or current.get("revision", 0) != pending.revision:
                return False
            state["documents"][pending.document_id] = {
                **current, "active_generation_id": target, "revision": pending.revision + 1,
                "filename": filename, "embedding_space_id": space,
                "expected_chunk_count": receipt["expected_chunk_count"],
                "created_at": current.get("created_at", receipt["activated_at"]),
                "updated_at": receipt["activated_at"],
                "activations": [*current.get("activations", []), receipt],
            }
            if self.owner_id is not None:
                state["documents"][pending.document_id]["owner_id"] = self.owner_id
        return True

    def all_chunks(self, document_id=None, *, include_embeddings=True):
        return self._snapshot_rows(self._read(), document_id, include_embeddings)

    def dense_chunks(self, manifest: EmbeddingManifest, document_id=None):
        state = self._read()
        if state["manifests"].get(manifest.embedding_space_id) != manifest.record():
            return []
        return compatible_chunks(self._snapshot_rows(state, document_id, True), manifest)

    def _snapshot_rows(self, state, document_id, include_embeddings):
        pointers = {doc_id: (doc["active_generation_id"], doc["embedding_space_id"])
                    for doc_id, doc in state["documents"].items() if doc.get("owner_id") == self.owner_id}
        rows = list(state["legacy"]) if self.owner_id is None else []
        for doc_id, (generation, _) in pointers.items():
            if document_id is None or doc_id == document_id:
                rows.extend(state["generations"][generation]["rows"])
        return list(visible_rows((row for row in rows if row.get("owner_id") == self.owner_id),
                                 pointers, document_id, include_embeddings))


def generation_metadata(pending):
    return {"document_id": pending.document_id, "base_revision": pending.revision,
            "status": "staging", "created_at": now()} | (
        {"owner_id": pending.owner_id} if pending.owner_id is not None else {})


def staged_metadata(rows, space):
    return {"embedding_space_id": space, "expected_chunk_count": len(rows),
            "filename": rows[0]["filename"], "embedded_at": rows[0]["embedded_at"],
            "content_fingerprint": rows[0].get("content_fingerprint", rows[0]["document_id"]),
            "extraction_method": rows[0].get("extraction_method", "pdf_text"),
            **({"processing": rows[0]["processing"]} if "processing" in rows[0] else {})}


def atlas_index_definition(dimensions: int, *, owned=True) -> dict:
    return {"fields": [
        {"type": "vector", "path": "embedding", "numDimensions": dimensions, "similarity": "cosine"},
        {"type": "filter", "path": "embedding_space_id"},
        {"type": "filter", "path": "generation_id"},
    ] + ([{"type": "filter", "path": "owner_id"}] if owned else [])}


def atlas_pipeline(vector, index_name, space, generations, expected_count, owner_id=None):
    return [
        {"$vectorSearch": {
            "index": index_name, "path": "embedding", "queryVector": vector, "exact": True,
            "limit": expected_count,
            "filter": {"embedding_space_id": space, "generation_id": {"$in": sorted(generations)}} | (
                {"owner_id": owner_id} if owner_id is not None else {}),
        }},
        {"$project": {"score": {"$meta": "vectorSearchScore"}}},
    ]


class MongoStore(GenerationStore):
    def __init__(self, uri: str, database: str = "pfa_agent", collection: str = "chunks"):
        if not uri:
            raise ValueError("MongoDB configuration is missing")
        from pymongo import MongoClient, ReadPreference
        from pymongo.read_concern import ReadConcern
        from pymongo.write_concern import WriteConcern

        self.client = MongoClient(uri, serverSelectionTimeoutMS=7000, timeoutMS=12000)
        db = self.client.get_database(database, read_preference=ReadPreference.PRIMARY,
                                      read_concern=ReadConcern("majority"),
                                      write_concern=WriteConcern(w="majority"))
        self.legacy = db[collection]
        self.collection = db[f"{collection}__versioned"]
        self.catalog = db[f"{collection}__documents"]
        self.generations = db[f"{collection}__generations"]
        self.manifests = db[f"{collection}__manifests"]

    def _scope(self, selector):
        return {**selector, "owner_id": self.owner_id}

    def _document(self, doc_id):
        return self.catalog.find_one(self._scope({"_id": doc_id})) or {}

    def _generation(self, generation):
        return self.generations.find_one(self._scope({"_id": generation})) or {}

    def _generation_rows(self, generation):
        return list(self.collection.find(self._scope({"generation_id": generation}), {"_id": 0}))

    def _registered_manifest(self, space):
        return self.manifests.find_one({"_id": space}, {"_id": 0})

    def _reserve(self, pending):
        try:
            self.generations.insert_one({"_id": pending.generation_id, **generation_metadata(pending)})
        except DuplicateKeyError as exc:
            raise StorageConflict("Duplicate generation identifier") from exc

    def _fail_staging(self, generation):
        self.generations.update_one(self._scope({"_id": generation, "status": "staging"}),
                                    {"$set": {"status": "failed"}})

    def _stage(self, pending, rows, manifest):
        record = manifest.record()
        space = record["embedding_space_id"]
        try:
            self.manifests.update_one({"_id": space}, {"$setOnInsert": record}, upsert=True)
        except DuplicateKeyError:
            if self._registered_manifest(space) != record:
                raise
        selector = {"_id": pending.generation_id, "status": "staging", "document_id": pending.document_id,
                    "base_revision": pending.revision,
                    "expected_chunk_count": {"$exists": False}}
        if not self.generations.update_one(self._scope(selector), {"$set": staged_metadata(rows, space)}).matched_count:
            raise StorageConflict("Generation is already sealed")
        self.collection.insert_many([dict(row, _id=f"{pending.generation_id}:{row['chunk_id']}")
                                     for row in rows], ordered=True)
        self._verify_generation(pending.document_id, pending.generation_id, manifest, require_ready=False)
        if not self.generations.update_one(self._scope({"_id": pending.generation_id, "status": "staging"}),
                                           {"$set": {"status": "ready"}}).matched_count:
            raise StorageConflict("Generation is no longer staging")

    def _cas(self, pending, target, filename, space, receipt):
        fields = {"active_generation_id": target, "filename": filename,
                  "embedding_space_id": space, "updated_at": receipt["activated_at"],
                  "expected_chunk_count": receipt["expected_chunk_count"]}
        if self.owner_id is not None:
            fields["owner_id"] = self.owner_id
        if pending.revision == 0:
            try:
                self.catalog.insert_one({"_id": pending.document_id, **fields, "revision": 1,
                                         "created_at": receipt["activated_at"], "activations": [receipt]})
            except DuplicateKeyError:
                return False
            return True
        result = self.catalog.update_one(self._scope({"_id": pending.document_id, "revision": pending.revision}),
                                         {"$set": fields, "$inc": {"revision": 1},
                                          "$push": {"activations": receipt}})
        return bool(result.matched_count)

    def all_chunks(self, document_id=None, *, include_embeddings=True):
        scope = {} if document_id is None else {"_id": document_id}
        catalog = list(self.catalog.find(
            self._scope(scope), {"active_generation_id": 1, "embedding_space_id": 1, "expected_chunk_count": 1}))
        pointers = {row["_id"]: (row["active_generation_id"], row["embedding_space_id"]) for row in catalog}
        projection = {} if include_embeddings else {"embedding": 0}
        legacy_query = ({"document_id": {"$nin": list(pointers)}} if document_id is None
                        else {"document_id": document_id})
        legacy_query["generation_id"] = {"$exists": False}
        legacy = (self.legacy.find(self._scope(legacy_query), projection)
                  if self.owner_id is None and document_id not in pointers else ())
        current = self.collection.find(self._scope({"generation_id": {"$in": [gid for gid, _ in pointers.values()]}}),
                                       projection) if pointers else ()
        rows = list(visible_rows(chain(legacy, current), pointers, document_id, include_embeddings))
        counts = Counter(row["generation_id"] for row in rows if row.get("generation_id"))
        if any(counts[doc["active_generation_id"]] != doc["expected_chunk_count"] for doc in catalog):
            raise RuntimeError("Could not read the complete active generation snapshot")
        return rows

    def atlas_vector_search(self, vector, top_k, index_name, manifest, document_id=None, *, snapshot=None):
        manifest.validate(vector)
        rows = (self.dense_chunks(manifest, document_id) if snapshot is None
                else self.compatible_snapshot(snapshot, manifest))
        if not rows:
            return [], "vector_local", "no_compatible_active_vectors"
        reason = "atlas_coverage_limit"
        if len(rows) <= ATLAS_COVERAGE_LIMIT:
            try:
                reason = "atlas_index_unavailable_or_incompatible"
                indexes = self.collection.list_search_indexes(name=index_name)
                if any(index_ready(index, manifest.dimensions, owned=self.owner_id is not None) for index in indexes):
                    by_id = {row["_id"]: row for row in rows}
                    generations = {row["generation_id"] for row in rows}
                    hits = list(self.collection.aggregate(atlas_pipeline(
                        vector, index_name, manifest.embedding_space_id, generations, len(rows), self.owner_id)))
                    ids = {hit.get("_id") for hit in hits}
                    reason = "atlas_snapshot_coverage_unverified"
                    if (len(hits) == len(rows) == len(ids) and ids == by_id.keys()
                            and all(type(hit.get("score")) in (int, float)
                                    and math.isfinite(hit["score"]) for hit in hits)):
                        ranked = [(by_id[hit["_id"]], hit["score"]) for hit in hits]
                        ranked.sort(key=lambda item: (-item[1], item[0]["chunk_id"]))
                        return ranked[:top_k], "vector_atlas", None
            except PyMongoError as exc:
                logger.warning("Atlas query unavailable error=%s", type(exc).__name__)
                reason = "atlas_operation_unavailable"
        return rank_vectors(vector, rows, top_k), "vector_local", reason


def index_ready(index, dimensions, *, owned=True):
    if not (index.get("status") == "READY" and index.get("queryable") is True
            and index.get("type") == "vectorSearch"):
        return False
    fields = index.get("latestDefinition", {}).get("fields", [])
    return all(required in fields for required in atlas_index_definition(dimensions, owned=owned)["fields"])
