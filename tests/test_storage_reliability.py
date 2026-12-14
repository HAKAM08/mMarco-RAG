from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import sys
from threading import Barrier, RLock
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError, NetworkTimeout

from src.document_agent import api
from src.document_agent.bm25 import rank_bm25, rank_vectors
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.store import (
    ActivationUncertain, LocalStore, MongoStore, StorageConflict, atlas_index_definition, prepare_rows,
)


class CollectionDouble:
    """Models the specific atomic collection operations used by the store."""
    def __init__(self):
        self.rows = {}
        self.lock = RLock()
        self.indexes = []
        self.hits = []
        self.pipeline = None

    def insert_one(self, row):
        with self.lock:
            if row["_id"] in self.rows:
                raise DuplicateKeyError("duplicate")
            self.rows[row["_id"]] = deepcopy(row)

    def insert_many(self, rows, *, ordered):
        for row in rows:
            self.insert_one(row)

    def find(self, selector, projection=None):
        with self.lock:
            selected = []
            for row in self.rows.values():
                if all(matches(row, k, value) for k, value in selector.items()):
                    if projection and any(projection.values()):
                        result = {k: v for k, v in row.items() if k == "_id" or projection.get(k)}
                    elif projection:
                        result = {k: v for k, v in row.items() if k not in projection}
                    else:
                        result = row
                    selected.append(deepcopy(result))
            return selected

    def find_one(self, selector, projection=None):
        return next(iter(self.find(selector, projection)), None)

    def update_one(self, selector, changes, upsert=False):
        with self.lock:
            row = self.find_one(selector)
            if row is None:
                if upsert:
                    self.insert_one({**selector, **changes["$setOnInsert"]})
                return SimpleNamespace(matched_count=0)
            row.update(changes.get("$set", {}))
            for field, value in changes.get("$inc", {}).items():
                row[field] += value
            for field, value in changes.get("$push", {}).items():
                row[field].append(value)
            self.rows[row["_id"]] = row
            return SimpleNamespace(matched_count=1)

    def list_search_indexes(self, *, name):
        return self.indexes

    def aggregate(self, pipeline):
        self.pipeline = pipeline
        return self.hits


def matches(row, key, value):
    if not isinstance(value, dict):
        return row.get(key) == value
    if "$in" in value:
        return row.get(key) in value["$in"]
    if "$nin" in value:
        return row.get(key) not in value["$nin"]
    return (key in row) == value["$exists"]


def mongo_double():
    store = MongoStore.__new__(MongoStore)
    for attr in ("legacy", "collection", "catalog", "generations", "manifests"):
        setattr(store, attr, CollectionDouble())
    return store


def chunk(doc="doc", text="ancien texte", i=0):
    return {"chunk_id": f"{doc}:{i}", "document_id": doc, "filename": f"{doc}.pdf",
            "page": i + 1, "chunk_index": 0, "text": text, "embedding": [1.0, 0.0]}


@pytest.fixture(params=["local", "mongo-double"])
def store(request, tmp_path):
    return LocalStore(tmp_path / "chunks.json") if request.param == "local" else mongo_double()


def test_manifest_fields_and_operational_metadata(manifest_factory):
    manifest = manifest_factory()
    assert manifest == manifest_factory()
    assert manifest.embedding_space_id == manifest_factory().embedding_space_id
    for fields in ({"checkpoint_sha256": "c" * 64}, {"tokenizer_sha256": "d" * 64},
                   {"preprocessing_version": "v2"}, {"dimensions": 128}):
        assert replace(manifest, **fields).embedding_space_id != manifest.embedding_space_id
    first = dict(manifest.record(), embedded_at="2025", checkpoint_path="/original")
    second = dict(manifest.record(), embedded_at="2026", checkpoint_path="/copy")
    assert first["embedding_space_id"] == second["embedding_space_id"]


def test_real_manifest_copied_checkpoint(tmp_path):
    original = CustomEmbedder(api.ROOT)
    source = api.ROOT / "checkpoints/v3/control_best.pt"
    target = tmp_path / "copy.pt"
    target.write_bytes(source.read_bytes())
    renamed = CustomEmbedder(api.ROOT, target)
    assert original.manifest == renamed.manifest
    assert original.manifest.checkpoint_sha256 == sha256(source.read_bytes()).hexdigest()
    original.manifest.validate(original.encode(["recherche documentaire"])[0])


@pytest.mark.parametrize("invalid", [[1.0], [1.0, float("nan")], [float("inf"), 0], [0, 0], [True, 0]])
def test_invalid_vectors(manifest_factory, invalid):
    with pytest.raises(ValueError):
        manifest_factory().validate(invalid)


def test_replacement_staging_snapshot_rollback_and_retention(store, manifest_factory):
    manifest = manifest_factory()
    first = store.begin("doc")
    store.put_document("doc", [chunk()], manifest, pending=first)
    snapshot = store.all_chunks()
    replacement = store.begin("doc")
    rows = prepare_rows(replacement, [chunk(text="nouveau texte", i=1)], manifest)
    store._stage(replacement, rows, manifest)
    assert store.all_chunks() == snapshot
    store._activate(replacement, replacement.generation_id, "doc.pdf", manifest.embedding_space_id)
    assert store.list_documents()[0]["chunks"] == 1
    assert store.all_chunks("doc")[0]["page"] == 2
    assert rank_bm25("ancien", store.all_chunks()) == []
    assert rank_bm25("ancien", snapshot)
    assert store.retention_status("doc", replacement.generation_id) == "active"
    assert store.retention_status("doc", first.generation_id) == "retained_for_reads_and_rollback"
    with pytest.raises(ValueError):
        store.rollback("doc", "not-a-generation", 2, manifest)
    with pytest.raises(ValueError):
        store.rollback("doc", first.generation_id, 2, replace(manifest, checkpoint_sha256="c" * 64))
    store.rollback("doc", first.generation_id, 2, manifest)
    assert store.all_chunks()[0]["page"] == 1
    with pytest.raises(StorageConflict):
        store.rollback("doc", replacement.generation_id, 2, manifest)


def test_write_failure_and_invalid_associations_preserve_previous(store, manifest_factory):
    manifest = manifest_factory()
    store.put_document("doc", [chunk()], manifest)
    for bad in ([], [chunk(), chunk()], [dict(chunk(), document_id="wrong")],
                [dict(chunk(), page=0)], [dict(chunk(), text=" \t")],
                [dict(chunk(), embedding_space_id="wrong")], [dict(chunk(), generation_id="wrong")]):
        pending = store.begin("doc")
        with pytest.raises(ValueError):
            store.put_document("doc", bad, manifest, pending=pending)
        assert store._generation(pending.generation_id)["status"] == "failed"
        assert store.all_chunks()[0]["text"] == "ancien texte"


@pytest.mark.parametrize("same_document", [True, False])
def test_concurrent_cas(store, manifest_factory, same_document):
    manifest = manifest_factory()
    start = Barrier(2)

    def upload(doc_id, text):
        pending = store.begin(doc_id)
        start.wait(timeout=10)
        try:
            store.put_document(doc_id, [chunk(doc_id, text)], manifest, pending=pending)
            return "published"
        except StorageConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(upload, "a", "alpha")
        b = pool.submit(upload, "a" if same_document else "b", "beta")
    assert sorted((a.result(), b.result())) == (
        ["conflict", "published"] if same_document else ["published", "published"])
    assert len(store.all_chunks()) == (1 if same_document else 2)


def test_partial_mongo_write_and_duplicate_reservation(manifest_factory, monkeypatch):
    store = mongo_double()
    manifest = manifest_factory()
    store.put_document("doc", [chunk()], manifest)
    pending = store.begin("doc")
    with pytest.raises(StorageConflict):
        store._reserve(pending)

    original = store.collection.insert_many

    def partial(rows, *, ordered):
        store.collection.insert_one(rows[0])
        raise NetworkTimeout("lost connection after first chunk")

    monkeypatch.setattr(store.collection, "insert_many", partial)
    with pytest.raises(NetworkTimeout):
        store.put_document("doc", [chunk(text="staging"), chunk(i=1)], manifest, pending=pending)
    assert store._generation(pending.generation_id)["status"] == "failed"
    assert len(store._generation_rows(pending.generation_id)) == 1
    assert [row["text"] for row in store.all_chunks()] == ["ancien texte"]
    monkeypatch.setattr(store.collection, "insert_many", original)
    store.put_document("doc", [chunk(text="retry")], manifest)
    assert [row["text"] for row in store.all_chunks()] == ["retry"]


@pytest.mark.parametrize("applied", [True, False])
def test_uncertain_activation_and_retry(store, manifest_factory, monkeypatch, applied):
    manifest = manifest_factory()
    store.put_document("doc", [chunk()], manifest)
    original = store._cas
    pending = store.begin("doc")

    def during_cas(*args):
        if applied:
            original(*args)
        raise NetworkTimeout("ack lost")

    monkeypatch.setattr(store, "_cas", during_cas)
    if applied:
        assert store.put_document("doc", [chunk(text="actualisé")], manifest, pending=pending) == 1
    else:
        with pytest.raises(ActivationUncertain) as err:
            store.put_document("doc", [chunk(text="actualisé")], manifest, pending=pending)
        assert err.value.generation_id == pending.generation_id
    assert store.reconcile_activation("doc", pending.generation_id) is applied
    assert store._generation(pending.generation_id)["status"] == "ready"
    assert store.all_chunks()[0]["text"] == ("actualisé" if applied else "ancien texte")
    monkeypatch.setattr(store, "_cas", original)
    store.put_document("doc", [chunk(text="fresh retry")], manifest)
    assert store.reconcile_activation("doc", pending.generation_id) is applied


def test_interrupted_ready_generation_remains_invisible_after_restart(tmp_path, manifest_factory):
    path = tmp_path / "chunks.json"
    store = LocalStore(path)
    manifest = manifest_factory()
    store.put_document("doc", [chunk()], manifest)
    pending = store.begin("doc")
    store._stage(pending, prepare_rows(pending, [chunk(text="orphan")], manifest), manifest)
    reopened = LocalStore(path)
    assert reopened.all_chunks()[0]["text"] == "ancien texte"
    assert reopened.retention_status("doc", pending.generation_id) == "never_published_or_unresolved"
    reopened.put_document("doc", [chunk(text="fresh")], manifest)
    assert reopened.all_chunks()[0]["text"] == "fresh"


def test_legacy_inventory_and_dense_scope(store, manifest_factory):
    legacy = chunk("legacy", "voiture")
    if isinstance(store, LocalStore):
        store.filepath.write_text(json.dumps([legacy]), encoding="utf-8")
    else:
        store.legacy.insert_one(dict(legacy, _id="legacy"))
    manifest = manifest_factory()
    alternate = replace(manifest, checkpoint_sha256="d" * 64)
    store.put_document("a", [chunk("a", "voiture")], manifest)
    store.put_document("b", [chunk("b", "voiture")], alternate)
    assert {r["document_id"] for r, _ in rank_bm25("voiture", store.all_chunks())} == {"legacy", "a", "b"}
    assert [r["document_id"] for r, _ in rank_vectors([1, 0], store.dense_chunks(manifest))] == ["a"]
    assert store.dense_chunks(manifest, "legacy") == []
    assert {r["document_id"]: r["dense_compatibility"] for r in store.inventory(manifest)} == {
        "a": "compatible", "b": "incompatible", "legacy": "unknown"}
    assert store.all_chunks("a")[0]["page"] == 1
    store.put_document("legacy", [chunk("legacy", "reindexed")], manifest)
    assert [row["text"] for row in store.all_chunks("legacy")] == ["reindexed"]
    if isinstance(store, LocalStore):
        assert store._read()["legacy"][0] == legacy
    else:
        assert store.legacy.find_one({"_id": "legacy"})["text"] == "voiture"


def test_atlas_filters_coverage_and_reported_fallback(manifest_factory, monkeypatch, signed_in):
    manifest = manifest_factory()
    store = mongo_double()
    store.put_document("doc", [chunk(), chunk(i=1)], manifest)
    pending = store.begin("doc")
    rows = prepare_rows(pending, [chunk(text="staged")], manifest)
    store._stage(pending, rows, manifest)
    active = store.all_chunks()
    store.collection.indexes = [{"status": "READY", "queryable": True, "type": "vectorSearch",
                                 "latestDefinition": atlas_index_definition(2)}]
    store.collection.hits = [{"_id": row["_id"], "score": 0.9 - i / 10} for i, row in enumerate(active)]
    ranked, mode, reason = store.atlas_vector_search([1, 0], 1, "index", manifest)
    search = store.collection.pipeline[0]["$vectorSearch"]
    assert search["exact"] and search["limit"] == 2
    assert search["filter"] == {"embedding_space_id": manifest.embedding_space_id,
                                "generation_id": {"$in": [active[0]["generation_id"]]}}
    assert (mode, reason, ranked[0][0]["page"]) == ("vector_atlas", None, 1)
    store.collection.hits[1]["_id"] = f"{pending.generation_id}:doc:0"
    assert store.atlas_vector_search([1, 0], 2, "index", manifest)[1:] == (
        "vector_local", "atlas_snapshot_coverage_unverified")
    store.collection.indexes[0]["latestDefinition"] = atlas_index_definition(128)
    assert store.atlas_vector_search([1, 0], 2, "index", manifest)[1:] == (
        "vector_local", "atlas_index_unavailable_or_incompatible")
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "get_embedder", lambda: SimpleNamespace(manifest=manifest, encode=lambda _: [[1, 0]]))
    client, owner = signed_in
    scoped = store.owned(owner)
    scoped.put_document("private", [chunk("private")], manifest)
    data = client.post("/search", json={"query": "texte", "mode": "vector_atlas"}).json()
    assert data["mode"] == "vector_local" and data["requested_mode"] == "vector_atlas"
    assert data["results"][0]["generation_id"] == scoped.all_chunks()[0]["generation_id"]


def test_atlas_operation_error_and_incomplete_authoritative_snapshot(manifest_factory, monkeypatch):
    manifest = manifest_factory()
    store = mongo_double()
    store.put_document("doc", [chunk(), chunk(i=1)], manifest)

    def timeout(*_args, **_kwargs):
        raise NetworkTimeout("private diagnostic")

    monkeypatch.setattr(store.collection, "list_search_indexes", timeout)
    ranked, mode, reason = store.atlas_vector_search([1, 0], 2, "index", manifest)
    assert len(ranked) == 2
    assert (mode, reason) == ("vector_local", "atlas_operation_unavailable")
    store.collection.rows.pop(next(iter(store.collection.rows)))
    with pytest.raises(RuntimeError, match="complete active generation"):
        store.all_chunks()


def test_local_inventory_dry_run_is_read_only(tmp_path, manifest_factory, monkeypatch, capsys):
    from scripts import inventory_document_embeddings as inventory

    path = tmp_path / "export.json"
    original = json.dumps([chunk("legacy")]).encode()
    path.write_bytes(original)
    monkeypatch.setattr(inventory, "CustomEmbedder", lambda *_: SimpleNamespace(manifest=manifest_factory()))
    monkeypatch.setattr(sys, "argv", ["inventory", "--dry-run", "--local-json", str(path)])
    inventory.main()
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] is True
    assert result["documents"][0]["dense_compatibility"] == "unknown"
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_failed_embedding_preserves_old_document_and_redacts_error(store, manifest_factory, monkeypatch, signed_in):
    from src.document_agent.indexing import owned_document_id
    client, owner = signed_in
    payload = b"%PDF-1.4 synthetic bytes"
    doc_id = sha256(payload).hexdigest()
    manifest = manifest_factory()
    scoped = store.owned(owner)
    owned_id = owned_document_id(owner, doc_id)
    scoped.put_document(owned_id, [chunk(owned_id)], manifest)
    original = scoped.all_chunks(owned_id)
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "_extract_pdf", lambda *_: (doc_id, [chunk(doc_id, "new")], 1))

    def fail(_texts):
        raise RuntimeError("sensitive filesystem detail")

    monkeypatch.setattr(api, "get_embedder", lambda: SimpleNamespace(manifest=manifest, encode=fail))
    response = client.post(
        "/documents/upload", files={"file": ("fixture.pdf", payload, "application/pdf")})
    assert response.status_code == 503
    assert response.json() == {"detail": {"code": "document_indexing_unavailable"}}
    assert scoped.all_chunks(owned_id) == original
