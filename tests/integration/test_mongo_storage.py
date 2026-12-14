"""Opt-in MongoStore tests against the Phase 1C localhost replica set only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import os
from threading import Barrier
from uuid import uuid4

import pytest
from pymongo import MongoClient
from pymongo.errors import BulkWriteError, NetworkTimeout, PyMongoError

from src.document_agent.bm25 import rank_bm25, rank_vectors
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.store import (
    ActivationUncertain, MongoStore, StorageConflict, prepare_rows,
)

pytestmark = pytest.mark.skipif(
    os.getenv("PFA_PHASE1C_MONGO") != "1",
    reason="requires the opt-in Phase 1C disposable MongoDB replica set",
)

URI = "mongodb://127.0.0.1:27183/?directConnection=true&replicaSet=pfa-phase1c-rs"
MEMBER = "phase1c-mongodb:27017"


@pytest.fixture(scope="session")
def mongo_server():
    # No .env, arbitrary URI, or test database name comes from the environment.
    with MongoClient(URI, serverSelectionTimeoutMS=3000, timeoutMS=5000) as client:
        try:
            hello = client.admin.command("hello")
        except PyMongoError as exc:
            pytest.fail(f"Phase 1C replica set unavailable ({type(exc).__name__}); check Compose health")
        if (hello.get("setName") != "pfa-phase1c-rs" or hello.get("hosts") != [MEMBER]
                or hello.get("me") != MEMBER
                or not hello.get("isWritablePrimary") or hello.get("passives") or hello.get("arbiters")):
            pytest.fail("Phase 1C replica-set identity or readiness check failed")
        yield client


@pytest.fixture
def stores(mongo_server):
    name = f"pfa_phase1c_{uuid4().hex}"
    assert name not in mongo_server.list_database_names()
    first = MongoStore(URI, name)
    second = MongoStore(URI, name)
    try:
        yield first, second
    finally:
        try:
            first.client.drop_database(first.catalog.database)
        finally:
            first.client.close()
            second.client.close()


def chunk(doc="doc", text="previous evidence", index=0, vector=None):
    return {"document_id": doc, "chunk_id": f"{doc}:{index}", "text": text,
            "filename": f"{doc}.pdf", "page": index + 1, "chunk_index": 0,
            "extraction_method": "pdf_text", "embedding": [1.0, 0.0] if vector is None else vector}


def race(first, second):
    barrier = Barrier(2, timeout=10)

    def attempt(action):
        barrier.wait()
        try:
            action()
        except StorageConflict:
            return "conflict"
        return "published"

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(attempt, first)
        b = pool.submit(attempt, second)
        return [a.result(), b.result()]


def test_private_sidecars_share_only_successful_owner_revisions(stores):
    from src.document_agent.embedding_sets import compatible_sets, set_key
    from src.document_agent.model_registry import MODELS
    from src.document_agent.workspace_records import WorkspaceRecords

    first, second = stores
    identity = uuid4().hex
    writer, reader = first.owned(identity), second.owned(identity)
    outsider = second.owned(uuid4().hex)
    left = WorkspaceRecords(writer, "conversations")
    right = WorkspaceRecords(reader, "conversations")
    foreign = WorkspaceRecords(outsider, "conversations")
    initial = {"updated_at": "2026-01-01", "messages": []}
    assert left.put("thread", initial)
    assert not right.put("thread", initial)
    assert foreign.get("thread") is None and foreign.list() == []
    def publish(collection, submission):
        if not collection.put("thread", initial | {"messages": [{"submission_id": submission}]}, 1):
            raise StorageConflict("stale conversation")

    result = race(lambda: publish(left, "one"), lambda: publish(right, "two"))
    assert sorted(result) == ["conflict", "published"]
    assert len(left.get("thread")["messages"]) == 1

    record = WorkspaceRecords(writer, "embedding_sets")
    model = "v7-compact"
    key = set_key("doc", "generation", model)
    row = {"document_id": "doc", "generation_id": "generation", "chunk_id": "chunk"}
    initial = {"updated_at": "2026-01-01", "manifest": MODELS[model].manifest.record()}
    assert record.put(key, initial | {"status": "running"})
    assert not compatible_sets(reader, [row], model)
    assert record.put(key, initial | {"status": "cancelled"}, 1)
    assert not record.put(key, initial | {"status": "published"}, 1)
    assert not compatible_sets(reader, [row], model)
    assert record.put(key, initial | {"status": "published", "vectors": {"chunk": [1.] + [0.] * 127}}, 2)
    assert len(compatible_sets(reader, [row], model)) == 1
    assert not compatible_sets(outsider, [row], model)
    assert not compatible_sets(reader, [row | {"generation_id": "replacement"}], model)


def test_research_review_ledger_atomic_freeze_and_privacy(stores, manifest_factory):
    from fastapi import HTTPException
    from src.document_agent.research_reviews import CollectionCreate, Draft, Freeze, Review, ReviewLedger, digest

    first, second = stores
    owner = uuid4().hex
    left, right = ReviewLedger(first.owned(owner)), ReviewLedger(second.owned(owner))
    foreign = ReviewLedger(second.owned(uuid4().hex))
    collection = left.create(CollectionCreate(title="Disposable draft", split="final"))
    identifier = collection["id"]
    document_id = "a" * 64
    writer = first.owned(owner)
    generation = writer.begin(document_id)
    writer.put_document(document_id, [chunk(document_id)], manifest_factory(), pending=generation)
    draft = Draft(question="Quelle valeur est absente ?", criteria="Abstention attendue",
                  category="unsupported", answerable=False,
                  document_scope=[{"document_id": document_id, "generation_id": generation.generation_id}])
    case = left.add(identifier, draft)
    assert foreign.list() == []
    assert right.list()[0]["cases"][0]["id"] == case["id"]
    with pytest.raises(HTTPException) as premature:
        right.freeze(identifier, Freeze(protocol="Protocol specified before evaluation"))
    assert premature.value.status_code == 409
    barrier = Barrier(2, timeout=10)
    review = Review(decision="accept", confidence=4, note="Synthetic test review", adjudicated=True)

    def attempt(ledger):
        put = ledger.records.put

        def synchronized(*args, **kwargs):
            barrier.wait()
            return put(*args, **kwargs)

        ledger.records.put = synchronized
        try:
            ledger.review(identifier, case["id"], review)
            return 201
        except HTTPException as exc:
            return exc.status_code
        finally:
            ledger.records.put = put

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, (left, right))) == [201, 409]
    frozen = right.freeze(identifier, Freeze(protocol="Protocol specified before evaluation"))
    assert len(frozen["cases"][0]["reviews"]) == 1
    assert frozen["dataset_sha256"] == digest({k: v for k, v in frozen.items() if k != "dataset_sha256"})
    with pytest.raises(HTTPException) as immutable:
        left.add(identifier, draft)
    assert immutable.value.status_code == 409
    next_version = left.create(CollectionCreate(title="Correction", split="final", supersedes=identifier))
    assert next_version["version"] == 2 and not next_version["cases"][0]["reviews"]
    assert right.list()[0]["status"] == "frozen"


def test_advanced_pdf_replacement_and_historical_sources(stores, manifest_factory, monkeypatch, tmp_path):
    import pymupdf
    from fastapi import HTTPException
    from src.document_agent.api import published_source
    from src.document_agent.document_intelligence import CHUNK_POLICY, intelligent_pdf
    from src.document_agent.indexing import index_document
    from src.document_agent.pdf_ingest import pdf_to_chunks

    monkeypatch.setenv("AGENT_SOURCE_DIR", str(tmp_path))
    first, second = stores
    identity = uuid4().hex
    writer, reader = first.owned(identity), second.owned(identity)
    outsider = second.owned(uuid4().hex)
    manifest = manifest_factory()

    class Encoder:
        def encode(self, texts):
            return [[1., 0.] for _ in texts]

    encoder = Encoder()
    encoder.manifest = manifest
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((30, 60), "La pression nominale du circuit de secours est de 42 kPa.")
        data = pdf.tobytes()

    def legacy(payload, filename):
        document, rows = pdf_to_chunks(payload, filename)
        return document, rows, 1

    old = index_document(data, "audit.pdf", legacy, writer, lambda: encoder)
    new = index_document(data, "audit.pdf", intelligent_pdf, writer, lambda: encoder)
    document, before, after = old["document_id"], old["generation_id"], new["generation_id"]
    assert document == new["document_id"] and before != after
    assert reader._document(document)["active_generation_id"] == after
    assert reader._generation(after)["processing"]["chunk_policy"] == CHUNK_POLICY
    for generation in (before, after):
        assert published_source(reader, document, generation)[1] == data
        with pytest.raises(HTTPException) as error:
            published_source(outsider, document, generation)
        assert error.value.status_code == 404
    reader.rollback(document, before, 2, manifest)
    assert writer._document(document)["active_generation_id"] == before
    assert published_source(writer, document, after)[1] == data


def test_publish_replace_and_captured_snapshot(stores, manifest_factory):
    writer, reader = stores
    manifest = manifest_factory()
    first = writer.begin("doc")
    writer.put_document("doc", [chunk()], manifest, pending=first)
    assert reader._document("doc")["revision"] == 1
    snapshot = reader.all_chunks()
    replacement = writer.begin("doc")
    rows = prepare_rows(replacement, [chunk(text="replacement evidence", index=2)], manifest)
    writer._stage(replacement, rows, manifest)
    assert reader.all_chunks() == snapshot
    writer._activate(replacement, replacement.generation_id, rows[0]["filename"], manifest.embedding_space_id)
    doc = reader._document("doc")
    assert doc["revision"] == 2
    assert doc["active_generation_id"] == replacement.generation_id
    assert doc["embedding_space_id"] == manifest.embedding_space_id
    assert doc["expected_chunk_count"] == 1
    assert reader._registered_manifest(manifest.embedding_space_id) == manifest.record()
    active, = reader.dense_chunks(manifest)
    assert (active["document_id"], active["generation_id"], active["page"], active["filename"]) == (
        "doc", replacement.generation_id, 3, "doc.pdf")
    assert active["extraction_method"] == "pdf_text"
    assert rank_bm25("previous", reader.all_chunks()) == []
    assert rank_bm25("previous", snapshot)[0][0]["generation_id"] == first.generation_id
    assert reader._generation_rows(first.generation_id)
    assert reader.retention_status("doc", replacement.generation_id) == "active"


def test_concurrent_same_revision_and_independent_documents(stores, manifest_factory):
    first, second = stores
    manifest = manifest_factory()
    first.put_document("doc", [chunk()], manifest)
    a, b = first.begin("doc"), second.begin("doc")
    assert a.revision == b.revision == 1
    result = race(lambda: first.put_document("doc", [chunk(text="alpha")], manifest, pending=a),
                  lambda: second.put_document("doc", [chunk(text="beta")], manifest, pending=b))
    assert sorted(result) == ["conflict", "published"]
    winner, loser = (a, b) if result[0] == "published" else (b, a)
    assert first._document("doc")["revision"] == 2
    assert first.activation_receipt("doc", winner.generation_id)
    assert first.activation_receipt("doc", loser.generation_id) is None
    assert [row["generation_id"] for row in second.all_chunks()] == [winner.generation_id]
    assert first._generation(loser.generation_id)["status"] == "ready"
    assert race(lambda: first.put_document("a", [chunk("a")], manifest),
                lambda: second.put_document("b", [chunk("b")], manifest)) == ["published", "published"]
    assert {row["document_id"] for row in first.all_chunks()} == {"doc", "a", "b"}


def test_ordered_bulk_failure_unpublished_stages_and_fresh_retry(stores, manifest_factory):
    writer, reader = stores
    manifest = manifest_factory()
    writer.put_document("doc", [chunk()], manifest)
    pending = writer.begin("doc")
    with pytest.raises(StorageConflict):
        writer._reserve(pending)
    chunks = [chunk(text="partial"), chunk(text="duplicate", index=1)]
    rows = prepare_rows(pending, chunks, manifest)
    writer.collection.insert_one(dict(rows[1], _id=f"{pending.generation_id}:{rows[1]['chunk_id']}"))
    with pytest.raises(BulkWriteError) as error:
        writer.put_document("doc", chunks, manifest, pending=pending)
    assert error.value.details["nInserted"] == 1
    assert error.value.details["writeErrors"][0]["code"] == 11000
    assert reader._generation(pending.generation_id)["status"] == "failed"
    assert reader._document("doc")["revision"] == 1
    before_stage = writer.begin("doc")
    writer.abandon(before_stage)
    sealed = writer.begin("doc")
    writer._stage(sealed, prepare_rows(sealed, [chunk(text="sealed")], manifest), manifest)
    assert [row["text"] for row in reader.all_chunks()] == ["previous evidence"]
    writer.put_document("doc", [chunk(text="fresh retry")], manifest)
    assert [row["text"] for row in reader.all_chunks()] == ["fresh retry"]
    assert reader.activation_receipt("doc", sealed.generation_id) is None


def test_receipt_reconciles_injected_post_write_ack_loss(stores, manifest_factory, monkeypatch):
    writer, reader = stores
    manifest = manifest_factory()
    first = writer.begin("doc")
    cas = writer._cas

    def committed_then_raise(*args):
        assert cas(*args)
        raise NetworkTimeout("injected after acknowledged write")

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_cas", committed_then_raise)
        assert writer.put_document("doc", [chunk()], manifest, pending=first) == 1
    assert reader.activation_receipt("doc", first.generation_id)["generation_id"] == first.generation_id
    pending = writer.begin("doc")

    def raise_before_write(*args):
        raise NetworkTimeout("injected before write")

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_cas", raise_before_write)
        with pytest.raises(ActivationUncertain) as error:
            writer.put_document("doc", [chunk(text="unconfirmed")], manifest, pending=pending)
    assert error.value.operation_id == pending.generation_id
    assert reader.activation_receipt("doc", pending.generation_id) is None
    assert reader._generation(pending.generation_id)["status"] == "ready"
    writer.put_document("doc", [chunk(text="replaced")], manifest)
    assert reader.activation_receipt("doc", first.generation_id)
    assert reader._document("doc")["revision"] == 2


def test_rollback_is_scoped_and_competes_with_replacement(stores, manifest_factory, monkeypatch):
    writer, operator = stores
    manifest = manifest_factory()
    first = writer.begin("doc")
    writer.put_document("doc", [chunk()], manifest, pending=first)
    current = writer.begin("doc")
    writer.put_document("doc", [chunk(text="current")], manifest, pending=current)
    other = writer.begin("other")
    writer.put_document("other", [chunk("other")], manifest, pending=other)
    for invalid in ("absent", other.generation_id):
        with pytest.raises(ValueError):
            operator.rollback("doc", invalid, 2, manifest)
    operator.rollback("doc", first.generation_id, 2, manifest)
    assert writer._document("doc")["active_generation_id"] == first.generation_id
    receipt = writer._document("doc")["activations"][-1]
    assert receipt["operation_id"] != first.generation_id
    next_version = writer.begin("doc")
    at_cas = Barrier(2, timeout=10)

    def synchronized(cas):
        def attempt(*args):
            at_cas.wait()
            return cas(*args)
        return attempt

    monkeypatch.setattr(writer, "_cas", synchronized(writer._cas))
    monkeypatch.setattr(operator, "_cas", synchronized(operator._cas))
    result = race(lambda: writer.put_document("doc", [chunk(text="third")], manifest, pending=next_version),
                  lambda: operator.rollback("doc", current.generation_id, 3, manifest))
    assert sorted(result) == ["conflict", "published"]
    target = next_version.generation_id if result[0] == "published" else current.generation_id
    assert writer._document("doc")["revision"] == 4
    assert writer.retention_status("doc", target) == "active"
    assert {r["generation_id"] for r in writer.all_chunks("doc")} == {target}
    assert writer._generation_rows(first.generation_id)


def test_legacy_inventory_and_synthetic_reembedding(stores):
    writer, reader = stores
    embedder = CustomEmbedder(Path(__file__).resolve().parents[2])
    manifest = embedder.manifest
    incompatible = replace(manifest, checkpoint_sha256="a" * 64)
    legacy = chunk("legacy", "searchable legacy", vector=[float("nan")] + [0.0] * 127)
    writer.legacy.insert_one(dict(legacy, _id="legacy"))
    vector, = embedder.encode(["searchable current"])
    writer.put_document("current", [chunk("current", "searchable current", vector=vector)], manifest)
    writer.put_document("different", [chunk("different", "searchable other", vector=vector)], incompatible)
    assert {row["document_id"]: row["dense_compatibility"] for row in reader.inventory(manifest)} == {
        "legacy": "unknown", "current": "compatible", "different": "incompatible"}
    assert len(rank_bm25("searchable", reader.all_chunks(include_embeddings=False))) == 3
    assert [row["document_id"] for row, _ in rank_vectors(vector, reader.dense_chunks(manifest))] == ["current"]
    with pytest.raises(ValueError):
        writer.put_document("legacy", [legacy], manifest)
    assert reader._document("legacy") == {}
    migrated = dict(legacy, embedding=embedder.encode([legacy["text"]])[0])
    writer.put_document("legacy", [migrated], manifest)
    assert reader.dense_chunks(manifest, "legacy")[0]["embedding_space_id"] == manifest.embedding_space_id
    assert "embedding_space_id" not in reader.legacy.find_one({"_id": "legacy"})
    writer.put_document("legacy", [migrated], manifest)
    assert reader._document("legacy")["revision"] == 2
    assert len(reader.all_chunks("legacy")) == 1
    current, = reader.dense_chunks(manifest, "current")
    writer.collection.update_one({"_id": current["_id"]}, {"$set": {"embedding": legacy["embedding"]}})
    assert reader.dense_chunks(manifest, "current") == []
    assert rank_bm25("current", reader.all_chunks("current", include_embeddings=False))
