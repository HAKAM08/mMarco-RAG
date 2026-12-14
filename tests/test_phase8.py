from threading import Event
from time import perf_counter
from uuid import uuid4

import pytest

from scripts.phase3_fake_provider import FakeProvider
from scripts.smoke_phase8 import spark_pdf
from src.document_agent import api
from src.document_agent.answering import AnswerRequest, generate_answer
from src.document_agent.embedding_sets import compatible_sets, reindex_slot, run_reindex, set_key
from src.document_agent.conversations import contextual_query, revision_snapshot
from src.document_agent.model_registry import MODELS, ResearchEmbedder
from src.document_agent.retrieval import RetrievalResult
from src.document_agent.workspace_records import WorkspaceRecords
from test_authentication import browser, register


def test_registry_paths_are_pinned_and_spaces_are_distinct(tmp_path):
    assert len({spec.manifest.embedding_space_id for spec in MODELS.values()}) == 4
    spec = MODELS["v7-bigru"]
    checkpoint = tmp_path / "checkpoints" / spec.path
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"wrong checkpoint")
    tokenizer = tmp_path / "models/v2/tokenizer.json"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.write_bytes((api.ROOT / "models/v2/tokenizer.json").read_bytes())
    with pytest.raises(ValueError, match="fingerprint"):
        ResearchEmbedder(tmp_path, spec, "v7-bigru")


def test_progress_failure_and_space_isolation(auth_environment):
    owner = api.get_store().owned(uuid4().hex)
    database = WorkspaceRecords(owner, "embedding_sets")
    manifest = MODELS["v7-bigru"].manifest
    key = set_key("d", "g", "v7-bigru")
    row = {"document_id": "d", "generation_id": "g", "chunk_id": "c", "text": "Spark"}
    record = {"status": "running", "updated_at": "2026-01-01", "job_id": "one", "manifest": manifest.record()}
    assert database.put(key, record)
    assert not compatible_sets(owner, [row], "v7-bigru")

    class Encoder:
        def encode(self, model, texts):
            raise ValueError("inference failed")

    assert reindex_slot.acquire(blocking=False)
    run_reindex(database, key, [row], Encoder(), "v7-bigru", "one")
    failed = database.get(key)
    assert failed["status"] == "failed"
    assert not compatible_sets(owner, [row], "v7-bigru")
    assert database.put(key, failed | {"status": "published", "vectors": {"c": [1.] + [0.] * 127}},
                        failed["revision"])
    assert len(compatible_sets(owner, [row], "v7-bigru")) == 1
    assert not compatible_sets(owner, [row], "v7-compact")
    assert not compatible_sets(owner, [row | {"generation_id": "new"}], "v7-bigru")


def test_reindex_cancellation_during_encoding_prevents_publication(auth_environment):
    owner = api.get_store().owned(uuid4().hex)
    database = WorkspaceRecords(owner, "embedding_sets")
    key = set_key("d", "g", "v7-bigru")
    row = {"document_id": "d", "generation_id": "g", "chunk_id": "c", "text": "Spark"}
    record = {"status": "running", "updated_at": "2026-01-01", "job_id": "one",
              "manifest": MODELS["v7-bigru"].manifest.record()}
    assert database.put(key, record)

    class CancellingEncoder:
        def encode(self, model, texts):
            current = database.get(key)
            assert database.put(key, current | {"status": "cancelled"}, current["revision"])
            return [[1.] + [0.] * 127]

    assert reindex_slot.acquire(blocking=False)
    run_reindex(database, key, [row], CancellingEncoder(), "v7-bigru", "one")
    assert database.get(key)["status"] == "cancelled"
    assert not compatible_sets(owner, [row], "v7-bigru")


def test_conversation_owner_context_revision_and_fallback(auth_environment):
    provider = FakeProvider('{"claims":[{"text":"Apache Spark utilise les checkpoints.","evidence_ids":["S1"]}]}')
    provider.claim_output = True
    api.app.dependency_overrides[api.get_provider] = lambda: provider
    try:
        with browser() as owner, browser() as other:
            assert register(owner).status_code == 201
            assert register(other, "b@example.test").status_code == 201
            payload = spark_pdf()
            upload = owner.post("/documents/upload", files={"file": ("spark.pdf", payload, "application/pdf")})
            assert upload.status_code == 200
            doc = upload.json()["document_id"]
            created = owner.post("/conversations", json={"title": "Spark"}).json()
            root = "/conversations/" + created["id"]
            first = {"submission_id": uuid4().hex, "question": "Comment Apache Spark gère les pannes ?",
                     "document_id": doc, "mode": "research_hybrid", "detail": "concise"}
            assert owner.post(root + "/messages", json=first).status_code == 202
            actual = owner.get(root).json()["messages"][-1]
            assert actual["status"] == "completed"
            assert actual["result"]["retrieval"]["effective_mode"] == "bm25"
            assert actual["result"]["citations"][0]["generation_id"] == upload.json()["generation_id"]
            assert "concise" in actual["result"]["generation"]["prompt_version"]
            assert len(owner.post(root + "/messages", json=first).json()["messages"]) == 2
            follow = first | {"submission_id": uuid4().hex, "question": "Et pourquoi ?", "detail": "detailed",
                              "recover_evidence": True}
            assert owner.post(root + "/messages", json=follow).status_code == 202
            contextual = owner.get(root).json()["messages"][-1]
            assert "Apache Spark" in contextual["retrieval_query"]
            assert contextual["retrieval_rounds"] <= 2
            assert "detailed" in contextual["result"]["generation"]["prompt_version"]
            assert owner.post(f"{root}/messages/{actual['id']}/expand",
                              json={"submission_id": uuid4().hex}).status_code == 202
            documents = f"/documents/{doc}"
            assert other.get("/conversations").json() == []
            for path in (root, documents + "/embeddings/status"):
                assert other.get(path).status_code == 404
            for operation in ("expand", "regenerate", "cancel"):
                assert other.post(f"{root}/messages/{actual['id']}/{operation}",
                                  json={"submission_id": uuid4().hex}).status_code == 404
            assert other.post(documents + "/embeddings/reindex", json={"model": "v7-bigru"}).status_code == 404
            assert owner.patch(root, json={"title": "Spark technique"}).json()["title"] == "Spark technique"
            route = owner.post("/search", json={"query": "«Spark»", "mode": "adaptive", "document_id": doc}).json()
            assert route["mode"] == "bm25" and route["routing"]["reasons"] == ["exact_term_signal"]
            route = owner.post("/search", json={"query": "sans vocabulaire commun", "mode": "adaptive", "document_id": doc}).json()
            assert route["fallback_reason"] == "no_compatible_active_vectors"
            catalog = api.get_store().owned(owner.get("/auth/me").json()["user_id"])
            historical = upload.json()["generation_id"]
            assert owner.post("/documents/upload", files={
                "file": ("spark.pdf", payload, "application/pdf")
            }).status_code == 200
            assert catalog._document(doc)["active_generation_id"] != historical
            old_rows = revision_snapshot(catalog, [(doc, historical)], False)
            assert old_rows and all(r["generation_id"] == historical and "embedding" not in r for r in old_rows)
    finally:
        api.app.dependency_overrides.pop(api.get_provider, None)


def test_contextual_fallback_does_not_add_context_to_exact_query():
    question = 'Quelle valeur pour "SPARK_VERSION" en 2025 ?'
    assert contextual_query(question, "Un autre sujet") == question
    assert contextual_query("Et pourquoi ?", None) == "Et pourquoi ?"


def test_expansion_keeps_claims_with_new_citations():
    provider = FakeProvider('{"claims":[{"text":"Le seuil est de 15.","evidence_ids":["S2"]},'
                            '{"text":"Le délai de reprise est de 10 ms.","evidence_ids":["S1"]}]}')
    provider.claim_output = True
    rows = [
        {"text": "Le délai de reprise est de 10 ms.", "chunk_id": "new", "page": 2},
        {"text": "Le seuil est de 15.", "chunk_id": "old", "page": 1},
    ]
    ranking = [(row | {"document_id": "doc", "generation_id": "gen", "filename": "test.pdf"}, 1.) for row in rows]
    retrieval = RetrievalResult(ranking, "bm25", "bm25", None, [], 2, 0, 0)
    previous = {"claims": [{"text": "Le seuil est de 15."}], "citations": [
        {"document_id": "doc", "generation_id": "gen", "chunk_id": "old"},
    ]}
    result, code = generate_answer(AnswerRequest(question="Comment fonctionne la reprise ?"),
                                   retrieval, provider, perf_counter(), prior_answer=previous)
    assert code == 200 and result.status == "answered" and result.partial
    assert [claim.text for claim in result.claims] == ["Le délai de reprise est de 10 ms."]
    assert [citation.chunk_id for citation in result.citations] == ["new"]


def test_cancel_while_provider_in_progress(auth_environment):
    from concurrent.futures import ThreadPoolExecutor

    entered, release = Event(), Event()

    def generate(_):
        entered.set()
        assert release.wait(10)
        return '{"answer":"Spark. [S1]"}'

    api.app.dependency_overrides[api.get_provider] = lambda: FakeProvider(generate)
    try:
        with browser() as owner, ThreadPoolExecutor() as pool:
            account = register(owner).json()
            assert account.get("user_id")
            assert owner.post("/documents/upload", files={
                "file": ("spark.pdf", spark_pdf(), "application/pdf")
            }).status_code == 200
            root = "/conversations/" + owner.post("/conversations", json={"title": "Cancel"}).json()["id"]
            future = pool.submit(owner.post, root + "/messages", json={
                "question": "Que fait Spark ?", "submission_id": uuid4().hex,
            })
            try:
                assert entered.wait(10)
                running = owner.get(root).json()["messages"][-1]
                assert running["stage"] == "generating"
                assert owner.post(f"{root}/messages/{running['id']}/cancel").status_code == 200
            finally:
                release.set()
            assert future.result(timeout=10).status_code == 202
            final = owner.get(root).json()["messages"][-1]
            assert final["status"] == "cancelled" and "result" not in final
    finally:
        api.app.dependency_overrides.pop(api.get_provider, None)
