from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from threading import Barrier
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.document_agent import api, auth
from src.document_agent.store import StorageConflict, atlas_index_definition

ORIGIN = "http://localhost:5173"
PASSWORD = "une phrase secrète suffisamment longue 🔒"


def browser():
    return TestClient(api.app, base_url="http://localhost", headers={"Origin": ORIGIN})


def bootstrap(client):
    response = client.get("/auth/csrf")
    assert response.status_code == 200
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]


def register(client, email="a@example.test"):
    bootstrap(client)
    return client.post("/auth/register", json={"full_name": "Amina Test", "email": email, "password": PASSWORD})


def test_registration_login_revoke_and_safe_persistence(auth_environment, tmp_path):
    with browser() as client:
        created = register(client, "Amina@EXAMPLE.test")
        assert created.status_code == 201
        assert created.headers["cache-control"] == "no-store"
        assert "httponly" in created.headers["set-cookie"].lower()
        assert "samesite=strict" in created.headers["set-cookie"].lower()
        assert set(created.json()) == {"full_name", "email", "user_id"}
        assert client.get("/auth/me").json() == created.json()
        cookie = auth.settings().cookie
        old = client.cookies[cookie]
        stored = (tmp_path / "accounts.json").read_text(encoding="utf-8")
        assert "$argon2id$" in stored and PASSWORD not in stored and old not in stored
        assert sha256(old.encode()).hexdigest() in stored
        logged = client.post("/auth/login", json={"email": "amina@example.test", "password": PASSWORD})
        assert logged.status_code == 200 and client.cookies[cookie] != old
        renewed = client.cookies[cookie]
        with browser() as replay:
            replay.cookies.set(cookie, old)
            assert replay.get("/auth/me").status_code == 401
            replay.cookies.set(cookie, renewed)
            assert replay.get("/auth/me").status_code == 200
            assert client.post("/auth/logout").status_code == 204
            assert replay.get("/auth/me").status_code == 401
        assert client.get("/auth/me").status_code == 401


def test_duplicate_email_concurrent(auth_environment):
    barrier = Barrier(2, timeout=10)

    def attempt(email):
        with browser() as client:
            bootstrap(client)
            barrier.wait()
            return client.post("/auth/register", json={
                "full_name": "Duplicate Test", "email": email, "password": PASSWORD
            }).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, ["duplicate@example.test", "DUPLICATE@EXAMPLE.TEST"]))
    assert sorted(outcomes) == [201, 409]
    assert len(auth.accounts()._read()["users"]) == 1
    with browser() as client:
        assert register(client, "duplicate@example.test").status_code == 409


@pytest.mark.parametrize("changes", [
    {"email": "not-email"}, {"email": "a@foo..test"}, {"password": "short"},
    {"password": "a" * 257}, {"full_name": " "}, {"user_id": "forged"}, {"role": "admin"},
])
def test_invalid_registration(auth_environment, changes):
    with browser() as client:
        bootstrap(client)
        result = client.post("/auth/register", json={
            "full_name": "Valid Person", "email": "valid@example.test", "password": PASSWORD, **changes
        })
        assert result.status_code == 422
        assert result.json() == {"detail": {"code": "invalid_auth_input"}}


def test_csrf_invalid_credentials_and_rate_limit(auth_environment):
    with browser() as client:
        assert client.post("/auth/register", json={}).status_code == 403
        assert register(client).status_code == 201
        assert client.post("/auth/logout", headers={"Origin": "https://elsewhere.test"}).status_code == 403
        assert client.post("/search", headers={"X-CSRF-Token": "wrong"}, json={"query": "secret"}).status_code == 403
        expected = {"detail": {"code": "invalid_credentials"}}
        for i in range(8):
            bad = client.post("/auth/login", json={
                "email": "a@example.test" if i % 2 else "absent@example.test", "password": "incorrect"
            })
            assert (bad.status_code, bad.json()) == (401, expected)
        throttled = client.post("/auth/login", json={"email": "a@example.test", "password": PASSWORD})
        assert throttled.status_code == 429 and "retry-after" in throttled.headers
        for _ in range(4):
            assert client.post("/auth/register", json={}).status_code == 422
        assert client.post("/auth/register", json={}).status_code == 429


def test_session_idle_absolute_invalid_and_health(auth_environment, monkeypatch):
    clock = [1000]
    monkeypatch.setattr(auth, "time", lambda: clock[0])
    monkeypatch.setenv("AGENT_SESSION_IDLE_SECONDS", "10")
    monkeypatch.setenv("AGENT_SESSION_ABSOLUTE_SECONDS", "20")
    with browser() as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/openapi.json").status_code == 401
        assert register(client).status_code == 201
        assert client.get("/openapi.json").status_code == 200
        clock[0] += 9
        assert client.get("/auth/me").status_code == 200
        clock[0] += 9
        assert client.get("/auth/me").status_code == 200
        clock[0] += 2
        assert client.get("/auth/me").status_code == 401
        assert client.post("/auth/login", json={"email": "a@example.test", "password": PASSWORD}).status_code == 200
        clock[0] += 10
        assert client.get("/auth/me").status_code == 401
        client.cookies.set(auth.settings().cookie, "a" * 43)
        assert client.get("/auth/me").status_code == 401


def test_https_cookie_and_bounded_body(auth_environment, monkeypatch):
    monkeypatch.setenv("AGENT_AUTH_LOCAL_HTTP", "0")
    monkeypatch.setenv("AGENT_PUBLIC_ORIGIN", "https://documind.example.test")
    with browser() as insecure:
        assert insecure.get("/auth/csrf").status_code == 403
    with TestClient(api.app, base_url="https://documind.example.test",
                    headers={"Origin": "https://documind.example.test"}) as client:
        bootstrap(client)
        large = client.post("/auth/login", content=b"x" * 16385, headers={"Content-Type": "application/json"})
        assert large.status_code == 413
        logged = client.post("/auth/register", json={
            "full_name": "Secure Person", "email": "secure@example.test", "password": PASSWORD})
        assert logged.status_code == 201
        header = logged.headers["set-cookie"]
        assert "__Host-documind_session=" in header and "; Secure" in header
        assert "Domain=" not in header and "Path=/" in header


def test_login_upgrades_an_older_argon2id_hash(auth_environment):
    from argon2 import PasswordHasher

    with browser() as client:
        assert register(client).status_code == 201
        store = auth.accounts()
        email = "a@example.test"
        old = PasswordHasher(memory_cost=8192, time_cost=1, parallelism=1).hash(PASSWORD)
        store.upgrade(email, store.user(email)["password_hash"], old, 1)
        assert client.post("/auth/login", json={"email": email, "password": PASSWORD}).status_code == 200
        updated = store.user(email)["password_hash"]
        assert updated != old and auth.HASHER.verify(updated, PASSWORD)
        assert not auth.HASHER.check_needs_rehash(updated)


def test_selected_legacy_plan_is_read_only(tmp_path, signed_in, monkeypatch, capsys):
    import json
    import sys
    from scripts import plan_legacy_workspace

    _, owner = signed_in
    digest = "1" * 64
    source = tmp_path / "chunks.json"
    source.write_text(json.dumps([{"document_id": digest, "chunk_id": "old", "filename": "legacy.pdf",
                                   "page": 1, "text": "old"}]), encoding="utf-8")
    original = source.read_bytes()
    account_file = tmp_path / "accounts.json"
    accounts_before = account_file.read_bytes()
    args = ["plan", "--dry-run", "--legacy-json", str(source), "--accounts-json", str(account_file),
            "--target-user", owner, "--document", digest]
    monkeypatch.setattr(sys, "argv", args)
    plan_legacy_workspace.main()
    result = json.loads(capsys.readouterr().out)
    assert result["planned"][0]["missing_provenance"] == 1
    assert result["planned"][0]["new_document_id"] != digest
    assert not (tmp_path / "workspaces").exists()
    assert source.read_bytes() == original and account_file.read_bytes() == accounts_before
    args[args.index(owner)] = "0" * 32
    with pytest.raises(SystemExit):
        plan_legacy_workspace.main()


def pdf(text):
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), text)
        return doc.tobytes()


def upload(client, payload):
    result = client.post("/documents/upload", files={"file": ("same.pdf", payload, "application/pdf")})
    assert result.status_code == 200, result.text
    return result.json()


def test_private_two_users_and_identical_uploads(auth_environment, manifest_factory, monkeypatch):
    from src.document_agent import api_indra

    manifest = manifest_factory()
    embedder = SimpleNamespace(manifest=manifest, encode=lambda texts: [[1., 0.] for _ in texts])
    monkeypatch.setattr(api, "get_embedder", lambda: embedder)
    monkeypatch.setattr(api_indra, "get_embedder", lambda: embedder)
    monkeypatch.setattr(api_indra, "extract_ocr_pages", lambda *_: [
        {"page": 1, "text": "OCR special", "ocr_source": "ocr"}
    ])
    def fake_ocr(data, filename):
        digest = sha256(data).hexdigest()
        return digest, [{"document_id": digest, "filename": filename, "page": 1, "chunk_index": 0,
                         "text": "OCR special"}], 1
    monkeypatch.setattr(api_indra, "ocr_to_chunks", fake_ocr)

    raw_store = api.get_store()
    with raw_store._edit() as state:
        state["legacy"].append({"document_id": "legacy", "chunk_id": "legacy:1", "page": 1,
                                "filename": "private.pdf", "text": "legacy secret"})
    file_a = pdf("sharedword alphaexclusive")
    file_b = pdf("sharedword betaexclusive")
    with browser() as a, browser() as b, browser() as anonymous:
        for path in ("/documents", "/system/status", "/auth/me"):
            assert anonymous.get(path).status_code == 401
        for path in ("/documents/upload", "/ocr/preview", "/documents/upload-ocr", "/search"):
            assert anonymous.post(path).status_code == 401
        owner_a = register(a).json()["user_id"]
        doc_a = upload(a, file_a)
        reference = a.post("/search", json={"query": "sharedword"}).json()
        owner_b = register(b, "b@example.test").json()["user_id"]
        assert b.get("/documents").json() == {"documents": []}
        assert b.get("/documents", headers={"X-Workspace-User": owner_a}).status_code == 401
        doc_b = upload(b, file_b)
        assert a.post("/search", json={"query": "sharedword"}).json() == reference
        for client, mine, foreign, owner in ((a, doc_a, doc_b, owner_b), (b, doc_b, doc_a, owner_a)):
            assert [d["document_id"] for d in client.get("/documents").json()["documents"]] == [mine["document_id"]]
            for mode in ("bm25", "vector_local", "hybrid"):
                found = client.post("/search", json={"query": "sharedword", "mode": mode, "owner_id": owner}).json()
                assert {r["document_id"] for r in found["results"]} == {mine["document_id"]}
                assert client.post("/search", json={"query": "sharedword", "mode": mode,
                                                    "document_id": foreign["document_id"]}).status_code == 404
        assert not a.post("/search", json={"query": "betaexclusive"}).json()["results"]
        assert not b.post("/search", json={"query": "alphaexclusive"}).json()["results"]
        assert not a.post("/search", json={"query": "legacy secret"}).json()["results"]
        same = upload(b, file_a)
        new = upload(a, file_a)
        assert same["document_id"] != doc_a["document_id"]
        assert new["document_id"] == doc_a["document_id"]
        owned_a, owned_b = raw_store.owned(owner_a), raw_store.owned(owner_b)
        assert owned_a._generation(same["generation_id"]) == {}
        assert owned_b._document(same["document_id"])["revision"] == 1
        assert owned_a._document(new["document_id"])["revision"] == 2
        assert owned_a._generation(new["generation_id"])["content_fingerprint"] == sha256(file_a).hexdigest()
        with pytest.raises((ValueError, StorageConflict)):
            owned_a.rollback(new["document_id"], same["generation_id"], 2, manifest)
        assert owned_a.activation_receipt(same["document_id"], same["generation_id"]) is None
        with BytesIO() as data:
            Image.new("RGB", (8, 8), "white").save(data, format="PNG")
            image = data.getvalue()
        assert a.post("/ocr/preview", files={"file": ("scan.png", image, "image/png")}).status_code == 200
        ocr = a.post("/documents/upload-ocr", files={"file": ("scan.png", image, "image/png")})
        assert ocr.status_code == 200
        assert b.post("/search", json={"query": "OCR special", "document_id": ocr.json()["document_id"]}).status_code == 404


def test_mongo_owner_filters_and_atlas_rejects_foreign_hits(manifest_factory):
    from test_storage_reliability import mongo_double, chunk

    root = mongo_double()
    a, b = (root.owned(c * 32) for c in ("a", "b"))
    manifest = manifest_factory()
    a.put_document("owner-a", [chunk("owner-a")], manifest)
    b.put_document("owner-b", [chunk("owner-b")], manifest)
    a_row, = a.all_chunks()
    b_row, = b.all_chunks()
    assert a._document("owner-b") == {}
    assert a._generation(b_row["generation_id"]) == {}
    root.collection.indexes = [{"status": "READY", "queryable": True, "type": "vectorSearch",
                                "latestDefinition": atlas_index_definition(2)}]
    root.collection.hits = [{"_id": b_row["_id"], "score": 1.0}]
    ranked, mode, reason = a.atlas_vector_search([1, 0], 1, "index", manifest)
    assert root.collection.pipeline[0]["$vectorSearch"]["filter"] == {
        "owner_id": a.owner_id, "embedding_space_id": manifest.embedding_space_id,
        "generation_id": {"$in": [a_row["generation_id"]]},
    }
    assert (mode, reason, ranked[0][0]["document_id"]) == (
        "vector_local", "atlas_snapshot_coverage_unverified", "owner-a")
    root.collection.hits = [{"_id": a_row["_id"], "score": 1.0}]
    assert a.atlas_vector_search([1, 0], 1, "index", manifest)[1:] == ("vector_atlas", None)
