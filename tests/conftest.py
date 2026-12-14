import pytest
from fastapi.testclient import TestClient

from src.document_agent.provenance import EmbeddingManifest


@pytest.fixture
def auth_environment(tmp_path, monkeypatch):
    from src.document_agent import api, auth
    monkeypatch.setenv("AGENT_AUTH_LOCAL_HTTP", "1")
    monkeypatch.setenv("AGENT_PUBLIC_ORIGIN", "http://localhost:5173")
    monkeypatch.setenv("AGENT_BACKEND", "local")
    monkeypatch.setenv("AGENT_LOCAL_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(auth, "limits", auth.RateLimit())
    auth.accounts.cache_clear()
    api.get_store.cache_clear()
    clear_store = api.get_store.cache_clear
    yield
    auth.accounts.cache_clear()
    clear_store()


@pytest.fixture
def signed_in(auth_environment):
    from src.document_agent.api import app
    with TestClient(app, base_url="http://localhost", headers={"Origin": "http://localhost:5173"}) as client:
        client.headers["X-CSRF-Token"] = client.get("/auth/csrf").json()["csrf_token"]
        response = client.post("/auth/register", json={
            "full_name": "Test User", "email": "fixture@example.test", "password": "mot de passe de test solide"})
        assert response.status_code == 201, response.text
        yield client, response.json()["user_id"]


@pytest.fixture
def manifest_factory():
    def make(dimensions=2, **changes):
        values = dict(architecture="Toy", model_version="1", checkpoint_sha256="a" * 64,
                      tokenizer_sha256="b" * 64, vocabulary_size=8, max_sequence_length=16,
                      dimensions=dimensions, token_embedding_width=4, hidden_width=4,
                      dropout=0.2, pad_id=0, unk_id=1)
        return EmbeddingManifest(**(values | changes))
    return make
