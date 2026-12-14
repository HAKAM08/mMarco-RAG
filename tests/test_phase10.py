import json
from uuid import uuid4

import pytest

from src.document_agent import api
from src.document_agent.evaluation_metrics import ocr_metrics
from src.document_agent.observability import RuntimeMetrics
from src.document_agent.research_artifacts import experiment_index
from src.document_agent.research_lab import relevance_metrics
from src.document_agent.research_reviews import digest
from test_authentication import browser, register


def test_registry_projects_verified_sources_and_hides_raw_reports(tmp_path):
    rows = {row["id"]: row for row in experiment_index()}
    assert len(rows["v7-bigru"]["models"]) == 4
    assert rows["retrieval-development"]["rankings"]["L0"]["Recall@5"] == pytest.approx(.8589)
    assert "checkpoint" not in rows["v7-compact"]["models"][0]
    assert all(row["status"] == "unavailable" for row in experiment_index(tmp_path))
    folder = tmp_path / "phase8"
    folder.mkdir()
    (folder / "development.json").write_text('{"ranked":{"L0":{"Recall@5":1e999}}}', encoding="utf8")
    assert next(row for row in experiment_index(tmp_path) if row["id"] == "retrieval-development")["reason"] == "invalid"


def test_observability_and_reference_metrics():
    samples = RuntimeMetrics()
    for i in range(270):
        samples.record("search", i)
    samples.record("private question", 1)
    samples.record("search", float("nan"))
    assert samples.snapshot()["search"]["samples"] == 256
    assert samples.snapshot()["search"]["outcomes"] == {"ok": 270}
    assert "private question" not in samples.snapshot()
    assert ocr_metrics("Été 42", "été 24") == {
        "cer": pytest.approx(2/6), "wer": .5, "numerical_token_recall": 0, "accent_character_recall": 1,
    }
    anchors = [{"chunk_id": "a", "generation_id": "g", "page": 1, "group": "one"},
               {"chunk_id": "b", "generation_id": "g", "page": 2, "group": "one"}]
    out = relevance_metrics([({"chunk_id": "b", "generation_id": "g", "page": 2}, 1.)], anchors)
    assert out["Recall@5"] == .5 and out["evidence_group_recall@5"] == 1 and out["page_recall@5"] == .5


def test_research_endpoints_default_deny_and_use_uuid_allowlist(signed_in, monkeypatch):
    client, owner = signed_in
    monkeypatch.delenv("AGENT_RESEARCH_ENABLED", raising=False)
    for path in ("experiments", "runtime", "collections"):
        assert client.get("/laboratory/" + path).status_code == 403
    for path in ("compare", "ocr", "collections",
                 f"collections/{uuid4()}/cases", f"collections/{uuid4()}/freeze",
                 f"collections/{uuid4()}/cases/{uuid4()}/reviews"):
        assert client.post("/laboratory/" + path, json={}).status_code == 403
    monkeypatch.setenv("AGENT_RESEARCH_ENABLED", "1")
    monkeypatch.setenv("AGENT_RESEARCH_USER_IDS", owner)
    assert client.get("/laboratory/collections").json() == []
    assert client.post("/laboratory/compare", json={"question": "Test", "document_id": "e"*64}).status_code == 404
    assert client.post("/laboratory/ocr", json={"reference": "Test", "document_id": "e"*64, "generation_id": "a"*32,
                                                "page": 1, "independent_reference": False}).status_code == 422
    assert client.get("/laboratory/experiments").status_code == 200


def test_private_review_freeze_and_comparison_use_published_generation(signed_in, monkeypatch, manifest_factory):
    import pymupdf

    client, owner = signed_in
    monkeypatch.setenv("AGENT_RESEARCH_ENABLED", "1")
    monkeypatch.setenv("AGENT_RESEARCH_USER_IDS", owner)

    class Encoder:
        manifest = manifest_factory()

        def encode(self, texts):
            return [[1., 0.] for _ in texts]

    monkeypatch.setattr(api, "get_embedder", Encoder)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), "Le circuit du moteur nominal utilise exactement 42 kPa.")
        data = pdf.tobytes()
    uploaded = client.post("/documents/upload", files={"file": ("audit.pdf", data, "application/pdf")}).json()
    body = {"question": "Quelle pression utilise le moteur ?", "document_id": uploaded["document_id"], "depth": 3}
    sample = client.post("/laboratory/compare", json=body)
    assert sample.status_code == 200, sample.text
    evidence = sample.json()["results"][0]["passages"][0]
    assert all("metrics" not in row for row in sample.json()["results"])
    assert "embedding" not in evidence and evidence["generation_id"] == uploaded["generation_id"]
    anchor = {key: evidence[key] for key in ("document_id", "generation_id", "page", "chunk_id")}
    anchor.update(group="pression", excerpt="42 kPa")
    draft = {"question": body["question"], "criteria": "Mention de la pression", "category": "numeric",
             "answerable": True, "evidence": [anchor]}
    ident = client.post("/laboratory/collections", json={"title": "Développement", "split": "development"}).json()["id"]
    base = f"/laboratory/collections/{ident}"
    case = client.post(base + "/cases", json=draft)
    assert case.status_code == 201, case.text
    assert case.json()["draft"]["evidence"][0]["chunk_character_offset"] > 0
    freeze = {"protocol": "Mesurer le rappel des preuves sur les passages publiés."}
    assert client.post(base + "/freeze", json=freeze).status_code == 409
    case_id = case.json()["id"]
    assert client.post(base + f"/cases/{case_id}/reviews", json={"decision": "accept", "confidence": 4,
                                                                  "note": "Vérifié sur la page", "adjudicated": True}).status_code == 201
    ranked = client.post("/laboratory/compare", json=body | {"collection_id": ident, "case_id": case_id}).json()
    assert ranked["results"][0]["metrics"]["Recall@5"] == 1
    frozen = client.post(base + "/freeze", json=freeze).json()
    assert frozen.pop("dataset_sha256") == digest(frozen)
    assert client.post(base + "/cases", json=draft).status_code == 409
    final = client.post("/laboratory/collections", json={"title": "Final", "split": "final"}).json()["id"]
    assert client.post(f"/laboratory/collections/{final}/cases", json=draft).status_code == 409
    with browser() as other:
        user = register(other, "research-b@example.test").json()["user_id"]
        monkeypatch.setenv("AGENT_RESEARCH_USER_IDS", f"{owner},{user}")
        assert other.get("/laboratory/collections").json() == []
        assert other.post(base + "/freeze", json=freeze).status_code == 404
