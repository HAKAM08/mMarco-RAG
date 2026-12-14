"""Verify the research API with real cached models and a disposable synthetic ledger."""
import argparse
import json
import os
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from scripts.evaluate_phase9 import SCAN, fixture


def verify(directory):
    os.environ.update(AGENT_BACKEND="local", AGENT_AUTH_LOCAL_HTTP="1",
                      AGENT_PUBLIC_ORIGIN="http://localhost:5173", AGENT_LOCAL_DATA_DIR=str(directory),
                      AGENT_RESEARCH_ENABLED="1", HF_HUB_OFFLINE="1")
    from src.document_agent.api_indra import app

    options = {"base_url": "http://localhost", "headers": {"Origin": "http://localhost:5173"}}
    checks = {}

    def signup(client):
        client.headers["X-CSRF-Token"] = client.get("/auth/csrf").json()["csrf_token"]
        result = client.post("/auth/register", json={"full_name": "Phase 10 synthetic test",
                             "email": f"phase10-{uuid4().hex}@example.test", "password": uuid4().hex})
        result.raise_for_status()
        return result.json()["user_id"]

    with TestClient(app, **options) as client, TestClient(app, **options) as foreign:
        owner = signup(client)
        other = signup(foreign)
        os.environ["AGENT_RESEARCH_USER_IDS"] = owner
        checks["unprivileged_denied"] = foreign.get("/laboratory/experiments").status_code == 403
        experiments = client.get("/laboratory/experiments")
        experiments.raise_for_status()
        checks["artifacts_projected"] = all(item["status"] == "complete" for item in experiments.json())
        checks["curve_png"] = client.get("/laboratory/plots/training-v6").headers.get("content-type") == "image/png"
        content = fixture()
        upload = client.post("/documents/upload-intelligent", files={"file": ("audit.pdf", content, "application/pdf")})
        upload.raise_for_status()
        ids = upload.json()
        document_id = ids["document_id"]
        url = "/documents/" + document_id + "/embeddings"
        reindex = client.post(url + "/reindex", json={"model": "v7-compact"})
        reindex.raise_for_status()
        compare_body = {"question": "Quelle est la pression étalon du capteur A17 ?", "document_id": document_id}
        compared = client.post("/laboratory/compare", json=compare_body)
        compared.raise_for_status()
        comparison = compared.json()
        checks["seven_scoped_branches"] = len(comparison["results"]) == 7 and comparison["compatible_chunks"]["v7-compact"] > 0
        checks["no_labels_no_scores"] = all("metrics" not in row for row in comparison["results"])
        evidence = next(item for item in comparison["results"][0]["passages"] if item["page"] == 4)
        anchor = {name: evidence[name] for name in ("document_id", "generation_id", "chunk_id", "page")}
        draft = client.post("/laboratory/collections", json={"title": "Vérification synthétique", "split": "development"})
        draft.raise_for_status()
        root = "/laboratory/collections/" + draft.json()["id"]
        case = client.post(root + "/cases", json={"question": compare_body["question"], "category": "numeric",
                           "criteria": "Réponse de référence de la fixture: 42 kPa.", "answerable": True,
                           "evidence": [anchor | {"group": "pressure", "excerpt": "42 kPa"}]})
        case.raise_for_status()
        case_id = case.json()["id"]
        freeze = {"protocol": "Test mécanique synthétique, évaluer les passages de la page quatre."}
        checks["draft_freeze_rejected"] = client.post(root + "/freeze", json=freeze).status_code == 409
        # Test the human action API with scripted synthetic fixture labels. This is not human adjudication evidence.
        review = client.post(root + f"/cases/{case_id}/reviews", json={
            "decision": "accept", "confidence": 5, "note": "Automated test of the review endpoint.", "adjudicated": True,
        })
        review.raise_for_status()
        ranked = client.post("/laboratory/compare", json=compare_body | {"collection_id": draft.json()["id"], "case_id": case_id})
        ranked.raise_for_status()
        checks["labeled_group_recall"] = ranked.json()["results"][0]["metrics"]["evidence_group_recall@5"] == 1
        frozen = client.post(root + "/freeze", json=freeze)
        frozen.raise_for_status()
        checks["frozen_immutable"] = client.post(root + "/freeze", json=freeze).status_code == 409
        os.environ["AGENT_RESEARCH_USER_IDS"] = f"{owner},{other}"
        checks["allowed_other_ledger_empty"] = foreign.get("/laboratory/collections").json() == []
        checks["allowed_other_document_denied"] = foreign.post("/laboratory/compare", json=compare_body).status_code == 404
        response = client.post("/laboratory/ocr", json={"document_id": document_id, "generation_id": ids["generation_id"],
                               "page": 4, "reference": SCAN, "independent_reference": True})
        response.raise_for_status()
        result = response.json()
        checks["ocr_reference_comparison"] = len(result["results"]) == 4 and any(
            row["method"] == "none" and row.get("cer") == 0 for row in result["results"])
        status = client.get("/laboratory/runtime")
        status.raise_for_status()
        checks["runtime_instrumented"] = "comparison" in status.json()["operations"]
    return {"transport": "FastAPI TestClient with real cached Indra and retrieval models",
            "labels": "Scripted synthetic UI/API workflow check, not human judgments",
            "checks": checks, "ocr": result, "status": "passed" if all(checks.values()) else "failed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-directory", type=Path, default=Path("data/app/phase10-lab-smoke"))
    parser.add_argument("--output", type=Path, default=Path("reports/phase10/laboratory-smoke.json"))
    args = parser.parse_args()
    result = verify(args.data_directory / uuid4().hex)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result["status"], result["checks"])
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
