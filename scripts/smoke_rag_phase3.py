"""Run a local Ollama RAG smoke with a synthetic PDF and isolated storage."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pymupdf
from fastapi.testclient import TestClient


def runtime_info(path, key):
    try:
        with httpx.Client(base_url="http://127.0.0.1:11434", trust_env=False, timeout=3) as client:
            response = client.get(path)
            response.raise_for_status()
            return response.json()[key]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(AGENT_BACKEND="local", AGENT_AUTH_LOCAL_HTTP="1",
                      AGENT_PUBLIC_ORIGIN="http://localhost:5173", LLM_PROVIDER="ollama",
                      LLM_BASE_URL="http://127.0.0.1:11434")
    with TemporaryDirectory(prefix="phase3-smoke-") as uid_path:
        os.environ["AGENT_LOCAL_DATA_DIR"] = uid_path
        from src.document_agent.api_indra import app
        from src.document_agent.api import get_provider

        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 70), "Support de cours synthétique : Apache Spark.")
            pdf.new_page().insert_text(
                (50, 70), "Spark Structured Streaming permet de traiter les données en temps réel.")
            payload = pdf.tobytes()
        with TestClient(app, base_url="http://localhost", headers={"Origin": "http://localhost:5173"}) as client:
            client.headers["X-CSRF-Token"] = client.get("/auth/csrf").json()["csrf_token"]
            register = client.post("/auth/register", json={
                "full_name": "Phase Three Smoke", "email": "smoke@example.test",
                "password": "isolated synthetic smoke account",
            })
            register.raise_for_status()
            health = client.get("/llm/health").json()
            upload = client.post("/documents/upload", files={"file": ("spark-synthetique.pdf", payload, "application/pdf")})
            upload.raise_for_status()
            scope = upload.json()["document_id"]
            loaded_before = runtime_info("/api/ps", "models")
            results = []
            for question in ("Quel composant de Spark permet de traiter les données en temps réel ?",
                             "Quel est le budget annuel en euros du projet Spark ?"):
                response = client.post("/answer", json={"question": question, "document_id": scope})
                results.append({"http_status": response.status_code, "response": response.json()})
            loaded_after = runtime_info("/api/ps", "models")
    factual, unsupported = [row["response"] for row in results]
    passed = (all(row["http_status"] == 200 for row in results)
              and factual.get("status") == "answered"
              and "Structured Streaming" in factual["answer"]
              and bool(factual["citations"])
              and all(c["page"] == 2 and c["document_id"] == scope
                      and c["generation_id"] == upload.json()["generation_id"] for c in factual["citations"])
              and unsupported.get("reason") == "model_abstained" and not unsupported["citations"])
    model = health.get("model")
    report = {"dataset": "spark-synthetic-pdf-v1", "execution_status": "passed" if passed else "failed",
              "runtime_version": runtime_info("/api/version", "version"),
              "model_resident_before": (any(row.get("model") == model for row in loaded_before)
                                        if loaded_before is not None else None),
              "loaded_model": next((row for row in loaded_after or [] if row.get("model") == model), None),
              "health": health, "settings": get_provider().settings.model_dump(exclude={"base_url"}),
              "upload": upload.json(), "retrieval": {"mode": "bm25", "top_k": 10}, "cases": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps({"execution_status": report["execution_status"],
                      "cases": [r["response"].get("status") for r in results]}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
