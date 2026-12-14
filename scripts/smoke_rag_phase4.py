"""Verify the real local claim-to-source flow over loopback HTTP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx
import pymupdf


def register(client, account):
    client.headers["X-CSRF-Token"] = client.get("/auth/csrf").json()["csrf_token"]
    response = client.post("/auth/register", json={"full_name": "Phase Four Smoke",
                           "email": f"{account}@example.test", "password": "isolated smoke test password"})
    response.raise_for_status()


def measure(client, path, **options):
    start = perf_counter()
    response = client.request("POST" if "json" in options or "files" in options else "GET", path, **options)
    return response, round((perf_counter() - start) * 1000, 3)


def run(base):
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 75), "Cours synthétique : introduction à Spark.")
        document.new_page().insert_text((50, 75), "Spark Structured Streaming traite les données en temps réel.")
        payload = document.tobytes()
    options = {"base_url": base, "headers": {"Origin": "http://localhost:5173"}, "trust_env": False,
               "timeout": 200}
    with httpx.Client(**options) as owner, httpx.Client(**options) as foreign:
        register(owner, "owner")
        register(foreign, "foreign")
        health = owner.get("/llm/health").json()
        upload, upload_ms = measure(owner, "/documents/upload",
                                    files={"file": ("spark.pdf", payload, "application/pdf")})
        upload.raise_for_status()
        ids = upload.json()
        path = "/documents/{document_id}/generations/{generation_id}/source".format(**ids)
        questions = [("support_off", "Quel composant de Spark traite les données en temps réel ?", False),
                     ("support_off_warm", "Quel composant de Spark traite les données en temps réel ?", False),
                     ("support_on", "Quel composant de Spark traite les données en temps réel ?", True),
                     ("unsupported", "Quel est le budget annuel du projet Spark ?", True)]
        cases = {}
        for label, question, verify in questions:
            response, wall = measure(owner, "/answer", json={"question": question, "verify_support": verify,
                                     "document_id": ids["document_id"]})
            cases[label] = {"http": response.status_code, "wall_ms": wall, "response": response.json()}
        first = cases["support_off"]["response"]
        citations = first.get("citations", [])
        citation = citations[0] if citations else {}
        path_page = path + "/pages/" + str(citation.get("page", 2))
        page, page_ms = measure(owner, path_page, params={"chunk_id": citation.get("chunk_id", "")})
        original, original_ms = measure(owner, path)
        denied = foreign.get(path)
        denied_page = foreign.get(path_page)
        passed = (all(cases[label]["response"].get("status") == "answered"
                      and cases[label]["response"].get("claims")
                      and "Structured Streaming" in cases[label]["response"]["answer"]
                      for label in ("support_off", "support_off_warm", "support_on"))
                  and cases["unsupported"]["response"].get("status") == "insufficient_evidence"
                  and citation.get("page") == 2 and citation.get("generation_id") == ids["generation_id"]
                  and original.content == payload and page.status_code == 200
                  and page.headers.get("X-Evidence-Highlight") == "chunk"
                  and denied.status_code == denied_page.status_code == 404)
        return {"status": "passed" if passed else "failed", "dataset": "spark-synthetic-phase4-v1",
                "health": health, "cases": cases, "upload_ms": upload_ms,
                "source": {"sha256": hashlib.sha256(payload).hexdigest(), "original_ms": original_ms,
                           "original_matches": original.content == payload, "preview_ms": page_ms,
                           "preview_status": page.status_code, "highlight": page.headers.get("X-Evidence-Highlight"),
                           "page_count": page.headers.get("X-Source-Page-Count"),
                           "foreign_original_http": denied.status_code, "foreign_preview_http": denied_page.status_code}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18764)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    with TemporaryDirectory(prefix="phase4-smoke-") as directory:
        env = os.environ | {"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen2.5:3b",
                            "LLM_BASE_URL": "http://127.0.0.1:11434"}
        args_server = [sys.executable, "-m", "scripts.start_local_backend", "--port", str(args.port),
                       "--data-directory", directory]
        with subprocess.Popen(args_server, env=env) as server:
            try:
                for _ in range(80):
                    if server.poll() is not None:
                        raise RuntimeError("Smoke backend exited")
                    try:
                        if httpx.get(base + "/health", timeout=1, trust_env=False).status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    sleep(.25)
                else:
                    raise RuntimeError("Smoke backend unavailable")
                report = run(base)
            finally:
                server.terminate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, ensure_ascii=False)
    print(report["status"])
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
