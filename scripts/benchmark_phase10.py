"""Bounded real-HTTP workload against a disposable local DocuMind instance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx
import pymupdf

from scripts.evaluate_phase9 import SCAN, add_scan, fixture
from scripts.smoke_phase8 import check, wait_for
from scripts.smoke_rag_phase4 import register


def native(pages):
    with pymupdf.open() as pdf:
        for number in range(1, pages + 1):
            page = pdf.new_page()
            page.insert_text((40, 60), f"Module {number} - Le compresseur C-17 fonctionne a 42 kPa.")
            for j in range(8 if pages > 1 else 1):
                page.insert_text((40, 90 + j * 22), f"Controle {j}: verifier la pression avant chaque reprise.")
        return pdf.tobytes()


def scanned():
    with pymupdf.open() as pdf:
        add_scan(pdf.new_page(), SCAN, pymupdf.Rect(45, 120, 550, 420), dpi=105)
        return pdf.tobytes()


def timed(action):
    start = perf_counter()
    response = action()
    return response, (perf_counter() - start) * 1000


def run(url, origin, pid=None):
    options = {"base_url": url, "headers": {"Origin": origin}, "trust_env": False, "timeout": 250}
    process = None
    if pid:
        import psutil
        process = psutil.Process(pid)
    samples = []

    def resource_sample(stage):
        if process:
            cpu = process.cpu_times()
            memory = process.memory_info()
            samples.append({"stage": stage, "working_set_bytes": memory.rss,
                            "app_cpu_seconds": cpu.user + cpu.system})

    result = {"scope": "single process, synthetic workload, concurrency capped at two", "uploads": {},
              "retrieval": {}, "errors": [], "resource_samples": samples}
    account = "phase10-" + uuid4().hex[:12]
    with httpx.Client(**options) as client:
        register(client, account)
        resource_sample("before")
        documents = {}
        for key, content, pages, advanced in (("small_native", native(1), 1, False),
                                              ("larger_native", native(12), 12, False),
                                              ("scan", scanned(), 1, True), ("mixed", fixture(), 7, True)):
            endpoint = "/documents/upload-intelligent" if advanced else "/documents/upload"
            response, elapsed = timed(lambda: client.post(endpoint, files={"file": (key + ".pdf", content, "application/pdf")}))
            upload = check(response)
            documents[key] = upload["document_id"]
            result["uploads"][key] = {"bytes": len(content), "pages": pages, "chunks": upload["chunks"],
                                      "indexed_pages": upload["pages_with_text"], "milliseconds": elapsed,
                                      "chunks_per_second": upload["chunks"] / (elapsed / 1000)}
            resource_sample(key)
        route = "/documents/" + documents["mixed"] + "/embeddings"
        start = perf_counter()
        check(client.post(route + "/reindex", json={"model": "v7-compact"}))
        result["reindex"] = wait_for(lambda: check(client.get(route + "/status"))["models"]["v7-compact"],
                                     lambda item: item["status"] != "running", timeout=30)
        result["reindex"]["wall_ms"] = (perf_counter() - start) * 1000
        resource_sample("reindex")
        for mode, scope in (("bm25", None), ("research_hybrid", documents["mixed"]), ("adaptive", documents["mixed"])):
            request = {"query": "Quelle pression est indiquée pour le capteur A17 ?", "mode": mode, "model": "v7-compact"}
            if scope:
                request["document_id"] = scope
            warm = check(client.post("/search", json=request))
            measurements = []
            for _ in range(8):
                response, elapsed = timed(lambda: client.post("/search", json=request))
                if response.is_success:
                    measurements.append(elapsed)
                else:
                    result["errors"].append({"operation": mode, "http": response.status_code})
            if measurements:
                ordered = sorted(measurements)
                result["retrieval"][mode] = {"samples": len(ordered), "p50_ms": median(ordered),
                                             "p95_ms": ordered[ceil(.95 * len(ordered)) - 1],
                                             "effective_mode": warm["mode"]}
        cookies = client.cookies
        headers = dict(client.headers)

        def concurrent_request(path, **kwargs):
            with httpx.Client(**(options | {"cookies": cookies, "headers": headers})) as worker:
                response, elapsed = timed(lambda: worker.post(path, **kwargs))
                return {"http": response.status_code, "milliseconds": elapsed,
                        "answer_status": response.json().get("status")}

        with ThreadPoolExecutor(max_workers=2) as pool:
            answer = pool.submit(concurrent_request, "/answer", json={
                "question": "Quelle est la pression étalon du capteur A17 ?",
                "document_id": documents["mixed"], "top_k": 2, "detail": "concise",
            })
            upload = pool.submit(concurrent_request, "/documents/upload",
                                 files={"file": ("concurrent.pdf", native(3), "application/pdf")})
            result["concurrent_ingest_and_answer"] = {"answer": answer.result(), "upload": upload.result()}
        resource_sample("after")
    result["status"] = ("passed" if not result["errors"] and result["reindex"]["status"] == "published"
                        and result["concurrent_ingest_and_answer"]["answer"]["answer_status"] == "answered"
                        and result["concurrent_ingest_and_answer"]["upload"]["http"] == 200 else "failed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18021")
    parser.add_argument("--origin", default="http://localhost:15180")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--output", type=Path, default=Path("reports/phase10/workload.json"))
    args = parser.parse_args()
    report = run(args.url, args.origin, args.pid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["status"])
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
