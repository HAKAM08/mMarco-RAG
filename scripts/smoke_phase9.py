"""Verify real mixed-PDF ingestion and local Ollama citations over HTTP."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from scripts.evaluate_phase9 import fixture
from scripts.smoke_phase8 import check, wait_for
from scripts.smoke_rag_phase4 import register


def verify(url, origin):
    options = {"base_url": url, "headers": {"Origin": origin}, "trust_env": False, "timeout": 40}
    report = {"checks": {}, "answers": {}}
    checks = report["checks"]
    data = fixture()
    suffix = uuid4().hex[:10]
    with httpx.Client(**options) as owner, httpx.Client(**options) as other:
        register(owner, "phase9-a-" + suffix)
        register(other, "phase9-b-" + suffix)
        report["llm"] = check(owner.get("/llm/health"))
        start = perf_counter()
        upload = check(owner.post("/documents/upload-intelligent", files={
            "file": ("phase9-audit.pdf", data, "application/pdf"),
        }))
        report["upload_ms"] = (perf_counter() - start) * 1000
        report["processing"] = upload["processing"]
        doc = upload["document_id"]
        original = f"/documents/{doc}/generations/{upload['generation_id']}/source"
        page_methods = {p["page"]: p["methods"] for p in upload["processing"]["pages"]}
        checks["native_can_skip_ocr"] = page_methods[1] == ["pdf_text"]
        checks["scan_recognized"] = page_methods[4] == ["indra_ocr"]
        checks["mixed_ocr_and_native"] = page_methods[5] == ["indra_ocr", "pdf_text"]
        checks["blank_page_recorded"] = page_methods[7] == []
        checks["original_bytes"] = owner.get(original).content == data
        checks["other_original_denied"] = other.get(original).status_code == 404
        checks["other_quality_denied"] = other.get(original + "/metadata").status_code == 404
        checks["quality_persisted"] = check(owner.get(original + "/metadata"))["processing"] == upload["processing"]
        checks["bad_csrf"] = owner.post("/documents/upload-intelligent", files={
            "file": ("bad.pdf", data, "application/pdf"),
        }, headers={"X-CSRF-Token": "invalid"}).status_code == 403
        conversation = check(owner.post("/conversations", json={"title": "Audit synthétique Phase 9"}))
        root = f"/conversations/{conversation['id']}"
        for mode, question, page, values in [
            ("concise", "Quelle est la pression étalon du capteur A17 ?", 4, ("42",)),
            ("detailed", "Quelle puissance nominale en kW est associée au moteur Boréal ?", 2, ("24",)),
            ("comprehensive", "Compare en kW les puissances nominales des moteurs Atlas et Boréal.", 2, ("18", "24")),
        ]:
            start = perf_counter()
            submitted = check(owner.post(root + "/messages", json={
                "question": question, "detail": mode, "document_id": doc, "top_k": 3, "submission_id": uuid4().hex,
            }))["messages"][-1]
            message = wait_for(
                lambda: next(m for m in check(owner.get(root))["messages"] if m["id"] == submitted["id"]),
                lambda m: m["status"] != "running",
            )
            result = message.get("result") or {}
            citations = [c for c in result.get("citations", []) if c["page"] == page]
            checks[mode + "_grounded"] = (result.get("status") == "answered" and bool(citations)
                                          and all(value in (result.get("answer") or "") for value in values))
            if citations:
                reference = citations[0]
                preview = owner.get(f"{original}/pages/{page}", params={"chunk_id": reference["chunk_id"]})
                checks[mode + "_exact_page"] = (preview.status_code == 200 and
                                                 reference["generation_id"] == upload["generation_id"])
            report["answers"][mode] = {"wall_ms": (perf_counter() - start) * 1000, "message": message}
        checks["other_conversation_denied"] = other.get(root).status_code == 404
    report["status"] = "passed" if all(checks.values()) else "failed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18019")
    parser.add_argument("--origin", default="http://localhost:15179")
    parser.add_argument("--output", type=Path, default=Path("reports/phase9/ollama-http.json"))
    args = parser.parse_args()
    report = verify(args.url, args.origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["status"], report["checks"])
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
