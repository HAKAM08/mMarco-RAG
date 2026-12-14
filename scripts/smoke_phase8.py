"""Exercise private conversations, V7 reindexing and grounded answers over real HTTP."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import httpx
import pymupdf

from scripts.smoke_rag_phase4 import register


def check(response):
    response.raise_for_status()
    return response.json()


def wait_for(operation, predicate, timeout=285):
    start = perf_counter()
    while perf_counter() - start < timeout:
        value = operation()
        if predicate(value):
            return value
        sleep(.35)
    raise TimeoutError("Operation exceeded smoke-test timeout")


def spark_pdf():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((45, 75),
            "Apache Spark utilise Structured Streaming pour traiter les donnees en temps reel.")
        pdf.new_page().insert_text((45, 75),
            "Apache Spark gere les pannes avec des points de controle (checkpointing).")
        pdf.new_page().insert_text((45, 75),
            "Apres une panne, Spark reprend au dernier offset du journal des points de controle.")
        return pdf.tobytes()


def exercise(url, origin):
    options = {"base_url": url, "headers": {"Origin": origin}, "trust_env": False, "timeout": 10}
    nonce = uuid4().hex[:12]
    with httpx.Client(**options) as owner, httpx.Client(**options) as other:
        register(owner, "smoke-a-" + nonce)
        register(other, "smoke-b-" + nonce)
        payload = spark_pdf()
        uploaded = check(owner.post("/documents/upload", files={"file": ("spark.pdf", payload, "application/pdf")}))
        doc = "/documents/" + uploaded["document_id"]
        source = f"{doc}/generations/{uploaded['generation_id']}/source"
        report = {"llm": check(owner.get("/llm/health")), "checks": {}}
        checks = report["checks"]
        checks["original_bytes"] = owner.get(source).content == payload
        search = {"query": "Apache Spark", "document_id": uploaded["document_id"], "mode": "research_hybrid"}
        fallback = check(owner.post("/search", json=search))
        checks["missing_embedding_fallback"] = fallback["mode"] == "bm25"
        for model in ("v7-bigru", "v7-compact"):
            start = perf_counter()
            check(owner.post(doc + "/embeddings/reindex", json={"model": model}))
            info = wait_for(lambda: check(owner.get(doc + "/embeddings/status"))["models"][model],
                            lambda value: value["status"] != "running", timeout=30)
            checks[f"published_{model}"] = info["status"] == "published" and info["completed_chunks"] == 3
            report[f"{model}_reindex_ms"] = round((perf_counter() - start) * 1000, 2)
        used = check(owner.post("/search", json=search | {"model": "v7-compact"}))
        checks["compatible_hybrid"] = used["routing"]["selected_model"] == "v7-compact"
        conversation = check(owner.post("/conversations", json={"title": "Spark synthétique"}))
        route = "/conversations/" + conversation["id"]

        def send(question, **settings):
            body = {"question": question, "document_id": uploaded["document_id"],
                    "submission_id": uuid4().hex} | settings
            initial = check(owner.post(route + "/messages", json=body))
            return initial["messages"][-1]["id"], body

        def completed(mid):
            phases = []
            t = perf_counter()

            def read():
                value = next(m for m in check(owner.get(route))["messages"] if m["id"] == mid)
                if value.get("stage") not in phases:
                    phases.append(value.get("stage"))
                return value

            result = wait_for(read, lambda m: m["status"] != "running")
            return result | {"observed_stages": phases, "wall_ms": round((perf_counter()-t)*1000, 2)}

        first_id, first_body = send("Comment Apache Spark gere-t-il les pannes avec des points de controle ?",
                                    detail="concise", top_k=1)
        first = completed(first_id)
        duplicate = check(owner.post(route + "/messages", json=first_body))
        checks["idempotent_submission"] = len(duplicate["messages"]) == 2
        follow_id, _ = send("Et à quel offset reprend-il après une panne ?", detail="detailed",
                            reformulate=True, top_k=1)
        follow = completed(follow_id)
        expanded = check(owner.post(f"{route}/messages/{first_id}/expand", json={"submission_id": uuid4().hex}))
        expanded = completed(expanded["messages"][-1]["id"])
        unsupported, _ = send("Superficie géographique du Groenland ?")
        unsupported = completed(unsupported)
        cancelled, _ = send("Quel est le role des points de controle dans Apache Spark ?")
        before_cancel = wait_for(
            lambda: check(owner.get(route))["messages"][-1],
            lambda m: m.get("stage") == "generating" or m["status"] != "running", timeout=15,
        )
        cancelled_state = check(owner.post(f"{route}/messages/{cancelled}/cancel"))["messages"][-1]
        checks["cancel_during_generation_stage"] = before_cancel["stage"] == "generating"
        checks["cancelled_without_result"] = cancelled_state["status"] == "cancelled" and "result" not in cancelled_state
        checks["conversation_persisted"] = len(check(owner.get(route))["messages"]) == 9
        report["cases"] = {"direct": first, "follow_up": follow, "expansion": expanded, "unsupported": unsupported}
        for key, item in (("direct", first), ("follow_up", follow), ("expansion", expanded)):
            result = item.get("result") or {}
            checks[f"{key}_claims"] = bool(result.get("claims") and result.get("citations"))
            if result.get("citations"):
                citation = result["citations"][0]
                preview = owner.get(f"{source}/pages/{citation['page']}", params={"chunk_id": citation["chunk_id"]})
                checks[f"{key}_source"] = preview.status_code == 200 and citation["generation_id"] == uploaded["generation_id"]
        checks["follow_up_addresses_offsets"] = "offset" in ((follow.get("result") or {}).get("answer") or "").lower()
        checks["contextual_retrieval"] = bool(follow.get("retrieval_query"))
        checks["unsupported_abstention"] = (unsupported.get("result") or {}).get("status") == "insufficient_evidence"
        checks["other_list_empty"] = check(other.get("/conversations")) == []
        checks["other_open_denied"] = other.get(route).status_code == 404
        checks["other_embeddings_denied"] = other.get(doc + "/embeddings/status").status_code == 404
        checks["other_document_reindex_denied"] = other.post(doc + "/embeddings/reindex", json={"model": "v7-bigru"}).status_code == 404
        checks["other_original_denied"] = other.get(source).status_code == 404
        checks["other_regenerate_denied"] = other.post(f"{route}/messages/{first_id}/regenerate",
                                                       json={"submission_id": uuid4().hex}).status_code == 404
        checks["other_expand_denied"] = other.post(f"{route}/messages/{first_id}/expand",
                                                   json={"submission_id": uuid4().hex}).status_code == 404
        checks["csrf_required"] = owner.post(route + "/messages", json=first_body,
                                            headers={"X-CSRF-Token": "invalid"}).status_code == 403
        report["status"] = "passed" if all(checks.values()) else "failed"
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18008")
    parser.add_argument("--origin", default="http://localhost:15178")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = exercise(args.url, args.origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["status"])
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
