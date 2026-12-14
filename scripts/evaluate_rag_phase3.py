"""Evaluate the authenticated API on synthetic evidence with a scripted generator."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from scripts.phase3_fake_provider import FakeProvider
from src.document_agent.provenance import EmbeddingManifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def load_dataset():
    base = json.loads((FIXTURES / "document_domain_synthetic.json").read_text(encoding="utf-8"))
    draft = json.loads((FIXTURES / "document_domain_phase3_draft.json").read_text(encoding="utf-8"))
    source_pages = [
        {"document_id": "synthetic-manual", "filename": "synthetic-manual.pdf", "page": page, "text": text}
        for page, text in enumerate(base["source_pages"], 1)
    ] + draft["source_pages"]
    return source_pages, base["questions"] + draft["questions"]


def publish(store, source_pages):
    manifest = EmbeddingManifest(
        architecture="Synthetic", model_version="1", checkpoint_sha256="a" * 64,
        tokenizer_sha256="b" * 64, vocabulary_size=8, max_sequence_length=16,
        dimensions=2, token_embedding_width=4, hidden_width=4, dropout=0.2, pad_id=0, unk_id=1,
    )
    documents = {}
    for row in source_pages:
        name = row["document_id"]
        documents.setdefault(name, []).append(row | {
            "chunk_id": f"{name}:p{row['page']}:c0", "chunk_index": 0, "embedding": [1.0, 0.0],
        })
    for name, rows in documents.items():
        store.put_document(name, rows, manifest)


def scripted_reply(question, evidence, prompts):
    sent = json.loads(prompts[1]["content"])["evidence"]
    refs = [source["id"] for label in evidence for source in sent if label["supporting_text"] in source["text"]]
    markers = " ".join(f"[{ref}]" for ref in dict.fromkeys(refs))
    return json.dumps({"answer": f"{question['expected_answer']} {markers}" if markers else ""})


def matches(row, label, text_key):
    return (row["document_id"] == label["document_id"] and row["page"] == label["page"]
            and label["supporting_text"] in row[text_key])


def coverage(rows, labels, text_key):
    groups = {label["evidence_group"] for label in labels}
    hit = {label["evidence_group"] for label in labels if any(matches(row, label, text_key) for row in rows)}
    return len(hit) / len(groups) if groups else None


def evaluate_case(client, app, provider_dependency, question, variant=None):
    labels = [label | {"evidence_group": label.get("evidence_group", str(index))}
              for index, label in enumerate(question["evidence"])]
    options = {"top_k": 10, "mode": "bm25"}
    if question.get("document_scope"):
        options["document_id"] = question["document_scope"]
    search = client.post("/search", json=options | {"query": question["question"]})
    search.raise_for_status()
    ranked = search.json()["results"]
    expected = "answered" if question["answerable"] else "insufficient_evidence"
    expected_http = 200
    if variant == "provider_unavailable":
        provider = FakeProvider(error="runtime_unavailable")
        expected, expected_http = "generation_unavailable", 503
    elif variant == "unknown_citation":
        provider = FakeProvider('{"answer":"7 [S1] [S99]"}')
        expected, expected_http = "invalid_generated_response", 502
    else:
        provider = FakeProvider(lambda prompts: scripted_reply(question, labels, prompts))
    app.dependency_overrides[provider_dependency] = lambda: provider
    try:
        response = client.post("/answer", json=options | {"question": question["question"]})
    finally:
        del app.dependency_overrides[provider_dependency]
    result = response.json()
    citations = result["citations"]
    sent = json.loads(provider.prompts[0][1]["content"])["evidence"] if provider.prompts else []
    sent_by_id = {row["id"]: row["text"] for row in sent}
    integrity = all(sent_by_id.get(c["citation_id"]) == c["supporting_excerpt"]
                    and any(all(c[key] == row[key] for key in ("chunk_id", "document_id", "generation_id",
                                                               "filename", "page"))
                            and c["supporting_excerpt"] in row["text"] for row in ranked)
                    for c in citations)
    precision = (sum(any(matches(c, label, "supporting_excerpt") for label in labels)
                     for c in citations) / len(citations)) if citations else None
    completeness = coverage(citations, labels, "supporting_excerpt") if variant is None else None
    status_ok = response.status_code == expected_http and result["status"] == expected
    return {
        "question_id": question["question_id"], "dataset_version": question["dataset_version"],
        "variant": variant, "answerable": question["answerable"], "expected_status": expected,
        "expected_http_status": expected_http, "http_status": response.status_code,
        "status": result["status"], "reason": result["reason"], "retrieval_evidence_group_recall_at_10":
            coverage(ranked, labels, "text"), "citation_precision": precision,
        "citation_group_completeness": completeness, "returned_citations_valid": integrity,
        "passed": status_ok and integrity and (expected != "answered" or precision == completeness == 1.0),
        "retrieval": result["retrieval"], "timings": result["timings"], "generation": result["generation"],
    }


def evaluate():
    os.environ.update(AGENT_BACKEND="local", AGENT_AUTH_LOCAL_HTTP="1",
                      AGENT_PUBLIC_ORIGIN="http://localhost:5173")
    with TemporaryDirectory(prefix="phase3-eval-") as directory:
        os.environ["AGENT_LOCAL_DATA_DIR"] = directory
        from src.document_agent.api import app, get_provider, get_store

        source_pages, questions = load_dataset()
        with TestClient(app, base_url="http://localhost", headers={"Origin": "http://localhost:5173"}) as client:
            client.headers["X-CSRF-Token"] = client.get("/auth/csrf").json()["csrf_token"]
            registration = client.post("/auth/register", json={
                "full_name": "Controlled Evaluation", "email": "evaluation@example.test",
                "password": "synthetic evaluation account",
            })
            registration.raise_for_status()
            publish(get_store().owned(registration.json()["user_id"]), source_pages)
            cases = [evaluate_case(client, app, get_provider, question) for question in questions]
            cases.append(evaluate_case(client, app, get_provider, questions[0], "provider_unavailable"))
            cases.append(evaluate_case(client, app, get_provider, questions[-1], "unknown_citation"))
    ordinary = [case for case in cases if case["variant"] is None]
    unsupported = [case for case in ordinary if not case["answerable"]]

    def average(metric):
        return mean(case[metric] for case in ordinary if case[metric] is not None)

    return {
        "execution_status": "completed",
        "execution_type": "controlled_provider", "provider": "fake", "model": FakeProvider.model,
        "prompt_version": cases[0]["generation"]["prompt_version"],
        "datasets": ["synthetic-v1", "phase3-synthetic-draft-v1"],
        "retrieval": {"mode": "bm25", "top_k": 10},
        "summary": {
            "cases": len(cases), "passed": sum(case["passed"] for case in cases),
            "retrieval_evidence_group_recall_at_10": average("retrieval_evidence_group_recall_at_10"),
            "citation_precision": average("citation_precision"),
            "citation_group_completeness": average("citation_group_completeness"),
            "unsupported_cases": len(unsupported),
            "abstention_accuracy_on_unsupported": mean(case["status"] == "insufficient_evidence" for case in unsupported),
            "false_answer_rate_on_unsupported": mean(case["status"] == "answered" for case in unsupported),
            "median_total_ms": median(case["timings"]["total_ms"] for case in ordinary),
            "mean_context_passages": mean(case["retrieval"]["context_passage_count"] for case in ordinary),
            "injected_provider_errors": 1,
            "provider_error_rate_excluding_injected": mean(
                case["status"] in {"generation_unavailable", "generation_failed", "invalid_generated_response"}
                for case in ordinary),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
