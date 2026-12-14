"""Compare retrieval on synthetic document labels and prepare a review pilot."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from scripts.evaluate_rag_phase3 import coverage, load_dataset, matches
from scripts.phase3_fake_provider import FakeProvider
from src.document_agent.api import get_embedder
from src.document_agent.answering import AnswerRequest, generate_answer
from src.document_agent.bm25 import LexicalCache, rank_vectors
from src.document_agent.hybrid import reciprocal_rank_fusion
from src.document_agent.retrieval import RetrievalResult, elapsed_ms


# Invented specifications for the pilot. Each tuple supplies a named entity,
# a value and unit, an operating phrase, and a paired mode.
PILOT = (
    ("Atlas", "12 requêtes", "collecte de flux", "échantillonnage"),
    ("Boréal", "18 millisecondes", "contrôle thermique", "automatique"),
    ("Cirrus", "24 kg", "transport de charge", "manuel"),
    ("Delta", "32 dimensions", "encodage des vecteurs", "compact"),
    ("Équinoxe", "48 exemples", "validation de données", "isolé"),
    ("Fjord", "60 euros", "simulation budgétaire", "annuel"),
)


def pilot(output):
    import pymupdf
    questions, rows = [], []
    for index, (name, value, operation, mode) in enumerate(PILOT):
        document_id = f"pilot-{index + 1}"
        first = f"{name} est un module fictif de {operation}. La limite de {name} est de {value}."
        second = f"{name} fonctionne en mode {mode}."
        English = f"The {name} maintenance code is ZX{100 + index}."
        extension = "png" if index == 2 else "pdf"
        method = "indra_ocr_candidate" if extension == "png" else "pdf_text"
        pages = [first, second, English]
        if name == "Boréal":
            pages.append("Addendum fictif Atlas : la limite est de 15 requêtes.")
        with pymupdf.open() as pdf:
            for content in ([" ".join(pages)] if extension == "png" else pages):
                pdf.new_page().insert_textbox((45, 65, 540, 760), content, fontsize=15)
            if extension == "png":
                original = pdf[0].get_pixmap().tobytes("png")
            else:
                original = pdf.tobytes(no_new_id=True)
        file = output / f"{document_id}.{extension}"
        with file.open("xb") as target:
            target.write(original)
        fingerprint = sha256(original).hexdigest()
        source = {"document_id": document_id, "filename": file.name, "source_fingerprint": fingerprint,
                  "extraction_method": method}
        page_map = (1, 1, 1) if extension == "png" else tuple(range(1, len(pages) + 1))
        for physical, content in zip(page_map, pages):
            existing = next((row for row in rows if row["document_id"] == document_id and row["page"] == physical), None)
            if existing:
                existing["text"] += " " + content
            else:
                rows.append(source | {"page": physical, "text": content})

        def evidence(page, excerpt, group):
            return source | {"page": page_map[page - 1], "supporting_text": excerpt, "evidence_group": group}

        items = [
            ("technical_exact", f"Quel est le mode de {name} ?", mode, [evidence(2, second, "mode")]),
            ("french_paraphrase", f"À quel usage est destiné le dispositif {name} ?", operation,
             [evidence(1, first, "operation")]),
            ("numerical", f"Quelle limite indique le document pour {name} ?", value, [evidence(1, first, "limit")]),
            ("multiple_passages" if extension != "png" else "technical_exact",
             f"Quels sont la limite et le mode de {name} ?", f"{value}, mode {mode}.",
             [evidence(1, first, "limit"), evidence(2, second, "mode")]),
            ("cross_language", f"Quel code de maintenance utilise {name} ?", f"ZX{100 + index}",
             [evidence(3, English, "code")]),
            ("no_support", f"Qui a breveté {name} en 2019 ?", None, []),
        ]
        for offset, (category, question, answer, labels) in enumerate(items, 1):
            questions.append({"dataset_version": "phase4-synthetic-pilot-v1", "question_id": f"{document_id}-{offset}",
                              "question": question, "expected_answer": answer, "answerable": answer is not None,
                              "category": category, "human_review_status": "draft", "adjudication_status": "pending",
                              "authorized_documents": [source], "evidence": labels})
    first, second = rows[0], next(row for row in rows if row["document_id"] == "pilot-2")
    labels = [dict(row, supporting_text=row["text"], evidence_group=row["document_id"]) for row in (first, second)]
    questions.append({"dataset_version": "phase4-synthetic-pilot-v1", "question_id": "pilot-comparison",
                      "question": "Quelles sont les deux limites indiquées pour Atlas et Boréal ?",
                      "expected_answer": "Atlas : 12 requêtes. Boréal : 18 millisecondes.", "answerable": True,
                      "category": "multiple_documents", "human_review_status": "draft",
                      "adjudication_status": "pending", "authorized_documents": [
                          {key: row[key] for key in ("filename", "document_id", "source_fingerprint",
                                                    "extraction_method")} for row in (first, second)],
                      "evidence": labels})
    addendum = next(row for row in rows if row["document_id"] == "pilot-2" and row["page"] == 4)
    questions.append(questions[-1] | {
        "question_id": "pilot-conflict", "category": "contradictory",
        "question": "Les deux sources indiquent-elles la même limite de requêtes Atlas ?",
        "expected_answer": "Le manuel indique 12 requêtes. L’addendum indique 15 requêtes.",
        "evidence": [labels[0], dict(addendum, supporting_text=addendum["text"], evidence_group="addendum")],
    })
    return rows, questions


def controlled_answer(question, labels, ranking, corpus_size):
    def reply(messages):
        entries = json.loads(messages[1]["content"])["evidence"]
        refs = [entry["id"] for entry in entries
                if any(label["supporting_text"] in entry["text"] for label in labels)]
        claims = [{"text": str(question["expected_answer"]).strip(), "evidence_ids": refs}] if refs else []
        return json.dumps({"claims": claims,
                           "conflict": question["category"] == "contradictory" and len(refs) > 1})

    provider = FakeProvider(reply)
    provider.claim_output = True
    response, code = generate_answer(AnswerRequest(question=question["question"], verify_support=True),
                                     RetrievalResult(ranking[:10], "bm25", "bm25", None, [],
                                                     corpus_size, 0, 0), provider, perf_counter())
    citations = [source.model_dump() for source in response.citations]
    grouped = coverage(citations, labels, "supporting_excerpt")
    identifiers = {source["citation_id"] for source in citations}
    return {
        "http_status": code, "answerable": question["answerable"], "answer_status": response.status,
        "citation_completeness": grouped,
        "citation_precision": (mean(any(matches(source, label, "supporting_excerpt") for label in labels)
                                    for source in citations) if citations else None),
        "claim_citation_coverage": (mean(bool(claim.evidence_ids) and set(claim.evidence_ids) <= identifiers
                                        for claim in response.claims) if response.claims else None),
        "citation_identifiers_valid": all(any(source["chunk_id"] == row["chunk_id"]
                                               and source["page"] == row["page"]
                                               and source["document_id"] == row["document_id"]
                                               and source["supporting_excerpt"] in row["text"]
                                               for row, _ in ranking) for source in citations),
        "partial": response.partial, "conflict": response.conflict,
        "timings": response.timings.model_dump(),
    }


def benchmark(rows, questions):
    embedder = get_embedder()
    passages = [row | {"chunk_id": f"{row['document_id']}:p{row['page']}"} for row in rows]
    for row, vector in zip(passages, embedder.encode([row["text"] for row in passages]), strict=True):
        row["embedding"] = vector
    cache = LexicalCache()
    l0_index = cache.index(passages, config="L0")
    l1_index = cache.index(passages, config="L1")
    cases = []
    depths = (1, 3, 5, 10, 20)
    for question, vector in zip(questions, embedder.encode([q["question"] for q in questions]), strict=True):
        query = question["question"]
        labels = [label | {"evidence_group": label.get("evidence_group", str(i))}
                  for i, label in enumerate(question["evidence"])]
        started = perf_counter()
        l0 = l0_index.search(query, passages, 20)
        l1 = l1_index.search(query, passages, 20)
        dense = rank_vectors(vector, passages, 20)
        hybrid = reciprocal_rank_fusion(l0, dense, lexical_weight=.95, dense_weight=.05,
                                        constant=10, lexical_depth=20, dense_depth=20, top_k=20)
        rankings = {"BM25 L0": l0, "BM25 L1": l1, "V3 Control": dense, "RRF": hybrid}
        ranking_ms = elapsed_ms(started)
        cases.append({"question_id": question["question_id"], "category": question["category"],
                      "label_status": question["human_review_status"], "ranking_ms_excluding_encoding": ranking_ms,
                      "controlled": controlled_answer(question, labels, l0, len(passages)),
                      "coverage": {mode: {depth: coverage([item[0] for item in ranking[:depth]], labels, "text")
                                          for depth in depths} for mode, ranking in rankings.items()}})
    summaries = {}
    for category in ["all", *sorted({case["category"] for case in cases})]:
        eligible = [case for case in cases if (category == "all" or case["category"] == category)
                    and case["coverage"]["BM25 L0"][1] is not None]
        if eligible:
            summaries[category] = {mode: {depth: mean(case["coverage"][mode][depth] for case in eligible)
                                          for depth in depths} for mode in cases[0]["coverage"]}
    controlled = [case["controlled"] for case in cases]
    predicted_abstentions = [row for row in controlled if row["answer_status"] == "insufficient_evidence"]
    actual_unsupported = [row for row in controlled if not row["answerable"]]
    controlled_summary = {key: mean(row[key] for row in controlled if row[key] is not None)
                          for key in ("claim_citation_coverage", "citation_precision", "citation_completeness")}
    controlled_summary.update(
        abstention_precision=mean(not row["answerable"] for row in predicted_abstentions),
        abstention_recall=mean(row["answer_status"] == "insufficient_evidence" for row in actual_unsupported),
        all_citation_identifiers_valid=all(row["citation_identifiers_valid"] for row in controlled),
    )
    return {"execution_status": "complete", "source": "synthetic and draft labels",
            "controlled_provider": "FakeProvider scripted claims", "prompt_version": "fr-claims-v1",
            "controlled_summary": controlled_summary,
            "embedding_space": embedder.manifest.embedding_space_id,
            "checkpoint_sha256": embedder.manifest.checkpoint_sha256,
            "corpus_passages": len(rows), "question_count": len(questions), "summaries": summaries, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    files = args.directory / "sources"
    files.mkdir()
    sources, draft = pilot(files)
    old_sources, old_questions = load_dataset()
    with (args.directory / "pilot.json").open("x", encoding="utf-8") as target:
        json.dump({"questions": draft}, target, ensure_ascii=False, indent=2)
    fields = ["question_id", "question", "category", "expected_answer", "answerable", "document_id", "filename",
              "source_fingerprint", "page", "supporting_text", "evidence_group", "extraction_method",
              "human_review_status", "adjudication_status", "reviewer_id", "claim_support", "review_notes"]
    with (args.directory / "annotations.csv").open("x", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for question in draft:
            for label in question["evidence"] or question["authorized_documents"]:
                writer.writerow(question | label)
    report = benchmark(old_sources + sources, old_questions + draft)
    with (args.directory / "retrieval.json").open("x", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
    print(json.dumps(report["summaries"]["all"], indent=2))


if __name__ == "__main__":
    main()
