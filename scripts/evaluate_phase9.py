"""Reproduce the Phase 9 synthetic extraction and retrieval audit offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import pymupdf

from scripts.benchmark_retrieval_phase1a import peak_process_memory
from src.document_agent.bm25 import BM25Index, rank_vectors
from src.document_agent.document_intelligence import (
    chunk_tokenizer, extract_layout, layout_chunks, ocr_page,
)
from src.document_agent.embedding import CustomEmbedder
from src.document_agent.evaluation_metrics import normalized, ocr_metrics
from src.document_agent.hybrid import reciprocal_rank_fusion
from src.document_agent.model_registry import ModelRegistry
from src.document_agent.ocr_ingest import get_indra_converter
from src.document_agent.pdf_ingest import pdf_to_chunks
from src.document_agent.research_routing import needs_expansion

ROOT = Path(__file__).resolve().parents[1]
SCAN = "Étalonnage du capteur A17. La pression étalon est 42 kPa. Vérifier le débit à 08:30."
MIXED = "Procédure B29. La vanne ferme à 75 degrés. Mesurer 18 secondes."


def add_scan(page, text, rectangle, *, dpi=110, color=(.25, .25, .25)):
    with pymupdf.open() as source:
        frame = source.new_page(width=450, height=115)
        frame.insert_textbox((17, 18, 435, 105), text, fontsize=18, color=color)
        pixels = frame.get_pixmap(dpi=dpi)
        page.insert_image(rectangle, stream=pixels.tobytes("png"))


def fixture():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((42, 50), "Hydraulique appliquée : maintenance et mesure de la pression.", fontsize=14)
        for x, y, text in [
            (42, 120, "Circuit primaire. La pompe P-17 alimente le réservoir."),
            (322, 120, "Circuit secondaire. Le filtre F-41 retient les impuretés."),
            (42, 205, "L'alerte FLOW_LOW arrête la pompe après 16 secondes."),
            (322, 205, "Le débit secondaire nominal est de 24 litres par minute."),
        ]:
            page.insert_textbox((x, y, x + 225, y + 55), text, fontsize=11)
        page = pdf.new_page()
        page.insert_text((45, 60), "Tableau des puissances nominales")
        for x in (45, 190, 350, 530):
            page.draw_line((x, 105), (x, 225))
        for y in (105, 145, 185, 225):
            page.draw_line((45, y), (530, y))
        for y, values in [(130, ("Moteur", "Puissance (kW)", "Régime (tr/min)")),
                          (170, ("Atlas", "18", "1250")), (210, ("Boréal", "24", "900"))]:
            for x, value in zip((55, 200, 360), values, strict=True):
                page.insert_text((x, y), value)
        page = pdf.new_page()
        text = "La procédure de maintenance vérifie périodiquement tous les équipements du circuit hydraulique. " * 19
        page.insert_textbox((45, 45, 550, 700), text + "Le code de restauration est RESTORE_Q72.",
                            fontsize=10)
        add_scan(pdf.new_page(), SCAN, pymupdf.Rect(45, 120, 550, 420), dpi=105)
        page = pdf.new_page()
        page.insert_text((45, 65), "Annexe native : instructions de maintenance et diagnostics.")
        add_scan(page, MIXED, pymupdf.Rect(45, 160, 550, 435), dpi=80, color=(.45, .45, .45))
        page = pdf.new_page()
        page.insert_text((45, 65), "Annexe orientée : la pièce ROT-19 possède deux roulements.")
        page.set_rotation(90)
        pdf.new_page()
        return pdf.tobytes(no_new_id=True)


CASES = [
    ("Quelle pompe alimente le réservoir ?", [(1, "pompe P-17")]),
    ("Comment réagit FLOW_LOW ?", [(1, "16 secondes")]),
    ("Quel est le débit nominal du circuit secondaire ?", [(1, "24 litres par minute")]),
    ("Quel filtre équipe le circuit secondaire et quelle pompe équipe le primaire ?",
     [(1, "filtre F-41"), (1, "pompe P-17")]),
    ("Quelle est la puissance du moteur Boréal ?", [(2, "boréal", "24", "900")]),
    ("Quel est le code de restauration ?", [(3, "RESTORE_Q72")]),
    ("Quelle est la pression étalon du capteur A17 ?", [(4, "42 kPa")]),
    ("Combien de temps attendre avec la procédure B29 ?", [(5, "18 secondes")]),
    ("Combien de roulements possède la pièce ROT-19 ?", [(6, "deux roulements")]),
]


def coverage(ranked, groups):
    hits = [any(row["page"] == page and all(normalized(part) in normalized(row["text"]) for part in parts)
                for row, _ in ranked) for page, *parts in groups]
    return mean(hits)


def score(rows, registry, tokenizer):
    queries = [question for question, _ in CASES]
    results, vectors = {}, {}
    start = perf_counter()
    for model_id in ("v7-bigru", "v7-compact"):
        bank = registry.encode(model_id, [row["text"] for row in rows])
        encoded = registry.encode(model_id, queries)
        vectors[model_id] = bank, encoded
    embedding_ms = (perf_counter() - start) * 1000
    lexical = {mode: BM25Index(rows, mode) for mode in ("L0", "L1")}
    for i, (query, groups) in enumerate(CASES):
        ranked, times = {}, {}
        for mode, index in lexical.items():
            start = perf_counter()
            ranked[mode] = index.search(query, rows, 20)
            times[mode] = (perf_counter() - start) * 1000
        for mode, (bank, encoded) in vectors.items():
            start = perf_counter()
            ranked[mode] = rank_vectors(encoded[i], [dict(row, embedding=v) for row, v in zip(rows, bank, strict=True)], 20)
            times[mode] = (perf_counter() - start) * 1000
        expand, _ = needs_expansion(query, ranked["L0"])
        for mode, lexical_mode, weight, use_dense in (
            ("fixed_L1_compact", "L1", .85, True), ("adaptive_compact", "L0", .95, expand),
        ):
            start = perf_counter()
            fused = reciprocal_rank_fusion(ranked[lexical_mode], ranked["v7-compact"], lexical_weight=weight,
                                          dense_weight=1-weight, constant=10, lexical_depth=20, dense_depth=20, top_k=20)
            ranked[mode] = [(row, score) for row, score, _ in fused] if use_dense else ranked[lexical_mode]
            times[mode] = times[lexical_mode] + ((perf_counter()-start)*1000 + times["v7-compact"] if use_dense else 0)
        for mode, items in ranked.items():
            pages = {g[0] for g in groups}
            results.setdefault(mode, []).append({
                "query": query, "evidence_at_5": coverage(items[:5], groups),
                "evidence_at_10": coverage(items[:10], groups),
                "page_recall_at_5": len(pages & {row["page"] for row, _ in items[:5]}) / len(pages),
                "ranking_ms": times[mode],
            })
    token_counts = [len(tokenizer.encode(row["text"], add_special_tokens=False).ids) for row in rows]
    return {"chunks": len(rows), "token_truncated_chunks": sum(n > 192 for n in token_counts),
            "max_tokens": max(token_counts), "embedding_and_query_encoding_ms": embedding_ms,
            "duplicate_text_chunks": len(rows) - len({normalized(row["text"]) for row in rows}),
            "span_retention": mean(coverage([(r, 0.) for r in rows], groups) for _, groups in CASES),
            "retrieval": {mode: {key: mean(case[key] for case in cases) for key in
                                  ("evidence_at_5", "evidence_at_10", "page_recall_at_5")}
                          | {"median_ranking_ms_excluding_encoding": median(case["ranking_ms"] for case in cases),
                             "cases": cases}
                          for mode, cases in results.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/phase9/synthetic.json"))
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    data = fixture()
    started = perf_counter()
    signature, legacy = pdf_to_chunks(data, "audit.pdf")
    legacy_ms = (perf_counter()-started)*1000
    converter = None
    ocr = {"status": "disabled"}
    if not args.native_only:
        try:
            converter = get_indra_converter()
            ocr = {"status": "measured", "pairs": []}
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                for index, expected in ((3, SCAN), (4, MIXED)):
                    for preset in ("none", "contrast"):
                        start = perf_counter()
                        actual = ocr_page(pdf[index], preset, converter)
                        # The paired OCR measurement covers the entire mixed page, including its native heading.
                        if index == 4:
                            heading = "Annexe native : instructions de maintenance et diagnostics."
                            expected_text = heading + " " + expected
                        else:
                            expected_text = expected
                        ocr["pairs"].append({"page": index + 1, "preset": preset, "expected": expected_text,
                                             "actual": actual, "milliseconds": (perf_counter()-start)*1000,
                                             **ocr_metrics(expected_text, actual)})
        except Exception as exc:
            ocr["status"] = "unavailable_or_partial"
            ocr["failure_type"] = type(exc).__name__
    start = perf_counter()
    improved = extract_layout(data, "audit.pdf", converter=converter, use_ocr=converter is not None)
    extraction_ms = (perf_counter()-start)*1000
    baseline_pages = [
        {"page": page, "classification": "baseline", "warnings": [],
         "blocks": [{"kind": "paragraph", "method": "pdf_text", "text": text, "bbox": None}]}
        for page, text in enumerate(read_native_text(data), 1) if text.strip()
    ]
    registry = ModelRegistry(ROOT, lambda: CustomEmbedder(ROOT))
    tokenizer = chunk_tokenizer()
    designs = {"A_legacy": legacy, "B_extraction": layout_chunks(improved, signature, "audit.pdf", structured=False),
               "C_chunking": layout_chunks(baseline_pages, signature, "audit.pdf"),
               "D_extraction_chunking": layout_chunks(improved, signature, "audit.pdf")}
    results = {key: score(rows, registry, tokenizer) for key, rows in designs.items()}
    report = {"synthetic_only": True, "fixture_sha256": sha256(data).hexdigest(), "physical_pages": 7,
              "legacy_pages_with_text": sorted({row["page"] for row in legacy}),
              "legacy_extraction_ms": legacy_ms, "improved_extraction_ms": extraction_ms, "ocr": ocr,
              "page_audit": [{"page": p["page"], "classification": p["classification"], "warnings": p["warnings"],
                              "blocks": [b["kind"] for b in p["blocks"]]} for p in improved],
              "designs": results, "peak_process_memory": peak_process_memory()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def read_native_text(data):
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        return [page.get_text("text", sort=True) for page in pdf]


if __name__ == "__main__":
    main()
