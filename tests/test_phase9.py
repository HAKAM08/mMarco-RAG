from types import SimpleNamespace

import pymupdf
import pytest

from scripts.evaluate_phase9 import fixture
from src.document_agent import api, api_indra
from src.document_agent.document_intelligence import (
    CHUNK_POLICY, bounded_segments, chunk_tokenizer, classify_page, extract_layout,
    intelligent_pdf, preprocess,
)
from test_authentication import register
from fastapi.testclient import TestClient


def test_page_classifier_reserves_uncertain_labels():
    assert classify_page("Une phrase bien lisible sur le moteur.", 0, True) == "reliable_native"
    assert classify_page("Titre", .5, True) == "mixed"
    assert classify_page("", .5, True) == "image_only"
    assert classify_page("x\ufffd\ufffd", 0, True) == "suspicious_native"
    assert classify_page("", 0, False) == "empty"
    assert classify_page("Titre", 0, True) == "insufficient_native"


def test_native_layout_keeps_column_order_and_table_association():
    pages = extract_layout(fixture(), "layout.pdf", use_ocr=False)
    columns = " ".join(b["text"] for b in pages[0]["blocks"])
    assert columns.index("FLOW_LOW") < columns.index("F-41")
    table = [b for b in pages[1]["blocks"] if b["kind"] == "table_row"]
    assert [r["text"] for r in table] == [
        "Moteur: Atlas | Puissance (kW): 18 | Régime (tr/min): 1250",
        "Moteur: Boréal | Puissance (kW): 24 | Régime (tr/min): 900",
    ]
    assert pages[5]["page"] == 6 and "ROT-19" in pages[5]["raw_native"]
    assert pages[6]["classification"] == "empty"


def test_mixed_pdf_sends_only_scan_candidates_to_ocr():
    class Converter:
        calls = 0

        def convert(self, path):
            assert path.endswith(".png")
            self.calls += 1
            yield 0, SimpleNamespace(text="Mesure OCR pour le capteur A17.")

    converter = Converter()
    _, rows, covered, processing = intelligent_pdf(fixture(), "audit.pdf", converter=converter)
    assert converter.calls == 2
    assert covered == 6
    assert {row["extraction_method"] for row in rows if row["page"] == 5} == {"pdf_text", "indra_ocr"}
    assert all(row["chunk_policy"] == CHUNK_POLICY for row in rows)
    assert len(processing["pages"]) == 7
    assert len({row["chunk_id"] for row in rows}) == len(rows)


def test_preprocessing_and_token_bounds_preserve_source_content():
    from PIL import Image

    original = Image.new("RGB", (10, 8), (42, 130, 158))
    adjusted = preprocess(original, "contrast")
    assert adjusted.size == original.size and adjusted.getpixel((0, 0))[0] == adjusted.getpixel((0, 0))[1]
    assert original.getpixel((0, 0)) == (42, 130, 158)
    tokenizer = chunk_tokenizer()
    long = ("résolution 12,5 kPa débit_élevé\n" * 180) + "RESTORE_Q72"
    pieces = list(bounded_segments(long, tokenizer))
    assert all(0 < len(tokenizer.encode(p, add_special_tokens=False).ids) <= 192 for p in pieces)
    assert " ".join(" ".join(p.split()) for p in pieces) == " ".join(long.split())


def test_password_and_malformed_pdf_are_rejected():
    with pymupdf.open() as pdf:
        pdf.new_page()
        locked = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner-test", user_pw="user-test")
    with pytest.raises(ValueError, match="Password"):
        extract_layout(locked, "locked.pdf")
    with pytest.raises(ValueError):
        extract_layout(b"%PDF-invalid", "broken.pdf")


def test_embedding_sidecar_bson_at_reindex_capacity():
    from bson import BSON
    from src.document_agent.embedding_sets import REINDEX_LIMIT
    from src.document_agent.model_registry import MODELS

    vector = [1.] + [0.] * 127
    record = {"manifest": MODELS["v7-compact"].manifest.record(), "vectors": {
        f"{'x' * 152}{index:08d}": vector for index in range(REINDEX_LIMIT)
    }}
    assert len(BSON.encode(record)) < 16 * 1024 * 1024


def test_advanced_upload_publishes_new_generation_and_original_stays_readable(auth_environment, monkeypatch):
    class Converter:
        def convert(self, _):
            yield 0, SimpleNamespace(text="Reconnaissance du capteur A17 et du circuit.")

    monkeypatch.setattr("src.document_agent.ocr_ingest.get_indra_converter", Converter)
    with TestClient(api_indra.app, base_url="http://localhost", headers={"Origin": "http://localhost:5173"}) as owner, \
            TestClient(api.app, base_url="http://localhost", headers={"Origin": "http://localhost:5173"}) as other:
        assert register(owner).status_code == 201
        assert register(other, "phase9-other@example.test").status_code == 201
        data = fixture()
        uploads = {"file": ("audit.pdf", data, "application/pdf")}
        original = owner.post("/documents/upload", files=uploads)
        revised = owner.post("/documents/upload-intelligent", files=uploads)
        assert original.status_code == revised.status_code == 200, revised.text
        old, new = original.json(), revised.json()
        assert old["document_id"] == new["document_id"]
        assert old["generation_id"] != new["generation_id"]
        assert new["processing"]["chunk_policy"] == CHUNK_POLICY
        for entry in (old, new):
            root = f"/documents/{entry['document_id']}/generations/{entry['generation_id']}/source"
            assert owner.get(root).content == data
            assert other.get(root).status_code == 404
            assert owner.get(root + "/pages/4").status_code == 200
        assert owner.get(root + "/metadata").json()["processing"] == new["processing"]
