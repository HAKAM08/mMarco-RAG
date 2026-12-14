from io import BytesIO
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.document_agent.ocr_ingest import (
    extract_ocr_pages, ocr_to_chunks, validate_ocr_upload
)


def png_bytes():
    out = BytesIO()
    Image.new('RGB', (50, 30), 'white').save(out, format='PNG')
    return out.getvalue()


class FakeConverter:
    def __init__(self, text): self.text = text
    def convert(self, path):
        assert Path(path).is_file()
        yield 0, SimpleNamespace(text=self.text, source='ocr')


def test_ocr_chunks_are_mongo_compatible():
    payload = png_bytes()
    doc_id, chunks, pages = ocr_to_chunks(payload, 'notes.png', converter=FakeConverter('Spark Streaming permet de traiter les flux en temps réel.'))
    assert pages == 1 and len(doc_id) == 64 and len(chunks) == 1
    assert chunks[0]['page'] == 1 and chunks[0]['chunk_id'].endswith(':p1:c0')
    assert chunks[0]['source_type'] == 'image'
    assert 'Spark Streaming' in chunks[0]['text']


def test_nonimage_rejected():
    with pytest.raises(ValueError, match='readable image'):
        validate_ocr_upload(b'not an image', 'notes.png')


def test_empty_ocr_rejected():
    with pytest.raises(ValueError, match='No readable text'):
        extract_ocr_pages(png_bytes(), 'notes.png', converter=FakeConverter('  '))


def test_api_preview_no_mongo_write(monkeypatch, signed_in):
    from src.document_agent import api_indra
    monkeypatch.setattr(api_indra, 'extract_ocr_pages', lambda *_: [{'page': 1, 'text': 'Bonjour le monde', 'ocr_source': 'ocr'}])
    client, _ = signed_in
    res = client.post('/ocr/preview', files={'file': ('notes.png', png_bytes(), 'image/png')})
    assert res.status_code == 200
    assert res.json()['preview_pages'][0]['text'] == 'Bonjour le monde'


def test_api_index_uses_existing_embedder_and_store(monkeypatch, tmp_path, manifest_factory, signed_in):
    from src.document_agent import api_indra
    from src.document_agent import api
    from src.document_agent.store import LocalStore
    payload = png_bytes()
    doc_id = sha256(payload).hexdigest()
    store = LocalStore(tmp_path / "chunks.json")

    class E:
        manifest = manifest_factory(128)

        def encode(self, texts):
            assert texts == ['Bonjour Spark']
            return [[1.0] + [0.0] * 127]
    row = {'text': 'Bonjour Spark', 'filename': 'notes.png', 'document_id': doc_id,
           'chunk_id': 'ocr:1', 'page': 1, 'chunk_index': 0, 'extraction_method': 'indra_ocr'}
    monkeypatch.setattr(api_indra, 'ocr_to_chunks', lambda *_: (doc_id, [row], 1))
    monkeypatch.setattr(api_indra, 'get_embedder', lambda: E())
    monkeypatch.setattr(api, 'get_store', lambda: store)
    client, owner = signed_in
    res = client.post('/documents/upload-ocr', files={'file': ('notes.png', payload, 'image/png')})
    assert res.status_code == 200, res.text
    assert res.json()['embedding_dimensions'] == 128
    assert len(store.owned(owner).dense_chunks(E.manifest)[0]['embedding']) == 128
