# Phase 7 — Indra OCR: photos and scanned PDFs

**Add-only:** does not overwrite the existing `src/document_agent/api.py`, training scripts, models, .env or MongoDB indexes.

Official tool: https://github.com/datalab-to/indra. As of Nov 25, 2026, tested with the published `indra-ocr==1.2.0` API. Windows is *not on the developers' tested OS list*; run the CLI smoke test first. Python >= 3.10. Model downloads from Hugging Face on first use (default ~114 MB with math; this integration calls `math=False` to reduce size). The OCR code is Apache-2.0; downloaded model weights have a **separate modified OpenRAIL-M license**.

## Install (project root, activated venv)

```powershell
python -m pip install -r requirements_indra_ocr.txt
python -m pytest tests/test_indra_integration.py -q
```

## Smoke test with a real photo of text

```powershell
indra-ocr "C:\path\to\your\photo.jpg" --format text --no-math
```

The first run downloads OCR models; after that, they are cached. A photo with printed text is best to start with. If CLI installation fails on Windows, send the full traceback before changing your existing environment.

## Launch the application, preserving the old endpoints

```powershell
python -m uvicorn src.document_agent.api_indra:app --reload --port 8001
```

Follow [the frontend setup](README_FRONTEND.md), sign in at http://localhost:5173, and open **Studio OCR**. Its authenticated requests use the following endpoints:

1. `POST /ocr/preview` — upload JPG, JPEG, PNG, WebP, BMP, TIFF or scanned PDF. Returns extracted text. Does NOT modify MongoDB.
2. `POST /documents/upload-ocr` — upload the same file. Generates 128-dimensional vectors with our own trained V3 BiGRU, stores normal `chunks` documents, records original filename and page number.
3. `POST /search` — search as usual with `mode=\"bm25\"` or `mode=\"vector_atlas\"`. Previous indexed PDFs remain available.
4. `/answer` remains available if the earlier `api_phase2.py` add-on is installed.

Image upload uses `page=1`; scanned PDF uses each actual page number. One long image/page can produce multiple chunks. Re-uploading the same exact bytes replaces the previous document contents, not duplicates it.

## Intended architecture

`photo / scanned PDF -> Indra OCR (pretrained OCR weights) -> text chunks -> OUR OWN V3 BiGRU embeddings -> MongoDB chunks + 128D vectors -> BM25 / Atlas Vector Search -> cited excerpts`

**Academic distinction:** Indra OCR is an external OCR module, not an AI model we trained ourselves. The embeddings and retrieval training remain our project contribution. OCR recognizes text from images, not object identities or general scene contents. It may make errors on blurry handwriting, low resolution, complex tables, or formulas. The math reader is off in this first integration.

## Security/operational limits

- File max: 12 MB; PDFs max: 150 pages; images max: 20 megapixels per frame; 2,000 chunks max.
- Models downloaded on first use. Avoid sensitive scans without authorization. MongoDB metadata includes original filenames.
- OCR preview and indexing require authentication and CSRF protection. Indexed chunks belong to the current workspace. See [Phase 2.5](PHASE_2_5_AUTHENTICATION.md) for deployment limits and the legacy recovery procedure.
- If you later move to 256D embeddings, migrate the vectors and index; these endpoints currently enforce 128D.

## Troubleshooting

- `ModuleNotFoundError: indra_ocr`: install with the same activated `.venv` via `python -m pip install -r requirements_indra_ocr.txt`.
- `ImportError` / `onnxruntime` Windows DLL failure: send `python -c \"import onnxruntime; print(onnxruntime.__version__)\"` output, along with Python architecture, before changing environments.
- `No readable text`: try a clear photo of printed text, upright and with good lighting.
- MongoDB connectivity: verify the existing `.env` and `client.admin.command('ping')`. Do **not** paste credentials.
