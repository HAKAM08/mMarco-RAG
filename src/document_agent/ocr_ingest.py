"""Indra OCR adapter for scanned PDFs and photographs of text.

Indra is an auxiliary pretrained OCR tool. The document embeddings are still
created by the project's separately trained custom BiGRU encoder.
"""
from __future__ import annotations

import hashlib
import io
from math import isfinite
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from .pdf_ingest import MAX_PAGES, MAX_PDF_BYTES, chunk_words, safe_filename

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | {".pdf"}
MAX_PIXELS_PER_FRAME = 20_000_000
MAX_TOTAL_IMAGE_PIXELS = 60_000_000
MAX_CHUNKS = 2000


@lru_cache(maxsize=1)
def get_indra_converter():
    """Load once per API worker; first use downloads model files from HF."""
    import indra_ocr

    threads = min(max(int(os.getenv("INDRA_OCR_THREADS", "2")), 1), 8)
    # Math disabled initially to keep the CPU-only PFA deployment light.
    return indra_ocr.load(threads=threads, math=False, mode="auto")


def validate_ocr_upload(data: bytes, filename: str) -> str:
    """Check size and actual file type before passing untrusted data to OCR."""
    if not data or len(data) > MAX_PDF_BYTES:
        raise ValueError("File must be nonempty and no larger than 12 MB")
    ext = Path(safe_filename(filename)).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Accepted: PDF, JPG, JPEG, PNG, WebP, BMP, TIFF")
    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise ValueError("File content is not a PDF")
        import fitz
        try:
            with fitz.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    raise ValueError("Password-protected PDFs are not supported")
                if document.page_count > MAX_PAGES:
                    raise ValueError(f"PDF exceeds {MAX_PAGES} pages")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("The PDF could not be opened") from exc
    else:
        from PIL import Image, UnidentifiedImageError
        try:
            with Image.open(io.BytesIO(data)) as picture:
                nframes = getattr(picture, "n_frames", 1)
                if nframes > MAX_PAGES:
                    raise ValueError("Too many frames in image")
                w, h = picture.size
                if w * h > MAX_PIXELS_PER_FRAME or w * h * nframes > MAX_TOTAL_IMAGE_PIXELS:
                    raise ValueError("Image resolution exceeds safety limits")
                picture.verify()
        except ValueError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ValueError("File content is not a readable image") from exc
    return ext


def extract_ocr_pages(data: bytes, filename: str, converter=None, *, include_layout=False) -> list[dict]:
    """Return page-numbered text, independent of storage and embedding steps."""
    ext = validate_ocr_upload(data, filename)
    if converter is None:
        converter = get_indra_converter()

    with tempfile.TemporaryDirectory(prefix="pfa_indra_") as tempdir:
        input_path = Path(tempdir) / ("upload" + ext)
        input_path.write_bytes(data)
        pages = []
        indices = set()
        for i, page in converter.convert(str(input_path)):
            page_number = int(i) + 1  # Indra's result indices are zero-based.
            if not 1 <= page_number <= MAX_PAGES or page_number in indices:
                raise ValueError("OCR returned an invalid physical page index")
            indices.add(page_number)
            extracted = getattr(page, "text", "") or ""
            extracted = re.sub(r"\s+", " ", extracted).strip()
            if not extracted:
                continue
            entry = {"page": page_number, "text": extracted, "ocr_source": getattr(page, "source", "ocr")}
            if include_layout:
                lines = []
                for line in (getattr(page, "lines", None) or [])[:120]:
                    box = [float(value) for value in line.box]
                    if len(box) == 4 and all(isfinite(value) for value in box):
                        lines.append({"text": line.text[:320], "box": box})
                entry.update(lines=lines, rotation=int(getattr(page, "rotation", 0)))
            pages.append(entry)
    if not pages:
        raise ValueError("No readable text found in the image or scanned PDF")
    return pages


def ocr_to_chunks(data: bytes, filename: str, *, converter=None,
                  chunk_size: int = 200, overlap: int = 40) -> tuple[str, list[dict], int]:
    """Create the SAME chunk schema consumed by the existing MongoDB store."""
    pages = extract_ocr_pages(data, filename, converter=converter)
    doc_id = hashlib.sha256(data).hexdigest()
    rows = []
    for page in pages:
        for chunk_index, chunk in enumerate(chunk_words(page["text"], chunk_size, overlap)):
            rows.append({
                "document_id": doc_id,
                "chunk_id": f"{doc_id}:p{page['page']}:c{chunk_index}",
                "filename": safe_filename(filename),
                "page": page["page"],
                "chunk_index": chunk_index,
                "text": chunk,
                "source_type": "scanned_pdf" if filename.lower().endswith(".pdf") else "image",
                "extraction_method": "indra_ocr",
                "ocr_source": page["ocr_source"],
            })
            if len(rows) > MAX_CHUNKS:
                raise ValueError("OCR produced too many chunks for one upload")
    if not rows:
        raise ValueError("OCR returned no usable text chunks")
    return doc_id, rows, len(pages)
