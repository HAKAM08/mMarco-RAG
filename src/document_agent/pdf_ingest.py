"""Extract page-based, overlapping plain-text chunks from small PDFs."""
from __future__ import annotations

import hashlib
import re
from pathlib import PureWindowsPath

MAX_PDF_BYTES = 12 * 1024 * 1024
MAX_PAGES = 150


def safe_filename(name: str) -> str:
    # Also handles Windows paths on POSIX when testing.
    name = PureWindowsPath(name.replace("/", "\\")).name
    name = re.sub(r"[^\w. -]", "_", name, flags=re.UNICODE).strip(". ")
    return name[:130] or "document.pdf"


def chunk_words(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    if not (chunk_size > overlap >= 0):
        raise ValueError("Need chunk_size > overlap >= 0")
    words = text.split()
    result = []
    stride = chunk_size - overlap
    for start in range(0, len(words), stride):
        segment = words[start: start + chunk_size]
        if not segment:
            break
        # Don't create an almost entirely redundant trailing chunk.
        if result and len(segment) <= overlap:
            break
        result.append(" ".join(segment))
        if start + chunk_size >= len(words):
            break
    return result


def pdf_to_chunks(content: bytes, filename: str, chunk_size: int = 200, overlap: int = 40) -> tuple[str, list[dict]]:
    if not content or len(content) > MAX_PDF_BYTES:
        raise ValueError(f"PDF must contain 1–{MAX_PDF_BYTES} bytes")
    if not content.startswith(b"%PDF-"):
        raise ValueError("Not a valid PDF header")
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only .pdf filenames are supported")
    import fitz

    doc_id = hashlib.sha256(content).hexdigest()
    chunks: list[dict] = []
    try:
        with fitz.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("Password-protected PDFs are not supported")
            if pdf.page_count > MAX_PAGES:
                raise ValueError(f"PDF exceeds the {MAX_PAGES}-page limit")
            for page_num, page in enumerate(pdf, 1):
                text = " ".join(page.get_text("text", sort=True).split())
                for idx, chunk in enumerate(chunk_words(text, chunk_size, overlap)):
                    chunks.append({
                        "chunk_id": f"{doc_id}:p{page_num}:c{idx}",
                        "document_id": doc_id,
                        "filename": safe_filename(filename),
                        "page": page_num,
                        "chunk_index": idx,
                        "text": chunk,
                    })
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise ValueError(f"Cannot read PDF: {exc}") from exc
    if not chunks:
        raise ValueError("No extractable text found. Scanned PDFs need OCR (not included yet).")
    return doc_id, chunks
