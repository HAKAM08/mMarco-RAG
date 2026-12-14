"""Opt-in page routing, conservative native layout and bounded PDF chunking."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
from threading import BoundedSemaphore
from unicodedata import category

import pymupdf

from .ocr_ingest import extract_ocr_pages, validate_ocr_upload
from .observability import runtime_metrics
from .pdf_ingest import chunk_words, safe_filename

EXTRACTION_POLICY = "pdf-layout-1"
CHUNK_POLICY = "page-structure-bpe-1"
MAX_OCR_PAGES = 24
MAX_RENDER_PIXELS = 6_000_000
MAX_EMBEDDED_IMAGE_PIXELS = 40_000_000
MAX_PAGE_TEXT = 100_000
MAX_CHUNKS = 2000
MAX_TOKENS = 192
intelligence_slot = BoundedSemaphore(1)


def classify_page(text, image_fraction, has_marks):
    letters = sum(c.isalpha() for c in text)
    damaged = sum(c == "\ufffd" or category(c) in {"Co", "Cc"} and not c.isspace() for c in text)
    if damaged and damaged / max(len(text), 1) >= .025:
        return "suspicious_native"
    if image_fraction >= .10 or (image_fraction > 0 and not letters):
        return "mixed" if letters else "image_only"
    if letters >= 25:
        return "reliable_native"
    return "insufficient_native" if text.strip() or has_marks else "empty"


def ordered_blocks(blocks, width):
    """Detect two clearly separated columns, keeping full-width blocks as separators."""
    left = [b for b in blocks if b["bbox"][2] <= width * .51]
    right = [b for b in blocks if b["bbox"][0] >= width * .49]
    if len(left) < 2 or len(right) < 2:
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    columns = [
        [b for b in left if b["bbox"][0] < width * .35],
        [b for b in right if b["bbox"][2] > width * .62],
    ]
    if min(map(len, columns)) < 2:
        return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    middle = [b for b in blocks if all(b not in col for col in columns)]
    result = []
    cutoff = float("-inf")
    for separator in [*sorted(middle, key=lambda b: b["bbox"][1]), None]:
        upper = separator["bbox"][1] if separator else float("inf")
        for column in columns:
            result.extend(sorted((b for b in column if cutoff <= b["bbox"][1] < upper),
                                 key=lambda b: b["bbox"][1]))
        if separator:
            result.append(separator)
        cutoff = upper
    return result


def native_blocks(page):
    blocks = []
    width = (page.rect * page.derotation_matrix).width
    layout = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    sizes = [span["size"] for block in layout["blocks"] for line in block.get("lines", [])
             for span in line["spans"] if span["text"].strip()]
    typical_size = median(sizes) if sizes else 0
    for raw in layout["blocks"]:
        groups = []
        for line in raw.get("lines", []):
            if not groups or abs(line["bbox"][0] - groups[-1][-1]["bbox"][0]) > width * .23:
                groups.append([])
            groups[-1].append(line)
        for lines in groups:
            text = "\n".join("".join(span["text"] for span in line["spans"]) for line in lines).strip()
            if not text:
                continue
            box = pymupdf.Rect(lines[0]["bbox"])
            for line in lines[1:]:
                box |= pymupdf.Rect(line["bbox"])
            largest = max(span["size"] for line in lines for span in line["spans"])
            if len(lines) <= 2 and len(text) <= 120 and largest >= typical_size * 1.18:
                kind = "heading"
            elif re.match(r"^(?:[•▪–-]|\d+[.)])\s+", text):
                kind = "list"
            else:
                kind = "paragraph"
            blocks.append({"bbox": list(box), "text": text, "kind": kind, "method": "pdf_text"})
    return blocks


def native_tables(page):
    """Represent ruled grids with complete headers and associated cell values."""
    tables = []
    for table in page.find_tables().tables[:8]:
        if not 2 <= table.col_count <= 12 or not 2 <= table.row_count <= 60 or table.header.external:
            continue
        grid = table.extract()
        headers = [" ".join((cell or "").split()) for cell in grid[0]]
        if not all(headers) or len(set(headers)) != len(headers):
            continue
        for row, geometry in zip(grid[1:], table.rows[1:], strict=True):
            fields = [f"{header}: {' '.join(value.split())}" for header, value in zip(headers, row, strict=True)
                      if value and value.strip()]
            if len(fields) == len(headers):
                tables.append({"bbox": list(geometry.bbox), "text": " | ".join(fields), "kind": "table_row",
                               "method": "pdf_text"})
    return tables


def preprocess(image, preset):
    if preset == "none":
        return image
    if preset != "contrast":
        raise ValueError("Unknown OCR preprocessing preset")
    from PIL import ImageOps

    return ImageOps.autocontrast(ImageOps.grayscale(image), cutoff=1).convert("RGB")


def ocr_page(page, preset, converter, *, with_layout=False):
    from io import BytesIO
    from PIL import Image

    scale = min(180 / 72, (MAX_RENDER_PIXELS / max(page.rect.get_area(), 1)) ** .5,
                4000 / max(page.rect.width, page.rect.height, 1))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    output = BytesIO()
    preprocess(image, preset).save(output, format="PNG")
    with runtime_metrics.operation("ocr"):
        pages = extract_ocr_pages(output.getvalue(), "page.png", converter=converter, include_layout=with_layout)
    text = " ".join(p["text"] for p in pages)
    if with_layout:
        return text, {"coordinate_space": "indra_rotated_raster_pixels", "input_size": [pixmap.width, pixmap.height],
                      "rotation": pages[0]["rotation"], "lines": pages[0]["lines"]}
    return text


def extract_layout(data, filename, *, converter=None, preset="none", use_ocr=True):
    if validate_ocr_upload(data, filename) != ".pdf":
        raise ValueError("Document intelligence requires a PDF")
    pages = []
    ocr_attempts = 0
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for number, page in enumerate(pdf, 1):
            warnings = []
            try:
                blocks = native_blocks(page)
                raw = "\n\n".join(block["text"] for block in blocks)
                if len(raw) > MAX_PAGE_TEXT or len(blocks) > 1500:
                    raise ValueError("PDF page exceeds the extraction workload limit")
                unrotated = page.rect * page.derotation_matrix
                images = page.get_image_info()
                image_fraction = min(1., sum((pymupdf.Rect(i["bbox"]) & unrotated).get_area() for i in images)
                                     / max(unrotated.get_area(), 1.))
            except (RuntimeError, ValueError):
                pages.append({"page": number, "classification": "extraction_failure", "blocks": [],
                              "raw_native": "", "warnings": ["native_extraction_failed"]})
                continue
            mark = bool(images or page.get_contents())
            classification = classify_page(raw, image_fraction, mark)
            blocks = ordered_blocks(blocks, unrotated.width)
            if len(blocks) >= 4:
                try:
                    blocks.extend(native_tables(page))
                except (ValueError, RuntimeError, IndexError):
                    warnings.append("table_layout_unavailable")
            if classification in {"image_only", "mixed", "suspicious_native", "insufficient_native"}:
                if not use_ocr or ocr_attempts >= MAX_OCR_PAGES:
                    warnings.append("ocr_not_attempted")
                elif sum(int(img["width"]) * int(img["height"]) for img in images) > MAX_EMBEDDED_IMAGE_PIXELS:
                    warnings.append("ocr_source_image_limit")
                else:
                    ocr_attempts += 1
                    try:
                        recognized, geometry = ocr_page(page, preset, converter, with_layout=True)
                        plain = " ".join(raw.casefold().split())
                        if classification == "mixed":
                            # Keep the native header once when OCR repeats it verbatim.
                            for block in blocks:
                                if block["kind"] == "table_row":
                                    continue
                                line = " ".join(block["text"].split())
                                pattern = rf"(?<!\w){re.escape(line)}(?!\w)"
                                recognized = re.sub(pattern, "", recognized, count=1, flags=re.IGNORECASE)
                            recognized = " ".join(recognized.split())
                        if recognized and " ".join(recognized.casefold().split()) != plain:
                            if classification == "suspicious_native":
                                blocks = []
                            blocks.append({"text": recognized[:MAX_PAGE_TEXT], "bbox": None, "kind": "ocr_page",
                                           "method": "indra_ocr", "geometry": geometry})
                        if classification in {"image_only", "mixed"}:
                            warnings.append("scan_layout_unverified")
                    except (ValueError, OSError, RuntimeError, ImportError):
                        warnings.append("ocr_unavailable_or_empty")
            pages.append({"page": number, "classification": classification, "blocks": blocks,
                          "page_height": unrotated.height,
                          "raw_native": raw, "warnings": warnings})
    mark_headers(pages)
    return pages


def mark_headers(pages):
    positions = []
    for page in pages:
        height = page.get("page_height", 0)
        edge = [block for block in page["blocks"] if block["bbox"] and len(block["text"]) <= 120
                and block["kind"] in {"paragraph", "heading"}
                and (block["bbox"][1] <= height * .10 or block["bbox"][3] >= height * .90)]
        positions.extend(edge)
    repetitions = Counter(" ".join(block["text"].split()).casefold() for block in positions)
    for block in positions:
        if repetitions[" ".join(block["text"].split()).casefold()] >= 3:
            block["kind"] = "repeated_margin_candidate"


@lru_cache(maxsize=1)
def chunk_tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(__file__).resolve().parents[2] / "models/v2/tokenizer.json"))


def bounded_segments(text, tokenizer):
    """Split oversized blocks at safe character offsets and recheck actual token lengths."""
    remaining = text.strip()
    while remaining:
        window = remaining[:4096]
        encoding = tokenizer.encode(window, add_special_tokens=False)
        if len(encoding.ids) <= MAX_TOKENS and len(window) == len(remaining):
            yield remaining
            return
        stop = encoding.offsets[MAX_TOKENS - 1][1] if len(encoding.ids) > MAX_TOKENS else len(window)
        if stop <= 0:
            raise ValueError("Tokenizer returned an invalid split position")
        boundary = max(remaining.rfind(" ", 0, stop), remaining.rfind("\n", 0, stop))
        if boundary >= stop // 2 and boundary > 0:
            stop = boundary
        while stop and len(tokenizer.encode(remaining[:stop], add_special_tokens=False).ids) > MAX_TOKENS:
            stop //= 2
        if not stop:
            raise ValueError("Cannot create a token-bounded chunk")
        yield remaining[:stop].rstrip()
        remaining = remaining[stop:].lstrip()


def layout_chunks(pages, document_id, filename, *, structured=True):
    rows = []
    tokenizer = chunk_tokenizer() if structured else None
    for page in pages:
        number = page["page"]
        blocks = page["blocks"]
        if not structured:
            blocks = [{"text": "\n".join(b["text"] for b in blocks), "bbox": None,
                       "method": "indra_ocr" if any(b["method"] == "indra_ocr" for b in blocks) else "pdf_text",
                       "kind": "page"}]
        index = 0
        for block in blocks:
            pieces = bounded_segments(block["text"], tokenizer) if tokenizer else chunk_words(block["text"])
            for piece_index, piece in enumerate(pieces):
                if len(rows) >= MAX_CHUNKS:
                    raise ValueError("Document produced too many chunks")
                rows.append({"document_id": document_id, "filename": safe_filename(filename), "page": number,
                             "chunk_index": index, "chunk_id": f"{document_id}:p{number}:c{index}", "text": piece,
                             "extraction_method": block["method"], "extraction_policy": EXTRACTION_POLICY,
                             "chunk_policy": CHUNK_POLICY if structured else "words-200-40",
                             "layout_kind": block["kind"], "bbox": block["bbox"],
                             "page_classification": page["classification"], "page_warnings": page["warnings"],
                             **({"ocr_layout": block["geometry"]} if piece_index == 0 and "geometry" in block else {})})
                index += 1
    return rows


def intelligent_pdf(data, filename, *, converter=None, preset="none"):
    document_id = sha256(data).hexdigest()
    pages = extract_layout(data, filename, converter=converter, preset=preset)
    with runtime_metrics.operation("chunking"):
        rows = layout_chunks(pages, document_id, filename)
    if not rows:
        raise ValueError("No readable text found in the image or scanned PDF")
    return document_id, rows, len({row["page"] for row in rows}), {
        "extraction_policy": EXTRACTION_POLICY, "chunk_policy": CHUNK_POLICY, "ocr_preprocessing": preset,
        "pages": [{"page": page["page"], "classification": page["classification"],
                   "methods": sorted({b["method"] for b in page["blocks"]}), "warnings": page["warnings"]}
                  for page in pages],
    }
