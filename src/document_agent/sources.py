"""Private original files and bounded previews of published generations."""
import hashlib
import io
import json
import math
import os
import re
import unicodedata
from pathlib import Path
from threading import Lock

from .pdf_ingest import MAX_PDF_BYTES, safe_filename

MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp",
        "BMP": "image/bmp", "TIFF": "image/tiff"}
render_lock = Lock()  # PyMuPDF page rendering is serialized within a worker.


class SourceUnavailable(ValueError):
    pass


class LocalSources:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def directory(self, owner, document, generation):
        if not all(isinstance(value, str) and re.fullmatch(f"[a-f0-9]{{{size}}}", value)
                   for value, size in ((owner, 32), (document, 64), (generation, 32))):
            raise SourceUnavailable("Invalid source identity")
        path = self.root / owner / document / generation
        if path.resolve() != path:
            raise SourceUnavailable("Unexpected source location")
        return path

    def retain(self, pending, payload, filename, fingerprint):
        if payload.startswith(b"%PDF-"):
            mime = "application/pdf"
            import pymupdf
            with pymupdf.open(stream=payload, filetype="pdf") as pdf:
                pages = pdf.page_count
        else:
            from PIL import Image
            with Image.open(io.BytesIO(payload)) as image:
                mime = MIME[image.format]
                pages = getattr(image, "n_frames", 1)
        directory = self.directory(pending.owner_id, pending.document_id, pending.generation_id)
        directory.mkdir(parents=True, exist_ok=False)
        metadata = {"filename": safe_filename(filename), "mime_type": mime, "size": len(payload),
                    "fingerprint": fingerprint, "page_count": pages}
        for name, data in (("original", payload), ("metadata.json", json.dumps(metadata).encode("utf-8"))):
            with (directory / name).open("xb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
        if os.name != "nt":
            for path in (directory, *directory.parents):
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if path == self.root.parent:
                    break

    def read(self, owner, document, generation):
        directory = self.directory(owner, document, generation)
        try:
            metadata_path, original = directory / "metadata.json", directory / "original"
            if any(path.resolve() != path or not path.is_file() for path in (metadata_path, original)):
                raise SourceUnavailable("Original missing")
            with metadata_path.open("rb") as file:
                meta = json.loads(file.read(4096))
            with original.open("rb") as file:
                data = file.read(MAX_PDF_BYTES + 1)
            if (not 0 < len(data) <= MAX_PDF_BYTES or len(data) != meta["size"]
                    or hashlib.sha256(data).hexdigest() != meta["fingerprint"]
                    or meta["mime_type"] not in {"application/pdf", *MIME.values()}):
                raise SourceUnavailable("Original failed integrity check")
            return meta, data
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise SourceUnavailable("Original unavailable") from exc


def sources_for(store):
    root = (store.filepath.parent.parent.parent / "sources" if hasattr(store, "filepath")
            else Path(os.getenv("AGENT_SOURCE_DIR", "data/app/sources")))
    return LocalSources(root)


def exact_word_rectangles(page, text):
    import pymupdf
    words = page.get_text("words", sort=True)
    normalize = lambda value: unicodedata.normalize("NFC", value)
    needle = normalize(text).split()
    tokens = [normalize(word[4]) for word in words]
    if not needle:
        return []
    hits = [i for i, token in enumerate(tokens)
            if token == needle[0] and tokens[i:i + len(needle)] == needle]
    if len(hits) != 1:
        return []
    rectangles = [pymupdf.Rect(word[:4]) for word in words[hits[0]:hits[0] + len(needle)]]
    return rectangles if all(rect.is_valid and not rect.is_empty and
                             page.rect.contains(rect * page.rotation_matrix) for rect in rectangles) else []


def render_page(meta, data, page, evidence=None, excerpt_chars=None):
    if not 1 <= page <= meta["page_count"]:
        raise IndexError("Physical page out of range")
    if meta["mime_type"] == "application/pdf":
        import pymupdf
        with render_lock, pymupdf.open(stream=data, filetype="pdf") as document:
            sheet = document[page - 1]
            longest = max(sheet.rect.width, sheet.rect.height)
            if not math.isfinite(longest) or longest <= 0:
                raise ValueError("Invalid page dimensions")
            scale = min(2, 1600 / longest)
            # Remove original annotations from the preview. Only this request's overlay is drawn.
            pix = sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale), annots=False)
            rectangles = exact_word_rectangles(sheet, evidence) if evidence else []
            if rectangles and excerpt_chars is not None:
                prefix = evidence[:excerpt_chars]
                if excerpt_chars < len(evidence) and not evidence[excerpt_chars].isspace():
                    rectangles = []
                else:
                    rectangles = rectangles[:len(prefix.split())]
            from PIL import Image, ImageDraw
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            overlay = ImageDraw.Draw(image, "RGBA")
            for rect in rectangles:
                positions = rect * sheet.rotation_matrix * pymupdf.Matrix(scale, scale)
                overlay.rectangle(tuple(positions), fill=(250, 202, 35, 92))
    else:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data)) as original:
            original.seek(page - 1)
            if original.width * original.height > 20_000_000:
                raise ValueError("Image frame exceeds preview limit")
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((1600, 1600))
        rectangles = []
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue(), bool(rectangles)
