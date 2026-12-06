"""Document loader for .txt, .md, and text-based .pdf files using pypdf."""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from pypdf import PdfReader

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


class UnreadableDocumentError(ValueError):
    """Raised when a document cannot be parsed or contains no extractable text."""


def load_document(
    file_path: Union[str, Path],
    upload_date: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load a .txt, .md, or .pdf file into page records with filename and page number."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnreadableDocumentError(
            f"Unsupported file type '{ext}' for '{path.name}'. Supported: .txt, .md, .pdf."
        )

    effective_upload_date = (
        upload_date
        or datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    )

    pages: List[Dict[str, Any]] = []
    if ext in (".txt", ".md"):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1")
        if not text.strip():
            raise UnreadableDocumentError(
                f"Document '{path.name}' is empty and contains no readable text."
            )
        pages.append(
            {
                "filename": path.name,
                "page": 1,
                "text": text,
                "upload_date": effective_upload_date,
            }
        )
        return pages

    # PDF extraction via pypdf
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise UnreadableDocumentError(
            f"Failed to read PDF '{path.name}': {exc}. "
            "If this is a scanned or encrypted PDF, note that TrustChain has no OCR support."
        ) from exc

    extracted_chars = 0
    for idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("Failed extracting page %d of %s: %s", idx, path.name, exc)
            page_text = ""
        cleaned = page_text.strip()
        if cleaned:
            extracted_chars += len(cleaned)
            pages.append(
                {
                    "filename": path.name,
                    "page": idx,
                    "text": cleaned,
                    "upload_date": effective_upload_date,
                }
            )

    if extracted_chars == 0 or not pages:
        raise UnreadableDocumentError(
            f"Could not extract any text from PDF '{path.name}'. "
            "Scanned/image-only PDFs have no OCR support in TrustChain; "
            "please upload a text-based PDF, .txt, or .md document."
        )

    return pages


def save_uploaded_file(
    filename: str,
    content_bytes: bytes,
    uploads_dir: Union[str, Path] = DEFAULT_UPLOADS_DIR,
) -> Path:
    """Persist uploaded raw bytes safely inside data/uploads/."""
    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = target_dir / safe_name
    dest.write_bytes(content_bytes)
    return dest


def clear_knowledge_base(
    uploads_dir: Union[str, Path] = DEFAULT_UPLOADS_DIR,
) -> int:
    """Delete all stored files in data/uploads/ and return count removed."""
    target_dir = Path(uploads_dir)
    if not target_dir.exists():
        return 0
    removed = 0
    for item in target_dir.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()
            removed += 1
    return removed
