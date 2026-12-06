"""Word-window document chunker with date extraction and source#page provenance."""

import re
from typing import Any, Dict, List, Optional


_DATE_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:Date|Effective|Updated|Published)\s*:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def extract_document_date(
    text: str, upload_date: Optional[str] = None
) -> Optional[str]:
    """Extract YYYY-MM-DD from Date:/Effective: header or body text, else upload_date."""
    m_line = _DATE_LINE_RE.search(text or "")
    if m_line:
        return m_line.group(1)
    m_iso = _ISO_DATE_RE.search(text or "")
    if m_iso:
        return m_iso.group(1)
    return upload_date


def chunk_pages(
    pages: List[Dict[str, Any]],
    *,
    reliability: float = 0.7,
    target_words: int = 150,
    overlap_words: int = 25,
) -> List[Dict[str, Any]]:
    """Split loaded page records into overlapping ~120-200 word chunks with provenance."""
    target = max(50, int(target_words))
    overlap = max(0, min(target // 2, int(overlap_words)))
    step = max(1, target - overlap)
    rel_clamped = round(max(0.0, min(1.0, float(reliability))), 4)

    # First detect document-level date across pages in case page 1 has the Date: header
    doc_level_date: Optional[str] = None
    for page in pages:
        cand = extract_document_date(page.get("text", ""), upload_date=None)
        if cand:
            doc_level_date = cand
            break

    chunks: List[Dict[str, Any]] = []
    for page in pages:
        filename = str(page.get("filename", "document.txt"))
        page_num = int(page.get("page", 1))
        text = str(page.get("text", "")).strip()
        upload_date = page.get("upload_date")
        if not text:
            continue

        page_date = (
            extract_document_date(text, upload_date=None)
            or doc_level_date
            or upload_date
        )
        words = text.split()
        source = f"{filename}#p{page_num}"

        if len(words) <= target:
            chunks.append(
                {
                    "chunk_id": f"{source}:c1",
                    "source": source,
                    "filename": filename,
                    "page": page_num,
                    "date": page_date,
                    "reliability": rel_clamped,
                    "text": " ".join(words),
                }
            )
            continue

        chunk_idx = 1
        start = 0
        while start < len(words):
            window = words[start : start + target]
            if not window:
                break
            chunk_text = " ".join(window)
            chunk_date = extract_document_date(chunk_text, upload_date=None) or page_date
            chunks.append(
                {
                    "chunk_id": f"{source}:c{chunk_idx}",
                    "source": source,
                    "filename": filename,
                    "page": page_num,
                    "date": chunk_date,
                    "reliability": rel_clamped,
                    "text": chunk_text,
                }
            )
            if start + target >= len(words):
                break
            start += step
            chunk_idx += 1

    return chunks
