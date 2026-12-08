"""Validate download formats and keep only auditable source metadata."""
from __future__ import annotations

from datetime import date
from io import BytesIO
import re

from pypdf import PdfReader
from pypdf.generic import DictionaryObject, IndirectObject, ArrayObject

from backend.acquisition.classify import classify
from backend.acquisition.html import Page

FORBIDDEN = {"/JS", "/JavaScript", "/Launch", "/EmbeddedFiles", "/EF", "/RichMedia",
             "/SubmitForm", "/ImportData", "/GoToR", "/Rendition", "/XFA"}


def inspect_pdf(payload):
    if not payload.startswith(b"%PDF-") or b"%%EOF" not in payload[-4096:]:
        raise ValueError("Invalid PDF signature or end marker")
    reader = PdfReader(BytesIO(payload), strict=True)
    if reader.is_encrypted or not 1 <= len(reader.pages) <= 400:
        raise ValueError("Encrypted PDF or unsupported page count")
    stack = [reader.trailer["/Root"]]
    seen = set()
    nodes = 0
    while stack:
        item = stack.pop()
        if isinstance(item, IndirectObject):
            key = (item.idnum, item.generation)
            if key in seen:
                continue
            seen.add(key)
            item = item.get_object()
        if isinstance(item, DictionaryObject):
            if FORBIDDEN.intersection(item) or any(str(item.get(key)) in FORBIDDEN for key in ("/S", "/Subtype")):
                raise ValueError("PDF contains unsupported active or embedded content")
            if "/URI" in item and not re.match(r"^(?:https?://|mailto:)", str(item["/URI"]), re.I):
                raise ValueError("PDF contains an unsupported link scheme")
            stack.extend(item.values())
        elif isinstance(item, ArrayObject):
            stack.extend(item)
        nodes += 1
        if nodes > 200_000:
            raise ValueError("PDF object count exceeds limit")
    count = len(reader.pages)
    sample = sorted({*range(min(12, count)), count // 2, count - 1})
    content = "\n".join((reader.pages[i].extract_text() or "")[:18000] for i in sample)
    if len(content.strip()) < 120:
        raise ValueError("Insufficient machine-readable PDF content")
    metatitle = str((reader.metadata or {}).get("/Title") or "").strip()[:200]
    title = metatitle if len(metatitle) >= 8 and not re.search(r"untitled|microsoft word|powerpoint", metatitle, re.I) else None
    return content, count, title


def publication_date(value):
    value = (value or "")[:10]
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def validate_pdf(response, candidate):
    if response.headers.get("content-type", "").split(";")[0].lower() not in {"application/pdf", "application/octet-stream"}:
        raise ValueError("Response Content-Type is not PDF")
    content, count, title = inspect_pdf(response.body)
    metadata = classify(content, candidate["title"] + " " + (title or ""), response.url, candidate["category"])
    warnings = []
    if metadata["branch"] == "CSE" and metadata["category"] == "syllabus":
        reader = PdfReader(BytesIO(response.body), strict=True)
        for page in reader.pages[min(12, count):min(40, count)]:
            if re.search(r"computer science and business system\s+GR\d{2}\s+course structure",
                         " ".join((page.extract_text() or "").split()), re.I):
                warnings.append("CSE cover conflicts with a Computer Science and Business System course-structure heading")
                break
    return {**metadata, "title": title or candidate["title"], "publication_date": None, "pages": count,
            "review_warnings": warnings}, response.body


def validate_html(response, candidate, blocks=None):
    if response.headers.get("content-type", "").split(";")[0].lower() not in {"text/html", "application/xhtml+xml"}:
        raise ValueError("Response Content-Type is not HTML")
    page = Page(response.text)
    if re.search(r"\b(?:noindex|noarchive)\b", page.meta.get("robots", ""), re.I):
        raise ValueError("HTML page declines archive or indexing")
    content = blocks if blocks is not None else page.content()
    title = candidate["title"] if blocks is not None else page.title or candidate["title"]
    metadata = classify(" ".join(b["section"] + " " + b["text"] for b in content),
                        title, response.url, candidate["category"])
    return {**metadata, "title": title,
            "publication_date": publication_date(page.meta.get("article:published_time") or page.meta.get("datepublished")),
            "pages": 0}, content
