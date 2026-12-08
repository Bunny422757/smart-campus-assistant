"""Convert approved campus artifacts to page- and section-scoped chunks."""
from __future__ import annotations

from io import BytesIO
import json
import re

from pypdf import PdfReader

from backend.acquisition.site import official_url

HEADING = re.compile(r"^(?:(?:\d{1,2}(?:\.\d{1,2})*\.?)[.)]?\s+[A-Z].{4,110}|"
                     r"(?:Academic Regulations|Detailed Syllabus|Course Structure)\b.{0,100})$")
TERM = re.compile(r"\b([IV]+)\s+Year\s+([IV]+)\s+Semester\b", re.I)
PROGRAMME_TERM = re.compile(r"^([IV]+)\s+B\.?\s*Tech\s*\([^)]{1,35}\)\s*[-–]\s*([IV]+)\s+Semester\b", re.I)
YEAR = re.compile(r"^Academic year (\d{4}-\d{2})\b")


def approved_blocks(payload, record):
    source = official_url(record["source_url"])
    if record["format"] == "json":
        document = json.loads(payload)
        if document.get("source_url") != source:
            raise ValueError("HTML citation URL does not match the approved source")
        for block in document["blocks"]:
            text = block["text"]
            year = YEAR.match(text)
            yield 0, block["section"], text, block.get("academic_year") or (year[1] if year else ""), 0, record["category"]
        return
    from backend.metadata_contract import parse_roman_numeral

    reader = PdfReader(BytesIO(payload), strict=True)
    section = record["title"]
    category = record["category"]
    term_number = 0
    for page, item in enumerate(reader.pages, 1):
        lines = [" ".join(line.split()) for line in (item.extract_text() or "").splitlines() if line.strip()]
        programme = next((m for line in lines if (m := PROGRAMME_TERM.match(line))), None)
        if programme and "syllabus" in record["categories"]:
            category = "syllabus"
            term_number = 2 * (parse_roman_numeral(programme[1]) - 1) + parse_roman_numeral(programme[2])
            section = programme[0]
        group = []
        for line in [*lines, None]:
            marker = line is not None and HEADING.fullmatch(line)
            if marker or line is None or sum(len(x) for x in group) > 1400:
                if group:
                    yield page, section, "\n".join(group), record.get("academic_year") or "", term_number, category
                group = []
                if marker:
                    section = line
                    if "regulations" in record["categories"] and re.match(r"^Academic Regulations", line, re.I):
                        category = "regulations"
                        term_number = 0
                    elif "syllabus" in record["categories"] and re.match(r"^(?:Detailed Syllabus|Course Structure)", line, re.I):
                        category = "syllabus"
            if line:
                group.append(line)
                term = TERM.search(line)
                if term and category == "syllabus":
                    term_number = 2 * (parse_roman_numeral(term[1]) - 1) + parse_roman_numeral(term[2])
