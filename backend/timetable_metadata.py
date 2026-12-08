"""Canonical timetable metadata parsing shared by ingestion and retrieval."""
from __future__ import annotations

import re

_SEMESTER_SUFFIX = re.compile(
    r"\b((?:I{1,3}|IV|V|VI|VII|VIII|[1-8](?:st|nd|rd|th)?)\s+semester)\s*$",
    re.IGNORECASE,
)
_SEMESTER_TOKEN = re.compile(
    r"\b((?:I{1,3}|IV|V|VI|VII|VIII|[1-8](?:st|nd|rd|th)?)\s+semester)\b",
    re.IGNORECASE,
)
_ROMAN = frozenset({"I", "II", "III", "IV", "V", "VI", "VII", "VIII"})


def canonicalize_semester(value: str) -> str:
    """Return the canonical stored token, removing leading degree/year labels."""
    if not isinstance(value, str):
        return value
    value = value.strip()
    match = _SEMESTER_SUFFIX.search(value)
    if not match:
        return value
    number, label = match.group(1).rsplit(None, 1)
    number = number.upper() if number.upper() in _ROMAN else number.lower()
    return f"{number} {label.title()}"


def parse_timetable_header(line: str) -> dict[str, str]:
    """Extract canonical semester and section from a timetable heading."""
    parsed: dict[str, str] = {}
    match = _SEMESTER_TOKEN.search(line)
    if match:
        parsed["semester"] = canonicalize_semester(match.group(1))
    section = re.search(r"-\s*(\w)\s*section\b", line, re.IGNORECASE)
    if section:
        parsed["section"] = section.group(1).upper()
    return parsed
