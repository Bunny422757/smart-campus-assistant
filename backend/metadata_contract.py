"""Pure metadata-v2 vocabulary, normalization, and validation contracts.

This module intentionally has no Chroma, LangChain, FastAPI, or runtime imports.
It defines contracts only; ingestion and retrieval adoption are separate phases.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Iterable, Mapping


RECORD_SCHEMA_VERSION = 2
MIN_SEMESTER_NUMBER = 1
MAX_SEMESTER_NUMBER = 8
MIN_UNIT_NUMBER = 1
MAX_UNIT_NUMBER = 8

_ROMAN_TO_INT = MappingProxyType({
    "I": 1, "II": 2, "III": 3, "IV": 4,
    "V": 5, "VI": 6, "VII": 7, "VIII": 8,
})
_INT_TO_ROMAN = MappingProxyType({value: key for key, value in _ROMAN_TO_INT.items()})
_ROMAN_PATTERN = r"VIII|VII|VI|IV|V|III|II|I"
_NUMBER_PATTERN = r"[1-8](?:st|nd|rd|th)?"
_SEMESTER_BEFORE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<number>{_ROMAN_PATTERN}|{_NUMBER_PATTERN})\s+semester\b",
    re.IGNORECASE,
)
_SEMESTER_AFTER = re.compile(
    rf"\bsemester\s*(?:number|no\.?|#)?\s*(?P<number>{_ROMAN_PATTERN}|{_NUMBER_PATTERN})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_DEGREE_CONTEXT = re.compile(
    r"(?<![A-Za-z0-9])(?P<year>IV|III|II|I|[1-4])\s*(?:(?P<program>B\s*\.?\s*Tech)\b|(?P<year_word>Year)\b)",
    re.IGNORECASE,
)
_UNIT_PATTERN = re.compile(
    rf"\b(?:unit|module)\s*[-:]?\s*(?P<number>{_ROMAN_PATTERN}|[1-8])(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ACADEMIC_YEAR_PATTERN = re.compile(r"^(?P<start>\d{4})\s*[-/]\s*(?P<end>\d{2}|\d{4})$")
_COURSE_CODE_PATTERN = re.compile(r"^[A-Z0-9]+(?:[-/][A-Z0-9]+)*$")
_VALID_WEEKDAYS = frozenset({"MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"})
_FORBIDDEN_IDENTITIES = frozenset({"unknown", "unknown subject", "all", "general"})


class MetadataContractError(ValueError):
    """Base error for malformed or ambiguous metadata values."""


class MetadataNormalizationError(MetadataContractError):
    """Raised when an input cannot safely produce a canonical identity."""


class MetadataValidationError(MetadataContractError):
    """Raised when a record violates the v2 metadata contract."""


class AmbiguousAliasError(MetadataNormalizationError):
    """Raised when an explicit alias maps to more than one identity."""


class RetrievalEligibility(str, Enum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    DISABLED = "disabled"


@dataclass(frozen=True)
class DocumentPolicy:
    doc_type: str
    category: str
    retrieval_eligibility: RetrievalEligibility
    scope_preserving_fallback: bool = False


DOCUMENT_POLICIES = MappingProxyType({
    "syllabus": DocumentPolicy("syllabus", "Syllabus", RetrievalEligibility.PRIMARY),
    "regulations": DocumentPolicy("regulations", "Regulations", RetrievalEligibility.PRIMARY),
    "placements": DocumentPolicy("placements", "Placements", RetrievalEligibility.PRIMARY),
    "notices": DocumentPolicy("notices", "Notices", RetrievalEligibility.DISABLED),
    "timetable_header": DocumentPolicy("timetable_header", "Timetable", RetrievalEligibility.PRIMARY),
    "timetable_officials": DocumentPolicy("timetable_officials", "Timetable", RetrievalEligibility.PRIMARY),
    "timetable_day": DocumentPolicy("timetable_day", "Timetable", RetrievalEligibility.PRIMARY),
    "timetable_faculty": DocumentPolicy("timetable_faculty", "Timetable", RetrievalEligibility.PRIMARY),
    "timetable_almanac": DocumentPolicy("timetable_almanac", "Timetable", RetrievalEligibility.PRIMARY),
    "timetable_page_fallback": DocumentPolicy(
        "timetable_page_fallback", "Timetable", RetrievalEligibility.SECONDARY,
        scope_preserving_fallback=True,
    ),
})
CATEGORIES = frozenset(policy.category for policy in DOCUMENT_POLICIES.values())
RETRIEVABLE_CATEGORIES = frozenset(
    policy.category for policy in DOCUMENT_POLICIES.values()
    if policy.retrieval_eligibility is not RetrievalEligibility.DISABLED
)

# Reviewed aliases shared by ingestion and retrieval. These preserve the
# repository's existing vocabulary; they do not introduce fuzzy matching.
SUBJECT_ALIASES = MappingProxyType({
    "dbms": "database management systems", "p&s": "probability and statistics",
    "prob": "probability and statistics", "ps": "probability and statistics",
    "dld": "digital logic design", "dsd": "digital system design",
    "os": "operating systems", "cn": "computer networks", "se": "software engineering",
    "coa": "computer organization and architecture", "oops": "object oriented programming",
    "oop": "object oriented programming", "daa": "design and analysis of algorithms",
    "ds": "data structures", "ml": "machine learning", "ai": "artificial intelligence",
    "fsd": "full stack development", "cd": "compiler design", "cc": "cloud computing",
    "wt": "web technologies", "es": "embedded systems", "sp": "system programming",
    "mp": "microprocessors", "flat": "formal languages and automata theory",
    "toc": "theory of computation", "dwm": "data warehousing and mining",
    "mefa": "managerial economics and financial analysis", "de": "differential equations",
    "la": "linear algebra", "dm": "discrete mathematics", "aca": "advanced computer architecture",
    "stqa": "software testing and quality assurance", "big data": "big data analytics",
    "iot": "internet of things", "nlp": "natural language processing", "ir": "information retrieval",
    "is": "information security", "cns": "cryptography and network security",
    "compiler design": "automata and compiler design",
    "linear algebra": "linear algebra and function approximation",
    "data structures": "data structures", "computer networks": "computer networks",
    "software engineering": "software engineering", "operating systems": "operating systems",
    "machine learning": "machine learning", "artificial intelligence": "artificial intelligence",
    "database management systems": "database management systems",
    "design and analysis of algorithms": "design and analysis of algorithms",
    "cloud computing": "cloud computing", "full stack development": "full stack development",
    "discrete mathematics": "discrete mathematics", "acd": "automata and compiler design",
})
REGULATION_SECTION_ALIASES = MappingProxyType({
    "attendance": "attendance", "credit": "credit", "promotion": "promotion",
    "backlog": "backlog", "examination": "examination", "exam": "examination",
    "detention": "detention", "evaluation": "evaluation", "grading": "evaluation",
    "grade": "evaluation", "marks": "evaluation", "award": "award_of_degree",
    "award of degree": "award_of_degree", "degree": "award_of_degree",
    "academic": "academic", "conduct": "conduct", "discipline": "conduct",
})


COMMON_REQUIRED_FIELDS = frozenset({
    "record_schema_version", "source_path", "doc_type", "category",
})
REQUIRED_FIELDS_BY_DOC_TYPE = MappingProxyType({
    "syllabus": COMMON_REQUIRED_FIELDS | {"chunk_type"},
    "regulations": COMMON_REQUIRED_FIELDS,
    "placements": COMMON_REQUIRED_FIELDS,
    "notices": COMMON_REQUIRED_FIELDS,
    "timetable_header": COMMON_REQUIRED_FIELDS,
    "timetable_officials": COMMON_REQUIRED_FIELDS,
    "timetable_day": COMMON_REQUIRED_FIELDS | {"weekday"},
    "timetable_faculty": COMMON_REQUIRED_FIELDS,
    "timetable_almanac": COMMON_REQUIRED_FIELDS,
    "timetable_page_fallback": COMMON_REQUIRED_FIELDS | {"page_number"},
})

# Python types are kept explicit so bool (a subclass of int) can be rejected.
SCALAR_FIELD_TYPES = MappingProxyType({
    "record_schema_version": int,
    "source_path": str,
    "doc_type": str,
    "category": str,
    "page_number": int,
    "page_count": int,
    "semester_number": int,
    "semester_label": str,
    "semester_heading_original": str,
    "degree_program": str,
    "degree_year_number": int,
    "academic_year_start": int,
    "academic_year_label": str,
    "section_code": str,
    "section_label_original": str,
    "subject_id": str,
    "subject_name": str,
    "subject_name_original": str,
    "course_code": str,
    "course_code_original": str,
    "unit_number": int,
    "unit_label": str,
    "unit_heading_original": str,
    "chunk_type": str,
    "regulation_section_id": str,
    "regulation_section_label": str,
    "regulation_heading_original": str,
    "regulation_version": str,
    "regulation_version_original": str,
    "weekday": str,
    "institute_name": str,
    "department_name": str,
    "effective_date": str,
    "effective_date_original": str,
    "issue_number": int,
})

_SEMESTER_CHUNK_TYPES = frozenset({
    "subject_meta", "unit", "textbooks", "references", "course_outcomes", "full_syllabus",
})
_REGULATION_SECTION_IDS = frozenset({
    "attendance", "credit", "promotion", "backlog", "examination", "detention",
    "evaluation", "award_of_degree", "academic", "conduct",
})
_DEGREE_PROGRAMS = frozenset({"B.Tech"})
_REGULATION_VERSION_PATTERN = re.compile(r"^R\d{2,4}$")
_CANONICAL_ID_FIELDS = frozenset({
    "section_code", "subject_id", "course_code", "regulation_section_id",
})


@dataclass(frozen=True)
class UnparsedValue:
    """Original text retained when it cannot safely become an identity."""

    original_text: str
    reason: str


@dataclass(frozen=True)
class SemesterIdentity:
    semester_number: int
    semester_label: str
    original_text: str
    degree_year_number: int | None = None
    degree_program: str | None = None


@dataclass(frozen=True)
class UnitIdentity:
    unit_number: int
    unit_label: str
    original_text: str


@dataclass(frozen=True)
class AcademicYearIdentity:
    academic_year_start: int
    academic_year_label: str
    original_text: str


def missing_value() -> None:
    """Represent an absent field by omission/None before serialization."""
    return None


def unparsed_value(value: object, reason: str) -> UnparsedValue:
    if not isinstance(value, str) or not value.strip():
        raise MetadataNormalizationError("Unparsed values must retain non-empty original text.")
    if not isinstance(reason, str) or not reason.strip():
        raise MetadataNormalizationError("An unparsed value requires a reason code.")
    return UnparsedValue(value, reason)


def parse_roman_numeral(value: str) -> int:
    if not isinstance(value, str):
        raise MetadataNormalizationError("Roman numeral must be text.")
    numeral = value.strip().upper()
    if numeral not in _ROMAN_TO_INT:
        raise MetadataNormalizationError("Roman numeral is malformed or outside the supported I–VIII range.")
    return _ROMAN_TO_INT[numeral]


def _parse_bounded_number(token: str, *, kind: str) -> int:
    value = token.upper()
    if value in _ROMAN_TO_INT:
        return _ROMAN_TO_INT[value]
    match = re.fullmatch(r"([1-8])(st|nd|rd|th)?", token, re.IGNORECASE)
    if not match:
        raise MetadataNormalizationError(f"{kind} must be in the supported 1–8 range.")
    number = int(match.group(1))
    suffix = match.group(2)
    expected_suffix = "st" if number == 1 else "nd" if number == 2 else "rd" if number == 3 else "th"
    if suffix and suffix.lower() != expected_suffix:
        raise MetadataNormalizationError(f"Invalid ordinal suffix for {kind}.")
    return number


def semester_label(semester_number: int) -> str:
    if isinstance(semester_number, bool) or not isinstance(semester_number, int) or not 1 <= semester_number <= 8:
        raise MetadataNormalizationError("Semester number must be an integer from 1 through 8.")
    return f"{_INT_TO_ROMAN[semester_number]} Semester"


def parse_semester(value: str) -> SemesterIdentity:
    """Parse a semester only when explicit semester context is present."""
    if not isinstance(value, str) or not value.strip():
        raise MetadataNormalizationError("Semester input must be non-empty text.")
    original = value.strip()
    matches = list(_SEMESTER_BEFORE.finditer(original)) + list(_SEMESTER_AFTER.finditer(original))
    if not matches:
        raise MetadataNormalizationError("Semester identity requires explicit semester context.")
    numbers = {_parse_bounded_number(match.group("number"), kind="Semester") for match in matches}
    if len(numbers) != 1:
        raise MetadataNormalizationError("Conflicting semester expressions are ambiguous.")
    degree_matches = list(_DEGREE_CONTEXT.finditer(original))
    degree_years = {_parse_bounded_number(match.group("year"), kind="Degree year") for match in degree_matches}
    if len(degree_years) > 1:
        raise MetadataNormalizationError("Conflicting degree-year expressions are ambiguous.")
    program_values = {"B.Tech" for match in degree_matches if match.group("program")}
    if len(program_values) > 1:
        raise MetadataNormalizationError("Conflicting degree-program expressions are ambiguous.")
    semester_number = next(iter(numbers))
    return SemesterIdentity(
        semester_number=semester_number,
        semester_label=semester_label(semester_number),
        original_text=original,
        degree_year_number=next(iter(degree_years)) if degree_years else None,
        degree_program=next(iter(program_values)) if program_values else None,
    )


def unit_label(unit_number: int) -> str:
    if isinstance(unit_number, bool) or not isinstance(unit_number, int) or not 1 <= unit_number <= 8:
        raise MetadataNormalizationError("Unit number must be an integer from 1 through 8.")
    return f"UNIT {_INT_TO_ROMAN[unit_number]}"


def parse_unit(value: str) -> UnitIdentity:
    if not isinstance(value, str) or not value.strip():
        raise MetadataNormalizationError("Unit input must be non-empty text.")
    original = value.strip()
    matches = list(_UNIT_PATTERN.finditer(original))
    if not matches:
        raise MetadataNormalizationError("Unit identity requires an explicit Unit or Module heading.")
    numbers = {_parse_bounded_number(match.group("number"), kind="Unit") for match in matches}
    if len(numbers) != 1:
        raise MetadataNormalizationError("Conflicting unit expressions are ambiguous.")
    number = next(iter(numbers))
    return UnitIdentity(number, unit_label(number), original)


def normalize_section(value: str) -> str:
    if not isinstance(value, str):
        raise MetadataNormalizationError("Section identity must be text.")
    normalized = " ".join(value.split()).upper()
    if not normalized or normalized.casefold() in _FORBIDDEN_IDENTITIES:
        raise MetadataNormalizationError("Section identity is missing or is a reserved sentinel.")
    if any(ord(char) < 32 for char in normalized):
        raise MetadataNormalizationError("Section identity contains control characters.")
    return normalized


def parse_academic_year(value: str) -> AcademicYearIdentity:
    if not isinstance(value, str) or not value.strip():
        raise MetadataNormalizationError("Academic year must be non-empty text.")
    original = value.strip()
    match = _ACADEMIC_YEAR_PATTERN.fullmatch(original)
    if not match:
        raise MetadataNormalizationError("Academic year must use YYYY-YY or YYYY-YYYY form.")
    start = int(match.group("start"))
    end_text = match.group("end")
    end = int(end_text) if len(end_text) == 4 else (start // 100) * 100 + int(end_text)
    if len(end_text) == 2 and end + 100 == start + 1:
        end += 100
    if end != start + 1:
        raise MetadataNormalizationError("Academic year range must contain consecutive years.")
    return AcademicYearIdentity(start, f"{start}-{end % 100:02d}", original)


def normalize_course_code(value: str) -> str:
    if not isinstance(value, str):
        raise MetadataNormalizationError("Course code must be text.")
    normalized = value.strip().upper()
    if not normalized or not _COURSE_CODE_PATTERN.fullmatch(normalized):
        raise MetadataNormalizationError("Course code is empty or has ambiguous formatting.")
    return normalized


def normalize_source_path(value: str) -> str:
    """Return a source-root-relative POSIX path; reject ambiguous/unsafe paths."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise MetadataNormalizationError("Source path must be non-empty text.")
    raw = value.strip()
    if not raw or raw != value:
        raise MetadataNormalizationError("Source path must not contain surrounding whitespace.")
    if raw.startswith(("/", "\\")) or PureWindowsPath(raw).drive or PureWindowsPath(raw).root:
        raise MetadataNormalizationError("Absolute, drive-qualified, and UNC source paths are forbidden.")
    has_forward, has_back = "/" in raw, "\\" in raw
    if has_forward and has_back:
        raise MetadataNormalizationError("Mixed source path separators are ambiguous.")
    normalized = raw.replace("\\", "/")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise MetadataNormalizationError("Source path contains an empty or traversal component.")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or pure.as_posix() != normalized or re.match(r"^[A-Za-z]:", normalized):
        raise MetadataNormalizationError("Source path is not a normalized relative POSIX path.")
    return normalized


def normalize_alias_key(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MetadataNormalizationError("Alias must be non-empty text.")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


class ExplicitAliasRegistry:
    """Exact reviewed aliases; no fuzzy matching is performed."""

    def __init__(self, aliases: Mapping[str, str | Iterable[str]] | None = None):
        collected: dict[str, set[str]] = {}
        for alias, identities in (aliases or {}).items():
            key = normalize_alias_key(alias)
            values = [identities] if isinstance(identities, str) else list(identities)
            if not values or any(not isinstance(item, str) or not item.strip() for item in values):
                raise MetadataNormalizationError("Aliases must map to one or more non-empty identities.")
            collected.setdefault(key, set()).update(item.strip() for item in values)
        self._aliases = MappingProxyType({key: frozenset(values) for key, values in collected.items()})

    def resolve(self, alias: str) -> str | None:
        values = self._aliases.get(normalize_alias_key(alias), frozenset())
        if len(values) > 1:
            raise AmbiguousAliasError("The reviewed alias maps to multiple identities.")
        return next(iter(values)) if values else None


class SubjectRegistry(ExplicitAliasRegistry):
    """Reviewed course/subject aliases keyed to stable subject identities."""


class RegulationSectionRegistry(ExplicitAliasRegistry):
    """Reviewed regulation-heading aliases keyed to stable section IDs."""


SUBJECT_REGISTRY = SubjectRegistry(SUBJECT_ALIASES)
REGULATION_SECTION_REGISTRY = RegulationSectionRegistry(REGULATION_SECTION_ALIASES)


def timetable_fallback_preserves_scope(
    primary_scope: Mapping[str, object], fallback_scope: Mapping[str, object],
) -> bool:
    """A secondary page-fallback may run only if every explicit scope is retained."""
    allowed_scope_fields = {
        "semester_number", "section_code", "academic_year_start",
        "degree_year_number", "degree_program",
    }
    if not isinstance(primary_scope, Mapping) or not isinstance(fallback_scope, Mapping):
        return False
    if any(key not in allowed_scope_fields for key in (*primary_scope.keys(), *fallback_scope.keys())):
        return False
    return all(key in fallback_scope and fallback_scope[key] == value for key, value in primary_scope.items())


def validate_record_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    """Validate one v2 record and return a shallow plain-dict copy."""
    if not isinstance(metadata, Mapping):
        raise MetadataValidationError("Record metadata must be a mapping.")
    row = dict(metadata)
    doc_type = row.get("doc_type")
    if not isinstance(doc_type, str) or doc_type not in DOCUMENT_POLICIES:
        raise MetadataValidationError("Unknown document type.")
    required = REQUIRED_FIELDS_BY_DOC_TYPE[doc_type]
    if required - row.keys():
        raise MetadataValidationError("Required metadata fields are missing.")
    if row.keys() - SCALAR_FIELD_TYPES.keys():
        raise MetadataValidationError("Metadata contains fields outside the v2 scalar schema.")
    for key, value in row.items():
        expected_type = SCALAR_FIELD_TYPES[key]
        if isinstance(value, bool) or not isinstance(value, expected_type):
            raise MetadataValidationError(f"Metadata field {key!r} has an invalid scalar type.")
        if isinstance(value, str) and not value.strip():
            raise MetadataValidationError(f"Metadata field {key!r} cannot be blank.")
    if row["record_schema_version"] != RECORD_SCHEMA_VERSION:
        raise MetadataValidationError("Unsupported record schema version.")
    policy = DOCUMENT_POLICIES[doc_type]
    if row.get("category") != policy.category:
        raise MetadataValidationError("Category does not match the document-type registry.")
    if normalize_source_path(row["source_path"]) != row["source_path"]:
        raise MetadataValidationError("Source path is not canonical POSIX-relative text.")

    for field in _CANONICAL_ID_FIELDS:
        if field in row and row[field].strip().casefold() in _FORBIDDEN_IDENTITIES:
            raise MetadataValidationError(f"Metadata field {field!r} uses a reserved sentinel as identity.")
    if "page_number" in row and row["page_number"] < 1:
        raise MetadataValidationError("page_number must be a positive one-based integer.")
    if "page_count" in row and row["page_count"] < 1:
        raise MetadataValidationError("page_count must be a positive integer.")
    if "issue_number" in row and row["issue_number"] < 1:
        raise MetadataValidationError("issue_number must be positive.")
    if "semester_number" in row:
        number = row["semester_number"]
        if not 1 <= number <= 8:
            raise MetadataValidationError("semester_number must be from 1 through 8.")
        if "semester_label" in row and row["semester_label"] != semester_label(number):
            raise MetadataValidationError("semester_label must be derived from semester_number.")
    elif "semester_label" in row:
        raise MetadataValidationError("semester_label requires semester_number.")
    if "degree_year_number" in row and not 1 <= row["degree_year_number"] <= 4:
        raise MetadataValidationError("degree_year_number must be from 1 through 4.")
    if "degree_program" in row and row["degree_program"] not in _DEGREE_PROGRAMS:
        raise MetadataValidationError("degree_program is not in the reviewed program registry.")
    if "academic_year_start" in row:
        start = row["academic_year_start"]
        if not 1000 <= start <= 9998:
            raise MetadataValidationError("academic_year_start is outside the supported four-digit range.")
        expected_label = f"{start}-{(start + 1) % 100:02d}"
        if row.get("academic_year_label") != expected_label:
            raise MetadataValidationError("academic_year_label must be the consecutive range derived from its start.")
    elif "academic_year_label" in row:
        raise MetadataValidationError("academic_year_label requires academic_year_start.")
    if "section_code" in row:
        try:
            if normalize_section(row["section_code"]) != row["section_code"]:
                raise MetadataValidationError("section_code is not canonical.")
        except MetadataNormalizationError as exc:
            raise MetadataValidationError("section_code is invalid.") from exc
    if "course_code" in row:
        try:
            if normalize_course_code(row["course_code"]) != row["course_code"]:
                raise MetadataValidationError("course_code is not canonical.")
        except MetadataNormalizationError as exc:
            raise MetadataValidationError("course_code is invalid.") from exc
    if "unit_number" in row:
        number = row["unit_number"]
        if not 1 <= number <= 8 or row.get("unit_label") != unit_label(number):
            raise MetadataValidationError("unit_number and unit_label are invalid or inconsistent.")
    elif "unit_label" in row:
        raise MetadataValidationError("unit_label requires unit_number.")
    if doc_type == "syllabus":
        chunk_type = row["chunk_type"]
        if chunk_type not in _SEMESTER_CHUNK_TYPES:
            raise MetadataValidationError("Unsupported syllabus chunk_type.")
        if chunk_type == "unit" and "unit_number" not in row:
            raise MetadataValidationError("Unit chunks require unit_number and unit_label.")
    if doc_type == "timetable_day" and (
        row["weekday"] not in _VALID_WEEKDAYS or row["weekday"] != row["weekday"].upper()
    ):
        raise MetadataValidationError("Timetable day records require a canonical weekday.")
    if "regulation_section_id" in row and row["regulation_section_id"] not in _REGULATION_SECTION_IDS:
        raise MetadataValidationError("Unknown regulation section identity.")
    if "regulation_version" in row and (
        not _REGULATION_VERSION_PATTERN.fullmatch(row["regulation_version"])
        or row["regulation_version"] != row["regulation_version"].upper()
    ):
        raise MetadataValidationError("Regulation version has invalid format.")
    if "effective_date" in row:
        try:
            parsed_date = date.fromisoformat(row["effective_date"])
        except ValueError as exc:
            raise MetadataValidationError("effective_date must use ISO YYYY-MM-DD format.") from exc
        if parsed_date.isoformat() != row["effective_date"]:
            raise MetadataValidationError("effective_date must be canonical ISO format.")
    return row

