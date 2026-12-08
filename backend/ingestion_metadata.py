"""Extraction boundary: translate parser evidence to validated v2 metadata.

Parser inputs retain historical field names internally. They are never persisted.
No subject identities or regulation aliases are inferred from fuzzy text.
"""
import re

from backend.metadata_contract import (
    DOCUMENT_POLICIES, REGULATION_SECTION_REGISTRY, MetadataNormalizationError, normalize_course_code,
    normalize_section, normalize_source_path, parse_academic_year,
    parse_semester, parse_unit, validate_record_metadata,
)


def extraction_metadata(raw):
    raw = dict(raw)
    # Header evidence historically used a different namespace.
    evidence = {key.removeprefix("meta_"): value for key, value in raw.items()}
    kind = raw["doc_type"]
    if kind == "timetable_metadata":
        kind = {"header": "timetable_header", "officials": "timetable_officials"}[raw["metadata_section"]]
    if kind == "timetable_full_backup":
        kind = "timetable_page_fallback"
    if kind == "timetable":
        raise ValueError("Unstructured timetable records require an explicit extraction subtype.")
    row = {
        "record_schema_version": 2,
        "source_path": normalize_source_path(raw["source"]),
        "doc_type": kind,
        "category": DOCUMENT_POLICIES[kind].category,
    }
    for old, new in (("page", "page_number"), ("total_pages", "page_count"),
                     ("institute", "institute_name"), ("department", "department_name")):
        if evidence.get(old) is not None:
            row[new] = evidence[old]
    heading = evidence.get("semester_info") or evidence.get("semester")
    if heading and heading not in {"Unknown", "All", "General"}:
        row["semester_heading_original"] = heading
        try:
            identity = parse_semester(heading)
        except MetadataNormalizationError:
            pass
        else:
            row.update(semester_number=identity.semester_number, semester_label=identity.semester_label)
            if identity.degree_year_number:
                row["degree_year_number"] = identity.degree_year_number
            if identity.degree_program:
                row["degree_program"] = identity.degree_program
        years = set(re.findall(r"\b\d{4}[-/](?:\d{4}|\d{2})\b", heading))
        if len(years) == 1:
            try:
                year = parse_academic_year(next(iter(years)))
            except MetadataNormalizationError:
                pass
            else:
                row.update(academic_year_start=year.academic_year_start,
                           academic_year_label=year.academic_year_label)
    if kind.startswith("timetable_"):
        if evidence.get("section"):
            row["section_label_original"] = evidence["section"]
            try:
                row["section_code"] = normalize_section(evidence["section"])
            except MetadataNormalizationError:
                pass
        if kind == "timetable_day":
            row["weekday"] = evidence["day"].strip().upper()
        if evidence.get("effective_date"):
            row["effective_date_original"] = evidence["effective_date"]
        issue = str(evidence.get("issue_number", ""))
        if issue.isdecimal() and int(issue) > 0:
            row["issue_number"] = int(issue)
    if kind == "syllabus":
        subject = evidence.get("subject")
        if subject and subject.casefold() not in {"unknown", "unknown subject", "general", "all"}:
            row["subject_name_original"] = subject
            row["subject_name"] = " ".join(subject.split())
        code = evidence.get("course_code")
        if code and code.casefold() not in {"unknown", "all", "general"}:
            row["course_code_original"] = code
            try:
                row["course_code"] = normalize_course_code(code)
            except MetadataNormalizationError:
                pass
        row["chunk_type"] = evidence.get("chunk_type", "full_syllabus")
        unit = evidence.get("unit")
        if unit and unit not in {"General", "Unknown", "All"}:
            row["unit_heading_original"] = unit
            try:
                identity = parse_unit(unit)
            except MetadataNormalizationError:
                # Preserve text without asserting that this is a parsed unit.
                row["chunk_type"] = "full_syllabus"
            else:
                row.update(unit_number=identity.unit_number, unit_label=identity.unit_label, chunk_type="unit")
    if kind == "regulations":
        section = evidence.get("section")
        if section and section.casefold() != "general":
            row["regulation_heading_original"] = section
            try:
                section_id = REGULATION_SECTION_REGISTRY.resolve(section)
            except MetadataNormalizationError:
                section_id = None
            if section_id is not None:
                row["regulation_section_id"] = section_id
                row["regulation_section_label"] = section_id.replace("_", " ").title()
        version = evidence.get("regulation_version")
        if version:
            row["regulation_version_original"] = version
            if re.fullmatch(r"R\d{2,4}", version, re.I):
                row["regulation_version"] = version.upper()
    return validate_record_metadata(row)


def make_document(*, page_content, metadata):
    from langchain_core.documents import Document
    return Document(page_content=page_content, metadata=extraction_metadata(metadata))
