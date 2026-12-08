"""Adapter from shared SCA retrieval to offline evaluation records."""
from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

from backend.rag_evaluation import EvaluationError, RetrievedItem, UnsupportedRetrievalCase
from backend.metadata_versions import require_metadata_schema, validate_metadata_source
from backend.metadata_contract import (
    MetadataNormalizationError, normalize_section, parse_academic_year,
    parse_semester, validate_record_metadata,
)
import re


def normalize_source_id(value: str) -> str:
    """Map ingestion paths to the dataset's exact ``data/...`` convention."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Retrieved source metadata is empty or invalid.")
    value = value.strip().replace("\\", "/")
    win = PureWindowsPath(value)
    parts = value.split("/")
    if win.is_absolute() or win.drive or value.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Retrieved source metadata is not a normalized relative path.")
    normalized = PurePosixPath(value).as_posix()
    return normalized if normalized.startswith("data/") else f"data/{normalized}"


class RetrievalEvaluationAdapter:
    """Calls the exact production retrieval component without constructing chat/LLM."""
    SUPPORTED = frozenset({"Timetable", "Syllabus", "Regulations", "Placements", "Examinations"})

    def __init__(self, shared_retrieval, *, metadata_schema_version: int | None = None):
        self.shared_retrieval = shared_retrieval
        inferred = getattr(shared_retrieval, "metadata_schema_version", 1)
        self.metadata_schema_version = require_metadata_schema(
            inferred if metadata_schema_version is None else metadata_schema_version
        )
        if self.metadata_schema_version != inferred:
            raise ValueError("Evaluation adapter and shared retrieval metadata schemas must match.")

    def __call__(self, question: str, category: str):
        if category not in self.SUPPORTED:
            raise UnsupportedRetrievalCase("The requested category is not supported by current single-category retrieval.")
        kwargs = {}
        if self.metadata_schema_version == 2:
            kwargs = self._canonical_query_scope(question, category)
        result = self.shared_retrieval.retrieve(question, category, **kwargs)
        items = []
        for rank, doc in enumerate(result.documents, 1):
            metadata = getattr(doc, "metadata", {}) or {}
            if self.metadata_schema_version == 2:
                try:
                    validate_record_metadata(metadata)
                except ValueError as exc:
                    raise EvaluationError("Retrieved metadata is incompatible with schema v2.") from exc
                source = metadata.get("source_path")
            else:
                try:
                    validate_metadata_source(metadata, 1)
                except ValueError as exc:
                    raise EvaluationError("Retrieved metadata is incompatible with schema v1.") from exc
                source = metadata.get("source")
            if not source:
                raise EvaluationError("Retrieved document is missing source metadata.")
            try:
                source_id = normalize_source_id(source)
            except ValueError as exc:
                raise EvaluationError("Retrieved source metadata cannot be normalized safely.") from exc
            page = metadata.get("page_number") if self.metadata_schema_version == 2 else metadata.get("page")
            if isinstance(page, bool) or not isinstance(page, (int, str)):
                page = None
            doc_type = metadata.get("doc_type")
            if not isinstance(doc_type, str) or not doc_type.strip():
                doc_type = None
            # The current LangChain Chroma search returns Documents only. It
            # does not expose Chroma IDs or distances, so neither is fabricated.
            items.append(RetrievedItem(source_id, None, doc_type, page, rank))
        return tuple(items)

    @staticmethod
    def _canonical_query_scope(question: str, category: str) -> dict:
        """Extract only explicit, unambiguous scope for schema-v2 filters.

        The evaluator never derives scope from expected judgments. Missing
        scope remains omitted; conflicting expressions fail instead of widening.
        """
        if category not in {"Timetable", "Examinations", "Syllabus"}:
            return {}
        kwargs = {}
        semester_expressions = re.findall(
            r"\b(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?)\s+semester\b|"
            r"\bsemester\s*(?:number|no\.?|#)?\s*(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?)\b",
            question, re.I,
        )
        if semester_expressions:
            try:
                identities = {parse_semester(value).semester_number for value in semester_expressions}
            except MetadataNormalizationError as exc:
                raise EvaluationError("Query contains an invalid semester scope.") from exc
            if len(identities) != 1:
                raise EvaluationError("Query contains conflicting semester scopes.")
            kwargs["semester"] = next(iter(identities))
            # Degree year is separate from semester identity and only retained
            # when a reviewed explicit degree marker is present.
            degree_patterns = re.findall(r"\b(?:I{1,3}|IV|[1-4](?:st|nd|rd|th)?)\s*(?:B\s*\.?\s*Tech|Year)\b", question, re.I)
            degree_years = set()
            for expression in degree_patterns:
                try:
                    degree_years.add(parse_semester(expression + " " + semester_expressions[0]).degree_year_number)
                except MetadataNormalizationError:
                    continue
            degree_years.discard(None)
            if len(degree_years) > 1:
                raise EvaluationError("Query contains conflicting degree-year scopes.")
            if degree_years:
                kwargs["degree_year"] = next(iter(degree_years))
        year_matches = re.findall(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", question)
        if year_matches:
            try:
                years = {parse_academic_year(value).academic_year_label for value in year_matches}
            except MetadataNormalizationError as exc:
                raise EvaluationError("Query contains an invalid academic-year scope.") from exc
            if len(years) > 1:
                raise EvaluationError("Query contains conflicting academic-year scopes.")
            kwargs["academic_year"] = next(iter(years))
        section_matches = re.findall(
            r"\bsection\s+([A-Za-z0-9]+)\b|\b([A-Za-z]{2,}\s+[A-Za-z])\s+section\b",
            question, re.I,
        )
        sections = set()
        for first, second in section_matches:
            raw = first or second
            try:
                sections.add(normalize_section(raw))
            except MetadataNormalizationError as exc:
                raise EvaluationError("Query contains an invalid section scope.") from exc
        if len(sections) > 1:
            raise EvaluationError("Query contains conflicting section scopes.")
        if sections:
            kwargs["section"] = next(iter(sections))
        return kwargs
