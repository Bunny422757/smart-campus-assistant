"""Offline, dependency-injected retrieval evaluation primitives.

This module deliberately does not import the application router, Chroma,
embedding libraries, or an LLM provider.
"""

from __future__ import annotations

import json
import math
import os
import stat
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

EVALUATOR_VERSION = "1.2"
SUPPORTED_DATASET_SCHEMA = 1
VALID_CATEGORIES = frozenset({
    "Timetable", "Syllabus", "Regulations", "Placements",
    "Examinations", "Facilities", "Administration", "All",
})
VALID_ANSWERABILITY = frozenset({"answerable", "unanswerable", "ambiguous"})


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset violates its strict schema."""


class EvaluationError(ValueError):
    """Raised when evaluator input or retrieval output is malformed."""


class UnsupportedRetrievalCase(EvaluationError):
    """A dataset case cannot be evaluated by the configured retrieval path."""


@dataclass(frozen=True)
class RelevanceJudgment:
    identifier: str
    grade: int


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    question: str
    category: str
    expected_sources: tuple[RelevanceJudgment, ...] | None
    expected_chunks: tuple[RelevanceJudgment, ...] | None
    expected_page: int | str | None
    expected_section: str | None
    answerability: str
    expected_answer_facts: tuple[str, ...]
    difficulty: str | None
    query_type: str | None
    provenance: tuple["CaseProvenance", ...] = ()
    unanswerable_reason: str | None = None
    clarification_needed: str | None = None
    judgment_confidence: float | None = None


@dataclass(frozen=True)
class CaseProvenance:
    source_id: str
    page: int | str | None
    evidence_note: str


@dataclass(frozen=True)
class SourceInventoryEntry:
    source_id: str
    path: str
    sha256: str
    document_type: str
    page_count: int | None
    review_status: str


@dataclass(frozen=True)
class EvaluationDataset:
    version: str
    cases: tuple[EvaluationCase, ...]
    source_inventory: tuple[SourceInventoryEntry, ...] = ()


@dataclass(frozen=True)
class RetrievedItem:
    source_id: str
    chunk_id: str | None = None
    doc_type: str | None = None
    page: int | str | None = None
    rank: int | None = None
    score: float | None = None
    score_kind: str | None = None


def _judgments(value: object, field: str) -> tuple[RelevanceJudgment, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise DatasetValidationError(f"{field} must be a list or null.")
    result: list[RelevanceJudgment] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"id", "grade"}:
            raise DatasetValidationError(f"Each {field} item must contain exactly id and grade.")
        identifier, grade = item["id"], item["grade"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier != identifier.strip():
            raise DatasetValidationError(f"{field} identifiers must be non-empty normalized strings.")
        if identifier in seen:
            raise DatasetValidationError(f"{field} contains a duplicate identifier.")
        if isinstance(grade, bool) or not isinstance(grade, int) or grade < 1 or grade > 3:
            raise DatasetValidationError(f"{field} grades must be integers from 1 to 3.")
        result.append(RelevanceJudgment(identifier, grade))
        seen.add(identifier)
    return tuple(result)


def load_dataset(path: str | os.PathLike[str]) -> EvaluationDataset:
    """Load and strictly validate a UTF-8 JSON dataset."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError("Evaluation dataset is unreadable or malformed JSON.") from exc
    if not isinstance(raw, dict) or not {"schema_version", "dataset_version", "cases"}.issubset(raw) or set(raw) - {"schema_version", "dataset_version", "cases", "source_inventory"}:
        raise DatasetValidationError("Dataset has missing or unsupported top-level fields.")
    version = raw["schema_version"]
    if isinstance(version, bool) or version != SUPPORTED_DATASET_SCHEMA:
        raise DatasetValidationError("Unsupported evaluation dataset schema version.")
    dataset_version, rows = raw["dataset_version"], raw["cases"]
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise DatasetValidationError("dataset_version must be a non-empty string.")
    if not isinstance(rows, list):
        raise DatasetValidationError("cases must be a list.")

    inventory_rows = raw.get("source_inventory", [])
    if not isinstance(inventory_rows, list):
        raise DatasetValidationError("source_inventory must be a list when present.")
    inventory: list[SourceInventoryEntry] = []
    seen_source_ids: set[str] = set()
    inventory_fields = {"source_id", "path", "sha256", "document_type", "page_count", "review_status"}
    for item in inventory_rows:
        if not isinstance(item, dict) or set(item) != inventory_fields:
            raise DatasetValidationError("Each source inventory entry has an invalid field set.")
        source_id, source_path, digest = item["source_id"], item["path"], item["sha256"]
        if not isinstance(source_id, str) or not source_id.strip() or source_id != source_id.strip():
            raise DatasetValidationError("Source identifiers must be normalized non-empty strings.")
        if source_id in seen_source_ids:
            raise DatasetValidationError("Source inventory contains duplicate identifiers.")
        if not isinstance(source_path, str) or not source_path or "\\" in source_path or source_path.startswith("/") or any(part in {"", ".", ".."} for part in source_path.split("/")):
            raise DatasetValidationError("Source paths must be normalized relative POSIX paths.")
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise DatasetValidationError("Source inventory SHA-256 is malformed.")
        if source_id != source_path:
            raise DatasetValidationError("Source identifier must match its normalized relative path.")
        doc_type, page_count, review_status = item["document_type"], item["page_count"], item["review_status"]
        if not isinstance(doc_type, str) or not doc_type.strip():
            raise DatasetValidationError("document_type must be a non-empty string.")
        if page_count is not None and (isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1):
            raise DatasetValidationError("page_count must be a positive integer or null.")
        if review_status not in {"grounded_review", "limited_review", "not_judged", "non_authoritative"}:
            raise DatasetValidationError("review_status is unsupported.")
        inventory.append(SourceInventoryEntry(source_id, source_path, digest, doc_type, page_count, review_status))
        seen_source_ids.add(source_id)

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    required = {
        "case_id", "question", "category", "expected_sources", "expected_chunks",
        "expected_page", "expected_section", "answerability", "expected_answer_facts",
        "difficulty", "query_type",
    }
    optional = {"provenance", "unanswerable_reason", "clarification_needed", "judgment_confidence"}
    for row in rows:
        if not isinstance(row, dict) or not required.issubset(row) or set(row) - required - optional:
            raise DatasetValidationError("Every case must contain required fields and only supported optional fields.")
        case_id, question, category = row["case_id"], row["question"], row["category"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id != case_id.strip():
            raise DatasetValidationError("case_id must be a non-empty normalized string.")
        if case_id in seen_ids:
            raise DatasetValidationError("Dataset contains duplicate case IDs.")
        if not isinstance(question, str) or not question.strip():
            raise DatasetValidationError("question must be a non-empty string.")
        if not isinstance(category, str) or category not in VALID_CATEGORIES:
            raise DatasetValidationError("category is not supported.")
        answerability = row["answerability"]
        if not isinstance(answerability, str) or answerability not in VALID_ANSWERABILITY:
            raise DatasetValidationError("answerability must be answerable or unanswerable.")
        sources = _judgments(row["expected_sources"], "expected_sources")
        chunks = _judgments(row["expected_chunks"], "expected_chunks")
        if sources is None and chunks is None:
            # Missing judgments are represented as an explicit skip, not zero relevance.
            pass
        facts = row["expected_answer_facts"]
        if not isinstance(facts, list) or any(not isinstance(f, str) or not f.strip() for f in facts):
            raise DatasetValidationError("expected_answer_facts must be a list of non-empty strings.")
        page = row["expected_page"]
        if page is not None and (isinstance(page, bool) or not isinstance(page, (str, int))):
            raise DatasetValidationError("expected_page must be a string, integer, or null.")
        section = row["expected_section"]
        if section is not None and (not isinstance(section, str) or not section.strip()):
            raise DatasetValidationError("expected_section must be a non-empty string or null.")
        difficulty, query_type = row["difficulty"], row["query_type"]
        for label, value in (("difficulty", difficulty), ("query_type", query_type)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise DatasetValidationError(f"{label} must be a non-empty string or null.")
        provenance_rows = row.get("provenance", [])
        if not isinstance(provenance_rows, list):
            raise DatasetValidationError("provenance must be a list.")
        provenance: list[CaseProvenance] = []
        for evidence in provenance_rows:
            if not isinstance(evidence, dict) or set(evidence) != {"source_id", "page", "evidence_note"}:
                raise DatasetValidationError("Each provenance entry must contain source_id, page, and evidence_note.")
            source_id, evidence_page, note = evidence["source_id"], evidence["page"], evidence["evidence_note"]
            if not isinstance(source_id, str) or not source_id.strip():
                raise DatasetValidationError("Provenance source_id must be non-empty.")
            if evidence_page is not None and (isinstance(evidence_page, bool) or not isinstance(evidence_page, (str, int))):
                raise DatasetValidationError("Provenance page must be a string, integer, or null.")
            if not isinstance(note, str) or not note.strip():
                raise DatasetValidationError("Provenance evidence_note must be non-empty.")
            provenance.append(CaseProvenance(source_id, evidence_page, note))
        reason, clarification = row.get("unanswerable_reason"), row.get("clarification_needed")
        for label, value in (("unanswerable_reason", reason), ("clarification_needed", clarification)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise DatasetValidationError(f"{label} must be a non-empty string or null.")
        confidence = row.get("judgment_confidence")
        if confidence is not None and (isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0):
            raise DatasetValidationError("judgment_confidence must be between zero and one.")
        if "source_inventory" in raw and answerability in {"unanswerable", "ambiguous"} and not reason:
            raise DatasetValidationError("Unanswerable and ambiguous cases require an explicit reason.")
        if answerability == "ambiguous" and not clarification:
            raise DatasetValidationError("Ambiguous cases require clarification_needed.")
        cases.append(EvaluationCase(
            case_id, question, category, sources, chunks, page, section, answerability,
            tuple(facts), difficulty, query_type, tuple(provenance), reason, clarification,
            float(confidence) if confidence is not None else None,
        ))
        seen_ids.add(case_id)
    return EvaluationDataset(dataset_version, tuple(cases), tuple(inventory))


def _validate_k_values(k_values: Iterable[int]) -> tuple[int, ...]:
    values = tuple(k_values)
    if not values or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in values):
        raise EvaluationError("K values must be a non-empty sequence of positive integers.")
    if len(set(values)) != len(values):
        raise EvaluationError("K values must be unique.")
    return tuple(sorted(values))


def _metric_values(
    expected: Sequence[RelevanceJudgment], retrieved_ids: Sequence[str], k: int,
) -> dict[str, float]:
    grades = {item.identifier: item.grade for item in expected}
    top = list(retrieved_ids[:k])
    hits = [identifier for identifier in top if identifier in grades]
    recall = len(set(hits)) / len(grades)
    precision = len(set(hits)) / k
    reciprocal_rank = next((1.0 / rank for rank, identifier in enumerate(retrieved_ids, 1) if identifier in grades), 0.0)
    dcg = sum((2 ** grades[item] - 1) / math.log2(rank + 1)
              for rank, item in enumerate(retrieved_ids[:k], 1) if item in grades)
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return {
        "recall": recall,
        "precision": precision,
        "hit_rate": 1.0 if hits else 0.0,
        "reciprocal_rank": reciprocal_rank,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def _case_judgments(case: EvaluationCase) -> tuple[RelevanceJudgment, ...] | None:
    if case.expected_chunks is not None:
        return case.expected_chunks
    return case.expected_sources


def _item_key(item: RetrievedItem, use_chunks: bool) -> str:
    return item.chunk_id if use_chunks else item.source_id


def _aggregate(rows: Sequence[dict]) -> dict:
    result = {}
    for key in ("recall", "precision", "hit_rate", "mrr", "ndcg"):
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = sum(values) / len(values) if values else None
    result["by_k"] = {}
    all_k = sorted({int(k) for row in rows for k in row.get("metrics", {})})
    for k in all_k:
        result["by_k"][str(k)] = {
            metric: (sum(row["metrics"][str(k)][metric] for row in rows if str(k) in row.get("metrics", {})) /
                     sum(str(k) in row.get("metrics", {}) for row in rows))
            for metric in ("recall", "precision", "hit_rate", "ndcg")
        }
    answer_values = [row["answerability_correct"] for row in rows if row.get("answerability_correct") is not None]
    result["answerability_accuracy"] = sum(answer_values) / len(answer_values) if answer_values else None
    result["judged_cases"] = sum(row.get("recall") is not None for row in rows)
    result["answerability_cases"] = sum(row.get("answerability_correct") is not None for row in rows)
    coverage = [row["source_coverage"] for row in rows if row.get("source_coverage") is not None]
    result["source_coverage"] = sum(coverage) / len(coverage) if coverage else None
    distinct = [row["distinct_source_count"] for row in rows if row.get("distinct_source_count") is not None]
    result["mean_distinct_sources"] = sum(distinct) / len(distinct) if distinct else 0.0
    return result


def _coverage_group(rows: Sequence[dict], ks: Sequence[int]) -> dict:
    """Source-only macro metrics; unsupported retrieval is never a zero score."""
    scored = [row for row in rows if row["source_metrics"]]
    completed = [row for row in rows if row["category_supported"]]
    return {
        "case_count": len(rows),
        "case_ids": [row["case_id"] for row in rows],
        "completed_retrieval_count": len(completed),
        "unsupported_category_count": len(rows) - len(completed),
        "source_metric_denominator": len(scored),
        "coverage_denominator": len(scored),
        "source_metrics": {
            "by_k": {str(k): {
                metric: (sum(row["source_metrics"][str(k)][metric] for row in scored) / len(scored)
                         if scored else None)
                for metric in ("recall", "precision", "hit_rate", "ndcg")
            } for k in ks},
            "mrr": (sum(row["source_metrics"][str(ks[0])]["reciprocal_rank"] for row in scored) / len(scored)
                    if scored else None),
            "expected_source_coverage": (sum(row["source_coverage"] for row in scored) / len(scored)
                                         if scored else None),
        },
        "returned_chunk_count": sum(row["returned_chunk_count"] for row in completed),
        "distinct_source_count_sum": sum(row["distinct_source_count"] for row in completed),
        "distinct_retrieved_source_count": len({entry["source_id"] for row in completed
                                                for entry in row["deduplicated_source_ranks"]}),
        "deduplicated_source_ranks": {row["case_id"]: row["deduplicated_source_ranks"] for row in rows},
    }


def evaluate(
    dataset: EvaluationDataset,
    search_fn: Callable[[str, str], Sequence[RetrievedItem]],
    *,
    k_values: Iterable[int] = (1, 3, 5),
    retrieval_config_id: str,
    generation_id: str | None = None,
    abstention_fn: Callable[[EvaluationCase, Sequence[RetrievedItem]], bool] | None = None,
    evaluated_at: str | None = None,
) -> dict:
    """Evaluate an injected search function. No model/database is constructed here."""
    ks = _validate_k_values(k_values)
    if not isinstance(retrieval_config_id, str) or not retrieval_config_id.strip():
        raise EvaluationError("retrieval_config_id must be a non-empty string.")
    if generation_id is not None and (not isinstance(generation_id, str) or not generation_id.strip()):
        raise EvaluationError("generation_id must be a non-empty string or null.")
    timestamp = evaluated_at or datetime.now(timezone.utc).isoformat()
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise EvaluationError("evaluated_at must be a non-empty ISO timestamp.")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvaluationError("evaluated_at must be an ISO timestamp.") from exc
    if parsed_timestamp.tzinfo is None:
        raise EvaluationError("evaluated_at must include a timezone.")
    per_case: list[dict] = []
    categories: dict[str, list[dict]] = defaultdict(list)
    skipped = 0
    document_types: dict[str, list[dict]] = defaultdict(list)
    category_document_types: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for case in dataset.cases:
        retrieval_status = "completed"
        unsupported_reason = None
        try:
            raw_items = search_fn(case.question, case.category)
        except UnsupportedRetrievalCase:
            raw_items = ()
            retrieval_status = "unsupported"
            unsupported_reason = "unsupported_category"
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise EvaluationError(f"Retriever returned malformed results for case {case.case_id}.")
        items = []
        for value in raw_items:
            if isinstance(value, RetrievedItem):
                item = value
            elif isinstance(value, Mapping) and "source_id" in value and set(value).issubset({"source_id", "chunk_id", "doc_type", "page", "rank", "score", "score_kind"}):
                item = RetrievedItem(**value)
            else:
                raise EvaluationError(f"Retriever returned malformed result for case {case.case_id}.")
            if not isinstance(item.source_id, str) or not item.source_id.strip():
                raise EvaluationError(f"Retriever returned an invalid identifier for case {case.case_id}.")
            if item.chunk_id is not None and (not isinstance(item.chunk_id, str) or not item.chunk_id.strip()):
                raise EvaluationError(f"Retriever returned an invalid chunk identifier for case {case.case_id}.")
            if item.doc_type is not None and (not isinstance(item.doc_type, str) or not item.doc_type.strip()):
                raise EvaluationError(f"Retriever returned an invalid document type for case {case.case_id}.")
            if item.page is not None and (isinstance(item.page, bool) or not isinstance(item.page, (str, int))):
                raise EvaluationError(f"Retriever returned an invalid page for case {case.case_id}.")
            if item.rank is not None and (isinstance(item.rank, bool) or not isinstance(item.rank, int) or item.rank < 1):
                raise EvaluationError(f"Retriever returned an invalid rank for case {case.case_id}.")
            if item.rank is not None and item.rank != len(items) + 1:
                raise EvaluationError(f"Retriever rank does not match result order for case {case.case_id}.")
            if item.score is not None and (isinstance(item.score, bool) or not isinstance(item.score, (int, float)) or not math.isfinite(item.score)):
                raise EvaluationError(f"Retriever returned an invalid score for case {case.case_id}.")
            if item.score is not None and item.score_kind not in {"distance", "similarity"}:
                raise EvaluationError(f"Retriever score kind must identify distance or similarity for case {case.case_id}.")
            if item.score is None and item.score_kind is not None:
                raise EvaluationError(f"Retriever score kind requires a score for case {case.case_id}.")
            items.append(item)
        judgments = _case_judgments(case)
        chunk_ids_unavailable = case.expected_chunks is not None and any(item.chunk_id is None for item in items)
        if chunk_ids_unavailable and retrieval_status == "completed":
            retrieval_status = "unsupported"
            unsupported_reason = "chunk_ids_unavailable"
        case_row: dict = {
            "case_id": case.case_id,
            "category": case.category,
            "answerability": case.answerability,
            "retrieved": [
                {key: value for key, value in {
                    "rank": item.rank if item.rank is not None else rank,
                    "source_id": item.source_id, "chunk_id": item.chunk_id,
                    "doc_type": item.doc_type, "page": item.page,
                    "score": item.score, "score_kind": item.score_kind,
                }.items() if value is not None}
                for rank, item in enumerate(items, 1)
            ],
            "metrics": {},
            "skip_reason": unsupported_reason,
            "retrieval_status": retrieval_status,
            "answerability_correct": None,
            "distinct_source_count": len({item.source_id for item in items}),
        }
        if retrieval_status == "unsupported":
            skipped += 1
        elif judgments is None:
            case_row["skip_reason"] = "missing_relevance_judgments"
            skipped += 1
        elif not judgments:
            case_row["skip_reason"] = "empty_relevance_set"
            skipped += 1
        else:
            use_chunks = case.expected_chunks is not None
            # A source can contribute several chunks. At source-level, count it
            # once at its first rank; at chunk-level, retain distinct chunk IDs.
            result_ids = list(dict.fromkeys(_item_key(item, use_chunks) for item in items))
            for k in ks:
                values = _metric_values(judgments, result_ids, k)
                case_row["metrics"][str(k)] = values
            # Summary metrics use the largest requested cutoff; MRR is cutoff-independent here.
            summary = case_row["metrics"][str(ks[-1])]
            case_row.update({
                "recall": summary["recall"], "precision": summary["precision"],
                "hit_rate": summary["hit_rate"], "mrr": summary["reciprocal_rank"],
                "ndcg": summary["ndcg"],
            })
        if case.expected_sources:
            expected_source_ids = {item.identifier for item in case.expected_sources}
            found_sources = expected_source_ids.intersection(item.source_id for item in items)
            case_row["source_coverage"] = len(found_sources) / len(expected_source_ids)
        # Additive reporting: legacy metrics above retain their original semantics.
        case_row["category_supported"] = unsupported_reason != "unsupported_category"
        source_ids = list(dict.fromkeys(item.source_id for item in items))
        first_ranks = {}
        for rank, item in enumerate(items, 1):
            first_ranks.setdefault(item.source_id, rank)
        case_row["returned_chunk_count"] = len(items)
        case_row["deduplicated_source_ranks"] = [
            {"source_id": source, "rank": rank, "first_chunk_rank": first_ranks[source]}
            for rank, source in enumerate(source_ids, 1)
        ]
        case_row["source_metrics"] = {
            str(k): _metric_values(case.expected_sources, source_ids, k) for k in ks
        } if case.expected_sources and case_row["category_supported"] else {}
        for document_type in {item.doc_type for item in items if item.doc_type}:
            document_types[document_type].append(case_row)
            category_document_types[case.category][document_type].append(case_row)
        if abstention_fn is not None and retrieval_status == "completed":
            predicted_unanswerable = abstention_fn(case, tuple(items))
            if not isinstance(predicted_unanswerable, bool):
                raise EvaluationError("abstention_fn must return a boolean.")
            correct = predicted_unanswerable == (case.answerability in {"unanswerable", "ambiguous"})
            case_row["answerability_correct"] = 1.0 if correct else 0.0
        per_case.append(case_row)
        categories[case.category].append(case_row)

    groups = {
        "supported_answerable": [r for r in per_case if r["answerability"] == "answerable" and r["category_supported"]],
        "unsupported_answerable": [r for r in per_case if r["answerability"] == "answerable" and not r["category_supported"]],
        "scoped_unanswerable": [r for r in per_case if r["answerability"] == "unanswerable"],
        "ambiguous": [r for r in per_case if r["answerability"] == "ambiguous"],
        "unsupported_categories": [r for r in per_case if not r["category_supported"]],
    }
    return {
        "dataset_version": dataset.version,
        "evaluation_timestamp": timestamp,
        "evaluator_version": EVALUATOR_VERSION,
        "retrieval_config_id": retrieval_config_id,
        "generation_id": generation_id,
        "case_count": len(per_case),
        "skipped_cases": skipped,
        "invalid_cases": 0,
        "k_values": list(ks),
        "aggregate_metrics": _aggregate(per_case),
        "category_metrics": {name: _aggregate(categories[name]) for name in sorted(categories)},
        "document_type_metrics": {name: _aggregate(rows) for name, rows in sorted(document_types.items())},
        "category_document_type_metrics": {
            category: {name: _aggregate(rows) for name, rows in sorted(types.items())}
            for category, types in sorted(category_document_types.items())
        },
        "cases": per_case,
        "coverage_reporting": {
            "schema_version": 1,
            "definitions": {
                "groups": "First four groups partition cases; unsupported_categories overlaps them. Support is reported by the injected retriever.",
                "source_metrics": "Macro averages over completed retrievals with nonempty expected_sources; absent judgments and unsupported categories are excluded. Empty retrievals score zero.",
                "precision": "Relevant distinct sources in top k divided by k, even when fewer sources are returned.",
                "ranking": "Sources deduplicated in first-occurrence order; MRR uses the entire returned source ranking.",
                "coverage": "Mean per-case fraction of expected sources retrieved at any returned rank; not corpus coverage.",
                "counts": "Returned chunk count counts result entries, not unique chunk IDs; distinct_source_count_sum sums per-case distinct counts; distinct_retrieved_source_count is the group union.",
                "limitations": "Source metrics do not establish passage relevance, answer correctness, abstention, or clarification success. Legacy aggregate fields are unchanged.",
            },
            "groups": {name: _coverage_group(rows, ks) for name, rows in groups.items()},
            "categories": {name: {
                group: _coverage_group([r for r in rows if r["category"] == name], ks)
                for group, rows in groups.items()
            } for name in sorted(categories)},
        },
    }


def validate_new_output_path(path: str | os.PathLike[str], *, project_root: str | os.PathLike[str]) -> Path:
    """Accept only a new file under an existing, non-symlink output directory."""
    raw = Path(path)
    if not raw.is_absolute() or raw.exists() or raw.is_symlink():
        raise EvaluationError("Output path must be absolute, new, and not a symlink.")
    parent = raw.parent.resolve(strict=True)
    root = Path(project_root).resolve(strict=True)
    protected = (
        root / "data", root / "vector_db_dir",
        Path("C:/SCA-Backups/chroma"), Path("C:/SCA-Restore-Rehearsal"),
        Path("C:/SCA-Indexes"),
    )
    candidate = raw.resolve(strict=False)
    for protected_path in protected:
        protected_candidate = protected_path.resolve(strict=False)
        try:
            candidate.relative_to(protected_candidate)
        except ValueError:
            try:
                protected_candidate.relative_to(candidate)
            except ValueError:
                continue
        raise EvaluationError("Benchmark output overlaps a protected project or data root.")
    try:
        candidate.relative_to(root)
    except ValueError:
        pass
    else:
        raise EvaluationError("Benchmark output must be outside the project directory.")
    cursor = raw.parent.absolute()
    while True:
        try:
            path_stat = cursor.lstat()
        except OSError as exc:
            raise EvaluationError("Output path contains an unresolved directory.") from exc
        if cursor.is_symlink() or bool(getattr(path_stat, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
            raise EvaluationError("Output path contains a symlink or reparse point.")
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    return parent / raw.name

