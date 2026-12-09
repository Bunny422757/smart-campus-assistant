"""Static quality and provenance checks for curated evaluation datasets."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

from backend.rag_evaluation import EvaluationDataset


def audit_dataset(
    dataset: EvaluationDataset,
    *,
    source_root: str | Path,
    required_categories: tuple[str, ...] = (),
) -> dict:
    root = Path(source_root).resolve(strict=True)
    source_by_id = {entry.source_id: entry for entry in dataset.source_inventory}
    issues: list[dict[str, str]] = []
    referenced_sources: set[str] = set()
    duplicate_questions: list[str] = []
    seen_questions: dict[str, str] = {}
    missing_judgments: list[str] = []
    insufficient_evidence: list[str] = []
    unanswerable_without_reason: list[str] = []
    invalid_source_references: list[dict[str, str]] = []
    hash_mismatches: list[str] = []

    for source in dataset.source_inventory:
        source_path = (root / Path(*source.path.split("/"))).resolve(strict=False)
        try:
            source_path.relative_to(root)
        except ValueError:
            issues.append({"code": "source_path_escape", "identifier": source.source_id})
            continue
        if not source_path.is_file():
            issues.append({"code": "source_file_missing", "identifier": source.source_id})
            continue
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if digest != source.sha256:
            hash_mismatches.append(source.source_id)

    for case in dataset.cases:
        normalized = re.sub(r"\s+", " ", case.question).strip().casefold()
        if normalized in seen_questions:
            duplicate_questions.append(case.case_id)
        else:
            seen_questions[normalized] = case.case_id

        if case.expected_sources is None and case.expected_chunks is None:
            missing_judgments.append(case.case_id)
        if case.answerability == "answerable" and (
            not (case.expected_sources or case.expected_chunks)
            or not case.expected_answer_facts
            or not case.provenance
        ):
            insufficient_evidence.append(case.case_id)
        if case.answerability in {"unanswerable", "ambiguous"} and not case.unanswerable_reason:
            unanswerable_without_reason.append(case.case_id)

        case_source_ids = set()
        for judgment in case.expected_sources or ():
            case_source_ids.add(judgment.identifier)
        for evidence in case.provenance:
            case_source_ids.add(evidence.source_id)
        for source_id in case_source_ids:
            referenced_sources.add(source_id)
            if source_id not in source_by_id:
                invalid_source_references.append({"case_id": case.case_id, "source_id": source_id})
        for evidence in case.provenance:
            source = source_by_id.get(evidence.source_id)
            if source and isinstance(evidence.page, int) and (
                isinstance(evidence.page, bool) or evidence.page < 1
                or (source.page_count is not None and evidence.page > source.page_count)
            ):
                issues.append({"code": "provenance_page_out_of_range", "identifier": case.case_id})
        if case.answerability == "unanswerable" and (case.expected_sources or case.expected_chunks):
            issues.append({"code": "unanswerable_positive_judgments", "identifier": case.case_id})
        if case.answerability == "ambiguous" and not case.clarification_needed:
            issues.append({"code": "missing_clarification", "identifier": case.case_id})
        if case.answerability == "answerable":
            provenance_ids = {entry.source_id for entry in case.provenance}
            expected_ids = {entry.identifier for entry in case.expected_sources or ()}
            if expected_ids - provenance_ids:
                insufficient_evidence.append(case.case_id)

    if hash_mismatches:
        issues.extend({"code": "source_hash_mismatch", "identifier": value} for value in hash_mismatches)
    if duplicate_questions:
        issues.extend({"code": "duplicate_question", "identifier": value} for value in duplicate_questions)
    if insufficient_evidence:
        issues.extend({"code": "insufficient_evidence", "identifier": value} for value in sorted(set(insufficient_evidence)))
    if unanswerable_without_reason:
        issues.extend({"code": "missing_unanswerable_reason", "identifier": value} for value in unanswerable_without_reason)
    if invalid_source_references:
        issues.extend({"code": "invalid_source_reference", **value} for value in invalid_source_references)
    categories = Counter(case.category for case in dataset.cases)
    missing_categories = sorted(set(required_categories) - set(categories))
    issues.extend({"code": "required_category_missing", "identifier": category} for category in missing_categories)

    return {
        "dataset_version": dataset.version,
        "case_count": len(dataset.cases),
        "answerable_count": sum(case.answerability == "answerable" for case in dataset.cases),
        "unanswerable_count": sum(case.answerability == "unanswerable" for case in dataset.cases),
        "ambiguous_count": sum(case.answerability == "ambiguous" for case in dataset.cases),
        "category_distribution": dict(sorted(categories.items())),
        "answerability_distribution": dict(sorted(Counter(case.answerability for case in dataset.cases).items())),
        "judged_document_type_case_counts": dict(sorted(Counter(
            doc_type for case in dataset.cases
            for doc_type in {source_by_id[j.identifier].document_type for j in case.expected_sources or ()
                             if j.identifier in source_by_id}
        ).items())),
        "source_inventory_count": len(dataset.source_inventory),
        "referenced_source_count": len(referenced_sources),
        "unreferenced_inventory_sources": sorted(set(source_by_id) - referenced_sources),
        "missing_relevance_judgment_cases": missing_judgments,
        "duplicate_question_cases": duplicate_questions,
        "invalid_source_references": invalid_source_references,
        "source_hash_mismatches": hash_mismatches,
        "insufficient_evidence_cases": sorted(set(insufficient_evidence)),
        "unanswerable_without_reason_cases": unanswerable_without_reason,
        "missing_required_categories": missing_categories,
        "issues": issues,
        "valid": not issues,
        "limitations": [
            "Hash and path checks establish fixture provenance, not institutional authority.",
            "Manual judgments cover only the listed page-level evidence; unreviewed pages are not negative evidence.",
        ],
    }
