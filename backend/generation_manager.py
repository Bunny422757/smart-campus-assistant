"""Read-only resolution of an active-generation pointer into a descriptor.

This module validates pointer, filesystem, manifest, and declared compatibility
metadata only. It does not initialize application services, Chroma, embeddings,
vector stores, or routers. Passing resolution does not imply runtime readiness.
"""

from __future__ import annotations

from backend.metadata_versions import require_metadata_schema

import json
import stat
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

from backend.generation_pointer import (
    ActiveGenerationPointer,
    GenerationDirectoryNotFoundError,
    GenerationPointerError,
    PointerIntegrityError,
    PointerNotFoundError,
    PointerPathError,
    PointerSchemaError,
    read_pointer,
    validate_generation_reference,
)
from backend.index_builder import (
    MANIFEST_NAME,
    ManifestValidationError,
    validate_manifest,
)


@dataclass(frozen=True, slots=True)
class ResolutionRequirements:
    collection_name: str
    embedding_model_identifier: str
    embedding_model_revision: str
    embedding_dimension: int
    metadata_schema_version: int

    def __post_init__(self) -> None:
        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("Expected collection name must be non-empty.")
        if not isinstance(self.embedding_model_identifier, str) or not self.embedding_model_identifier.strip():
            raise ValueError("Expected embedding model identifier must be non-empty.")
        if not isinstance(self.embedding_model_revision, str) or not self.embedding_model_revision.strip():
            raise ValueError("Expected embedding model revision must be non-empty.")
        if self.embedding_model_revision.strip().casefold() in {"unknown", "unverified", "none"}:
            raise ValueError("Expected embedding model revision must be verified.")
        if isinstance(self.embedding_dimension, bool) or not isinstance(self.embedding_dimension, int) or self.embedding_dimension < 1:
            raise ValueError("Expected embedding dimension must be a positive integer.")
        require_metadata_schema(self.metadata_schema_version)
        if isinstance(self.metadata_schema_version, bool) or not isinstance(self.metadata_schema_version, int) or self.metadata_schema_version < 1:
            raise ValueError("Expected metadata schema version must be a positive integer.")


@dataclass(frozen=True, slots=True)
class CompatibilityCheck:
    field: str
    expected: str | int
    actual: str | int | None
    compatible: bool


@dataclass(frozen=True, slots=True)
class GenerationDescriptor:
    generation_id: str
    generation_path: Path
    manifest_path: Path
    pointer_revision: int
    manifest_schema_version: int
    collection_name: str
    embedding_model_identifier: str
    embedding_model_revision: str
    embedding_dimension: int
    metadata_schema_version: int
    manifest: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class GenerationReadiness:
    pointer_valid: bool
    pointer_revision: int | None
    expected_generation_id: str | None
    manifest_valid: bool | None
    compatibility_result: str
    compatibility_checks: tuple[CompatibilityCheck, ...]
    pointer_resolution_ready: bool
    runtime_readiness: str
    failure_category: str | None
    diagnostic: str


@dataclass(frozen=True, slots=True)
class GenerationResolution:
    descriptor: GenerationDescriptor | None
    readiness: GenerationReadiness


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _result(
    *, pointer: ActiveGenerationPointer | None = None,
    generation_id: str | None = None,
    manifest_valid: bool | None = None,
    compatibility_result: str = "not_checked",
    checks: tuple[CompatibilityCheck, ...] = (),
    ready: bool = False,
    failure_category: str | None = None,
    diagnostic: str,
    descriptor: GenerationDescriptor | None = None,
) -> GenerationResolution:
    return GenerationResolution(
        descriptor=descriptor,
        readiness=GenerationReadiness(
            pointer_valid=pointer is not None,
            pointer_revision=pointer.revision if pointer else None,
            expected_generation_id=generation_id,
            manifest_valid=manifest_valid,
            compatibility_result=compatibility_result,
            compatibility_checks=checks,
            pointer_resolution_ready=ready,
            runtime_readiness="not_assessed",
            failure_category=failure_category,
            diagnostic=diagnostic,
        ),
    )


def _pointer_failure(exc: GenerationPointerError) -> tuple[str, str]:
    if isinstance(exc, PointerNotFoundError):
        return "pointer_missing", "Active-generation pointer is missing."
    if isinstance(exc, PointerIntegrityError):
        return "pointer_integrity_invalid", "Active-generation pointer integrity validation failed."
    if isinstance(exc, GenerationDirectoryNotFoundError):
        return "generation_missing", "Current generation directory is missing."
    if isinstance(exc, PointerPathError):
        return "unsafe_generation_path", "Pointer or generation path failed safety validation."
    if isinstance(exc, PointerSchemaError):
        return "pointer_malformed", "Active-generation pointer schema validation failed."
    return "pointer_invalid", "Active-generation pointer could not be validated."


def resolve_active_generation(
    index_root: str | Path,
    requirements: ResolutionRequirements,
    *,
    protected_roots: Iterable[str | Path] | None = None,
    active_database_path: str | Path | None = None,
    backup_root: str | Path | None = None,
    restoration_rehearsal_root: str | Path | None = None,
    staging_roots: Iterable[str | Path] | None = None,
    additional_protected_paths: Iterable[str | Path] | None = None,
) -> GenerationResolution:
    """Resolve only the pointer's current generation; never falls back.

    Requirements must describe the compatibility contract expected by a future
    runtime caller. This function only confirms declared metadata; it does not
    load an embedding model or inspect the generation's Chroma collection.
    """
    protection = {
        "protected_roots": protected_roots,
        "active_database_path": active_database_path,
        "backup_root": backup_root,
        "restoration_rehearsal_root": restoration_rehearsal_root,
        "staging_roots": staging_roots,
        "additional_protected_paths": additional_protected_paths,
    }
    try:
        pointer = read_pointer(index_root, **protection)
    except GenerationPointerError as exc:
        category, diagnostic = _pointer_failure(exc)
        return _result(failure_category=category, diagnostic=diagnostic)

    generation_id = pointer.current.generation_id
    try:
        generation_path = validate_generation_reference(
            index_root, pointer.current, **protection,
        )
    except PointerPathError:
        return _result(
            pointer=pointer, generation_id=generation_id,
            failure_category="unsafe_generation_path",
            diagnostic="Current generation path failed safety validation.",
        )

    manifest_path = generation_path / MANIFEST_NAME
    try:
        manifest_stat = manifest_path.lstat()
    except OSError:
        manifest_stat = None
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if manifest_stat is not None and (
        manifest_path.is_symlink()
        or bool(getattr(manifest_stat, "st_file_attributes", 0) & reparse_flag)
    ):
        return _result(
            pointer=pointer, generation_id=generation_id,
            failure_category="unsafe_manifest_path",
            diagnostic="Generation manifest path uses a symlink or reparse point.",
        )
    if not manifest_path.is_file():
        return _result(
            pointer=pointer, generation_id=generation_id,
            failure_category="manifest_missing",
            diagnostic="Current generation manifest is missing.",
        )
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return _result(
            pointer=pointer, generation_id=generation_id,
            failure_category="manifest_invalid",
            diagnostic="Current generation manifest is unreadable or malformed.",
        )
    if not isinstance(manifest_data, dict):
        return _result(
            pointer=pointer, generation_id=generation_id,
            failure_category="manifest_invalid",
            diagnostic="Current generation manifest must be a JSON object.",
        )
    if manifest_data.get("generation_id") != generation_id:
        return _result(
            pointer=pointer, generation_id=generation_id,
            manifest_valid=False, failure_category="manifest_generation_mismatch",
            diagnostic="Manifest generation identity does not match the pointer."
        )
    try:
        manifest = validate_manifest(manifest_data, expected_generation_id=generation_id)
    except ManifestValidationError:
        return _result(
            pointer=pointer, generation_id=generation_id,
            manifest_valid=False, failure_category="manifest_invalid",
            diagnostic="Current generation manifest failed schema validation.",
        )

    if manifest["build_status"] != "succeeded":
        return _result(
            pointer=pointer, generation_id=generation_id, manifest_valid=True,
            failure_category="build_incomplete",
            diagnostic="Current generation build has not succeeded.",
        )
    if manifest["validation_status"] != "passed":
        return _result(
            pointer=pointer, generation_id=generation_id, manifest_valid=True,
            failure_category="generation_validation_incomplete",
            diagnostic="Current generation validation has not passed.",
        )

    embedding = manifest["embedding"]
    actual_revision = embedding["model_revision"]
    if actual_revision.strip().casefold() in {"unknown", "unverified", "none"}:
        return _result(
            pointer=pointer, generation_id=generation_id, manifest_valid=True,
            compatibility_result="incompatible",
            failure_category="embedding_revision_unknown",
            diagnostic="Generation embedding revision is unknown.",
        )
    checks = (
        CompatibilityCheck("collection_name", requirements.collection_name, manifest["collection_name"], requirements.collection_name == manifest["collection_name"]),
        CompatibilityCheck("embedding_model_identifier", requirements.embedding_model_identifier, embedding["model_identifier"], requirements.embedding_model_identifier == embedding["model_identifier"]),
        CompatibilityCheck("embedding_model_revision", requirements.embedding_model_revision, actual_revision, requirements.embedding_model_revision == actual_revision),
        CompatibilityCheck("embedding_dimension", requirements.embedding_dimension, embedding["dimension"], requirements.embedding_dimension == embedding["dimension"]),
        CompatibilityCheck("metadata_schema_version", requirements.metadata_schema_version, manifest["metadata_schema_version"], requirements.metadata_schema_version == manifest["metadata_schema_version"]),
    )
    if not all(check.compatible for check in checks):
        return _result(
            pointer=pointer, generation_id=generation_id, manifest_valid=True,
            compatibility_result="incompatible", checks=checks,
            failure_category="generation_incompatible",
            diagnostic="Generation metadata does not match the declared compatibility requirements.",
        )

    descriptor = GenerationDescriptor(
        generation_id=generation_id,
        generation_path=generation_path,
        manifest_path=manifest_path,
        pointer_revision=pointer.revision,
        manifest_schema_version=manifest["schema_version"],
        collection_name=manifest["collection_name"],
        embedding_model_identifier=embedding["model_identifier"],
        embedding_model_revision=actual_revision,
        embedding_dimension=embedding["dimension"],
        metadata_schema_version=manifest["metadata_schema_version"],
        manifest=_freeze(manifest),
    )
    return _result(
        pointer=pointer, generation_id=generation_id, manifest_valid=True,
        compatibility_result="compatible", checks=checks, ready=True,
        diagnostic="Pointer and generation metadata resolved; runtime readiness was not assessed.",
        descriptor=descriptor,
    )
