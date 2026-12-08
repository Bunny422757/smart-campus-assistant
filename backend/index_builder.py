"""Build and validate isolated, non-activated SCA staging generations."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import numbers
import ntpath
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Mapping, Sequence

from backend.config import PROJECT_ROOT, get_settings

BACKUP_ROOT = Path(r"C:\SCA-Backups\chroma")
REHEARSAL_ROOT = Path(r"C:\SCA-Restore-Rehearsal")
DEFAULT_COLLECTION = "campus_documents_v3"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 2
from backend.metadata_versions import require_metadata_schema, validate_metadata_source, validate_document_set

METADATA_SCHEMA_VERSION = 1
CHUNKING_SCHEMA_VERSION = 1
BUILD_STATUSES = {"building", "succeeded", "failed"}
VALIDATION_STATUSES = {"pending", "passed", "failed"}
PROCESSING_STATUSES = {"pending", "running", "succeeded", "failed"}
SOURCE_STATUSES = {"pending", "processed", "skipped", "failed"}
OUTCOME_CODES = {
    "processed", "unsupported_type", "unclassified", "empty_content", "scanned_no_text",
    "insufficient_extracted_text", "binary_content", "no_chunks_after_filter", "parser_error", "processing_error",
}


class StagingTargetError(ValueError):
    """Raised when a staging directory cannot be proven safe to use."""


class StagingBuildError(RuntimeError):
    """Raised when a staging build fails; its generation is retained."""


class ManifestValidationError(ValueError):
    """Raised for incomplete or invalid generation manifests."""


@dataclass(frozen=True)
class StagingBuildResult:
    generation_path: Path
    collection_name: str
    record_count: int


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _looks_like_windows_path(value: str) -> bool:
    return bool(ntpath.splitdrive(value)[0]) or value.startswith(("\\\\", "//"))


def _validate_windows_syntax(value: str) -> None:
    if value.startswith(("\\\\?\\", "\\\\.\\", "//?/", "//./")):
        raise StagingTargetError("Windows device and extended-length paths are not accepted.")
    drive, tail = ntpath.splitdrive(value)
    if not drive or not tail.startswith(("\\", "/")) or drive.startswith("\\"):
        raise StagingTargetError("A fully qualified local Windows path is required.")
    if ":" in tail:
        raise StagingTargetError("Alternate data stream paths are not accepted.")
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"COM{i}" for i in range(1, 10))
    reserved.update(f"LPT{i}" for i in range(1, 10))
    for component in (part for part in re.split(r"[\\/]", tail) if part):
        if component.endswith((".", " ")) or component.split(".", 1)[0].upper() in reserved:
            raise StagingTargetError("Ambiguous Windows path component.")


def _has_reparse_point(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction_check = getattr(path, "is_junction", None)
    if callable(junction_check) and junction_check():
        return True
    try:
        attrs = path.lstat().st_file_attributes
    except (AttributeError, OSError):
        return False
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _canonical_path(value: str | os.PathLike[str], *, require_existing_parent: bool = False) -> Path:
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise StagingTargetError("A non-empty filesystem path is required.")
    if _looks_like_windows_path(raw):
        _validate_windows_syntax(raw)
        if os.name != "nt":
            raise StagingTargetError("Windows paths cannot be resolved on this operating system.")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        raise StagingTargetError("Staging and protected paths must be absolute.")
    try:
        if candidate.exists() or candidate.is_symlink():
            resolved = candidate.resolve(strict=True)
            if not resolved.is_dir():
                raise StagingTargetError("Database paths must resolve to directories.")
            return resolved
        if require_existing_parent:
            probe = candidate.parent
            if not probe.exists() or not probe.is_dir():
                raise StagingTargetError("The staging target parent must exist as a directory.")
        else:
            probe = candidate
            while not probe.exists() and not probe.is_symlink():
                parent = probe.parent
                if parent == probe:
                    raise StagingTargetError("Path has no resolvable existing ancestor.")
                probe = parent
        if probe.is_symlink() or not probe.exists():
            raise StagingTargetError("A path ancestor is missing or is a dangling link.")
        suffix = candidate.relative_to(probe) if probe != candidate else Path()
        resolved = probe.resolve(strict=True)
        if suffix.parts and not resolved.is_dir():
            raise StagingTargetError("A missing path descends from a non-directory ancestor.")
        return resolved / suffix
    except StagingTargetError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise StagingTargetError("The path could not be resolved safely.") from exc


def _path_key(path: Path) -> tuple[str, str]:
    value = os.fspath(path)
    if _looks_like_windows_path(value):
        return "windows", ntpath.normcase(ntpath.normpath(value))
    return "native", os.path.normcase(os.path.normpath(value))


def _paths_overlap(first: Path, second: Path) -> bool:
    first_kind, first_key = _path_key(first)
    second_kind, second_key = _path_key(second)
    if first_kind != second_kind:
        return False
    module = ntpath if first_kind == "windows" else os.path
    try:
        common = module.commonpath((first_key, second_key))
    except ValueError:
        return False
    return common in (first_key, second_key)


def _assert_no_reparse_ancestors(path: Path) -> None:
    for component in (path, *path.parents):
        if _has_reparse_point(component):
            raise StagingTargetError("Staging paths through symlinks or junctions are not accepted.")


def validate_staging_target(
    staging_target: str | os.PathLike[str] | None,
    *,
    active_path: str | os.PathLike[str] | None = None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> Path:
    """Validate an explicit, new generation path without creating it."""
    if staging_target is None or not os.fspath(staging_target).strip():
        raise StagingTargetError("An explicit staging target is required.")
    if active_path is None:
        try:
            active_path = get_settings().chroma_directory
        except Exception as exc:
            raise StagingTargetError("The active database path could not be resolved.") from exc
    if protected_roots is None:
        protected_roots = (PROJECT_ROOT, BACKUP_ROOT, REHEARSAL_ROOT)
    try:
        target = _canonical_path(staging_target, require_existing_parent=True)
        active = _canonical_path(active_path)
        protected = [_canonical_path(root) for root in protected_roots]
    except StagingTargetError:
        raise
    except Exception as exc:
        raise StagingTargetError("A protected database path could not be resolved.") from exc
    raw_target = Path(os.fspath(staging_target)).expanduser()
    if raw_target.exists() or raw_target.is_symlink():
        raise StagingTargetError("The staging target already exists; generations are never reused.")
    if not target.name or target == target.parent:
        raise StagingTargetError("A filesystem root cannot be a staging target.")
    _assert_no_reparse_ancestors(target.parent)
    if any(_paths_overlap(target, path) for path in (active, *protected)):
        raise StagingTargetError("The staging target overlaps a protected database path.")
    return target


def _safe_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ManifestValidationError("Source path must be a normalized relative POSIX path.")
    pure = PurePosixPath(value)
    if (pure.is_absolute() or re.match(r"^[A-Za-z]:", value) or value.startswith("//")
            or any(part in ("", ".", "..") for part in pure.parts) or pure.as_posix() != value):
        raise ManifestValidationError("Source path must be normalized and remain within the source root.")
    return value


def _valid_code(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", value) is not None


def _validate_manifest_data(manifest: object, *, expected_generation_id: str | None = None) -> dict:
    if not isinstance(manifest, dict):
        raise ManifestValidationError("Manifest must be a JSON object.")
    required = {
        "schema_version", "generation_id", "created_at", "updated_at", "build_status",
        "processing_status", "validation_status", "collection_name", "source_document_count",
        "chunk_count", "chunking", "embedding", "chroma_version", "metadata_schema_version",
        "sources", "source_processing_outcomes", "validation_results", "failure",
    }
    missing = required - manifest.keys()
    if missing:
        raise ManifestValidationError("Manifest is missing required fields.")
    if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ManifestValidationError("Unsupported manifest schema version.")
    generation_id = manifest["generation_id"]
    if not isinstance(generation_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", generation_id):
        raise ManifestValidationError("Invalid generation identifier.")
    if expected_generation_id is not None and generation_id != expected_generation_id:
        raise ManifestValidationError("Manifest generation does not match its directory.")
    for key in ("created_at", "updated_at"):
        if not _is_timestamp(manifest[key]):
            raise ManifestValidationError(f"Invalid timezone-aware {key} timestamp.")
    if datetime.fromisoformat(manifest["updated_at"].replace("Z", "+00:00")) < datetime.fromisoformat(manifest["created_at"].replace("Z", "+00:00")):
        raise ManifestValidationError("Manifest update timestamp precedes creation.")
    for key in ("collection_name",):
        if not isinstance(manifest[key], str) or not manifest[key].strip():
            raise ManifestValidationError(f"Invalid {key} field.")
    if not isinstance(manifest["build_status"], str) or manifest["build_status"] not in BUILD_STATUSES:
        raise ManifestValidationError("Invalid build status.")
    if not isinstance(manifest["validation_status"], str) or manifest["validation_status"] not in VALIDATION_STATUSES:
        raise ManifestValidationError("Invalid validation status.")
    if not isinstance(manifest["processing_status"], str) or manifest["processing_status"] not in PROCESSING_STATUSES:
        raise ManifestValidationError("Invalid processing status.")
    if manifest["validation_status"] != "pending" and manifest["build_status"] != "succeeded":
        raise ManifestValidationError("Validation can only finish for a successful build.")
    if manifest["build_status"] != "succeeded" and manifest["validation_status"] != "pending":
        raise ManifestValidationError("Incomplete builds must remain validation-pending.")
    if isinstance(manifest["source_document_count"], bool) or not isinstance(manifest["source_document_count"], int) or manifest["source_document_count"] < 0:
        raise ManifestValidationError("Invalid source document count.")
    if manifest["chunk_count"] is not None and (isinstance(manifest["chunk_count"], bool) or not isinstance(manifest["chunk_count"], int) or manifest["chunk_count"] < 0):
        raise ManifestValidationError("Invalid chunk count.")
    if type(manifest["metadata_schema_version"]) is not int or manifest["metadata_schema_version"] not in (1, 2):
        raise ManifestValidationError("Invalid metadata schema version.")
    if not isinstance(manifest["chunking"], dict) or isinstance(manifest["chunking"].get("schema_version"), bool) or manifest["chunking"].get("schema_version") != CHUNKING_SCHEMA_VERSION or not isinstance(manifest["embedding"], dict):
        raise ManifestValidationError("Chunking and embedding configuration must be objects.")
    if not isinstance(manifest["embedding"].get("model_identifier"), str) or not manifest["embedding"]["model_identifier"]:
        raise ManifestValidationError("Embedding model identifier is required.")
    if not isinstance(manifest["embedding"].get("model_revision"), str) or not manifest["embedding"]["model_revision"]:
        raise ManifestValidationError("Embedding model revision must be known or explicitly marked unknown.")
    if manifest["chroma_version"] is not None and not isinstance(manifest["chroma_version"], str):
        raise ManifestValidationError("Invalid Chroma package version.")
    if manifest["chroma_version"] == "":
        raise ManifestValidationError("Chroma package version must be unknown or non-empty.")
    dimension = manifest["embedding"].get("dimension")
    if dimension is not None and (isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1):
        raise ManifestValidationError("Invalid embedding dimension.")
    if manifest["build_status"] == "succeeded" and (dimension is None or manifest["chunk_count"] is None):
        raise ManifestValidationError("Successful builds must record the measured embedding dimension.")
    if not isinstance(manifest["sources"], list):
        raise ManifestValidationError("Source inventory must be a list.")
    if len(manifest["sources"]) != manifest["source_document_count"]:
        raise ManifestValidationError("Source inventory count is inconsistent.")
    seen: set[str] = set()
    chunk_sum = 0
    outcome_counts = {status: 0 for status in SOURCE_STATUSES}
    for source in manifest["sources"]:
        source_fields = {
            "path", "sha256", "classification", "status", "outcome_code", "chunks_before_filter",
            "chunks_filtered", "chunks_indexed", "failure_code",
        }
        if not isinstance(source, dict) or not source_fields <= source.keys():
            raise ManifestValidationError("Invalid source inventory entry.")
        path = _safe_relative_path(source["path"])
        if path in seen:
            raise ManifestValidationError("Duplicate source inventory path.")
        seen.add(path)
        if source["sha256"] is not None and (not isinstance(source["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])):
            raise ManifestValidationError("Invalid source SHA-256 digest.")
        if not isinstance(source["status"], str) or source["status"] not in SOURCE_STATUSES:
            raise ManifestValidationError("Invalid source processing status.")
        outcome_counts[source["status"]] += 1
        if source["classification"] is not None and not isinstance(source["classification"], str):
            raise ManifestValidationError("Invalid source classification.")
        if source["outcome_code"] is not None and (not isinstance(source["outcome_code"], str) or source["outcome_code"] not in OUTCOME_CODES):
            raise ManifestValidationError("Invalid source outcome code.")
        for count_key in ("chunks_before_filter", "chunks_filtered", "chunks_indexed"):
            value = source[count_key]
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ManifestValidationError("Invalid per-source chunk count.")
        if source["failure_code"] is not None and (not isinstance(source["failure_code"], str) or not _valid_code(source["failure_code"])):
            raise ManifestValidationError("Invalid sanitized source failure code.")
        if source["status"] != "pending" and source["sha256"] is None:
            raise ManifestValidationError("Terminal source outcomes require a source hash.")
        before, filtered, indexed = (source[key] for key in ("chunks_before_filter", "chunks_filtered", "chunks_indexed"))
        if source["status"] == "pending":
            if source["outcome_code"] is not None or any(v is not None for v in (before, filtered, indexed, source["failure_code"])):
                raise ManifestValidationError("Pending sources cannot contain terminal outcomes.")
        elif source["status"] == "processed":
            if (source["outcome_code"] != "processed" or indexed is None or indexed < 1
                    or before is None or filtered is None or source["failure_code"] is not None
                    or source["classification"] is None):
                raise ManifestValidationError("Processed source outcome is inconsistent.")
        elif source["status"] == "skipped":
            if source["outcome_code"] not in OUTCOME_CODES - {"processed", "parser_error", "processing_error"}:
                raise ManifestValidationError("Skipped source outcome is inconsistent.")
            if indexed != 0 or before is None or filtered is None or source["failure_code"] is not None:
                raise ManifestValidationError("Skipped source chunk counts are inconsistent.")
        elif source["status"] == "failed":
            if source["outcome_code"] not in {"parser_error", "processing_error"} or source["failure_code"] not in {"parser_error", "processing_error"}:
                raise ManifestValidationError("Failed source outcome is inconsistent.")
            if source["outcome_code"] != source["failure_code"]:
                raise ManifestValidationError("Failed source outcome and failure code contradict each other.")
        if source["outcome_code"] in {"unclassified", "unsupported_type", "binary_content"} and source["classification"] is not None:
            raise ManifestValidationError("Unclassified, unsupported, and binary sources cannot have a document classification.")
        if before is not None and filtered is not None and indexed is not None and before - filtered != indexed:
            raise ManifestValidationError("Per-source chunk counts do not reconcile.")
        if indexed is not None:
            chunk_sum += indexed
    outcomes = manifest["source_processing_outcomes"]
    if not isinstance(outcomes, dict) or set(outcomes) != set(SOURCE_STATUSES):
        raise ManifestValidationError("Invalid source processing outcome counts.")
    if any(isinstance(outcomes[k], bool) or not isinstance(outcomes[k], int) or outcomes[k] < 0 for k in SOURCE_STATUSES):
        raise ManifestValidationError("Invalid source processing outcome counts.")
    if outcomes != outcome_counts or sum(outcomes.values()) != manifest["source_document_count"]:
        raise ManifestValidationError("Source outcome counts do not match inventory entries.")
    if manifest["chunk_count"] is not None and chunk_sum != manifest["chunk_count"]:
        raise ManifestValidationError("Source chunk counts are inconsistent.")
    if manifest["processing_status"] == "succeeded" and (outcomes["pending"] or outcomes["failed"]):
        raise ManifestValidationError("Completed processing cannot leave pending or failed sources.")
    if manifest["processing_status"] == "pending" and outcomes["pending"] != manifest["source_document_count"]:
        raise ManifestValidationError("Pending processing cannot contain terminal source outcomes.")
    if manifest["processing_status"] in {"pending", "running"} and manifest["chunk_count"] is not None:
        raise ManifestValidationError("Incomplete source processing cannot claim a final chunk count.")
    if manifest["processing_status"] == "succeeded" and manifest["chunk_count"] is None:
        raise ManifestValidationError("Completed source processing must record the chunk count.")
    if manifest["processing_status"] == "failed" and manifest["build_status"] != "failed":
        raise ManifestValidationError("Failed processing requires a failed build state.")
    if manifest["processing_status"] in {"pending", "running"} and manifest["build_status"] == "succeeded":
        raise ManifestValidationError("A successful build requires completed source processing.")
    if manifest["build_status"] == "succeeded" and (manifest["processing_status"] != "succeeded" or outcomes["failed"] or outcomes["pending"]):
        raise ManifestValidationError("Successful builds require complete successful source processing.")
    if manifest["failure"] is not None and not isinstance(manifest["failure"], dict):
        raise ManifestValidationError("Invalid failure record.")
    if manifest["build_status"] == "failed" and (manifest["failure"] is None or not _valid_code(manifest["failure"].get("code"))):
        raise ManifestValidationError("Failed builds require a sanitized failure record.")
    if manifest["build_status"] == "succeeded" and manifest["failure"] is not None:
        raise ManifestValidationError("Successful builds cannot contain build failure information.")
    if manifest["build_status"] == "building" and manifest["failure"] is not None:
        raise ManifestValidationError("Building generations cannot contain terminal failure information.")
    if manifest["build_status"] == "failed" and manifest["validation_status"] != "pending":
        raise ManifestValidationError("Failed builds must remain validation-pending.")
    if not isinstance(manifest["validation_results"], dict) or not isinstance(manifest["failure"], (dict, type(None))):
        raise ManifestValidationError("Invalid validation or failure information.")
    results = manifest["validation_results"]
    required_checks = {"collection_exists", "collection_count", "embedding_dimension", "ids_unique", "metadata_valid", "source_coverage_valid"}
    if manifest["validation_status"] == "passed":
        if set(results) != required_checks | {"completed_at"} or any(results[key] is not True for key in required_checks - {"collection_count", "embedding_dimension"}):
            raise ManifestValidationError("Passed validation is missing successful required checks.")
        if (isinstance(results.get("collection_count"), bool) or not isinstance(results.get("collection_count"), int)
                or isinstance(results.get("embedding_dimension"), bool) or not isinstance(results.get("embedding_dimension"), int)
                or results.get("collection_count") != manifest["chunk_count"] or results.get("embedding_dimension") != dimension
                or not _is_timestamp(results.get("completed_at"))):
            raise ManifestValidationError("Passed validation result values contradict the manifest.")
    if manifest["validation_status"] == "failed" and (set(results) != {"status", "failure_code", "started_at", "completed_at"}
            or results.get("status") != "failed" or not _valid_code(results.get("failure_code"))
            or not _is_timestamp(results.get("started_at")) or not _is_timestamp(results.get("completed_at"))):
        raise ManifestValidationError("Failed validation requires a sanitized failure code.")
    if manifest["validation_status"] == "pending":
        if results and (set(results) != {"status", "started_at"} or results.get("status") != "running" or not _is_timestamp(results.get("started_at"))):
            raise ManifestValidationError("Pending validation has an invalid or terminal attempt state.")
    if manifest["failure"] is not None:
        if set(manifest["failure"]) != {"code"} or not _valid_code(manifest["failure"].get("code")):
            raise ManifestValidationError("Failure information contains unsupported or unsanitized fields.")
    return manifest


def _is_timestamp(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def validate_manifest(manifest_or_path: Mapping | str | os.PathLike[str], *, expected_generation_id: str | None = None) -> dict:
    """Validate manifest structure without importing or initializing Chroma."""
    if isinstance(manifest_or_path, Mapping):
        manifest = dict(manifest_or_path)
    else:
        manifest_path = Path(manifest_or_path)
        if expected_generation_id is None:
            expected_generation_id = manifest_path.parent.name
        try:
            with manifest_path.open("r", encoding="utf-8") as stream:
                manifest = json.load(stream)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ManifestValidationError("Manifest is missing, unreadable, or malformed JSON.") from exc
    return _validate_manifest_data(manifest, expected_generation_id=expected_generation_id)


def _atomic_write_manifest(generation_path: Path, manifest: dict) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=generation_path,
            prefix=".manifest-", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(manifest, temporary, sort_keys=True, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, generation_path / MANIFEST_NAME)
    except OSError as exc:
        raise StagingBuildError("Unable to atomically write the staging manifest.") from exc
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass


def _write_manifest(generation_path: Path, manifest: dict) -> None:
    manifest["updated_at"] = _now()
    _validate_manifest_data(manifest, expected_generation_id=generation_path.name)
    _atomic_write_manifest(generation_path, manifest)


def _create_manifest(
    generation_path: Path, *, collection_name: str, model_identifier: str,
    chunking: Mapping | None, metadata_schema_version: int, sources: Sequence[Mapping],
    chunk_count: int, model_revision: str | None,
) -> dict:
    source_rows = [dict(source) for source in sources]
    outcomes = {status: sum(row.get("status") == status for row in source_rows) for status in SOURCE_STATUSES}
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generation_id": generation_path.name,
        "created_at": _now(),
        "updated_at": _now(),
        "build_status": "building",
        "processing_status": "pending",
        "validation_status": "pending",
        "collection_name": collection_name,
        "source_document_count": len(source_rows),
        "chunk_count": chunk_count,
        "chunking": dict(chunking or {"schema_version": CHUNKING_SCHEMA_VERSION, "implementation": "unspecified"}),
        "embedding": {"model_identifier": model_identifier, "model_revision": model_revision or "unknown", "dimension": None},
        "chroma_version": _package_version("chromadb"),
        "metadata_schema_version": metadata_schema_version,
        "sources": source_rows,
        "source_processing_outcomes": outcomes,
        "validation_results": {},
        "failure": None,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def snapshot_source_files(source_root: str | os.PathLike[str]) -> dict[str, str]:
    """Return normalized relative paths and hashes for files under the source root."""
    from backend.acquisition import managed_path

    root = Path(source_root).resolve(strict=True)
    snapshot: dict[str, str] = {}
    files = sorted(
        (item for item in root.rglob("*") if item.is_file() and not managed_path(item.relative_to(root).as_posix())),
        key=lambda item: item.as_posix().casefold(),
    )
    for source in files:
        resolved = source.resolve(strict=True)
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise StagingBuildError("A source resolves outside the source root.") from exc
        _safe_relative_path(relative)
        digest = hashlib.sha256()
        try:
            with resolved.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as exc:
            raise StagingBuildError("Unable to hash a source document.") from exc
        if relative in snapshot:
            raise StagingBuildError("Duplicate normalized source path.")
        snapshot[relative] = digest.hexdigest()
    return snapshot


def discover_source_paths(source_root: str | os.PathLike[str]) -> list[str]:
    """Discover source paths without parsing or hashing content."""
    from backend.acquisition import managed_path

    root = Path(source_root).resolve(strict=True)
    paths: list[str] = []
    for item in root.rglob("*"):
        if item.is_file() and not managed_path(item.relative_to(root).as_posix()):
            try:
                relative = item.relative_to(root).as_posix()
            except ValueError as exc:
                raise StagingBuildError("A source path escaped its root.") from exc
            _safe_relative_path(relative)
            paths.append(relative)
    return sorted(set(paths), key=str.casefold)


def _refresh_outcome_counts(manifest: dict) -> None:
    counts = {status: 0 for status in SOURCE_STATUSES}
    for source in manifest["sources"]:
        counts[source["status"]] += 1
    manifest["source_processing_outcomes"] = counts


def create_staging_generation(
    *, staging_target: str | os.PathLike[str], source_root: str | os.PathLike[str],
    collection_name: str, embedding_model: str, chunking: Mapping,
    model_revision: str | None = None,
    metadata_schema_version: int = METADATA_SCHEMA_VERSION,
    documents: Sequence[object] | None = None,
    active_path: str | os.PathLike[str] | None = None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> Path:
    """Create an initial manifest; v2 requires fully prepared records first.

    V1 retains its existing pre-parsing lifecycle. V2 records are validated
    before any generation write and again at the persistence boundary.
    """
    require_metadata_schema(metadata_schema_version)
    if metadata_schema_version == 2 or documents is not None:
        validate_document_set(documents, metadata_schema_version)
    target = validate_staging_target(staging_target, active_path=active_path, protected_roots=protected_roots)
    source_rows = [{
        "path": path, "sha256": None, "classification": None, "status": "pending",
        "outcome_code": None, "chunks_before_filter": None, "chunks_filtered": None,
        "chunks_indexed": None, "failure_code": None,
    } for path in discover_source_paths(source_root)]
    if metadata_schema_version == 2:
        known_sources = {row["path"] for row in source_rows}
        if not set(validate_document_set(documents, 2)).issubset(known_sources):
            raise ManifestValidationError("Record source is absent from the source inventory.")
    manifest = _create_manifest(
        target, collection_name=collection_name, model_identifier=embedding_model,
        chunking=chunking, metadata_schema_version=metadata_schema_version,
        sources=source_rows, chunk_count=None, model_revision=model_revision,
    )
    _validate_manifest_data(manifest, expected_generation_id=target.name)
    try:
        target.mkdir()
    except FileExistsError as exc:
        raise StagingTargetError("The staging target was created concurrently; refusing reuse.") from exc
    except OSError as exc:
        raise StagingBuildError("Unable to create the staging generation directory.") from exc
    try:
        _atomic_write_manifest(target, manifest)
    except StagingBuildError:
        # The new generation is retained even if its first manifest write fails.
        raise
    return target


class SourceOutcomeTracker:
    """Persist safe per-file processing progress in the generation manifest."""

    def __init__(self, generation_path: str | os.PathLike[str]):
        self.path = Path(generation_path)
        self.manifest = validate_manifest(self.path / MANIFEST_NAME, expected_generation_id=self.path.name)

    def _save(self) -> None:
        _refresh_outcome_counts(self.manifest)
        _write_manifest(self.path, self.manifest)

    def start_processing(self) -> None:
        self.manifest["processing_status"] = "running"
        self._save()

    def reload(self) -> None:
        self.manifest = validate_manifest(self.path / MANIFEST_NAME, expected_generation_id=self.path.name)

    def set_hashes(self, hashes: Mapping[str, str]) -> None:
        if set(hashes) != {source["path"] for source in self.manifest["sources"]}:
            raise StagingBuildError("Source discovery changed after generation initialization.")
        for source in self.manifest["sources"]:
            digest = hashes[source["path"]]
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise StagingBuildError("Invalid source hash snapshot.")
            source["sha256"] = digest
        self._save()

    def record(self, source_path: str, *, classification: str | None, status: str,
               outcome_code: str, chunks_before_filter: int | None = None,
               chunks_filtered: int | None = None, chunks_indexed: int | None = None,
               failure_code: str | None = None) -> None:
        normalized = _safe_relative_path(source_path.replace("\\", "/"))
        source = next((entry for entry in self.manifest["sources"] if entry["path"] == normalized), None)
        if source is None or source["status"] != "pending":
            raise StagingBuildError("Unknown or already completed source outcome.")
        source.update({
            "classification": classification, "status": status, "outcome_code": outcome_code,
            "chunks_before_filter": chunks_before_filter, "chunks_filtered": chunks_filtered,
            "chunks_indexed": chunks_indexed, "failure_code": failure_code,
        })
        self._save()

    def finish_processing(self, chunk_count: int) -> None:
        if self.manifest["source_processing_outcomes"]["pending"]:
            raise StagingBuildError("Source processing cannot finish while files remain pending.")
        indexed_sum = sum(source["chunks_indexed"] or 0 for source in self.manifest["sources"])
        if indexed_sum != chunk_count:
            raise StagingBuildError("Indexed chunk total does not match per-source outcomes.")
        self.manifest["processing_status"] = "succeeded"
        self.manifest["chunk_count"] = chunk_count
        self._save()

    def verify_unchanged_sources(self, source_root: str | os.PathLike[str], expected_hashes: Mapping[str, str]) -> None:
        if dict(expected_hashes) != snapshot_source_files(source_root):
            raise StagingBuildError("Source inventory changed during document processing.")

    def fail_processing(self, code: str) -> None:
        self.manifest["processing_status"] = "failed"
        self.manifest["build_status"] = "failed"
        self.manifest["validation_status"] = "pending"
        self.manifest["failure"] = {"code": code}
        self._save()

    def fail_build(self, code: str = "build_error") -> None:
        self.manifest["build_status"] = "failed"
        self.manifest["validation_status"] = "pending"
        self.manifest["failure"] = {"code": code}
        self._save()


def _create_persistent_client(path: Path):
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    return chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))


def _check_generation_path(
    generation_path: str | os.PathLike[str], *, active_path: str | os.PathLike[str] | None,
    protected_roots: Iterable[str | os.PathLike[str]] | None,
) -> Path:
    if active_path is None:
        try:
            active_path = get_settings().chroma_directory
        except Exception as exc:
            raise StagingTargetError("The active database path could not be resolved.") from exc
    if protected_roots is None:
        protected_roots = (PROJECT_ROOT, BACKUP_ROOT, REHEARSAL_ROOT)
    path = _canonical_path(generation_path)
    active = _canonical_path(active_path)
    protected = [_canonical_path(root) for root in protected_roots]
    _assert_no_reparse_ancestors(path)
    if any(_paths_overlap(path, item) for item in (active, *protected)):
        raise StagingTargetError("The generation overlaps a protected database path.")
    return path


def build_staging_index(
    *, generation_path: str | os.PathLike[str],
    documents: Sequence[object],
    embedding_factory: Callable[[], object],
    active_path: str | os.PathLike[str] | None = None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    client_factory: Callable[[Path], object] | None = None,
) -> StagingBuildResult:
    """Write chunks into an initialized generation; never activates or cleans it."""
    if not callable(embedding_factory):
        raise TypeError("embedding_factory must be callable.")
    if not documents:
        raise ValueError("At least one prepared document is required.")
    generation_path = _check_generation_path(generation_path, active_path=active_path, protected_roots=protected_roots)
    manifest = validate_manifest(generation_path / MANIFEST_NAME, expected_generation_id=generation_path.name)
    collection_name = manifest["collection_name"]
    if manifest["build_status"] != "building" or manifest["processing_status"] != "succeeded":
        raise StagingBuildError("Generation is not ready for index construction.")
    if manifest["chunk_count"] != len(documents):
        raise StagingBuildError("Generation chunk count does not match the prepared documents.")
    if (generation_path / "chroma").exists():
        raise StagingBuildError("A Chroma directory already exists; generation reuse is refused.")

    validate_document_set(
        documents, manifest["metadata_schema_version"],
        {source["path"]: source["chunks_indexed"] for source in manifest["sources"] if source["chunks_indexed"]},
    )

    try:
        _assert_no_reparse_ancestors(generation_path)
        chroma_path = generation_path / "chroma"
        chroma_path.mkdir()
        embeddings = embedding_factory()
        client = (client_factory or _create_persistent_client)(chroma_path)
        collection = client.create_collection(name=collection_name)
        texts = [str(document.page_content) for document in documents]
        metadatas = [dict(document.metadata or {}) for document in documents]
        vectors = embeddings.embed_documents(texts)
        if len(vectors) != len(texts):
            raise ValueError("Embedding count does not match document count.")
        dimensions = {len(vector) for vector in vectors if hasattr(vector, "__len__")}
        if len(dimensions) != 1 or any(not hasattr(vector, "__len__") for vector in vectors):
            raise ValueError("Embedding vectors have inconsistent dimensions.")
        manifest["embedding"]["dimension"] = dimensions.pop()
        ids = [f"doc_{index}" for index in range(len(texts))]
        collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=vectors)
        count = collection.count()
        if count != len(texts):
            raise ValueError("Staging collection count does not match prepared document count.")
        manifest["build_status"] = "succeeded"
        _write_manifest(generation_path, manifest)
        return StagingBuildResult(generation_path, collection_name, count)
    except Exception as exc:
        manifest["build_status"] = "failed"
        manifest["validation_status"] = "pending"
        manifest["failure"] = {"code": "build_error"}
        try:
            _write_manifest(generation_path, manifest)
        except StagingBuildError as manifest_exc:
            raise StagingBuildError("Build failed and its manifest could not record the failure.") from manifest_exc
        if isinstance(exc, StagingTargetError):
            raise
        raise StagingBuildError(f"Staging build failed ({type(exc).__name__}); generation retained.") from exc


def validate_staging_generation(
    generation_path: str | os.PathLike[str], *,
    active_path: str | os.PathLike[str] | None = None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    client_factory: Callable[[Path], object] | None = None,
    batch_size: int = 256,
) -> dict:
    """Validate a manifest and scan its Chroma store in bounded pages.

    The generation must remain immutable for the duration of validation.
    Chroma offset pagination does not provide snapshot isolation.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    path = _check_generation_path(generation_path, active_path=active_path, protected_roots=protected_roots)
    manifest_path = path / MANIFEST_NAME
    manifest = validate_manifest(manifest_path, expected_generation_id=path.name)
    if manifest["build_status"] != "succeeded":
        raise ManifestValidationError("Only successfully built generations can be validated.")
    validation_started_at = _now()
    manifest["validation_results"] = {"status": "running", "started_at": validation_started_at}
    _write_manifest(path, manifest)
    try:
        chroma_path = path / "chroma"
        if not chroma_path.is_dir() or _has_reparse_point(chroma_path):
            raise ManifestValidationError("Staging Chroma directory is missing or unsafe.")
        client = (client_factory or _create_persistent_client)(chroma_path)
        collection = client.get_collection(manifest["collection_name"])
        count = collection.count()
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ManifestValidationError("Staging collection returned an invalid count.")
        if count != manifest["chunk_count"]:
            raise ManifestValidationError("Staging collection count does not match the manifest.")
        if count == 0:
            raise ManifestValidationError("Staging collection must not be empty.")

        seen_ids: set[str] = set()
        stored_sources: dict[str, int] = {}
        processed_count = 0
        expected_dim = manifest["embedding"].get("dimension")
        for offset in range(0, count, batch_size):
            expected_page_size = min(batch_size, count - offset)
            rows = collection.get(
                limit=batch_size, offset=offset,
                include=["embeddings", "metadatas"],
            )
            if not isinstance(rows, Mapping):
                raise ManifestValidationError("Staging collection returned an invalid page.")
            ids = rows.get("ids")
            embeddings = rows.get("embeddings")
            metadatas = rows.get("metadatas")
            if ids is None or embeddings is None or metadatas is None:
                raise ManifestValidationError("Staging collection page is missing required fields.")
            if any(
                isinstance(items, (str, bytes, Mapping))
                or not hasattr(items, "__len__")
                or not hasattr(items, "__iter__")
                for items in (ids, embeddings, metadatas)
            ):
                raise ManifestValidationError("Staging collection page fields are malformed.")
            try:
                page_lengths = (len(ids), len(embeddings), len(metadatas))
            except TypeError as exc:
                raise ManifestValidationError("Staging collection page fields are malformed.") from exc
            if page_lengths != (expected_page_size,) * 3:
                raise ManifestValidationError("Staging collection returned an incomplete or inconsistent page.")

            for record_id, vector, metadata in zip(ids, embeddings, metadatas):
                if not isinstance(record_id, str) or not record_id:
                    raise ManifestValidationError("Staging collection contains an invalid record ID.")
                if record_id in seen_ids:
                    raise ManifestValidationError("Staging collection contains duplicate record IDs.")
                seen_ids.add(record_id)

                try:
                    vector_valid = (
                        not isinstance(vector, (str, bytes, Mapping))
                        and hasattr(vector, "__len__")
                        and len(vector) == expected_dim
                        and all(
                            not isinstance(value, bool)
                            and isinstance(value, numbers.Real)
                            and math.isfinite(float(value))
                            for value in vector
                        )
                    )
                except (TypeError, ValueError, OverflowError):
                    vector_valid = False
                if not vector_valid:
                    raise ManifestValidationError("Stored embedding dimensions or values are invalid.")

                source_path = validate_metadata_source(metadata, manifest["metadata_schema_version"])
                stored_sources[source_path] = stored_sources.get(source_path, 0) + 1
            processed_count += page_lengths[0]

        if processed_count != count or len(seen_ids) != count:
            raise ManifestValidationError("Processed record count does not match the collection count.")
        final_count = collection.count()
        if isinstance(final_count, bool) or not isinstance(final_count, int) or final_count != count:
            raise ManifestValidationError("Staging collection count changed during validation.")
        expected_sources = {source["path"]: source["chunks_indexed"] for source in manifest["sources"] if source["chunks_indexed"]}
        if stored_sources != expected_sources:
            raise ManifestValidationError("Stored source coverage does not match the manifest inventory.")
        manifest["validation_results"] = {
            "collection_exists": True, "collection_count": count,
            "embedding_dimension": expected_dim, "ids_unique": True,
            "metadata_valid": True, "source_coverage_valid": True,
            "completed_at": _now(),
        }
        manifest["validation_status"] = "passed"
        _write_manifest(path, manifest)
        return manifest
    except Exception as exc:
        manifest["validation_status"] = "failed"
        manifest["validation_results"] = {
            "status": "failed", "failure_code": type(exc).__name__,
            "started_at": validation_started_at, "completed_at": _now(),
        }
        try:
            _write_manifest(path, manifest)
        except StagingBuildError as manifest_exc:
            raise StagingBuildError("Validation failed and its manifest could not record the result.") from manifest_exc
        if isinstance(exc, ManifestValidationError):
            raise
        raise ManifestValidationError(f"Staging validation failed ({type(exc).__name__}).") from exc
