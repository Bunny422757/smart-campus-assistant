"""Standalone, non-activating active-generation pointer utilities.

This module validates pointer and filesystem metadata only. It never imports
FastAPI, Chroma, embedding libraries, or the runtime vector-store provider.
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import re
import stat
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, Iterator, Mapping


POINTER_FILENAME = "active-generation.json"
POINTER_SCHEMA_VERSION = 1
PROPOSED_INDEX_ROOT = Path(r"C:\SCA-Indexes")
GENERATION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
MAX_POINTER_BYTES = 16 * 1024
DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
LOCK_FILENAME = ".active-generation.lock"

_MODULE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTECTED_ROOTS = (
    _MODULE_ROOT,
    _MODULE_ROOT / "vector_db_dir",
)
if os.name == "nt":
    DEFAULT_PROTECTED_ROOTS += (Path(r"C:\SCA-Backups\chroma"), Path(r"C:\SCA-Restore-Rehearsal"))


class GenerationPointerError(ValueError):
    """Base class for sanitized pointer and path failures."""

    code = "generation_pointer_error"


class PointerNotFoundError(GenerationPointerError):
    code = "pointer_not_found"


class PointerSchemaError(GenerationPointerError):
    code = "pointer_schema_invalid"


class PointerIntegrityError(GenerationPointerError):
    code = "pointer_integrity_invalid"


class PointerPathError(GenerationPointerError):
    code = "pointer_path_invalid"


class GenerationDirectoryNotFoundError(PointerPathError):
    code = "generation_directory_missing"


class StalePointerRevisionError(GenerationPointerError):
    code = "pointer_revision_stale"


class PointerWriteError(GenerationPointerError):
    code = "pointer_write_failed"


class PointerLockTimeoutError(GenerationPointerError):
    code = "pointer_lock_timeout"


@dataclass(frozen=True, slots=True)
class GenerationReference:
    generation_id: str
    path: str

    def __post_init__(self) -> None:
        _validate_reference_fields(self.generation_id, self.path)


@dataclass(frozen=True, slots=True)
class ActiveGenerationPointer:
    schema_version: int
    revision: int
    current: GenerationReference
    previous: GenerationReference | None
    updated_at: str
    content_sha256: str

    @classmethod
    def create(
        cls,
        *,
        revision: int,
        current: GenerationReference,
        previous: GenerationReference | None = None,
        updated_at: str | None = None,
    ) -> "ActiveGenerationPointer":
        payload = {
            "schema_version": POINTER_SCHEMA_VERSION,
            "revision": revision,
            "current": _reference_to_dict(current),
            "previous": _reference_to_dict(previous) if previous else None,
            "updated_at": updated_at or _utc_now(),
        }
        pointer = _pointer_from_payload({
            **payload,
            "content_sha256": hashlib.sha256(_canonical_json(payload)).hexdigest(),
        })
        return pointer


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _canonical_json(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def _reference_to_dict(reference: GenerationReference | None) -> dict[str, str] | None:
    if reference is None:
        return None
    return {"generation_id": reference.generation_id, "path": reference.path}


def _validate_reference_fields(generation_id: object, relative_path: object) -> None:
    if not isinstance(generation_id, str) or not GENERATION_ID_PATTERN.fullmatch(generation_id):
        raise PointerSchemaError("Generation reference has an invalid identifier.")
    if not isinstance(relative_path, str) or not relative_path or "\\" in relative_path:
        raise PointerPathError("Generation reference path must be normalized POSIX-relative text.")
    if ":" in relative_path or relative_path.startswith("/"):
        raise PointerPathError("Generation reference path must be relative and unqualified.")
    posix_path = PurePosixPath(relative_path)
    if posix_path.is_absolute() or posix_path.as_posix() != relative_path:
        raise PointerPathError("Generation reference path is not normalized.")
    if len(posix_path.parts) != 2 or posix_path.parts[0] != "generations":
        raise PointerPathError("Generation reference must be a direct child of generations/.")
    if any(part in ("", ".", "..") for part in posix_path.parts):
        raise PointerPathError("Generation reference path contains an unsafe component.")
    if posix_path.parts[1] != generation_id:
        raise PointerPathError("Generation reference path does not match its identifier.")


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise PointerSchemaError("Pointer timestamp must be a UTC timestamp string.")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError as exc:
        raise PointerSchemaError("Pointer timestamp is invalid.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise PointerSchemaError("Pointer timestamp must include a UTC timezone.")
    return parsed


def _parse_reference(value: object, *, optional: bool = False) -> GenerationReference | None:
    if value is None and optional:
        return None
    if not isinstance(value, dict) or set(value) != {"generation_id", "path"}:
        raise PointerSchemaError("Pointer generation reference has an invalid shape.")
    return GenerationReference(value["generation_id"], value["path"])


def _pointer_from_payload(payload: object) -> ActiveGenerationPointer:
    if not isinstance(payload, dict):
        raise PointerSchemaError("Pointer document must be a JSON object.")
    required = {"schema_version", "revision", "current", "previous", "updated_at", "content_sha256"}
    if set(payload) != required:
        raise PointerSchemaError("Pointer document has missing or unexpected fields.")
    version = payload["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != POINTER_SCHEMA_VERSION:
        raise PointerSchemaError("Unsupported pointer schema version.")
    revision = payload["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise PointerSchemaError("Pointer revision must be a positive integer.")
    _parse_timestamp(payload["updated_at"])
    current = _parse_reference(payload["current"])
    previous = _parse_reference(payload["previous"], optional=True)
    if previous is not None and (
        previous.generation_id == current.generation_id or previous.path == current.path
    ):
        raise PointerSchemaError("Current and previous generations must be distinct.")
    digest = payload["content_sha256"]
    if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
        raise PointerIntegrityError("Pointer checksum has an invalid format.")
    unsigned = {key: value for key, value in payload.items() if key != "content_sha256"}
    expected_digest = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    if digest != expected_digest:
        raise PointerIntegrityError("Pointer checksum does not match its contents.")
    return ActiveGenerationPointer(
        schema_version=version,
        revision=revision,
        current=current,
        previous=previous,
        updated_at=payload["updated_at"],
        content_sha256=digest,
    )


def _pointer_to_payload(pointer: ActiveGenerationPointer) -> dict[str, object]:
    return {
        "schema_version": pointer.schema_version,
        "revision": pointer.revision,
        "current": _reference_to_dict(pointer.current),
        "previous": _reference_to_dict(pointer.previous),
        "updated_at": pointer.updated_at,
        "content_sha256": pointer.content_sha256,
    }


def _has_reparse_point(path: Path) -> bool:
    try:
        details = path.lstat()
    except OSError:
        return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    attributes = getattr(details, "st_file_attributes", 0)
    return path.is_symlink() or bool(attributes & reparse_flag)


def _assert_no_reparse_ancestors(path: Path) -> None:
    for component in (path, *path.parents):
        if _has_reparse_point(component):
            raise PointerPathError("Pointer paths through symlinks or reparse points are not accepted.")


def _canonical_directory(path_value: str | os.PathLike[str], *, must_exist: bool) -> Path:
    raw = os.fspath(path_value)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise PointerPathError("A valid absolute directory path is required.")
    windows_path = PureWindowsPath(raw)
    if windows_path.drive.startswith("\\") or raw.startswith(("\\\\", "//")):
        raise PointerPathError("Network and UNC paths are not accepted for the index root.")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        raise PointerPathError("Index and protected roots must be absolute paths.")
    _assert_no_reparse_ancestors(candidate)
    try:
        canonical = candidate.resolve(strict=must_exist)
    except (OSError, RuntimeError, ValueError) as exc:
        raise PointerPathError("A configured directory path could not be resolved safely.") from exc
    if must_exist and not canonical.is_dir():
        raise PointerPathError("Configured index paths must be directories.")
    return canonical


def _path_key(path: Path) -> tuple[str, str]:
    value = os.fspath(path)
    if os.name == "nt":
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


def _all_protected_roots(
    extra: Iterable[str | os.PathLike[str]] | None,
    active_database_path: str | os.PathLike[str] | None = None,
    backup_root: str | os.PathLike[str] | None = None,
    restoration_rehearsal_root: str | os.PathLike[str] | None = None,
    staging_roots: Iterable[str | os.PathLike[str]] | None = None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None = None,
) -> tuple[Path, ...]:
    roots: list[Path] = []
    configured = tuple(
        root for root in (active_database_path, backup_root, restoration_rehearsal_root)
        if root is not None
    )
    supplied = (*configured, *(staging_roots or ()), *(additional_protected_paths or ()), *(extra or ()))
    for root in (*DEFAULT_PROTECTED_ROOTS, *supplied):
        roots.append(_canonical_directory(root, must_exist=False))
    return tuple(roots)


def _validate_lock_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise PointerPathError("Lock timeout must be a finite non-negative number.")
    value = float(timeout)
    if not (value >= 0.0 and value < float("inf")):
        raise PointerPathError("Lock timeout must be a finite non-negative number.")
    return value


def _try_lock(descriptor: int) -> bool:
    if os.name == "nt":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if getattr(exc, "winerror", None) in (32, 33, 36) or exc.errno in (11, 13, 36):
                return False
            raise
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _unlock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def _pointer_writer_lock(index_root: Path, timeout: float) -> Iterator[None]:
    """Coordinate writers through a persistent lock file; never unlink it."""
    lock_path = index_root / LOCK_FILENAME
    _assert_no_reparse_ancestors(lock_path)
    if lock_path.exists() and not lock_path.is_file():
        raise PointerPathError("Pointer lock path must be a regular file.")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise PointerWriteError("Pointer writer lock could not be opened.") from exc
    locked = False
    deadline = time.monotonic() + timeout
    try:
        if os.fstat(descriptor).st_size == 0:
            # The Windows CRT byte-range lock targets byte zero. Concurrent
            # initializers may both write this same harmless sentinel byte.
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.write(descriptor, b"\0")
            os.fsync(descriptor)
        while True:
            try:
                locked = _try_lock(descriptor)
            except OSError as exc:
                raise PointerWriteError("Pointer writer lock could not be acquired.") from exc
            if locked:
                break
            if time.monotonic() >= deadline:
                raise PointerLockTimeoutError("Timed out waiting for the pointer writer lock.")
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        yield
    finally:
        try:
            if locked:
                _unlock(descriptor)
        finally:
            os.close(descriptor)


def validate_index_root(
    index_root: str | os.PathLike[str], *,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    active_database_path: str | os.PathLike[str] | None = None,
    backup_root: str | os.PathLike[str] | None = None,
    restoration_rehearsal_root: str | os.PathLike[str] | None = None,
    staging_roots: Iterable[str | os.PathLike[str]] | None = None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None = None,
) -> Path:
    """Validate an existing trusted root without creating or opening data stores."""
    root = _canonical_directory(index_root, must_exist=True)
    protected = _all_protected_roots(
        protected_roots, active_database_path, backup_root,
        restoration_rehearsal_root, staging_roots, additional_protected_paths,
    )
    if any(_paths_overlap(root, item) for item in protected):
        raise PointerPathError("Index root overlaps a protected project or data root.")
    generations = root / "generations"
    _assert_no_reparse_ancestors(generations)
    if not generations.is_dir():
        raise PointerPathError("The index root must contain an existing generations directory.")
    return root


def validate_generation_reference(
    index_root: str | os.PathLike[str],
    reference: GenerationReference,
    *,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    active_database_path: str | os.PathLike[str] | None = None,
    backup_root: str | os.PathLike[str] | None = None,
    restoration_rehearsal_root: str | os.PathLike[str] | None = None,
    staging_roots: Iterable[str | os.PathLike[str]] | None = None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None = None,
) -> Path:
    """Resolve a reference to an existing direct-child generation directory."""
    _validate_reference_fields(reference.generation_id, reference.path)
    root = validate_index_root(
        index_root, protected_roots=protected_roots,
        active_database_path=active_database_path,
        backup_root=backup_root,
        restoration_rehearsal_root=restoration_rehearsal_root,
        staging_roots=staging_roots,
        additional_protected_paths=additional_protected_paths,
    )
    expected = root.joinpath(*PurePosixPath(reference.path).parts)
    _assert_no_reparse_ancestors(expected)
    if not expected.exists():
        raise GenerationDirectoryNotFoundError("Referenced generation directory is missing.")
    try:
        resolved = expected.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise PointerPathError("Referenced generation directory is missing or unresolved.") from exc
    if not resolved.is_dir() or resolved.name != reference.generation_id:
        raise PointerPathError("Referenced generation directory does not match its identifier.")
    generations_root = (root / "generations").resolve(strict=True)
    if resolved.parent != generations_root:
        raise PointerPathError("Referenced generation is not a direct child of generations/.")
    protected = _all_protected_roots(
        protected_roots, active_database_path, backup_root,
        restoration_rehearsal_root, staging_roots, additional_protected_paths,
    )
    if any(_paths_overlap(resolved, item) for item in protected):
        raise PointerPathError("Referenced generation overlaps a protected data root.")
    return resolved


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise PointerSchemaError("Pointer JSON contains duplicate object keys.")
        result[key] = value
    return result


def _pointer_file(index_root: Path, pointer_path: str | os.PathLike[str] | None) -> Path:
    expected = index_root / POINTER_FILENAME
    if pointer_path is None:
        return expected
    candidate = Path(pointer_path)
    if not candidate.is_absolute():
        raise PointerPathError("Pointer file path must be absolute.")
    try:
        resolved_parent = candidate.parent.resolve(strict=True)
        if resolved_parent != index_root or candidate.name != POINTER_FILENAME:
            raise PointerPathError("Pointer file must be active-generation.json in the index root.")
    except (OSError, RuntimeError, ValueError) as exc:
        raise PointerPathError("Pointer file path could not be resolved safely.") from exc
    return expected


def read_pointer(
    index_root: str | os.PathLike[str], *,
    pointer_path: str | os.PathLike[str] | None = None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    active_database_path: str | os.PathLike[str] | None = None,
    backup_root: str | os.PathLike[str] | None = None,
    restoration_rehearsal_root: str | os.PathLike[str] | None = None,
    staging_roots: Iterable[str | os.PathLike[str]] | None = None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None = None,
) -> ActiveGenerationPointer:
    """Read and validate the pointer; never scans temp files or falls back."""
    root = validate_index_root(
        index_root, protected_roots=protected_roots,
        active_database_path=active_database_path,
        backup_root=backup_root,
        restoration_rehearsal_root=restoration_rehearsal_root,
        staging_roots=staging_roots,
        additional_protected_paths=additional_protected_paths,
    )
    target = _pointer_file(root, pointer_path)
    _assert_no_reparse_ancestors(target)
    if not target.is_file():
        raise PointerNotFoundError("Active-generation pointer is missing.")
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise PointerNotFoundError("Active-generation pointer could not be read.") from exc
    if len(raw) > MAX_POINTER_BYTES:
        raise PointerSchemaError("Pointer document exceeds the maximum supported size.")
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
    except GenerationPointerError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PointerSchemaError("Pointer document is not valid UTF-8 JSON.") from exc
    pointer = _pointer_from_payload(document)
    validate_generation_reference(
        root, pointer.current, protected_roots=protected_roots,
        active_database_path=active_database_path,
        backup_root=backup_root,
        restoration_rehearsal_root=restoration_rehearsal_root,
        staging_roots=staging_roots,
        additional_protected_paths=additional_protected_paths,
    )
    if pointer.previous is not None:
        validate_generation_reference(
            root, pointer.previous, protected_roots=protected_roots,
            active_database_path=active_database_path,
            backup_root=backup_root,
            restoration_rehearsal_root=restoration_rehearsal_root,
            staging_roots=staging_roots,
            additional_protected_paths=additional_protected_paths,
        )
    return pointer


def write_pointer(
    index_root: str | os.PathLike[str],
    pointer: ActiveGenerationPointer,
    *,
    expected_revision: int | None,
    protected_roots: Iterable[str | os.PathLike[str]] | None = None,
    active_database_path: str | os.PathLike[str] | None = None,
    backup_root: str | os.PathLike[str] | None = None,
    restoration_rehearsal_root: str | os.PathLike[str] | None = None,
    staging_roots: Iterable[str | os.PathLike[str]] | None = None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None = None,
    lock_timeout: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
) -> ActiveGenerationPointer:
    """Atomically write a revision under a bounded cross-process writer lock.

    The persistent lock file is intentionally never removed. This coordinates
    pointer writers only; it does not activate or restart any runtime.
    """
    timeout = _validate_lock_timeout(lock_timeout)
    root = validate_index_root(
        index_root, protected_roots=protected_roots,
        active_database_path=active_database_path,
        backup_root=backup_root,
        restoration_rehearsal_root=restoration_rehearsal_root,
        staging_roots=staging_roots,
        additional_protected_paths=additional_protected_paths,
    )
    with _pointer_writer_lock(root, timeout):
        return _write_pointer_locked(
            root, pointer, expected_revision=expected_revision,
            protected_roots=protected_roots,
            active_database_path=active_database_path,
            backup_root=backup_root,
            restoration_rehearsal_root=restoration_rehearsal_root,
            staging_roots=staging_roots,
            additional_protected_paths=additional_protected_paths,
        )


def _write_pointer_locked(
    root: Path,
    pointer: ActiveGenerationPointer,
    *,
    expected_revision: int | None,
    protected_roots: Iterable[str | os.PathLike[str]] | None,
    active_database_path: str | os.PathLike[str] | None,
    backup_root: str | os.PathLike[str] | None,
    restoration_rehearsal_root: str | os.PathLike[str] | None,
    staging_roots: Iterable[str | os.PathLike[str]] | None,
    additional_protected_paths: Iterable[str | os.PathLike[str]] | None,
) -> ActiveGenerationPointer:
    target = root / POINTER_FILENAME
    _assert_no_reparse_ancestors(target)
    payload = _pointer_to_payload(pointer)
    validated = _pointer_from_payload(payload)
    validation_args = {
        "protected_roots": protected_roots,
        "active_database_path": active_database_path,
        "backup_root": backup_root,
        "restoration_rehearsal_root": restoration_rehearsal_root,
        "staging_roots": staging_roots,
        "additional_protected_paths": additional_protected_paths,
    }
    validate_generation_reference(root, validated.current, **validation_args)
    if validated.previous is not None:
        validate_generation_reference(root, validated.previous, **validation_args)

    if target.exists():
        current = read_pointer(root, **validation_args)
        if expected_revision is None or current.revision != expected_revision:
            raise StalePointerRevisionError("Pointer revision changed before the requested update.")
        if validated.revision != current.revision + 1 or validated.previous != current.current:
            raise PointerSchemaError("Updated pointer must increment revision and retain the previous current generation.")
    else:
        if expected_revision is not None or validated.revision != 1 or validated.previous is not None:
            raise StalePointerRevisionError("Initial pointer must use revision 1 with no previous generation.")

    encoded = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    temporary = root / f".{POINTER_FILENAME}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(temporary, flags, 0o600)
        try:
            remaining = memoryview(encoded)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("Pointer write made no progress.")
                remaining = remaining[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, target)
    except OSError as exc:
        # Deliberately retain any temporary file for inspection/recovery.
        raise PointerWriteError("Atomic pointer write failed; no temporary file was removed.") from exc
    return validated
