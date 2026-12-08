"""Build a complete, generation-bound runtime from a resolved descriptor.

This module deliberately does not resolve pointers or import FastAPI, Chroma,
Hugging Face, LangChain Chroma, or the application router. Concrete runtime
dependencies are supplied through factories by a future integration layer.
"""

from __future__ import annotations

import math
import numbers
import os
import stat
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from backend.generation_manager import GenerationDescriptor
from backend.generation_pointer import GenerationReference, validate_generation_reference
from backend.index_builder import MANIFEST_NAME, validate_manifest
from backend.metadata_versions import require_metadata_schema, validate_metadata_source


@dataclass(frozen=True, slots=True)
class RuntimeRequirements:
    collection_name: str
    embedding_model_identifier: str
    embedding_model_revision: str
    embedding_dimension: int
    metadata_schema_version: int
    active_database_path: Path
    required_metadata_fields: tuple[str, ...] = ("source", "doc_type")
    sample_size: int = 4
    protected_roots: tuple[Path, ...] = ()
    backup_root: Path | None = None
    restoration_rehearsal_root: Path | None = None
    staging_roots: tuple[Path, ...] = ()
    additional_protected_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.required_metadata_fields, tuple):
            object.__setattr__(self, "required_metadata_fields", tuple(self.required_metadata_fields))
        if not isinstance(self.active_database_path, Path):
            object.__setattr__(self, "active_database_path", Path(self.active_database_path))
        if not isinstance(self.protected_roots, tuple):
            object.__setattr__(self, "protected_roots", tuple(Path(path) for path in self.protected_roots))
        if self.backup_root is not None and not isinstance(self.backup_root, Path):
            object.__setattr__(self, "backup_root", Path(self.backup_root))
        if self.restoration_rehearsal_root is not None and not isinstance(self.restoration_rehearsal_root, Path):
            object.__setattr__(self, "restoration_rehearsal_root", Path(self.restoration_rehearsal_root))
        for name in ("staging_roots", "additional_protected_paths"):
            value = getattr(self, name)
            if not isinstance(value, tuple):
                object.__setattr__(self, name, tuple(Path(path) for path in value))
        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("Runtime collection name must be non-empty.")
        if not isinstance(self.embedding_model_identifier, str) or not self.embedding_model_identifier.strip():
            raise ValueError("Runtime embedding model identifier must be non-empty.")
        if not isinstance(self.embedding_model_revision, str) or not self.embedding_model_revision.strip():
            raise ValueError("Runtime embedding model revision must be verified.")
        if self.embedding_model_revision.strip().casefold() in {"unknown", "unverified", "none"}:
            raise ValueError("Runtime embedding model revision must be verified.")
        if isinstance(self.embedding_dimension, bool) or not isinstance(self.embedding_dimension, int) or self.embedding_dimension < 1:
            raise ValueError("Runtime embedding dimension must be a positive integer.")
        require_metadata_schema(self.metadata_schema_version)
        if self.metadata_schema_version == 2 and self.required_metadata_fields == ("source", "doc_type"):
            object.__setattr__(self, "required_metadata_fields", ("source_path", "doc_type"))
        if isinstance(self.metadata_schema_version, bool) or not isinstance(self.metadata_schema_version, int) or self.metadata_schema_version < 1:
            raise ValueError("Runtime metadata schema version must be a positive integer.")
        if isinstance(self.sample_size, bool) or not isinstance(self.sample_size, int) or self.sample_size < 1:
            raise ValueError("Runtime sample size must be a positive integer.")
        if not self.required_metadata_fields or any(
            not isinstance(field, str) or not field.strip() for field in self.required_metadata_fields
        ):
            raise ValueError("Required metadata fields must be non-empty strings.")
        if len(set(self.required_metadata_fields)) != len(self.required_metadata_fields):
            raise ValueError("Required metadata fields must be unique.")


@dataclass(frozen=True, slots=True)
class LoadedEmbeddingIdentity:
    model_identifier: str
    model_revision: str


@dataclass(frozen=True, slots=True)
class RuntimeCheck:
    name: str
    passed: bool
    expected: str | int | None = None
    actual: str | int | None = None


@dataclass(frozen=True, slots=True)
class RuntimeReadiness:
    ready: bool
    checks: tuple[RuntimeCheck, ...]


@dataclass(frozen=True, slots=True)
class GenerationHandle:
    """Frozen references for one generation; contained clients may be mutable."""

    descriptor: GenerationDescriptor
    handle_id: str
    embedding: object
    verified_model_revision: str
    verified_embedding_dimension: int
    chroma_client: object
    collection: object
    vector_store: object
    router: object
    initialized_at: str
    readiness: RuntimeReadiness


class GenerationRuntimeBuildError(RuntimeError):
    """Sanitized outer error retaining original and cleanup failures for callers/tests."""

    def __init__(
        self,
        message: str,
        *,
        original_exception: BaseException,
        cleanup_errors: Sequence[BaseException] = (),
        completed_checks: Sequence[RuntimeCheck] = (),
    ) -> None:
        super().__init__(message)
        self.original_exception = original_exception
        self.cleanup_errors = tuple(cleanup_errors)
        self.completed_checks = tuple(completed_checks)


EmbeddingFactory = Callable[..., object]
EmbeddingInspector = Callable[[object], LoadedEmbeddingIdentity]
ChromaClientFactory = Callable[[Path], object]
VectorStoreFactory = Callable[..., object]
RouterFactory = Callable[[object, GenerationDescriptor], object]
CleanupCallback = Callable[[object], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _is_reparse_point(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    )


def _validate_descriptor(
    descriptor: GenerationDescriptor,
    requirements: RuntimeRequirements,
) -> tuple[Path, int]:
    if not isinstance(descriptor, GenerationDescriptor):
        raise ValueError("A resolved GenerationDescriptor is required.")
    generation_id = descriptor.generation_id
    generation_path = Path(descriptor.generation_path)
    if not generation_path.is_absolute() or generation_path.name != generation_id:
        raise ValueError("Descriptor generation path and identifier are inconsistent.")
    index_root = generation_path.parent.parent
    reference = GenerationReference(generation_id, f"generations/{generation_id}")
    protected = validate_generation_reference(
        index_root,
        reference,
        protected_roots=requirements.protected_roots,
        active_database_path=requirements.active_database_path,
        backup_root=requirements.backup_root,
        restoration_rehearsal_root=requirements.restoration_rehearsal_root,
        staging_roots=requirements.staging_roots,
        additional_protected_paths=requirements.additional_protected_paths,
    )
    if protected != generation_path.resolve(strict=True):
        raise ValueError("Descriptor generation path is not canonical.")
    expected_manifest = protected / MANIFEST_NAME
    if Path(descriptor.manifest_path) != expected_manifest:
        raise ValueError("Descriptor manifest path is inconsistent with its generation path.")
    if _is_reparse_point(expected_manifest) or not expected_manifest.is_file():
        raise ValueError("Generation manifest is missing or unsafe.")
    manifest = descriptor.manifest
    if not isinstance(manifest, Mapping) or manifest.get("generation_id") != generation_id:
        raise ValueError("Descriptor manifest identity is inconsistent.")
    manifest_from_disk = validate_manifest(expected_manifest, expected_generation_id=generation_id)
    if _thaw(manifest) != manifest_from_disk:
        raise ValueError("On-disk manifest changed after descriptor resolution.")
    if manifest.get("build_status") != "succeeded" or manifest.get("validation_status") != "passed":
        raise ValueError("Descriptor generation has not passed build and validation.")
    embedding = manifest.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("Descriptor embedding metadata is malformed.")
    expected_values = (
        ("collection_name", requirements.collection_name, descriptor.collection_name, manifest.get("collection_name")),
        ("embedding_model_identifier", requirements.embedding_model_identifier, descriptor.embedding_model_identifier, embedding.get("model_identifier")),
        ("embedding_model_revision", requirements.embedding_model_revision, descriptor.embedding_model_revision, embedding.get("model_revision")),
        ("embedding_dimension", requirements.embedding_dimension, descriptor.embedding_dimension, embedding.get("dimension")),
        ("metadata_schema_version", requirements.metadata_schema_version, descriptor.metadata_schema_version, manifest.get("metadata_schema_version")),
    )
    for field, expected, described, recorded in expected_values:
        if expected != described or described != recorded:
            raise ValueError(f"Descriptor {field} does not match runtime requirements and manifest.")
    chunk_count = manifest.get("chunk_count")
    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count <= 0:
        raise ValueError("Descriptor manifest has an invalid chunk count.")
    if descriptor.manifest_schema_version != manifest.get("schema_version"):
        raise ValueError("Descriptor manifest schema version is inconsistent.")
    chroma_path = protected / "chroma"
    if _is_reparse_point(chroma_path) or not chroma_path.is_dir():
        raise ValueError("Generation-local Chroma directory is missing or unsafe.")
    sqlite_path = chroma_path / "chroma.sqlite3"
    if _is_reparse_point(sqlite_path) or not sqlite_path.is_file():
        raise ValueError("Generation-local Chroma persistence marker is missing or unsafe.")
    return chroma_path, chunk_count


def _validate_vector(vector: object, dimension: int) -> bool:
    if isinstance(vector, (str, bytes, Mapping)) or not hasattr(vector, "__len__"):
        return False
    try:
        return len(vector) == dimension and all(
            not isinstance(value, bool)
            and isinstance(value, numbers.Real)
            and math.isfinite(float(value))
            for value in vector
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _is_page_field(value: object) -> bool:
    # Chroma 0.4.24 returns IDs/metadata as lists and embeddings as a NumPy
    # array, which is iterable and sized but need not register as Sequence.
    return not isinstance(value, (str, bytes, Mapping)) and hasattr(value, "__len__") and hasattr(value, "__iter__")


def _same_collection_identity(first: object, second: object) -> bool:
    if first is second:
        return True
    first_id = getattr(first, "id", None)
    second_id = getattr(second, "id", None)
    return first_id is not None and second_id is not None and first_id == second_id


def _verify_vector_store_ownership(
    vector_store: object,
    *,
    client: object,
    collection: object,
    embedding: object,
) -> None:
    if getattr(vector_store, "_client", None) is not client:
        raise ValueError("Vector store is not bound to the generation client.")
    store_collection = getattr(vector_store, "_collection", None)
    if not _same_collection_identity(store_collection, collection):
        raise ValueError("Vector store is not bound to the validated generation collection.")
    if getattr(vector_store, "_embedding_function", None) is not embedding:
        raise ValueError("Vector store is not bound to the verified embedding object.")


def _verify_router_ownership(router: object, vector_store: object) -> None:
    if getattr(router, "vectorstore", None) is not vector_store:
        raise ValueError("Router is not bound to the generation vector store.")
    retriever = getattr(router, "retriever", None)
    if retriever is None or getattr(retriever, "vectorstore", None) is not vector_store:
        raise ValueError("Router retriever is not bound to the generation vector store.")


def build_generation_handle(
    descriptor: GenerationDescriptor,
    requirements: RuntimeRequirements,
    *,
    embedding_factory: EmbeddingFactory,
    embedding_inspector: EmbeddingInspector,
    chroma_client_factory: ChromaClientFactory,
    vector_store_factory: VectorStoreFactory,
    router_factory: RouterFactory,
    cleanup_callbacks: Mapping[str, CleanupCallback] | None = None,
) -> GenerationHandle:
    """Construct an isolated runtime using only injected dependency factories.

    The embedding factory is always asked for offline loading. The function
    opens only ``descriptor.generation_path / "chroma"`` and never resolves a
    pointer, reads application settings, or mutates generation files.
    """
    if not isinstance(requirements, RuntimeRequirements):
        raise ValueError("Explicit RuntimeRequirements are required.")
    # Validate descriptor and all paths before invoking any dependency factory.
    try:
        chroma_path, expected_count = _validate_descriptor(descriptor, requirements)
    except Exception as exc:
        raise GenerationRuntimeBuildError(
            "Generation runtime descriptor validation failed; no runtime resources were opened.",
            original_exception=exc,
        ) from exc
    callbacks = dict(cleanup_callbacks or {})
    acquired: list[tuple[str, object]] = []
    checks: list[RuntimeCheck] = [RuntimeCheck("descriptor", True)]

    def register(name: str, resource: object) -> object:
        acquired.append((name, resource))
        return resource

    def fail(original: BaseException) -> GenerationRuntimeBuildError:
        cleanup_errors: list[BaseException] = []
        for name, resource in reversed(acquired):
            callback = callbacks.get(name)
            if callback is None:
                continue
            try:
                callback(resource)
            except BaseException as cleanup_error:  # cleanup must not hide build failure
                cleanup_errors.append(cleanup_error)
        return GenerationRuntimeBuildError(
            "Generation runtime construction failed; no handle was published.",
            original_exception=original,
            cleanup_errors=cleanup_errors,
            completed_checks=checks,
        )

    try:
        embedding = register(
            "embedding",
            embedding_factory(
                model_identifier=requirements.embedding_model_identifier,
                model_revision=requirements.embedding_model_revision,
                local_files_only=True,
            ),
        )
        identity = embedding_inspector(embedding)
        if not isinstance(identity, LoadedEmbeddingIdentity):
            raise ValueError("Embedding inspector returned an invalid identity result.")
        if (
            identity.model_identifier != requirements.embedding_model_identifier
            or identity.model_revision != requirements.embedding_model_revision
            or identity.model_revision.strip().casefold() in {"unknown", "unverified", "none"}
        ):
            raise ValueError("Loaded embedding identity does not match verified runtime requirements.")
        checks.append(RuntimeCheck("embedding_identity", True, requirements.embedding_model_revision, identity.model_revision))

        probe = embedding.embed_query("SCA runtime dimension verification probe")
        if not _validate_vector(probe, requirements.embedding_dimension):
            raise ValueError("Embedding probe returned an invalid dimension or non-finite values.")
        checks.append(RuntimeCheck("embedding_dimension", True, requirements.embedding_dimension, len(probe)))

        client = register("client", chroma_client_factory(chroma_path))
        collection = register("collection", client.get_collection(name=descriptor.collection_name))
        count = collection.count()
        if isinstance(count, bool) or not isinstance(count, int) or count != expected_count:
            raise ValueError("Generation collection count does not match the validated manifest.")
        checks.append(RuntimeCheck("collection_count", True, expected_count, count))

        rows = collection.get(
            limit=min(requirements.sample_size, count),
            offset=0,
            include=["embeddings", "metadatas"],
        )
        if not isinstance(rows, Mapping):
            raise ValueError("Generation collection sample has an invalid response shape.")
        ids = rows.get("ids")
        embeddings = rows.get("embeddings")
        metadatas = rows.get("metadatas")
        expected_sample = min(requirements.sample_size, count)
        if any(
            not _is_page_field(value)
            for value in (ids, embeddings, metadatas)
        ):
            raise ValueError("Generation collection sample fields are missing or malformed.")
        if len(ids) != expected_sample or len(embeddings) != expected_sample or len(metadatas) != expected_sample:
            raise ValueError("Generation collection sample fields have inconsistent lengths.")
        if any(not isinstance(record_id, str) or not record_id for record_id in ids) or len(set(ids)) != len(ids):
            raise ValueError("Generation collection sample contains invalid or duplicate IDs.")
        if any(not _validate_vector(vector, requirements.embedding_dimension) for vector in embeddings):
            raise ValueError("Generation collection sample contains an invalid embedding vector.")
        required_fields = set(requirements.required_metadata_fields)
        source_inventory = {
            source.get("path") for source in descriptor.manifest.get("sources", ())
            if isinstance(source, Mapping)
        }
        for metadata in metadatas:
            if not isinstance(metadata, Mapping) or any(
                not isinstance(metadata.get(key), str) or not metadata.get(key).strip()
                for key in required_fields
            ):
                raise ValueError("Generation collection sample metadata is incomplete or invalid.")
            source_path = validate_metadata_source(metadata, requirements.metadata_schema_version)
            if source_path not in source_inventory:
                raise ValueError("Generation collection sample references a source outside the manifest inventory.")
        final_count = collection.count()
        if isinstance(final_count, bool) or not isinstance(final_count, int) or final_count != expected_count:
            raise ValueError("Generation collection count changed during runtime validation.")
        checks.append(RuntimeCheck("collection_sample", True, expected_sample, len(ids)))

        vector_store = register(
            "vector_store",
            vector_store_factory(
                collection_name=descriptor.collection_name,
                embedding_function=embedding,
                client=client,
                create_collection_if_not_exists=False,
            ),
        )
        _verify_vector_store_ownership(
            vector_store, client=client, collection=collection, embedding=embedding,
        )
        checks.append(RuntimeCheck("vector_store_ownership", True))

        router = register("router", router_factory(vector_store, descriptor))
        _verify_router_ownership(router, vector_store)
        checks.append(RuntimeCheck("router_ownership", True))

        return GenerationHandle(
            descriptor=descriptor,
            handle_id=uuid.uuid4().hex,
            embedding=embedding,
            verified_model_revision=identity.model_revision,
            verified_embedding_dimension=requirements.embedding_dimension,
            chroma_client=client,
            collection=collection,
            vector_store=vector_store,
            router=router,
            initialized_at=_utc_now(),
            readiness=RuntimeReadiness(ready=True, checks=tuple(checks)),
        )
    except Exception as exc:
        raise fail(exc) from exc
