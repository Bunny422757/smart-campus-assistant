"""Application-scoped runtime providers for legacy and pointer index modes."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Callable, Mapping

from backend.config import PROJECT_ROOT, Settings
from backend.generation_manager import ResolutionRequirements, resolve_active_generation
from backend.generation_runtime import (
    LoadedEmbeddingIdentity,
    RuntimeRequirements,
    build_generation_handle,
)
from backend.observability import safe_structured_event
from backend.runtime_provider import (
    GenerationRuntimeProvider,
    ProviderSnapshot,
    ProviderState,
    ProviderUnavailableError,
)
from backend.vector_store import VectorStoreProvider


class LegacyRuntimeLease:
    """Lease which lazily exposes the legacy store and its shared router."""

    def __init__(self, provider: "LegacyRuntimeProvider", token: str):
        self._provider = provider
        self._token = token
        self._released = False

    def _check(self) -> None:
        if self._released:
            raise ProviderUnavailableError("lease_released")

    @property
    def vector_store(self) -> object:
        self._check()
        return self._provider._get_store()

    @property
    def router(self) -> object:
        self._check()
        return self._provider._get_router()

    @property
    def mode(self) -> str:
        self._check()
        return "legacy"

    @property
    def generation_id(self) -> None:
        self._check()
        return None

    @property
    def pointer_revision(self) -> None:
        self._check()
        return None

    @property
    def handle_id(self) -> str:
        self._check()
        return "legacy-runtime"

    def release(self) -> None:
        if self._released:
            raise ProviderUnavailableError("lease_released")
        self._released = True
        self._provider._release(self._token)

    def __enter__(self) -> "LegacyRuntimeLease":
        self._check()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.release()
        return False


class LegacyRuntimeProvider:
    """App-owned adapter retaining lazy legacy DB/model/router initialization."""

    mode = "legacy"

    def __init__(
        self,
        settings: Settings,
        vector_store_provider: VectorStoreProvider,
        router_factory: Callable[[object], object],
    ) -> None:
        self.settings = settings
        self.vector_store_provider = vector_store_provider
        self._router_factory = router_factory
        self._condition = threading.Condition(threading.RLock())
        self._state = ProviderState.NEW
        self._tokens: set[str] = set()
        self._router: object | None = None
        self._store_lock = threading.Lock()
        self._router_lock = threading.Lock()
        self._cleanup_state = "not_started"

    def initialize(self, *, wait_timeout: float | None = None) -> ProviderSnapshot:
        with self._condition:
            if self._state is ProviderState.NEW:
                self._state = ProviderState.READY
                self._condition.notify_all()
            elif self._state is not ProviderState.READY:
                raise ProviderUnavailableError("provider_not_available")
            return self._snapshot_locked()

    def acquire(self) -> LegacyRuntimeLease:
        with self._condition:
            if self._state is not ProviderState.READY:
                raise ProviderUnavailableError("runtime_not_ready")
            token = uuid.uuid4().hex
            self._tokens.add(token)
            return LegacyRuntimeLease(self, token)

    def _release(self, token: str) -> None:
        with self._condition:
            if token not in self._tokens:
                raise ProviderUnavailableError("lease_released")
            self._tokens.remove(token)
            self._condition.notify_all()

    def _get_store(self) -> object:
        with self._store_lock:
            return self.vector_store_provider.get()

    def _get_router(self) -> object:
        if self._router is not None:
            return self._router
        with self._router_lock:
            if self._router is None:
                self._router = self._router_factory(self._get_store())
            return self._router

    def database_status(self) -> tuple[bool, int, str | None]:
        return self.vector_store_provider.status()

    def timetable_filters(self) -> tuple[list[str], list[str]]:
        store = self._get_store()
        return _filters_from_store(store, 1)

    def snapshot(self) -> ProviderSnapshot:
        with self._condition:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> ProviderSnapshot:
        ready = self._state is ProviderState.READY
        return ProviderSnapshot(
            mode=self.mode,
            state=self._state,
            pointer_resolution_ready=None,
            runtime_generation_ready=False,
            # Legacy mode intentionally stays not-ready until its lazy store
            # and router have both been constructed by a real chat request.
            chat_ready=bool(self.settings.groq_api_key) and self._router is not None if ready else False,
            generation_id=None,
            pointer_revision=None,
            active_leases=len(self._tokens),
            failure_category=None,
            cleanup_state=self._cleanup_state,
        )

    def shutdown(self, *, timeout: float = 30.0) -> ProviderSnapshot:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0:
            raise ValueError("Shutdown timeout must be a non-negative number.")
        deadline = time.monotonic() + float(timeout)
        with self._condition:
            if self._state is ProviderState.CLOSED:
                return self._snapshot_locked()
            self._state = ProviderState.CLOSING
            self._condition.notify_all()
            while self._tokens:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._cleanup_state = "drain_timeout"
                    return self._snapshot_locked()
                self._condition.wait(remaining)
            self._router = None
            self.vector_store_provider.reset()
            self._state = ProviderState.CLOSED
            self._cleanup_state = "process_scoped_references_released"
            return self._snapshot_locked()


class PointerRuntimeProvider:
    """Pointer-resolution telemetry wrapper around the generation provider."""

    mode = "pointer"

    def __init__(self, inner: GenerationRuntimeProvider, resolution_state: dict[str, bool | None]):
        self._inner = inner
        self._resolution_state = resolution_state

    def initialize(self, *, wait_timeout: float | None = None) -> ProviderSnapshot:
        self._inner.initialize(wait_timeout=wait_timeout)
        return self.snapshot()

    def acquire(self):
        return self._inner.acquire()

    def snapshot(self) -> ProviderSnapshot:
        return replace(
            self._inner.snapshot(),
            mode=self.mode,
            pointer_resolution_ready=self._resolution_state.get("ready"),
        )

    def shutdown(self, *, timeout: float = 30.0) -> ProviderSnapshot:
        result = self._inner.shutdown(timeout=timeout)
        return replace(
            result,
            mode=self.mode,
            pointer_resolution_ready=self._resolution_state.get("ready"),
        )

    def database_status(self) -> tuple[bool, int, str | None]:
        snapshot = self.snapshot()
        if not snapshot.runtime_generation_ready:
            return False, 0, snapshot.failure_category or "runtime_not_ready"
        try:
            with self.acquire() as lease:
                count = lease.collection.count()
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                return False, 0, "database_unavailable"
            return True, count, None
        except Exception:
            return False, 0, "database_unavailable"

    def timetable_filters(self) -> tuple[list[str], list[str]]:
        with self.acquire() as lease:
            return _filters_from_store(lease.vector_store, lease.metadata_schema_version)


def _filters_from_store(store: object, metadata_schema_version: int = 1) -> tuple[list[str], list[str]]:
    rows = store._collection.get(include=["metadatas"])
    metadata = rows.get("metadatas", [])
    if metadata_schema_version == 2:
        from backend.metadata_contract import DOCUMENT_POLICIES, RetrievalEligibility

        timetable = [item for item in metadata if item and item.get("doc_type") in DOCUMENT_POLICIES
                     and DOCUMENT_POLICIES[item["doc_type"]].category == "Timetable"
                     and DOCUMENT_POLICIES[item["doc_type"]].retrieval_eligibility is RetrievalEligibility.PRIMARY]
        sections = sorted({str(item["section_code"]).strip() for item in timetable if item.get("section_code")})
        semesters = sorted({str(item["semester_label"]).strip() for item in timetable if item.get("semester_label")})
        return sections, semesters
    if metadata_schema_version != 1:
        raise ValueError("Unsupported metadata schema version.")
    timetable = [item for item in metadata if item and "timetable" in str(item.get("doc_type", "")).lower()]
    sections = sorted({str(item["section"]).strip() for item in timetable if item.get("section")})
    semesters = sorted({str(item["semester"]).strip() for item in timetable if item.get("semester")})
    return sections, semesters


def _pointer_runtime_factory(settings: Settings, factories: Mapping[str, Callable] | None, state: dict[str, bool | None]):
    resolution_requirements = ResolutionRequirements(
        collection_name=settings.pointer_collection_name,
        embedding_model_identifier=settings.pointer_embedding_model_identifier,
        embedding_model_revision=settings.pointer_embedding_model_revision,
        embedding_dimension=settings.pointer_embedding_dimension,
        metadata_schema_version=settings.pointer_metadata_schema_version,
    )
    runtime_requirements = RuntimeRequirements(
        collection_name=settings.pointer_collection_name,
        embedding_model_identifier=settings.pointer_embedding_model_identifier,
        embedding_model_revision=settings.pointer_embedding_model_revision,
        embedding_dimension=settings.pointer_embedding_dimension,
        metadata_schema_version=settings.pointer_metadata_schema_version,
        active_database_path=settings.chroma_directory,
        protected_roots=(PROJECT_ROOT,),
        backup_root=Path(r"C:\SCA-Backups\chroma"),
        restoration_rehearsal_root=Path(r"C:\SCA-Restore-Rehearsal"),
    )

    def resolve():
        result = resolve_active_generation(
            settings.pointer_index_root,
            resolution_requirements,
            protected_roots=(PROJECT_ROOT,),
            active_database_path=settings.chroma_directory,
            backup_root=Path(r"C:\SCA-Backups\chroma"),
            restoration_rehearsal_root=Path(r"C:\SCA-Restore-Rehearsal"),
        )
        state["ready"] = result.readiness.pointer_resolution_ready
        if result.descriptor is None:
            error = RuntimeError(result.readiness.diagnostic)
            error.code = result.readiness.failure_category or "pointer_resolution_failed"
            raise error
        return result.descriptor

    def build():
        descriptor = resolve()
        injected = dict(factories or {})
        if not injected:
            injected.update(_default_runtime_factories(settings))
        handle = build_generation_handle(descriptor, runtime_requirements, **injected)
        current = resolve()
        if current.generation_id != descriptor.generation_id or current.pointer_revision != descriptor.pointer_revision:
            cleanup_failures: list[str] = []
            for name, resource in reversed((
                ("embedding", handle.embedding),
                ("client", handle.chroma_client),
                ("collection", handle.collection),
                ("vector_store", handle.vector_store),
                ("router", handle.router),
            )):
                callback = injected.get("cleanup_callbacks", {}).get(name)
                if callback is not None:
                    try:
                        callback(resource)
                    except Exception:
                        cleanup_failures.append(name)
            if cleanup_failures:
                safe_structured_event(
                    "generation.pointer_change_cleanup_failed",
                    error_code="resource_cleanup_failed",
                    resources=cleanup_failures[:5],
                    failure_count=len(cleanup_failures),
                )
            error = RuntimeError("Active generation changed during runtime initialization.")
            error.code = "pointer_changed_during_initialization"
            raise error
        return handle

    return build


def _default_runtime_factories(settings: Settings) -> dict[str, object]:
    def embedding_factory(*, model_identifier, model_revision, local_files_only):
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=model_identifier,
            model_kwargs={"local_files_only": local_files_only, "revision": model_revision},
        )

    def embedding_inspector(embedding):
        model = getattr(embedding, "client", None)
        first_module = model._first_module() if model is not None and hasattr(model, "_first_module") else None
        auto_model = getattr(first_module, "auto_model", None)
        config = getattr(auto_model, "config", None)
        revision = getattr(config, "_commit_hash", None)
        if not isinstance(revision, str) or not revision.strip():
            raise RuntimeError("Loaded embedding revision could not be verified.")
        identifier = getattr(embedding, "model_name", None)
        if not isinstance(identifier, str) or not identifier.strip():
            raise RuntimeError("Loaded embedding model identity could not be verified.")
        return LoadedEmbeddingIdentity(identifier, revision)

    def chroma_client_factory(path):
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        return chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False),
        )

    def vector_store_factory(**kwargs):
        from langchain_chroma import Chroma

        return Chroma(**kwargs)

    def router_factory(vector_store, descriptor):
        from router import DynamicRouterChain

        return DynamicRouterChain(
            vector_store,
            settings.college_name,
            settings.college_short,
            groq_api_key=settings.groq_api_key,
            groq_model=settings.groq_model,
            groq_timeout_seconds=settings.groq_timeout_seconds,
            groq_connect_timeout_seconds=settings.groq_connect_timeout_seconds,
            groq_read_timeout_seconds=settings.groq_read_timeout_seconds,
            groq_max_retries=settings.groq_max_retries,
            metadata_schema_version=descriptor.metadata_schema_version,
        )

    return {
        "embedding_factory": embedding_factory,
        "embedding_inspector": embedding_inspector,
        "chroma_client_factory": chroma_client_factory,
        "vector_store_factory": vector_store_factory,
        "router_factory": router_factory,
    }


def create_runtime_provider(settings: Settings, *, legacy_vector_provider=None, runtime_factories=None):
    if settings.index_mode == "legacy":
        if legacy_vector_provider is None:
            legacy_vector_provider = VectorStoreProvider(settings)
        from router import DynamicRouterChain

        return LegacyRuntimeProvider(
            settings,
            legacy_vector_provider,
            lambda store: DynamicRouterChain(
                store,
                settings.college_name,
                settings.college_short,
                groq_api_key=settings.groq_api_key,
                groq_model=settings.groq_model,
                groq_timeout_seconds=settings.groq_timeout_seconds,
                groq_connect_timeout_seconds=settings.groq_connect_timeout_seconds,
                groq_read_timeout_seconds=settings.groq_read_timeout_seconds,
                groq_max_retries=settings.groq_max_retries,
            ),
        )
    if settings.pointer_configuration_failure is not None:
        category = settings.pointer_configuration_failure

        def fail_closed():
            error = RuntimeError("Pointer runtime configuration is incomplete or invalid.")
            error.code = category
            raise error

        inner = GenerationRuntimeProvider(fail_closed, mode="generation")
        return PointerRuntimeProvider(inner, {"ready": False})
    resolution_state: dict[str, bool | None] = {"ready": None}
    factory = _pointer_runtime_factory(settings, runtime_factories, resolution_state)
    inner = GenerationRuntimeProvider(
        factory,
        mode="generation",
        cleanup_callbacks=(runtime_factories or {}).get("cleanup_callbacks"),
        chat_readiness_check=lambda _: bool(settings.groq_api_key),
    )
    return PointerRuntimeProvider(inner, resolution_state)
