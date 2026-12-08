"""Synchronous app-scoped runtime ownership, single-flight init, and leases.

This module is independent of FastAPI and concrete database/model packages.
Factories and cleanup callbacks are injected by a future integration layer.
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Callable, ContextManager, Iterable, Mapping, Protocol, Sequence, runtime_checkable


class ProviderState(str, Enum):
    NEW = "new"
    INITIALIZING = "initializing"
    READY = "ready"
    FAILED = "failed"
    CLOSING = "closing"
    CLOSED = "closed"


class RuntimeProviderError(RuntimeError):
    """Base error with a safe category suitable for HTTP/status translation."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class InitializationWaitTimeout(RuntimeProviderError):
    def __init__(self):
        super().__init__("initialization_wait_timeout", "Timed out waiting for runtime initialization.")


class ProviderInitializationError(RuntimeProviderError):
    def __init__(self, category: str):
        safe = category if _SAFE_CATEGORY.fullmatch(category) else "runtime_initialization_failed"
        super().__init__(safe, "Runtime initialization failed.")


class ProviderUnavailableError(RuntimeProviderError):
    def __init__(self, category: str = "runtime_not_ready"):
        safe = category if _SAFE_CATEGORY.fullmatch(category) else "runtime_not_ready"
        super().__init__(safe, "Runtime provider is not accepting requests.")


class LeaseReleasedError(RuntimeProviderError):
    def __init__(self):
        super().__init__("lease_released", "Runtime lease has already been released.")


_SAFE_CATEGORY = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


@dataclass(frozen=True, slots=True)
class ProviderSnapshot:
    mode: str
    state: ProviderState
    pointer_resolution_ready: bool | None
    runtime_generation_ready: bool
    chat_ready: bool | None
    generation_id: str | None
    pointer_revision: int | None
    active_leases: int
    failure_category: str | None
    cleanup_state: str


@runtime_checkable
class AppRuntimeProvider(Protocol):
    """Common future interface for mutually exclusive legacy/generation modes."""

    def initialize(self, *, wait_timeout: float | None = None) -> ProviderSnapshot: ...

    def acquire(self) -> "RuntimeLease": ...

    def snapshot(self) -> ProviderSnapshot: ...

    def shutdown(self, *, timeout: float = 30.0) -> ProviderSnapshot: ...


RuntimeFactory = Callable[[], object]
CleanupCallback = Callable[[object], None]
ResourceExtractor = Callable[[object], Sequence[tuple[str, object]]]
ChatReadinessCheck = Callable[[object], bool]


def _safe_failure_category(error: BaseException) -> str:
    category = getattr(error, "code", None)
    if isinstance(category, str) and _SAFE_CATEGORY.fullmatch(category):
        return category
    return "runtime_initialization_failed"


def _default_resource_extractor(runtime: object) -> tuple[tuple[str, object], ...]:
    """Return known GenerationHandle resources in acquisition order."""
    names = (
        ("embedding", "embedding"),
        ("client", "chroma_client"),
        ("collection", "collection"),
        ("vector_store", "vector_store"),
        ("router", "router"),
    )
    return tuple(
        (cleanup_name, getattr(runtime, attribute))
        for cleanup_name, attribute in names
        if hasattr(runtime, attribute)
    )


class RuntimeLease:
    """Request-scoped view over one provider-owned runtime.

    Use as a context manager and do not retain its resources after exit.
    """

    def __init__(self, provider: "GenerationRuntimeProvider", token: str, runtime: object):
        self._provider = provider
        self._token = token
        self._runtime = runtime
        self._released = False
        self._guard = threading.Lock()

    def _require_active(self) -> object:
        with self._guard:
            if self._released:
                raise LeaseReleasedError()
            return self._runtime

    @property
    def router(self) -> object:
        return getattr(self._require_active(), "router")

    @property
    def vector_store(self) -> object:
        return getattr(self._require_active(), "vector_store")

    @property
    def collection(self) -> object:
        return getattr(self._require_active(), "collection")

    @property
    def mode(self) -> str:
        self._require_active()
        return self._provider.mode

    @property
    def generation_id(self) -> str | None:
        runtime = self._require_active()
        descriptor = getattr(runtime, "descriptor", None)
        return getattr(descriptor, "generation_id", None)

    @property
    def pointer_revision(self) -> int | None:
        runtime = self._require_active()
        descriptor = getattr(runtime, "descriptor", None)
        return getattr(descriptor, "pointer_revision", None)

    @property
    def handle_id(self) -> str | None:
        return getattr(self._require_active(), "handle_id", None)

    @property
    def metadata_schema_version(self) -> int:
        runtime = self._require_active()
        descriptor = getattr(runtime, "descriptor", None)
        return getattr(descriptor, "metadata_schema_version", 1)

    def release(self) -> None:
        with self._guard:
            if self._released:
                raise LeaseReleasedError()
            self._provider._release(self._token)
            self._released = True
            self._runtime = None

    def __enter__(self) -> "RuntimeLease":
        self._require_active()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.release()
        return False


class GenerationRuntimeProvider:
    """Own one runtime for a process with single-flight initialization and leases.

    ``initialize`` runs the factory synchronously in its calling thread. The
    first caller is not cancellable; ``wait_timeout`` bounds only callers waiting
    behind another initializer. Future async lifespan code must offload it.
    """

    def __init__(
        self,
        runtime_factory: RuntimeFactory,
        *,
        mode: str = "generation",
        initialization_wait_timeout: float = 30.0,
        cleanup_callbacks: Mapping[str, CleanupCallback] | None = None,
        resource_extractor: ResourceExtractor | None = None,
        chat_readiness_check: ChatReadinessCheck | None = None,
    ) -> None:
        if mode not in {"generation", "legacy"}:
            raise ValueError("Provider mode must be 'generation' or 'legacy'.")
        self._initialization_wait_timeout = _validate_timeout(initialization_wait_timeout, "initialization wait timeout")
        self.mode = mode
        self._runtime_factory = runtime_factory
        self._cleanup_callbacks = dict(cleanup_callbacks or {})
        self._resource_extractor = resource_extractor or _default_resource_extractor
        self._chat_readiness_check = chat_readiness_check

        self._condition = threading.Condition(threading.RLock())
        self._state = ProviderState.NEW
        self._runtime: object | None = None
        self._factory_running = False
        self._cleanup_in_progress = False
        self._lease_tokens: set[str] = set()
        self._failure_category: str | None = None
        self._initialization_exception: BaseException | None = None
        self._cleanup_state = "not_started"
        self._chat_ready: bool | None = None
        self._pointer_resolution_ready: bool | None = None

    def initialize(self, *, wait_timeout: float | None = None) -> ProviderSnapshot:
        timeout = self._initialization_wait_timeout if wait_timeout is None else _validate_timeout(
            wait_timeout, "initialization wait timeout",
        )
        deadline = time.monotonic() + timeout
        leader = False
        with self._condition:
            while True:
                if self._state is ProviderState.READY:
                    return self._snapshot_locked()
                if self._state is ProviderState.FAILED:
                    raise ProviderInitializationError(self._failure_category or "runtime_initialization_failed") from self._initialization_exception
                if self._state in {ProviderState.CLOSING, ProviderState.CLOSED}:
                    raise ProviderUnavailableError("provider_closing")
                if self._state is ProviderState.NEW:
                    self._state = ProviderState.INITIALIZING
                    self._factory_running = True
                    leader = True
                    self._condition.notify_all()
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise InitializationWaitTimeout()
                self._condition.wait(remaining)

        if not leader:  # Defensive: the state machine makes this unreachable.
            raise ProviderUnavailableError()

        try:
            runtime = self._runtime_factory()
            self._validate_runtime(runtime)
            chat_ready = self._check_chat_readiness(runtime)
        except Exception as exc:
            with self._condition:
                self._factory_running = False
                self._initialization_exception = exc
                self._failure_category = _safe_failure_category(exc)
                if self._state is ProviderState.CLOSING:
                    self._state = ProviderState.CLOSED
                    self._cleanup_state = "not_required"
                else:
                    self._state = ProviderState.FAILED
                self._condition.notify_all()
            raise ProviderInitializationError(self._failure_category) from exc

        with self._condition:
            self._factory_running = False
            if self._state is ProviderState.CLOSING:
                self._cleanup_in_progress = True
                self._cleanup_state = "draining"
                self._condition.notify_all()
                dispose_after_race = True
            else:
                self._runtime = runtime
                self._chat_ready = chat_ready
                self._pointer_resolution_ready = True if self.mode == "generation" else None
                self._state = ProviderState.READY
                self._cleanup_state = "not_started"
                self._condition.notify_all()
                return self._snapshot_locked()

        if dispose_after_race:
            self._dispose_and_close(runtime)
            raise ProviderUnavailableError("provider_closed_during_initialization")
        raise ProviderUnavailableError()

    def acquire(self) -> RuntimeLease:
        with self._condition:
            if self._state is not ProviderState.READY or self._runtime is None:
                category = "provider_closing" if self._state in {ProviderState.CLOSING, ProviderState.CLOSED} else "runtime_not_ready"
                raise ProviderUnavailableError(category)
            token = uuid.uuid4().hex
            self._lease_tokens.add(token)
            return RuntimeLease(self, token, self._runtime)

    def _release(self, token: str) -> None:
        with self._condition:
            if token not in self._lease_tokens:
                raise LeaseReleasedError()
            self._lease_tokens.remove(token)
            self._condition.notify_all()

    def snapshot(self) -> ProviderSnapshot:
        with self._condition:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> ProviderSnapshot:
        runtime = self._runtime
        descriptor = getattr(runtime, "descriptor", None) if runtime is not None else None
        runtime_readiness = getattr(runtime, "readiness", None) if runtime is not None else None
        runtime_ready = self._state is ProviderState.READY and bool(getattr(runtime_readiness, "ready", True))
        generation_id = getattr(descriptor, "generation_id", None)
        pointer_revision = getattr(descriptor, "pointer_revision", None)
        pointer_ready = self._pointer_resolution_ready
        if self.mode == "generation" and runtime_ready:
            pointer_ready = True
        return ProviderSnapshot(
            mode=self.mode,
            state=self._state,
            pointer_resolution_ready=pointer_ready,
            runtime_generation_ready=runtime_ready if self.mode == "generation" else False,
            chat_ready=self._chat_ready if self._state is ProviderState.READY else False,
            generation_id=generation_id,
            pointer_revision=pointer_revision,
            active_leases=len(self._lease_tokens),
            failure_category=self._failure_category,
            cleanup_state=self._cleanup_state,
        )

    def shutdown(self, *, timeout: float = 30.0) -> ProviderSnapshot:
        timeout = _validate_timeout(timeout, "shutdown timeout")
        deadline = time.monotonic() + timeout
        with self._condition:
            if self._state is ProviderState.CLOSED:
                return self._snapshot_locked()
            if self._state in {ProviderState.NEW, ProviderState.FAILED}:
                self._state = ProviderState.CLOSING
                self._cleanup_state = "not_required" if self._runtime is None else "draining"
            elif self._state in {ProviderState.READY, ProviderState.INITIALIZING}:
                self._state = ProviderState.CLOSING
                self._cleanup_state = "draining"
            self._condition.notify_all()

            while self._factory_running or self._lease_tokens or self._cleanup_in_progress:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._cleanup_state = "drain_timeout"
                    self._condition.notify_all()
                    return self._snapshot_locked()
                self._condition.wait(remaining)
                if self._state is ProviderState.CLOSED:
                    return self._snapshot_locked()

            self._cleanup_in_progress = True
            runtime = self._runtime
            if runtime is None:
                self._state = ProviderState.CLOSED
                self._cleanup_in_progress = False
                if self._cleanup_state != "not_required":
                    self._cleanup_state = "completed"
                self._condition.notify_all()
                return self._snapshot_locked()

        return self._dispose_and_close(runtime)

    def _dispose_and_close(self, runtime: object) -> ProviderSnapshot:
        cleanup_errors: list[BaseException] = []
        resources = self._resource_extractor(runtime)
        for name, resource in reversed(tuple(resources)):
            callback = self._cleanup_callbacks.get(name)
            if callback is None:
                continue
            try:
                callback(resource)
            except Exception as exc:
                cleanup_errors.append(exc)

        attempted_names = {name for name, _ in resources if name in self._cleanup_callbacks}
        complete = len(attempted_names) == len({name for name, _ in resources}) and not cleanup_errors
        with self._condition:
            if self._runtime is runtime:
                self._runtime = None
            self._cleanup_in_progress = False
            self._state = ProviderState.CLOSED
            self._cleanup_state = "cleanup_failed" if cleanup_errors else (
                "completed" if complete else "process_scoped_references_released"
            )
            if cleanup_errors and self._failure_category is None:
                self._failure_category = "resource_cleanup_failed"
            self._condition.notify_all()
            return self._snapshot_locked()

    def _validate_runtime(self, runtime: object) -> None:
        if runtime is None or getattr(runtime, "router", None) is None or getattr(runtime, "vector_store", None) is None:
            raise ValueError("Runtime factory returned an incomplete runtime.")
        readiness = getattr(runtime, "readiness", None)
        if readiness is not None and getattr(readiness, "ready", True) is not True:
            raise ValueError("Runtime factory returned a runtime that is not ready.")

    def _check_chat_readiness(self, runtime: object) -> bool | None:
        if self._chat_readiness_check is None:
            return None
        return bool(self._chat_readiness_check(runtime))


def _validate_timeout(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number.")
    timeout = float(value)
    if timeout < 0 or not math.isfinite(timeout):
        raise ValueError(f"{label} must be a finite non-negative number.")
    return timeout
