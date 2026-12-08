"""Isolated tests for the app-scoped runtime provider core."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from backend.runtime_provider import (
    AppRuntimeProvider,
    GenerationRuntimeProvider,
    InitializationWaitTimeout,
    LeaseReleasedError,
    ProviderInitializationError,
    ProviderState,
    ProviderUnavailableError,
)


def fake_runtime(*, generation_id="gen-test", router=None, vector_store=None):
    return SimpleNamespace(
        descriptor=SimpleNamespace(generation_id=generation_id, pointer_revision=7),
        handle_id="handle-test",
        router=router or object(),
        vector_store=vector_store or object(),
        readiness=SimpleNamespace(ready=True),
        embedding=object(),
        chroma_client=object(),
        collection=object(),
    )


class RuntimeProviderTests(unittest.TestCase):
    def test_successful_initialization_and_leases_share_one_runtime(self):
        runtime = fake_runtime()
        calls = []
        provider = GenerationRuntimeProvider(lambda: (calls.append(1), runtime)[1])

        snapshot = provider.initialize()
        first = provider.acquire()
        second = provider.acquire()
        self.assertIsInstance(provider, AppRuntimeProvider)
        self.assertEqual(snapshot.state, ProviderState.READY)
        self.assertTrue(snapshot.runtime_generation_ready)
        self.assertEqual(snapshot.generation_id, "gen-test")
        self.assertEqual(snapshot.pointer_revision, 7)
        self.assertEqual(snapshot.active_leases, 0)
        self.assertIs(first.router, runtime.router)
        self.assertIs(second.vector_store, runtime.vector_store)
        self.assertEqual(first.handle_id, second.handle_id)
        self.assertEqual(provider.snapshot().active_leases, 2)
        first.release()
        second.release()
        self.assertEqual(provider.snapshot().active_leases, 0)
        self.assertEqual(calls, [1])

    def test_concurrent_initialization_is_single_flight(self):
        started = threading.Event()
        finish = threading.Event()
        runtime = fake_runtime()
        calls = []

        def factory():
            calls.append(1)
            started.set()
            self.assertTrue(finish.wait(3))
            return runtime

        provider = GenerationRuntimeProvider(factory)
        results = []
        errors = []

        def caller():
            try:
                provider.initialize()
                with provider.acquire() as lease:
                    results.append((lease.handle_id, lease.router))
            except Exception as exc:  # surfaced in the parent thread below
                errors.append(exc)

        threads = [threading.Thread(target=caller) for _ in range(5)]
        threads[0].start()
        self.assertTrue(started.wait(2))
        for thread in threads[1:]:
            thread.start()
        with provider._condition:
            self.assertTrue(provider._condition.wait_for(lambda: len(provider._condition._waiters) >= 4, timeout=2))
        finish.set()
        for thread in threads:
            thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 5)
        self.assertEqual({item[0] for item in results}, {"handle-test"})
        self.assertTrue(all(item[1] is runtime.router for item in results))
        self.assertEqual(calls, [1])

    def test_initialization_failure_is_retained_without_fallback_or_retry(self):
        calls = []

        def fail():
            calls.append(1)
            raise RuntimeError("secret=not-for-snapshot C:\\private\\path")

        provider = GenerationRuntimeProvider(fail, mode="generation")
        with self.assertRaises(ProviderInitializationError) as first:
            provider.initialize()
        with self.assertRaises(ProviderInitializationError) as second:
            provider.initialize()
        snapshot = provider.snapshot()
        self.assertEqual(first.exception.category, "runtime_initialization_failed")
        self.assertEqual(second.exception.category, first.exception.category)
        self.assertEqual(snapshot.state, ProviderState.FAILED)
        self.assertEqual(snapshot.mode, "generation")
        self.assertNotIn("secret", repr(snapshot))
        self.assertNotIn("private", repr(snapshot))
        self.assertEqual(calls, [1])

    def test_concurrent_failure_is_shared_and_sanitized(self):
        started = threading.Event()
        finish = threading.Event()
        calls = []

        def factory():
            calls.append(1)
            started.set()
            self.assertTrue(finish.wait(3))
            raise RuntimeError("private path and token=hidden")

        provider = GenerationRuntimeProvider(factory)
        outcomes = []

        def caller():
            try:
                provider.initialize()
            except Exception as exc:
                outcomes.append((type(exc), getattr(exc, "category", None), str(exc)))

        threads = [threading.Thread(target=caller) for _ in range(5)]
        threads[0].start()
        self.assertTrue(started.wait(2))
        for thread in threads[1:]:
            thread.start()
        with provider._condition:
            self.assertTrue(provider._condition.wait_for(lambda: len(provider._condition._waiters) >= 4, timeout=2))
        finish.set()
        for thread in threads:
            thread.join(3)

        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(len(outcomes), 5)
        self.assertEqual({item[0] for item in outcomes}, {ProviderInitializationError})
        self.assertEqual({item[1] for item in outcomes}, {"runtime_initialization_failed"})
        self.assertEqual({item[2] for item in outcomes}, {"Runtime initialization failed."})
        self.assertEqual(provider.snapshot().state, ProviderState.FAILED)
        self.assertEqual(calls, [1])

    def test_waiter_timeout_does_not_cancel_initializer(self):
        started = threading.Event()
        finish = threading.Event()
        provider = GenerationRuntimeProvider(lambda: (started.set(), finish.wait(2), fake_runtime())[2])
        errors = []
        leader = threading.Thread(target=lambda: self._capture_initialize(provider, errors))
        leader.start()
        self.assertTrue(started.wait(2))
        with self.assertRaises(InitializationWaitTimeout):
            provider.initialize(wait_timeout=0)
        finish.set()
        leader.join(3)
        self.assertEqual(errors, [])
        self.assertEqual(provider.snapshot().state, ProviderState.READY)

    @staticmethod
    def _capture_initialize(provider, errors):
        try:
            provider.initialize()
        except Exception as exc:
            errors.append(exc)

    def test_acquire_before_ready_and_after_shutdown_is_rejected(self):
        provider = GenerationRuntimeProvider(fake_runtime)
        with self.assertRaises(ProviderUnavailableError):
            provider.acquire()
        provider.initialize()
        provider.shutdown()
        with self.assertRaises(ProviderUnavailableError):
            provider.acquire()
        self.assertEqual(provider.snapshot().state, ProviderState.CLOSED)

    def test_lease_releases_after_router_exception_and_cannot_be_reused(self):
        router = SimpleNamespace(invoke=lambda _: (_ for _ in ()).throw(RuntimeError("failure")))
        provider = GenerationRuntimeProvider(lambda: fake_runtime(router=router))
        provider.initialize()
        lease = provider.acquire()
        with self.assertRaises(RuntimeError):
            with lease:
                lease.router.invoke({})
        self.assertEqual(provider.snapshot().active_leases, 0)
        with self.assertRaises(LeaseReleasedError):
            _ = lease.router
        with self.assertRaises(LeaseReleasedError):
            lease.release()

    def test_shutdown_waits_for_leases_and_rejects_new_ones(self):
        disposed = []
        runtime = fake_runtime()
        provider = GenerationRuntimeProvider(
            lambda: runtime,
            cleanup_callbacks={"router": lambda resource: disposed.append(resource)},
        )
        provider.initialize()
        lease = provider.acquire()
        result = []
        thread = threading.Thread(target=lambda: result.append(provider.shutdown(timeout=2)))
        thread.start()
        with provider._condition:
            self.assertTrue(provider._condition.wait_for(lambda: provider._state is ProviderState.CLOSING, timeout=2))
        with self.assertRaises(ProviderUnavailableError):
            provider.acquire()
        self.assertEqual(disposed, [])
        self.assertIs(lease.router, runtime.router)
        lease.release()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(disposed, [runtime.router])
        self.assertEqual(result[0].state, ProviderState.CLOSED)

    def test_drain_timeout_preserves_runtime_until_later_shutdown(self):
        disposed = []
        runtime = fake_runtime()
        provider = GenerationRuntimeProvider(
            lambda: runtime,
            cleanup_callbacks={"router": lambda resource: disposed.append(resource)},
        )
        provider.initialize()
        lease = provider.acquire()
        timed_out = provider.shutdown(timeout=0)
        self.assertEqual(timed_out.state, ProviderState.CLOSING)
        self.assertEqual(timed_out.cleanup_state, "drain_timeout")
        self.assertEqual(disposed, [])
        self.assertIs(lease.router, runtime.router)
        lease.release()
        completed = provider.shutdown(timeout=1)
        self.assertEqual(completed.state, ProviderState.CLOSED)
        self.assertEqual(disposed, [runtime.router])

    def test_cleanup_callbacks_run_in_reverse_resource_order(self):
        runtime = fake_runtime()
        seen = []
        callbacks = {name: lambda resource, name=name: seen.append(name) for name in (
            "embedding", "client", "collection", "vector_store", "router",
        )}
        provider = GenerationRuntimeProvider(lambda: runtime, cleanup_callbacks=callbacks)
        provider.initialize()
        snapshot = provider.shutdown()
        self.assertEqual(seen, ["router", "vector_store", "collection", "client", "embedding"])
        self.assertEqual(snapshot.cleanup_state, "completed")

    def test_cleanup_failure_is_sanitized_and_shutdown_finishes(self):
        runtime = fake_runtime()

        def fail(_):
            raise RuntimeError("credential=hidden")

        provider = GenerationRuntimeProvider(lambda: runtime, cleanup_callbacks={"router": fail})
        provider.initialize()
        snapshot = provider.shutdown()
        self.assertEqual(snapshot.state, ProviderState.CLOSED)
        self.assertEqual(snapshot.cleanup_state, "cleanup_failed")
        self.assertEqual(snapshot.failure_category, "resource_cleanup_failed")
        self.assertNotIn("hidden", repr(snapshot))

    def test_chat_readiness_is_distinct_and_legacy_mode_is_explicit(self):
        provider = GenerationRuntimeProvider(
            fake_runtime,
            mode="legacy",
            chat_readiness_check=lambda _: False,
        )
        snapshot = provider.initialize()
        self.assertEqual(snapshot.mode, "legacy")
        self.assertIsNone(snapshot.pointer_resolution_ready)
        self.assertFalse(snapshot.runtime_generation_ready)
        self.assertFalse(snapshot.chat_ready)

    def test_shutdown_during_initialization_disposes_result_without_publishing(self):
        started = threading.Event()
        finish = threading.Event()
        disposed = []
        runtime = fake_runtime()
        provider = GenerationRuntimeProvider(
            lambda: (started.set(), finish.wait(2), runtime)[2],
            cleanup_callbacks={"router": lambda resource: disposed.append(resource)},
        )
        errors = []
        initializer = threading.Thread(target=lambda: self._capture_initialize(provider, errors))
        initializer.start()
        self.assertTrue(started.wait(2))
        shutdown_result = []
        shutdown_thread = threading.Thread(target=lambda: shutdown_result.append(provider.shutdown(timeout=2)))
        shutdown_thread.start()
        with provider._condition:
            self.assertTrue(provider._condition.wait_for(lambda: provider._state is ProviderState.CLOSING, timeout=2))
        finish.set()
        initializer.join(3)
        shutdown_thread.join(3)
        self.assertFalse(initializer.is_alive())
        self.assertFalse(shutdown_thread.is_alive())
        self.assertEqual(disposed, [runtime.router])
        self.assertEqual(provider.snapshot().state, ProviderState.CLOSED)
        self.assertTrue(errors)
        self.assertIsInstance(errors[0], ProviderUnavailableError)


if __name__ == "__main__":
    unittest.main()
