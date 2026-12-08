from __future__ import annotations

import asyncio
import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.config import Settings
from backend.runtime_provider import GenerationRuntimeProvider, ProviderSnapshot, ProviderState


class FakeProvider:
    def __init__(
        self,
        *,
        mode="legacy",
        state=ProviderState.NEW,
        fail=False,
        pointer_ready=None,
        runtime_ready=False,
        failure_category=None,
        database_ready=True,
        database_error=None,
        chat_ready=True,
        shutdown_result=None,
    ):
        self.mode = mode
        self.state = state
        self.fail = fail
        self.pointer_ready = pointer_ready
        self.runtime_ready = runtime_ready
        self.failure_category = failure_category
        self.database_ready = database_ready
        self.database_error = database_error
        self.chat_ready = chat_ready
        self.shutdown_result = shutdown_result
        self.initialized_thread = None
        self.initialize_calls = 0
        self.shutdown_calls = 0
        self.database_checks = 0

    def initialize(self):
        self.initialize_calls += 1
        self.initialized_thread = threading.get_ident()
        if self.fail:
            self.state = ProviderState.FAILED
            raise RuntimeError("sensitive path must not be surfaced")
        self.state = ProviderState.READY
        return self.snapshot()

    def snapshot(self):
        return ProviderSnapshot(
            mode=self.mode,
            state=self.state,
            pointer_resolution_ready=self.pointer_ready,
            runtime_generation_ready=self.runtime_ready,
            chat_ready=self.chat_ready,
            generation_id="synthetic-generation" if self.runtime_ready else None,
            pointer_revision=7 if self.runtime_ready else None,
            active_leases=0,
            failure_category=self.failure_category or ("runtime_initialization_failed" if self.fail else None),
            cleanup_state="not_started",
        )

    def database_status(self):
        self.database_checks += 1
        return self.database_ready, 3 if self.database_ready else 0, self.database_error

    def acquire(self):
        raise AssertionError("This test provider does not serve chat")

    def shutdown(self, *, timeout):
        self.shutdown_calls += 1
        return self.shutdown_result or self.snapshot()


def _test_identity_resolver(_request):
    return AuthenticatedPrincipal("test-user", frozenset({Role.STUDENT}))


class AppLifespanTests(unittest.TestCase):
    def test_legacy_is_the_default_mode(self):
        self.assertEqual(Settings().index_mode, "legacy")

    def test_app_owns_one_provider_and_lifespan_initializes_off_event_loop(self):
        provider = FakeProvider()
        settings = Settings(groq_api_key="test-only")
        app = create_app(settings, provider_factory=lambda _: provider)
        loop_thread = []

        async def run_lifespan():
            loop_thread.append(threading.get_ident())
            async with app.router.lifespan_context(app):
                self.assertIs(app.state.runtime_provider, provider)
                self.assertEqual(
                    sum(value is provider for value in app.state._state.values()),
                    1,
                )
                self.assertIsNotNone(app.state.chat_service)

        asyncio.run(run_lifespan())
        self.assertNotEqual(provider.initialized_thread, loop_thread[0])
        self.assertEqual(provider.initialize_calls, 1)
        self.assertEqual(provider.shutdown_calls, 1)

    def test_lifespan_keeps_failed_startup_inspectable_and_shuts_down(self):
        provider = FakeProvider(fail=True)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider, identity_resolver=_test_identity_resolver)

        async def run_lifespan():
            async with app.router.lifespan_context(app):
                self.assertEqual(app.state.runtime_provider.snapshot().state, ProviderState.FAILED)

        asyncio.run(run_lifespan())
        self.assertEqual(provider.shutdown_calls, 1)

    def test_separate_apps_own_independent_provider_instances(self):
        made = []

        def factory(_):
            provider = FakeProvider()
            made.append(provider)
            return provider

        first = create_app(Settings(), provider_factory=factory)
        second = create_app(Settings(), provider_factory=factory)
        self.assertIsNot(first.state.runtime_provider, second.state.runtime_provider)
        self.assertEqual(len(made), 2)

    def test_lifespan_shutdown_waits_for_an_in_flight_provider_lease(self):
        runtime = SimpleNamespace(
            descriptor=SimpleNamespace(generation_id="synthetic", pointer_revision=1),
            handle_id="synthetic-handle",
            router=object(),
            vector_store=object(),
            readiness=SimpleNamespace(ready=True),
        )
        provider = GenerationRuntimeProvider(lambda: runtime)
        app = create_app(Settings(), provider_factory=lambda _: provider)
        release_completed = threading.Event()

        def release_during_drain(lease):
            with provider._condition:
                self.assertTrue(provider._condition.wait_for(
                    lambda: provider._state is ProviderState.CLOSING,
                    timeout=3,
                ))
            lease.release()
            release_completed.set()

        async def run_lifespan():
            async with app.router.lifespan_context(app):
                lease = provider.acquire()
                releaser = threading.Thread(target=release_during_drain, args=(lease,))
                releaser.start()
            releaser.join(3)
            self.assertFalse(releaser.is_alive())

        asyncio.run(run_lifespan())
        self.assertTrue(release_completed.is_set())
        self.assertEqual(provider.snapshot().state, ProviderState.CLOSED)

    def test_readiness_reports_degraded_startup_without_raw_exception(self):
        provider = FakeProvider(fail=True)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider, identity_resolver=_test_identity_resolver)
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/ready")
        response = endpoint()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})
        self.assertNotIn(b"sensitive path", response.body)

    def test_readiness_sanitizes_unexpected_provider_failure_categories(self):
        unsafe_category = "credential=hidden C:\\protected\\vector_db_dir"
        provider = FakeProvider(
            mode="pointer",
            state=ProviderState.FAILED,
            pointer_ready=False,
            failure_category=unsafe_category,
        )
        app = create_app(self._pointer_settings(), provider_factory=lambda _: provider, identity_resolver=_test_identity_resolver)
        response = self._readiness(app)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})
        self.assertNotIn(b"credential", response.body)
        self.assertNotIn(b"protected", response.body)

    def test_incomplete_pointer_configuration_is_inspectable_and_never_uses_legacy(self):
        settings = Settings(
            index_mode="pointer",
            pointer_configuration_failure="pointer_configuration_incomplete",
            groq_api_key="test-only",
        )
        app = create_app(settings, identity_resolver=_test_identity_resolver)

        async def run_lifespan():
            async with app.router.lifespan_context(app):
                response = self._readiness(app)
                self.assertEqual(response.status_code, 503)
                payload = json.loads(response.body)
                self.assertEqual(payload, {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})

        asyncio.run(run_lifespan())

    def test_legacy_readiness_before_initialization_is_not_ready_without_database_probe(self):
        provider = FakeProvider(state=ProviderState.NEW)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider, identity_resolver=_test_identity_resolver)
        response = self._readiness(app)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})
        self.assertEqual(provider.database_checks, 0)

    def test_legacy_readiness_uses_lazy_runtime_snapshot_without_database_probe(self):
        ready_provider = FakeProvider(state=ProviderState.READY)
        ready_app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: ready_provider, identity_resolver=_test_identity_resolver)
        response = self._readiness(ready_app)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.body), {"live": True, "ready": True, "state": "ready", "authentication_ready": True})
        self.assertEqual(ready_provider.database_checks, 0)

        failed_provider = FakeProvider(state=ProviderState.READY, chat_ready=False)
        failed_app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: failed_provider, identity_resolver=_test_identity_resolver)
        failed = self._readiness(failed_app)
        self.assertEqual(failed.status_code, 503)
        self.assertEqual(json.loads(failed.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})
        self.assertEqual(failed_provider.database_checks, 0)

    def test_pointer_readiness_distinguishes_resolution_and_runtime_failures(self):
        pointer_ready = FakeProvider(
            mode="pointer", state=ProviderState.READY, pointer_ready=True,
            runtime_ready=True, chat_ready=True,
        )
        ready_app = create_app(
            self._pointer_settings(),
            provider_factory=lambda _: pointer_ready,
            identity_resolver=_test_identity_resolver,
        )
        ready = self._readiness(ready_app)
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(json.loads(ready.body), {"live": True, "ready": True, "state": "ready", "authentication_ready": True})

        resolution_failed = FakeProvider(
            mode="pointer", state=ProviderState.FAILED, pointer_ready=False,
            failure_category="pointer_missing",
        )
        failed_app = create_app(
            self._pointer_settings(),
            provider_factory=lambda _: resolution_failed,
            identity_resolver=_test_identity_resolver,
        )
        failed = self._readiness(failed_app)
        self.assertEqual(failed.status_code, 503)
        self.assertEqual(json.loads(failed.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})

        runtime_failed = FakeProvider(
            mode="pointer", state=ProviderState.FAILED, pointer_ready=True,
            runtime_ready=False, failure_category="runtime_initialization_failed",
        )
        runtime_app = create_app(
            self._pointer_settings(),
            provider_factory=lambda _: runtime_failed,
            identity_resolver=_test_identity_resolver,
        )
        runtime_response = self._readiness(runtime_app)
        self.assertEqual(runtime_response.status_code, 503)
        self.assertEqual(json.loads(runtime_response.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})

    def test_closing_state_is_not_ready(self):
        provider = FakeProvider(state=ProviderState.CLOSING)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider, identity_resolver=_test_identity_resolver)
        response = self._readiness(app)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(json.loads(response.body), {"live": True, "ready": False, "state": "not_ready", "authentication_ready": True})

    @staticmethod
    def _readiness(app):
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/ready")
        return endpoint()

    @staticmethod
    def _pointer_settings():
        return Settings(
            index_mode="pointer",
            pointer_index_root=Path(r"C:\SCA-Not-Opened-By-Tests"),
            pointer_collection_name="synthetic",
            pointer_embedding_model_identifier="synthetic-model",
            pointer_embedding_model_revision="synthetic-revision",
            pointer_embedding_dimension=3,
            pointer_metadata_schema_version=1,
            groq_api_key="test-only",
        )

    def test_liveness_does_not_probe_database(self):
        provider = FakeProvider()
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider)
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/live")
        self.assertEqual(endpoint(), {"live": True})
        self.assertEqual(provider.database_checks, 0)

    def test_legacy_health_contract_fields_remain_compatible(self):
        provider = FakeProvider(state=ProviderState.READY, chat_ready=True)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider)
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/health")
        result = endpoint()
        self.assertEqual(result.model_dump(), {
            "status": "ok",
            "vector_db_ready": True,
            "groq_configured": True,
        })
        self.assertEqual(provider.database_checks, 0)

    def test_health_reuses_snapshot_and_remains_degraded_before_lazy_initialization(self):
        provider = FakeProvider(state=ProviderState.NEW, chat_ready=False)
        app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider)
        endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/health")
        first = endpoint()
        second = endpoint()
        self.assertEqual(first.status, "degraded")
        self.assertFalse(first.vector_db_ready)
        self.assertEqual(second.model_dump(), first.model_dump())
        self.assertEqual(provider.database_checks, 0)

    def test_shutdown_result_drain_timeout_and_cleanup_failure_are_logged_safely(self):
        timeout_result = ProviderSnapshot(
            mode="legacy", state=ProviderState.CLOSING, pointer_resolution_ready=None,
            runtime_generation_ready=False, chat_ready=False, generation_id=None,
            pointer_revision=None, active_leases=2, failure_category=None,
            cleanup_state="drain_timeout",
        )
        cleanup_result = ProviderSnapshot(
            mode="pointer", state=ProviderState.CLOSED, pointer_resolution_ready=True,
            runtime_generation_ready=False, chat_ready=False, generation_id=None,
            pointer_revision=None, active_leases=0, failure_category="resource_cleanup_failed",
            cleanup_state="cleanup_failed",
        )
        for result, expected_event in (
            (timeout_result, "runtime.shutdown_drain_timeout"),
            (cleanup_result, "runtime.shutdown_cleanup_failed"),
        ):
            with self.subTest(expected_event=expected_event):
                provider = FakeProvider(shutdown_result=result)
                app = create_app(Settings(groq_api_key="test-only"), provider_factory=lambda _: provider)

                async def run():
                    async with app.router.lifespan_context(app):
                        pass

                with self.assertLogs("backend.request", level="INFO") as captured:
                    asyncio.run(run())
                self.assertTrue(any(expected_event in line for line in captured.output))
                self.assertNotIn("credential", "\\n".join(captured.output).lower())


if __name__ == "__main__":
    unittest.main()
