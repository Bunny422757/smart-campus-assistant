from __future__ import annotations

import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.app_runtime import LegacyRuntimeProvider, PointerRuntimeProvider, create_runtime_provider
from backend.config import Settings, get_settings
from backend.generation_manager import GenerationReadiness, GenerationResolution
from backend.runtime_provider import GenerationRuntimeProvider, ProviderInitializationError, ProviderState, ProviderUnavailableError
from backend.schemas import ChatRequest
from backend.service import CampusChatService


class LeaseProvider:
    mode = "legacy"

    def __init__(self):
        self.acquires = 0
        self.releases = 0
        self.store = SimpleNamespace(_collection=SimpleNamespace(get=Mock(return_value={
            "metadatas": [
                {"doc_type": "timetable_day", "section": "CSE A", "semester": "I-1"},
                {"doc_type": "syllabus", "section": "ignored", "semester": "ignored"},
            ],
        })))
        self.router = SimpleNamespace(invoke=Mock(return_value={"answer": "Synthetic answer", "source_documents": []}))

    def acquire(self):
        self.acquires += 1
        parent = self

        class Lease:
            vector_store = parent.store
            router = parent.router

            def __enter__(self):
                return self

            def __exit__(self, *_):
                parent.releases += 1

        return Lease()


class RuntimeReadinessTests(unittest.TestCase):
    def test_invalid_mode_and_incomplete_pointer_configuration_are_rejected(self):
        with self.assertRaises(ValueError):
            Settings(index_mode="auto")
        with self.assertRaises(ValueError):
            Settings(index_mode="pointer")

    def test_environment_pointer_configuration_failure_is_retained_without_legacy_fallback(self):
        invalid_values = {
            "SCA_INDEX_MODE": "pointer",
            "SCA_INDEX_ROOT": "",
            "SCA_COLLECTION_NAME": "",
            "SCA_EMBEDDING_MODEL_IDENTIFIER": "",
            "SCA_EMBEDDING_MODEL_REVISION": "",
            "SCA_EMBEDDING_DIMENSION": "",
            "SCA_METADATA_SCHEMA_VERSION": "",
        }
        with patch.dict(os.environ, invalid_values), patch("backend.config.load_dotenv"):
            settings = get_settings()
        self.assertEqual(settings.index_mode, "pointer")
        self.assertEqual(settings.pointer_configuration_failure, "pointer_configuration_incomplete")
        legacy = Mock()
        provider = create_runtime_provider(settings, legacy_vector_provider=legacy)
        with self.assertRaises(ProviderInitializationError) as raised:
            provider.initialize()
        self.assertEqual(raised.exception.category, "pointer_configuration_incomplete")
        self.assertFalse(provider.snapshot().runtime_generation_ready)
        self.assertFalse(provider.snapshot().pointer_resolution_ready)
        legacy.get.assert_not_called()
        legacy.status.assert_not_called()

    def test_legacy_provider_initialization_does_not_open_database(self):
        store_provider = Mock()
        settings = Settings(groq_api_key="test-only")
        provider = LegacyRuntimeProvider(settings, store_provider, lambda _: object())
        snapshot = provider.initialize()
        self.assertEqual(snapshot.state, ProviderState.READY)
        self.assertIsNone(snapshot.pointer_resolution_ready)
        self.assertFalse(snapshot.runtime_generation_ready)
        store_provider.get.assert_not_called()
        store_provider.status.assert_not_called()

    def test_legacy_chat_readiness_tracks_lazy_store_and_router_creation(self):
        store_provider = Mock()
        store_provider.get.return_value = object()
        provider = LegacyRuntimeProvider(
            Settings(groq_api_key="test-only"), store_provider, lambda _store: object(),
        )
        provider.initialize()
        self.assertFalse(provider.snapshot().chat_ready)
        with provider.acquire() as lease:
            _ = lease.router
        self.assertTrue(provider.snapshot().chat_ready)
        store_provider.get.assert_called_once()
        store_provider.status.assert_not_called()

    def test_pointer_database_diagnostic_uses_live_collection_count(self):
        collection = SimpleNamespace(count=Mock(return_value=17))
        runtime = SimpleNamespace(
            router=object(), vector_store=object(), collection=collection,
            descriptor=SimpleNamespace(generation_id="synthetic", pointer_revision=1),
        )
        inner = GenerationRuntimeProvider(lambda: runtime, mode="generation")
        inner.initialize()
        provider = PointerRuntimeProvider(inner, {"ready": True})
        self.assertEqual(provider.database_status(), (True, 17, None))
        collection.count.assert_called_once_with()

    def test_legacy_mode_never_resolves_pointer_and_retains_lazy_store(self):
        store_provider = Mock()
        provider = create_runtime_provider(Settings(), legacy_vector_provider=store_provider)
        with patch("backend.app_runtime.resolve_active_generation") as resolve:
            provider.initialize()
        resolve.assert_not_called()
        store_provider.get.assert_not_called()

    def test_pointer_failure_never_falls_back_to_legacy_provider(self):
        with TemporaryDirectory() as temp:
            settings = Settings(
                index_mode="pointer",
                pointer_index_root=Path(temp),
                pointer_collection_name="synthetic",
                pointer_embedding_model_identifier="synthetic-model",
                pointer_embedding_model_revision="abc123",
                pointer_embedding_dimension=3,
                pointer_metadata_schema_version=1,
            )
            failed_resolution = GenerationResolution(
                descriptor=None,
                readiness=GenerationReadiness(
                    pointer_valid=False,
                    pointer_revision=None,
                    expected_generation_id=None,
                    manifest_valid=None,
                    compatibility_result="not_checked",
                    compatibility_checks=(),
                    pointer_resolution_ready=False,
                    runtime_readiness="not_assessed",
                    failure_category="pointer_missing",
                    diagnostic="Active-generation pointer is missing.",
                ),
            )
            legacy = Mock()
            provider = create_runtime_provider(
                settings,
                legacy_vector_provider=legacy,
                runtime_factories={
                    "embedding_factory": Mock(),
                    "embedding_inspector": Mock(),
                    "chroma_client_factory": Mock(),
                    "vector_store_factory": Mock(),
                    "router_factory": Mock(),
                },
            )
            with patch("backend.app_runtime.resolve_active_generation", return_value=failed_resolution):
                with self.assertRaises(ProviderInitializationError):
                    provider.initialize()
            self.assertEqual(provider.snapshot().pointer_resolution_ready, False)
            legacy.get.assert_not_called()
            legacy.status.assert_not_called()

    def test_pointer_mode_publishes_only_after_resolution_recheck(self):
        with TemporaryDirectory() as temp:
            settings = Settings(
                index_mode="pointer",
                pointer_index_root=Path(temp),
                pointer_collection_name="synthetic",
                pointer_embedding_model_identifier="synthetic-model",
                pointer_embedding_model_revision="abc123",
                pointer_embedding_dimension=3,
                pointer_metadata_schema_version=1,
                groq_api_key="test-only",
            )
            descriptor = SimpleNamespace(generation_id="synthetic-generation", pointer_revision=9)
            resolution = GenerationResolution(
                descriptor=descriptor,
                readiness=GenerationReadiness(
                    pointer_valid=True,
                    pointer_revision=9,
                    expected_generation_id="synthetic-generation",
                    manifest_valid=True,
                    compatibility_result="compatible",
                    compatibility_checks=(),
                    pointer_resolution_ready=True,
                    runtime_readiness="not_assessed",
                    failure_category=None,
                    diagnostic="synthetic test resolution",
                ),
            )
            runtime = SimpleNamespace(
                descriptor=descriptor,
                handle_id="synthetic-handle",
                router=object(),
                vector_store=object(),
                readiness=SimpleNamespace(ready=True),
            )
            legacy = Mock()
            with (
                patch("backend.app_runtime.resolve_active_generation", return_value=resolution) as resolve,
                patch("backend.app_runtime.build_generation_handle", return_value=runtime) as build,
            ):
                provider = create_runtime_provider(settings, legacy_vector_provider=legacy)
                snapshot = provider.initialize()
            self.assertEqual(resolve.call_count, 2)
            build.assert_called_once()
            self.assertEqual(snapshot.mode, "pointer")
            self.assertTrue(snapshot.pointer_resolution_ready)
            self.assertTrue(snapshot.runtime_generation_ready)
            self.assertEqual(snapshot.generation_id, "synthetic-generation")
            legacy.get.assert_not_called()
            legacy.status.assert_not_called()
            provider.shutdown()

    def test_pointer_revision_change_during_startup_prevents_publication(self):
        with TemporaryDirectory() as temp:
            settings = Settings(
                index_mode="pointer",
                pointer_index_root=Path(temp),
                pointer_collection_name="synthetic",
                pointer_embedding_model_identifier="synthetic-model",
                pointer_embedding_model_revision="abc123",
                pointer_embedding_dimension=3,
                pointer_metadata_schema_version=1,
            )

            def resolution(revision):
                descriptor = SimpleNamespace(generation_id="same-generation", pointer_revision=revision)
                return GenerationResolution(
                    descriptor=descriptor,
                    readiness=GenerationReadiness(
                        pointer_valid=True,
                        pointer_revision=revision,
                        expected_generation_id=descriptor.generation_id,
                        manifest_valid=True,
                        compatibility_result="compatible",
                        compatibility_checks=(),
                        pointer_resolution_ready=True,
                        runtime_readiness="not_assessed",
                        failure_category=None,
                        diagnostic="synthetic resolution",
                    ),
                )

            resources = {name: object() for name in ("embedding", "chroma_client", "collection", "vector_store", "router")}
            runtime = SimpleNamespace(
                descriptor=resolution(1).descriptor,
                handle_id="test-handle",
                router=resources["router"],
                vector_store=resources["vector_store"],
                embedding=resources["embedding"],
                chroma_client=resources["chroma_client"],
                collection=resources["collection"],
                readiness=SimpleNamespace(ready=True),
            )
            cleaned = []
            cleanup = {
                name: lambda resource, name=name: cleaned.append((name, resource))
                for name in ("router", "vector_store", "collection", "client", "embedding")
            }
            cleanup["router"] = lambda _resource: (_ for _ in ()).throw(
                RuntimeError("synthetic credential and protected path")
            )
            factories = {"cleanup_callbacks": cleanup}
            provider = create_runtime_provider(settings, runtime_factories=factories)
            with (
                patch("backend.app_runtime.resolve_active_generation", side_effect=(resolution(1), resolution(2))),
                patch("backend.app_runtime.build_generation_handle", return_value=runtime),
            ):
                with self.assertLogs("backend.request", level="INFO") as captured:
                    with self.assertRaises(ProviderInitializationError) as raised:
                        provider.initialize()
            self.assertEqual(raised.exception.category, "pointer_changed_during_initialization")
            self.assertEqual(provider.snapshot().state, ProviderState.FAILED)
            self.assertEqual(provider.snapshot().generation_id, None)
            self.assertEqual(
                [name for name, _ in cleaned],
                ["vector_store", "collection", "client", "embedding"],
            )
            log_text = "\\n".join(captured.output)
            self.assertIn("generation.pointer_change_cleanup_failed", log_text)
            self.assertIn("router", log_text)
            self.assertNotIn("credential", log_text)
            self.assertNotIn("protected path", log_text)
            with self.assertRaises(ProviderUnavailableError):
                provider.acquire()

    def test_chat_invocation_remains_serialized_between_leased_requests(self):
        provider = LeaseProvider()
        first_started = threading.Event()
        release_first = threading.Event()
        second_acquired = threading.Event()
        second_waiting_for_service_lock = threading.Event()
        active = 0
        maximum_active = 0
        invocation_count = 0
        calls_lock = threading.Lock()

        def invoke(_payload):
            nonlocal active, maximum_active, invocation_count
            with calls_lock:
                invocation_count += 1
                call_number = invocation_count
                active += 1
                maximum_active = max(maximum_active, active)
            if call_number == 1:
                first_started.set()
                self.assertTrue(release_first.wait(3))
            with calls_lock:
                active -= 1
            return {"answer": "ok", "source_documents": []}

        provider.router.invoke.side_effect = invoke
        original_acquire = provider.acquire

        def tracked_acquire():
            lease = original_acquire()
            if provider.acquires == 2:
                second_acquired.set()
            return lease

        provider.acquire = tracked_acquire
        service = CampusChatService(Settings(groq_api_key="test-only"), provider)

        service_lock = threading.Lock()
        service_lock_attempts = 0

        class ObservedServiceLock:
            def __enter__(self):
                nonlocal service_lock_attempts
                service_lock_attempts += 1
                if service_lock_attempts == 2:
                    second_waiting_for_service_lock.set()
                service_lock.acquire()
                return self

            def __exit__(self, *_):
                service_lock.release()

        service._lock = ObservedServiceLock()
        errors = []

        def ask():
            try:
                service.answer(ChatRequest(message="Show Monday timetable"))
            except Exception as exc:
                errors.append(exc)

        first = threading.Thread(target=ask)
        second = threading.Thread(target=ask)
        first.start()
        self.assertTrue(first_started.wait(2))
        second.start()
        self.assertTrue(second_acquired.wait(2))
        self.assertTrue(second_waiting_for_service_lock.wait(2))
        self.assertEqual(provider.router.invoke.call_count, 1)
        release_first.set()
        first.join(3)
        second.join(3)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(maximum_active, 1)
        self.assertEqual(provider.releases, 2)

    def test_chat_and_timetable_metadata_each_use_one_released_lease(self):
        provider = LeaseProvider()
        service = CampusChatService(Settings(groq_api_key="test-only"), provider)
        answer, category, sources = service.answer(ChatRequest(message="Show Monday timetable"))
        self.assertEqual((answer, category, sources), ("Synthetic answer", "Timetable", []))
        self.assertEqual(provider.acquires, 1)
        self.assertEqual(provider.releases, 1)

        sections, semesters = service.timetable_filters()
        self.assertEqual(sections, ["CSE A"])
        self.assertEqual(semesters, ["I-1"])
        self.assertEqual(provider.acquires, 2)
        self.assertEqual(provider.releases, 2)
        provider.router.invoke.assert_called_once()

    def test_chat_lease_is_released_when_router_raises(self):
        provider = LeaseProvider()
        provider.router.invoke.side_effect = RuntimeError("synthetic failure")
        service = CampusChatService(Settings(groq_api_key="test-only"), provider)
        with self.assertRaises(RuntimeError):
            service.answer(ChatRequest(message="Show Monday timetable"))
        self.assertEqual(provider.acquires, 1)
        self.assertEqual(provider.releases, 1)


if __name__ == "__main__":
    unittest.main()
