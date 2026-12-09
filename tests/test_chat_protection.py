from __future__ import annotations

import asyncio
import os
import threading
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.chat_admission import ChatAdmissionController, ChatAdmissionError
from backend.config import Settings, get_settings


class ChatAdmissionTests(unittest.TestCase):
    def test_capacity_rejects_immediately_when_waiters_disabled(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=0, max_wait_seconds=1)
        with gate.admit():
            with self.assertRaises(ChatAdmissionError) as raised:
                with gate.admit():
                    self.fail("saturated request must not be admitted")
            self.assertEqual(raised.exception.category, "chat_capacity_exhausted")
            self.assertEqual(gate.snapshot(), (1, 0, False))
        self.assertEqual(gate.snapshot(), (0, 0, False))

    def test_waiter_is_bounded_and_admitted_after_capacity_releases(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=1, max_wait_seconds=1)
        admitted = threading.Event()
        with gate.admit():
            worker = threading.Thread(target=lambda: self._admit_and_signal(gate, admitted))
            worker.start()
            with gate._condition:
                self.assertTrue(gate._condition.wait_for(lambda: gate._waiting == 1, timeout=1))
            with self.assertRaises(ChatAdmissionError) as raised:
                with gate.admit():
                    self.fail("waiter limit must reject another request")
            self.assertEqual(raised.exception.category, "chat_capacity_exhausted")
        self.assertTrue(admitted.wait(1))
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(gate.snapshot(), (0, 0, False))

    @staticmethod
    def _admit_and_signal(gate, event):
        with gate.admit():
            event.set()

    def test_wait_timeout_releases_waiter_slot(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=1, max_wait_seconds=0.03)
        with gate.admit():
            with self.assertRaises(ChatAdmissionError) as raised:
                with gate.admit():
                    self.fail("wait must time out")
        self.assertEqual(raised.exception.category, "chat_admission_timeout")
        self.assertEqual(gate.snapshot(), (0, 0, False))

    def test_permit_released_after_base_exception_cancellation(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=0, max_wait_seconds=0)
        with self.assertRaises(asyncio.CancelledError):
            with gate.admit():
                raise asyncio.CancelledError()
        self.assertEqual(gate.snapshot(), (0, 0, False))

    def test_shutdown_closes_admission_and_drains_active_request(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=1, max_wait_seconds=1)
        release = threading.Event()
        entered = threading.Event()

        def active_request():
            with gate.admit():
                entered.set()
                release.wait(2)

        worker = threading.Thread(target=active_request)
        worker.start()
        self.assertTrue(entered.wait(1))
        result = []
        shutdown = threading.Thread(target=lambda: result.append(gate.close_and_drain(timeout=2)))
        shutdown.start()
        with gate._condition:
            self.assertTrue(gate._condition.wait_for(lambda: gate._closing, timeout=1))
        with self.assertRaises(ChatAdmissionError) as raised:
            with gate.admit():
                self.fail("closing gate must reject admission")
        self.assertEqual(raised.exception.category, "chat_shutting_down")
        release.set()
        worker.join(2)
        shutdown.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(shutdown.is_alive())
        self.assertEqual(result, [True])
        self.assertEqual(gate.snapshot(), (0, 0, True))

    def test_shutdown_timeout_keeps_active_admission_accounted_for(self):
        gate = ChatAdmissionController(max_inflight=1, max_waiters=0, max_wait_seconds=0)
        with gate.admit():
            self.assertFalse(gate.close_and_drain(timeout=0))
            self.assertEqual(gate.snapshot(), (1, 0, True))
        self.assertEqual(gate.snapshot(), (0, 0, True))


class _FakeLease:
    def __init__(self, provider):
        self.router = provider.router
        self._provider = provider

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._provider.releases += 1


class _FakeRuntimeProvider:
    def __init__(self, invoke=None):
        self.releases = 0
        self.router = SimpleNamespace(invoke=invoke or Mock(return_value={"answer": "synthetic", "source_documents": []}))

    def initialize(self):
        return None

    def acquire(self):
        return _FakeLease(self)

    def snapshot(self):
        return SimpleNamespace(state=SimpleNamespace(value="ready"))

    def shutdown(self, *, timeout):
        return None


def _resolver(_request):
    return AuthenticatedPrincipal("synthetic-user", frozenset({Role.STUDENT}))


def _test_app(provider, **overrides):
    settings = Settings(
        environment="test",
        auth_mode="required",
        groq_api_key="synthetic-test-key",
        **overrides,
    )
    return create_app(settings, provider_factory=lambda _: provider, identity_resolver=_resolver)


def _rate_limit_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers={"retry-after": "7"})
    return RateLimitError("synthetic provider response body", response=response, body={"private": "synthetic"})


def _status_error(status):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return APIStatusError("synthetic provider response body", response=response, body={"private": "synthetic"})


class ChatApiProtectionTests(unittest.TestCase):
    def test_saturated_chat_returns_safe_503_without_retry_after(self):
        provider = _FakeRuntimeProvider()
        app = _test_app(provider, chat_max_inflight=1, chat_max_waiters=0, chat_max_wait_seconds=0)
        with TestClient(app) as client:
            with app.state.chat_admission.admit():
                response = client.post("/chat", json={"message": "Show Monday timetable"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "chat_capacity_exhausted")
        self.assertEqual(response.json()["error"]["request_id"], response.headers["x-request-id"])
        self.assertNotIn("retry-after", response.headers)
        self.assertEqual(provider.releases, 0)

    def test_chat_success_releases_runtime_lease_and_admission_permit(self):
        provider = _FakeRuntimeProvider()
        app = _test_app(provider)
        with TestClient(app) as client:
            response = client.post("/chat", json={"message": "Show Monday timetable"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(provider.releases, 1)
        self.assertEqual(app.state.chat_admission.snapshot(), (0, 0, True))

    def test_provider_failure_releases_runtime_lease_and_admission_permit(self):
        provider = _FakeRuntimeProvider(invoke=Mock(side_effect=RuntimeError("synthetic failure")))
        app = _test_app(provider)
        with TestClient(app) as client:
            response = client.post("/chat", json={"message": "Show Monday timetable"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "internal_server_error")
        self.assertEqual(provider.releases, 1)
        self.assertEqual(app.state.chat_admission.snapshot(), (0, 0, True))
        self.assertNotIn("synthetic failure", response.text)

    def test_rate_limit_and_timeout_errors_are_sanitized_without_retry_header(self):
        cases = (
            (_rate_limit_error(), 429, "provider_rate_limited"),
            (APITimeoutError(httpx.Request("POST", "https://api.groq.com/request")), 504, "provider_timeout"),
            (APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/request")), 503, "provider_unavailable"),
            (_status_error(503), 503, "provider_unavailable"),
            (_status_error(400), 502, "provider_request_failed"),
        )
        for error, status, code in cases:
            with self.subTest(code=code):
                provider = _FakeRuntimeProvider(invoke=Mock(side_effect=error))
                with TestClient(_test_app(provider)) as client:
                    response = client.post("/chat", json={"message": "Show Monday timetable"})
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotIn("retry-after", response.headers)
                self.assertNotIn("synthetic provider response", response.text)
                self.assertEqual(provider.releases, 1)


class ProviderTimeoutConfigurationTests(unittest.TestCase):
    def test_settings_defaults_and_invalid_values(self):
        settings = Settings()
        self.assertEqual(settings.chat_max_inflight, 1)
        self.assertEqual(settings.chat_max_waiters, 2)
        self.assertEqual(settings.chat_max_wait_seconds, 2.0)
        self.assertEqual(settings.groq_timeout_seconds, 60.0)
        self.assertEqual(settings.groq_connect_timeout_seconds, 5.0)
        self.assertEqual(settings.groq_read_timeout_seconds, 60.0)
        self.assertEqual(settings.groq_max_retries, 0)
        for values in (
            {"chat_max_inflight": 0},
            {"chat_max_waiters": -1},
            {"chat_max_wait_seconds": float("nan")},
            {"groq_timeout_seconds": 0},
            {"groq_connect_timeout_seconds": float("inf")},
            {"groq_read_timeout_seconds": 301},
            {"groq_max_retries": 1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Settings(**values)

    def test_environment_settings_are_loaded_and_nonzero_retries_fail_closed(self):
        values = {
            "GROQ_API_KEY": "test-only",
            "SCA_CHAT_MAX_INFLIGHT": "3",
            "SCA_CHAT_MAX_WAITERS": "4",
            "SCA_CHAT_MAX_WAIT_SECONDS": "1.5",
            "SCA_GROQ_TIMEOUT_SECONDS": "45",
            "SCA_GROQ_CONNECT_TIMEOUT_SECONDS": "3",
            "SCA_GROQ_READ_TIMEOUT_SECONDS": "40",
            "SCA_GROQ_MAX_RETRIES": "0",
        }
        with patch.dict(os.environ, values), patch("backend.config.load_dotenv"):
            configured = get_settings()
        self.assertEqual(configured.chat_max_inflight, 3)
        self.assertEqual(configured.chat_max_waiters, 4)
        self.assertEqual(configured.chat_max_wait_seconds, 1.5)
        self.assertEqual(configured.groq_timeout_seconds, 45.0)
        self.assertEqual(configured.groq_connect_timeout_seconds, 3.0)
        self.assertEqual(configured.groq_read_timeout_seconds, 40.0)
        self.assertEqual(configured.groq_max_retries, 0)
        with patch.dict(os.environ, {**values, "SCA_GROQ_MAX_RETRIES": "1"}), patch("backend.config.load_dotenv"):
            with self.assertRaisesRegex(ValueError, "SCA_GROQ_MAX_RETRIES must be 0"):
                get_settings()

    @unittest.skipUnless(find_spec("langchain_groq"), "optional legacy router dependencies")
    def test_dynamic_router_passes_explicit_supported_timeout_and_no_retries(self):
        from router import DynamicRouterChain

        fake_vectorstore = SimpleNamespace(as_retriever=Mock(return_value=object()))
        with patch("router.ChatGroq") as chat_groq:
            DynamicRouterChain(
                fake_vectorstore,
                "Synthetic Campus",
                "SC",
                groq_api_key="test-only",
                groq_model="synthetic-model",
                groq_timeout_seconds=40,
                groq_connect_timeout_seconds=4,
                groq_read_timeout_seconds=35,
                groq_max_retries=0,
            )
        kwargs = chat_groq.call_args.kwargs
        timeout = kwargs["timeout"]
        self.assertIsInstance(timeout, httpx.Timeout)
        self.assertEqual(timeout.connect, 4)
        self.assertEqual(timeout.read, 35)
        self.assertEqual(kwargs["max_retries"], 0)


if __name__ == "__main__":
    unittest.main()
