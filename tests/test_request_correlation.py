from __future__ import annotations

import json
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.config import Settings


class _Provider:
    def initialize(self):
        return None

    def snapshot(self):
        return type("Snapshot", (), {"state": type("State", (), {"value": "ready"})()})()

    def database_status(self):
        return True, 1, None

    def acquire(self):
        raise AssertionError("Chat path uses the stubbed service")

    def shutdown(self, *, timeout):
        return None


def _principal(_request):
    return AuthenticatedPrincipal("synthetic-user", frozenset({Role.STUDENT, Role.OPERATOR}))


def _make_app(settings: Settings | None = None):
    app = create_app(
        settings or Settings(environment="test", auth_mode="required", groq_api_key="synthetic"),
        provider_factory=lambda _settings: _Provider(),
        identity_resolver=_principal,
    )
    return app


class RequestCorrelationTests(unittest.TestCase):
    def test_success_header_is_server_generated_and_overwrites_client_value(self):
        with TestClient(_make_app()) as client:
            response = client.get("/live", headers={"X-Request-ID": "client-controlled"})
        request_id = response.headers.get("x-request-id")
        self.assertRegex(request_id or "", re.compile(r"^[0-9a-f]{32}$"))
        self.assertNotEqual(request_id, "client-controlled")

    def test_validation_body_limit_and_auth_errors_share_header_and_envelope_id(self):
        settings = Settings(
            environment="test", auth_mode="required", groq_api_key="synthetic",
            max_request_body_bytes=1024,
        )
        app = _make_app(settings)
        with TestClient(app) as client:
            invalid = client.post("/chat", json={"unexpected": "synthetic-invalid-field"})
            malformed = client.post("/chat", content=b'{"message":"synthetic-private', headers={"Content-Type": "application/json"})
            oversized = client.post("/chat", content=b"{" + b" " * 1024)
        for response, status in ((invalid, 422), (malformed, 422), (oversized, 413)):
            self.assertEqual(response.status_code, status)
            self.assertEqual(response.json()["error"]["request_id"], response.headers["x-request-id"])

        anonymous_app = create_app(
            Settings(environment="test", auth_mode="required", groq_api_key="synthetic"),
            provider_factory=lambda _settings: _Provider(),
            identity_resolver=lambda _request: None,
        )
        with TestClient(anonymous_app) as client:
            denied = client.post("/chat", json={"message": "hello campus"})
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(denied.json()["error"]["request_id"], denied.headers["x-request-id"])

    def test_unexpected_exception_is_sanitized_and_correlated(self):
        app = _make_app()

        @app.get("/synthetic-failure")
        def fail():
            raise RuntimeError("private-prompt-and-filesystem-path")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/synthetic-failure")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["request_id"], response.headers["x-request-id"])
        self.assertNotIn("private-prompt-and-filesystem-path", response.text)

    def test_concurrent_requests_have_distinct_ids(self):
        app = _make_app()
        barrier = threading.Barrier(2)

        @app.get("/synthetic-concurrent/{item_id}")
        def concurrent(item_id: str):
            barrier.wait(timeout=3)
            return {"item": item_id}

        with TestClient(app) as client:
            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(lambda item: client.get(f"/synthetic-concurrent/{item}"), ("a", "b")))
        ids = [response.headers["x-request-id"] for response in responses]
        self.assertEqual(len(set(ids)), 2)

    def test_structured_logs_have_safe_fields_and_omit_request_content(self):
        app = _make_app()
        secret_marker = "SYNTHETIC-PRIVATE-PROMPT-MARKER"
        with self.assertLogs("backend.request", level="INFO") as captured:
            with TestClient(app) as client:
                response = client.get("/live?private_query_parameter=do-not-log")
                client.post("/chat", json={"message": secret_marker + ("z" * 500)})

        entries = [json.loads(record.getMessage()) for record in captured.records]
        completion = next(item for item in entries if item["event"] == "http.request.completed" and item.get("route") == "/live")
        self.assertEqual(completion["request_id"], response.headers["x-request-id"])
        self.assertEqual(completion["method"], "GET")
        self.assertEqual(completion["status"], 200)
        self.assertIsInstance(completion["duration_ms"], (int, float))
        combined = "\n".join(record.getMessage() for record in captured.records)
        self.assertNotIn(secret_marker, combined)
        self.assertNotIn("private_query_parameter", combined)

    def test_admission_failure_is_correlated(self):
        app = _make_app(Settings(
            environment="test", auth_mode="required", groq_api_key="synthetic",
            chat_max_inflight=1, chat_max_waiters=0, chat_max_wait_seconds=0,
        ))
        entered = threading.Event()
        release = threading.Event()

        def slow_answer(_request):
            entered.set()
            release.wait(timeout=3)
            return "synthetic answer", "Syllabus", []

        app.state.chat_service.answer = Mock(side_effect=slow_answer)
        with TestClient(app) as client:
            with ThreadPoolExecutor(max_workers=1) as pool:
                first_future = pool.submit(client.post, "/chat", json={"message": "syllabus"})
                self.assertTrue(entered.wait(timeout=2))
                rejected = client.post("/chat", json={"message": "syllabus"})
                release.set()
                first = first_future.result(timeout=3)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(rejected.status_code, 503)
        self.assertEqual(rejected.json()["error"]["request_id"], rejected.headers["x-request-id"])


if __name__ == "__main__":
    unittest.main()
