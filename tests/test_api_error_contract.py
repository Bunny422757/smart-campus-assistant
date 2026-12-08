from __future__ import annotations

import unittest
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.config import Settings


class _Provider:
    def __init__(self, *, database_error=None):
        self.database_error = database_error

    def initialize(self):
        return None

    def snapshot(self):
        return SimpleNamespace(state=SimpleNamespace(value="ready"))

    def database_status(self):
        if self.database_error:
            raise self.database_error
        return True, 3, None

    def acquire(self):
        raise AssertionError("Chat is not expected in this test")

    def shutdown(self, *, timeout):
        return None


def _student(_request):
    return AuthenticatedPrincipal("synthetic-student", frozenset({Role.STUDENT}))


def _operator(_request):
    return AuthenticatedPrincipal("synthetic-operator", frozenset({Role.OPERATOR}))


def _app(*, resolver=_student, provider=None, **settings_overrides):
    settings = Settings(
        environment="test",
        auth_mode="required",
        groq_api_key="synthetic-test-value",
        **settings_overrides,
    )
    return create_app(
        settings,
        provider_factory=lambda _: provider or _Provider(),
        identity_resolver=resolver,
    )


def _assert_error(test: unittest.TestCase, response, *, status: int, code: str) -> dict:
    test.assertEqual(response.status_code, status)
    payload = response.json()
    test.assertEqual(set(payload), {"error"})
    error = payload["error"]
    test.assertEqual(error["code"], code)
    test.assertIsInstance(error["message"], str)
    test.assertTrue(error["message"])
    request_id = response.headers.get("x-request-id")
    test.assertIsInstance(request_id, str)
    test.assertEqual(len(request_id), 32)
    test.assertEqual(error["request_id"], request_id)
    return error


class SafeApiErrorContractTests(unittest.TestCase):
    def test_chat_validation_does_not_echo_submitted_text_or_pydantic_input(self):
        marker = "CHAT-PRIVATE-MARKER-91f21"
        with TestClient(_app()) as client:
            response = client.post("/chat", json={"message": marker + ("x" * 4_000)})
        error = _assert_error(self, response, status=422, code="validation_error")
        self.assertNotIn(marker, response.text)
        self.assertLessEqual(len(response.content), 2_048)
        self.assertLessEqual(len(error["details"]), 8)
        for detail in error["details"]:
            self.assertEqual(set(detail), {"location", "kind"})
            self.assertNotIn("input", detail)
            self.assertNotIn("ctx", detail)

    def test_pdf_validation_does_not_echo_content_or_unknown_location_keys(self):
        marker = "PDF-PRIVATE-MARKER-6ba3"
        messages = [
            {"role": "unknown-role-secret", "content": marker + ("y" * 10_000)}
            for _ in range(24)
        ]
        with TestClient(_app()) as client:
            response = client.post("/export/pdf", json={"messages": messages})
        error = _assert_error(self, response, status=422, code="validation_error")
        self.assertNotIn(marker, response.text)
        self.assertNotIn("unknown-role-secret", response.text)
        self.assertLessEqual(len(response.content), 2_048)
        self.assertLessEqual(len(error["details"]), 8)

    def test_malformed_json_has_safe_validation_envelope(self):
        marker = "BODY-SECRET-CONTENT"
        with TestClient(_app()) as client:
            response = client.post(
                "/chat",
                content=(b'{"message":"' + marker.encode("ascii")),
                headers={"Content-Type": "application/json"},
            )
        error = _assert_error(self, response, status=422, code="validation_error")
        self.assertNotIn(marker, response.text)
        self.assertIn("json_invalid", {item["kind"] for item in error["details"]})

    def test_authentication_status_and_headers_use_error_envelope(self):
        with TestClient(_app(resolver=lambda _request: None)) as client:
            unauthorized = client.post("/chat", json={"message": "stock market"})
        _assert_error(self, unauthorized, status=401, code="authentication_required")
        self.assertEqual(unauthorized.headers.get("www-authenticate"), "Bearer")

        with TestClient(_app()) as client:
            forbidden = client.get("/db/verify")
        _assert_error(self, forbidden, status=403, code="permission_denied")

    def test_body_limit_keeps_413_envelope(self):
        with TestClient(_app(max_request_body_bytes=128)) as client:
            response = client.post(
                "/chat",
                content=b"{" + b" " * 128,
                headers={"Content-Type": "application/json"},
            )
        _assert_error(self, response, status=413, code="request_body_too_large")

    def test_operator_database_error_is_sanitized(self):
        provider = _Provider(database_error=RuntimeError("private path and credentials"))
        with TestClient(_app(resolver=_operator, provider=provider)) as client:
            response = client.get("/db/verify")
        _assert_error(self, response, status=503, code="database_unavailable")
        self.assertNotIn("private path", response.text)
        self.assertNotIn("credentials", response.text)

    def test_unexpected_application_exception_returns_bounded_500_envelope(self):
        app = _app()

        @app.get("/synthetic-unexpected-error")
        def unexpected_error():
            raise RuntimeError("do-not-return-this-secret-path")

        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/synthetic-unexpected-error")
        _assert_error(self, response, status=500, code="internal_server_error")
        self.assertNotIn("do-not-return-this-secret-path", response.text)
        self.assertLessEqual(len(response.content), 2_048)

    def test_disabled_maintenance_errors_use_safe_envelopes(self):
        with TestClient(_app()) as client:
            clear = client.post("/db/clear")
            rebuild = client.post("/db/rebuild")
        _assert_error(self, clear, status=503, code="database_clear_disabled")
        _assert_error(self, rebuild, status=503, code="database_rebuild_disabled")

    def test_not_found_error_is_normalized(self):
        with TestClient(_app()) as client:
            response = client.get("/does-not-exist")
        _assert_error(self, response, status=404, code="not_found")


if __name__ == "__main__":
    unittest.main()
