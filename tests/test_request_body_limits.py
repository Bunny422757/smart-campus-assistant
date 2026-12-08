from __future__ import annotations

import asyncio
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.config import Settings
from backend.request_limits import RequestBodyLimitMiddleware


async def _run_middleware(chunks, *, limit=8, headers=()):
    observed = bytearray()
    output = []

    async def endpoint(scope, receive, send):
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            observed.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": bytes(observed), "more_body": False})

    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    if not messages:
        messages = [{"type": "http.request", "body": b"", "more_body": False}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        output.append(message)

    middleware = RequestBodyLimitMiddleware(endpoint, max_body_bytes=limit)
    scope = {"type": "http", "method": "POST", "path": "/test", "headers": list(headers)}
    await middleware(scope, receive, send)
    status = next(message["status"] for message in output if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in output if message["type"] == "http.response.body")
    return status, body, bytes(observed)


class RequestBodyLimitMiddlewareTests(unittest.TestCase):
    def test_below_and_exact_limit_are_accepted(self):
        for payload in (b"1234567", b"12345678"):
            with self.subTest(size=len(payload)):
                status, response_body, received = asyncio.run(_run_middleware([payload]))
                self.assertEqual(status, 200)
                self.assertEqual(response_body, payload)
                self.assertEqual(received, payload)

    def test_chunked_body_over_limit_is_rejected_before_consuming_later_chunks(self):
        status, body, received = asyncio.run(_run_middleware([b"12345", b"6789", b"ignored"]))
        self.assertEqual(status, 413)
        self.assertIn(b"request_body_too_large", body)
        self.assertEqual(received, b"12345")

    def test_chunked_body_is_limited_even_when_endpoint_does_not_read_it(self):
        output = []
        chunks = [
            {"type": "http.request", "body": b"12345", "more_body": True},
            {"type": "http.request", "body": b"6789", "more_body": False},
        ]

        async def endpoint(_scope, _receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        async def receive():
            return chunks.pop(0) if chunks else {"type": "http.disconnect"}

        async def send(message):
            output.append(message)

        middleware = RequestBodyLimitMiddleware(endpoint, max_body_bytes=8)
        scope = {"type": "http", "method": "GET", "path": "/live", "headers": []}
        asyncio.run(middleware(scope, receive, send))
        status = next(message["status"] for message in output if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in output if message["type"] == "http.response.body")
        self.assertEqual(status, 413)
        self.assertIn(b"request_body_too_large", body)

    def test_missing_content_length_is_bounded_by_actual_bytes(self):
        status, _, received = asyncio.run(_run_middleware([b"1234"], headers=()))
        self.assertEqual(status, 200)
        self.assertEqual(received, b"1234")

    def test_understated_content_length_does_not_bypass_actual_byte_count(self):
        status, body, received = asyncio.run(
            _run_middleware([b"1234", b"56789"], headers=((b"content-length", b"2"),))
        )
        self.assertEqual(status, 413)
        self.assertIn(b"request_body_too_large", body)
        self.assertEqual(received, b"1234")

    def test_oversized_declared_length_is_rejected_without_calling_application(self):
        called = []

        async def endpoint(*_args):
            called.append(True)

        middleware = RequestBodyLimitMiddleware(endpoint, max_body_bytes=8)
        output = []

        async def receive():
            self.fail("middleware should reject from Content-Length before reading")

        async def send(message):
            output.append(message)

        scope = {"type": "http", "method": "POST", "path": "/", "headers": [(b"content-length", b"9")]}
        asyncio.run(middleware(scope, receive, send))
        self.assertFalse(called)
        self.assertEqual(next(m["status"] for m in output if m["type"] == "http.response.start"), 413)

    def test_malformed_or_ambiguous_content_length_is_rejected(self):
        cases = (
            (((b"content-length", b"1x"),), 400, b"invalid_content_length"),
            (((b"content-length", b"1"), (b"content-length", b"1")), 400, b"invalid_content_length"),
            (((b"content-length", b"9" * 5000),), 413, b"request_body_too_large"),
        )
        for headers, expected_status, expected_code in cases:
            with self.subTest(expected_status=expected_status, header_count=len(headers)):
                status, body, _ = asyncio.run(_run_middleware([b"1"], headers=headers))
                self.assertEqual(status, expected_status)
                self.assertIn(expected_code, body)


class _FakeProvider:
    def initialize(self):
        return None

    def snapshot(self):
        return SimpleNamespace(state=SimpleNamespace(value="ready"))

    def shutdown(self, *, timeout):
        return None


def _test_resolver(_request):
    return AuthenticatedPrincipal("test-user", frozenset({Role.STUDENT}))


def _test_app(**settings_overrides):
    settings = Settings(
        environment="test",
        auth_mode="required",
        groq_api_key="configured-for-tests",
        **settings_overrides,
    )
    return create_app(
        settings,
        provider_factory=lambda _settings: _FakeProvider(),
        identity_resolver=_test_resolver,
    )


class RequestAndPdfContractTests(unittest.TestCase):
    def test_app_rejects_oversized_request_with_413(self):
        app = _test_app(max_request_body_bytes=128)
        with TestClient(app) as client:
            response = client.post("/chat", content=b"{" + b" " * 128, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["error"]["code"], "request_body_too_large")

    def test_malformed_json_keeps_safe_validation_response(self):
        with TestClient(_test_app()) as client:
            response = client.post("/chat", content=b"{", headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)

    def test_pdf_message_count_configuration_is_enforced(self):
        app = _test_app(max_pdf_messages=1)
        with TestClient(app) as client:
            response = client.post("/export/pdf", json={"messages": [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
            ]})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "pdf_message_limit_exceeded")

    def test_pdf_aggregate_char_limit_is_enforced(self):
        app = _test_app(max_pdf_total_chars=5)
        with TestClient(app) as client:
            response = client.post("/export/pdf", json={"messages": [
                {"role": "user", "content": "123"},
                {"role": "assistant", "content": "456"},
            ]})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "pdf_total_text_limit_exceeded")

    def test_small_pdf_export_still_returns_pdf(self):
        with TestClient(_test_app()) as client:
            response = client.post("/export/pdf", json={"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"%PDF"))

    def test_settings_reject_invalid_limits(self):
        for setting in (
            {"max_request_body_bytes": 0},
            {"max_request_body_bytes": True},
            {"max_request_body_bytes": 64 * 1024 * 1024 + 1},
            {"max_pdf_messages": 201},
            {"max_pdf_total_chars": 2_000_001},
        ):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                Settings(**setting)

    def test_chat_mutation_explicitly_disables_automatic_retry(self):
        source_path = Path(__file__).resolve().parents[1] / "frontend" / "src" / "hooks" / "useChat.ts"
        source = source_path.read_text(encoding="utf-8")
        self.assertRegex(
            source,
            re.compile(r"const mutation = useMutation\(\{\s*mutationFn: sendChatMessage,\s*//[^\n]*\n\s*retry: false,", re.MULTILINE),
        )


if __name__ == "__main__":
    unittest.main()
