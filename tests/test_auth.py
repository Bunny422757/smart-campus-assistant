from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role, local_development_identity
from backend.config import Settings


class _StoreCollection:
    def get(self, **_kwargs):
        return {"metadatas": []}


class _Lease:
    vector_store = SimpleNamespace(_collection=_StoreCollection())

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _Provider:
    def __init__(self):
        self.database_checks = 0

    def initialize(self):
        return None

    def snapshot(self):
        return SimpleNamespace(
            state=SimpleNamespace(value="ready"), mode="legacy",
            runtime_generation_ready=True, pointer_resolution_ready=None,
            chat_ready=True, failure_category=None,
        )

    def database_status(self):
        self.database_checks += 1
        return True, 2, None

    def acquire(self):
        return _Lease()

    def shutdown(self, *, timeout):
        return None


def _app(*, resolver=None, settings=None, provider=None):
    return create_app(
        settings or Settings(environment="test", auth_mode="required", groq_api_key="configured"),
        provider_factory=lambda _settings: provider or _Provider(),
        identity_resolver=resolver,
    )


class AuthenticationBoundaryTests(unittest.TestCase):
    def test_missing_resolver_fails_closed(self):
        settings = Settings(environment="production", auth_mode="required", groq_api_key="configured")
        with TestClient(_app(settings=settings)) as client:
            response = client.post("/chat", json={"message": "stock market"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "authentication_unavailable")

    def test_anonymous_user_is_rejected(self):
        with TestClient(_app(resolver=lambda _request: None)) as client:
            response = client.post("/chat", json={"message": "stock market"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"]["code"], "authentication_required")
        self.assertEqual(response.headers.get("www-authenticate"), "Bearer")

    def test_student_and_faculty_can_use_user_routes(self):
        for role in (Role.STUDENT, Role.FACULTY):
            resolver = lambda _request, selected=role: AuthenticatedPrincipal("user-1", frozenset({selected}))
            with TestClient(_app(resolver=resolver)) as client:
                chat = client.post("/chat", json={"message": "stock market"})
                filters = client.get("/metadata/timetable-filters")
            self.assertEqual(chat.status_code, 200)
            self.assertEqual(filters.status_code, 200)

    def test_student_is_denied_operator_route_and_operator_is_allowed(self):
        student = lambda _request: AuthenticatedPrincipal("student-1", frozenset({Role.STUDENT}))
        with TestClient(_app(resolver=student)) as client:
            denied = client.get("/db/verify")
        self.assertEqual(denied.status_code, 403)

        provider = _Provider()
        operator = lambda _request: AuthenticatedPrincipal("operator-1", frozenset({Role.OPERATOR}))
        with TestClient(_app(resolver=operator, provider=provider)) as client:
            allowed = client.get("/db/verify")
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["error"], None)

    def test_invalid_identity_and_spoofed_role_header_are_rejected(self):
        invalid = lambda _request: {"subject": "spoof", "roles": ["operator"]}
        with TestClient(_app(resolver=invalid)) as client:
            invalid_response = client.get("/db/verify")
        self.assertEqual(invalid_response.status_code, 401)

        no_identity = lambda _request: None
        with TestClient(_app(resolver=no_identity)) as client:
            spoofed = client.get("/db/verify", headers={"X-User-Role": "operator", "X-User": "attacker"})
        self.assertEqual(spoofed.status_code, 401)

    def test_development_identity_is_fixed_and_loopback_only(self):
        from starlette.requests import Request

        loopback = Request({"type": "http", "client": ("127.0.0.1", 1234)})
        remote = Request({"type": "http", "client": ("192.0.2.10", 1234)})
        self.assertEqual(local_development_identity(loopback).roles, frozenset({Role.STUDENT}))
        self.assertIsNone(local_development_identity(remote))

        forwarded_headers = [
            (b"x-forwarded-for", b"127.0.0.1"),
            (b"forwarded", b"for=127.0.0.1"),
            (b"x-real-ip", b"127.0.0.1"),
            (b"x-user-role", b"operator"),
        ]
        remote_with_spoofed_headers = Request({
            "type": "http", "client": ("192.0.2.10", 1234), "headers": forwarded_headers,
        })
        self.assertIsNone(local_development_identity(remote_with_spoofed_headers))

    def test_ipv4_and_ipv6_loopback_are_explicit_and_non_loopback_is_denied(self):
        from starlette.requests import Request

        for address in ("127.0.0.1", "127.0.0.2", "::1"):
            request = Request({"type": "http", "client": (address, 1234)})
            self.assertIsNotNone(local_development_identity(request), address)
        for address in ("::2", "192.0.2.1"):
            request = Request({"type": "http", "client": (address, 1234)})
            self.assertIsNone(local_development_identity(request), address)

    def test_development_authentication_is_not_the_default(self):
        defaults = Settings()
        self.assertEqual(defaults.environment, "production")
        self.assertEqual(defaults.auth_mode, "required")

        settings = Settings(environment="development", auth_mode="development", groq_api_key="configured")
        with TestClient(_app(settings=settings), client=("127.0.0.1", 1234)) as client:
            local_chat = client.post("/chat", json={"message": "stock market"})
        self.assertEqual(local_chat.status_code, 200)

    def test_production_rejects_development_authentication(self):
        with self.assertRaises(ValueError):
            Settings(environment="production", auth_mode="development")

        with self.assertRaises(ValueError):
            _app(
                settings=Settings(environment="production", auth_mode="required"),
                resolver=local_development_identity,
            )

    def test_required_mode_rejects_development_resolver_in_any_environment(self):
        with self.assertRaises(ValueError):
            _app(
                settings=Settings(environment="test", auth_mode="required"),
                resolver=local_development_identity,
            )

    def test_live_and_ready_are_minimal_and_do_not_disclose_generation_state(self):
        provider = _Provider()
        resolver = lambda _request: AuthenticatedPrincipal("test-user", frozenset({Role.STUDENT}))
        with TestClient(_app(provider=provider, resolver=resolver)) as client:
            live = client.get("/live")
            ready = client.get("/ready")
        self.assertEqual(live.json(), {"live": True})
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(ready.json(), {
            "live": True, "ready": True, "state": "ready", "authentication_ready": True,
        })
        self.assertNotIn("generation_id", ready.json())
        self.assertNotIn("pointer_revision", ready.json())
        self.assertNotIn("active_leases", ready.json())

    def test_required_auth_readiness_fails_without_resolver_and_passes_with_one(self):
        provider = _Provider()
        with TestClient(_app(provider=provider)) as client:
            unavailable = client.get("/ready")
        self.assertEqual(unavailable.status_code, 503)
        self.assertEqual(unavailable.json()["authentication_ready"], False)
        self.assertNotIn("resolver", str(unavailable.json()).lower())
        self.assertNotIn("identity", str(unavailable.json()).lower())

        resolver = lambda _request: AuthenticatedPrincipal("test-user", frozenset({Role.STUDENT}))
        with TestClient(_app(provider=provider, resolver=resolver)) as client:
            available = client.get("/ready")
        self.assertEqual(available.status_code, 200)
        self.assertTrue(available.json()["authentication_ready"])

    def test_development_auth_readiness_uses_explicit_local_identity(self):
        settings = Settings(environment="development", auth_mode="development", groq_api_key="configured")
        with TestClient(
            _app(settings=settings), client=("127.0.0.1", 1234),
        ) as client:
            response = client.get("/ready")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["authentication_ready"])

    def test_clear_and_rebuild_remain_disabled_without_database_operation(self):
        provider = _Provider()
        with TestClient(_app(provider=provider)) as client:
            cleared = client.post("/db/clear")
            rebuilt = client.post("/db/rebuild")
        self.assertEqual(cleared.status_code, 503)
        self.assertEqual(rebuilt.status_code, 503)
        self.assertEqual(provider.database_checks, 0)

    def test_production_docs_are_disabled(self):
        app = _app(settings=Settings(environment="production", auth_mode="required"))
        self.assertIsNone(app.docs_url)
        self.assertIsNone(app.redoc_url)
        self.assertIsNone(app.openapi_url)


if __name__ == "__main__":
    unittest.main()
