"""Request-scoped correlation and privacy-conscious structured logging."""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from typing import Any, Awaitable, Callable


request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("sca_request_id", default=None)
error_code_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("sca_error_code", default=None)
logger = logging.getLogger("backend.request")


def request_id_from_scope(scope: dict[str, Any]) -> str | None:
    state = scope.get("state")
    value = state.get("request_id") if isinstance(state, dict) else None
    return value if isinstance(value, str) else None


def structured_event(event: str, **fields: Any) -> None:
    """Emit a single JSON log record containing only explicitly supplied fields."""
    fields.setdefault("request_id", request_id_var.get())
    safe_fields = {key: value for key, value in fields.items() if value is not None}
    logger.info(json.dumps({"event": event, **safe_fields}, separators=(",", ":"), ensure_ascii=True))


def safe_structured_event(event: str, **fields: Any) -> None:
    """Best-effort logging for cleanup paths that must preserve primary errors."""
    try:
        structured_event(event, **fields)
    except Exception:
        return


class RequestCorrelationMiddleware:
    """Assign a server-generated ID and log request completion without bodies/URLs."""

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict]], send: Callable[..., Awaitable[None]]) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = request_id
        started = time.perf_counter()
        state["request_started_at"] = started
        token_id = request_id_var.set(request_id)
        token_error = error_code_var.set(None)
        response_status: int | None = None

        async def correlated_send(message: dict) -> None:
            nonlocal response_status
            if message.get("type") == "http.response.start":
                response_status = message.get("status")
                headers = [
                    (name, value)
                    for name, value in message.get("headers", ())
                    if name.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, correlated_send)
        except Exception:
            # ServerErrorMiddleware handles the exception outside user middleware.
            # Its handler logs the correlated failure using scope state.
            raise
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            route = scope.get("route")
            route_template = getattr(route, "path", None)
            # An uncaught exception is logged once by the outer server-error
            # handler; do not emit a misleading second completion record here.
            if response_status is not None:
                structured_event(
                    "http.request.completed",
                    request_id=request_id,
                    method=scope.get("method"),
                    route=route_template if isinstance(route_template, str) else None,
                    status=response_status,
                    duration_ms=duration_ms,
                    error_code=error_code_var.get(),
                )
            error_code_var.reset(token_error)
            request_id_var.reset(token_id)
