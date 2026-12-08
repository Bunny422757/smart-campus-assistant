"""ASGI request-body byte limit enforced while request chunks are consumed."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from backend.api_errors import error_json_bytes


class _RequestBodyTooLarge(Exception):
    pass


class RequestBodyLimitMiddleware:
    """Reject malformed or oversized bodies without buffering them in middleware."""

    def __init__(self, app: Callable[..., Awaitable[None]], *, max_body_bytes: int) -> None:
        if isinstance(max_body_bytes, bool) or not isinstance(max_body_bytes, int) or max_body_bytes < 1:
            raise ValueError("max_body_bytes must be a positive integer.")
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Callable[..., Awaitable[dict]], send: Callable[..., Awaitable[None]]) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        content_lengths = [value for name, value in scope.get("headers", ()) if name.lower() == b"content-length"]
        if len(content_lengths) > 1:
            await self._reject(send, 400, "invalid_content_length")
            return
        if content_lengths:
            raw_length = content_lengths[0].strip(b" \t")
            if not raw_length or not raw_length.isdigit():
                await self._reject(send, 400, "invalid_content_length")
                return
            normalized_length = raw_length.lstrip(b"0") or b"0"
            maximum_text = str(self.max_body_bytes).encode("ascii")
            if len(normalized_length) > len(maximum_text) or (
                len(normalized_length) == len(maximum_text) and normalized_length > maximum_text
            ):
                await self._reject(send, 413, "request_body_too_large")
                return

        received_bytes = 0
        response_started = False
        request_complete = False
        client_disconnected = False

        async def limited_receive() -> dict:
            nonlocal received_bytes, request_complete, client_disconnected
            message = await receive()
            if message.get("type") == "http.disconnect":
                client_disconnected = True
            elif message.get("type") == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_bytes:
                    raise _RequestBodyTooLarge
                if not message.get("more_body", False):
                    request_complete = True
            return message

        async def consume_unread_body() -> None:
            while not request_complete and not client_disconnected:
                message = await limited_receive()
                if message.get("type") == "http.disconnect":
                    return

        async def tracked_send(message: dict) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                # Some endpoints do not inspect request bodies. Consume any
                # unread chunks before committing their response so the byte
                # limit also applies to chunked bodies on those routes.
                await consume_unread_body()
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
            if not response_started:
                await consume_unread_body()
        except _RequestBodyTooLarge:
            # FastAPI parses request bodies before dispatching routes, so this
            # should occur before a response starts for the current API.
            if response_started:
                raise
            await self._reject(send, 413, "request_body_too_large")

    @staticmethod
    async def _reject(send: Callable[..., Awaitable[None]], status: int, code: str) -> None:
        body = error_json_bytes(code)
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body, "more_body": False})
