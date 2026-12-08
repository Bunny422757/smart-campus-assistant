"""Single-origin public demonstration entry point."""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app import create_app
from backend.auth import AuthenticatedPrincipal, Role
from backend.config import get_settings
from backend.public_corpus import prepare

_PDF = re.compile(r"/api/documents/[a-f0-9]{24}/pdf\Z")
_CHAT = {"/api/chat", "/api/export/pdf"}
_READ = {"/api/live", "/api/ready", "/api/health"}
_VISITOR = AuthenticatedPrincipal("public-demo", frozenset({Role.STUDENT}))
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "X-Frame-Options": "SAMEORIGIN",
}


class RateLimit:
    """One process, fixed minute windows and a bounded peer map."""

    def __init__(self, per_peer: int, total: int):
        if not 1 <= per_peer <= total <= 6000:
            raise ValueError("Invalid public request rate limits.")
        self.per_peer, self.total = per_peer, total
        self.window = -1
        self.peers: dict[str, int] = {}
        self.used = 0
        self.lock = threading.Lock()

    def admit(self, peer: str) -> tuple[bool, int]:
        seconds = int(time.monotonic())
        window, offset = divmod(seconds, 60)
        with self.lock:
            if window != self.window:
                self.window, self.used = window, 0
                self.peers.clear()
            count = self.peers.get(peer, 0)
            if self.used >= self.total or count >= self.per_peer:
                return False, 60 - offset
            self.used += 1
            self.peers[peer] = count + 1
        return True, 0


def create_public_app(frontend: Path | None = None) -> FastAPI:
    settings = get_settings()
    if settings.environment != "production" or not settings.data_first:
        raise ValueError("The public demo requires production mode and the data-first index.")
    if settings.index_mode != "legacy":
        raise ValueError("Disable the separate vector database provider in the public demo.")
    prepare()
    level = os.getenv("SCA_LOG_LEVEL", "INFO").upper()
    if level not in {"INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("Invalid production logging level.")
    logging.getLogger().setLevel(level)
    settings = replace(settings, groq_api_key=None)
    api = create_app(settings, identity_resolver=lambda _: _VISITOR)
    # Starlette does not propagate the lifespan of an ASGI child automatically.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=api.router.lifespan_context)
    rate = RateLimit(int(os.getenv("SCA_PUBLIC_PER_MINUTE", "30")), int(os.getenv("SCA_PUBLIC_TOTAL_PER_MINUTE", "120")))

    @app.middleware("http")
    async def public_surface(request: Request, call_next):
        path = request.scope["path"]
        method = request.method
        if path == "/api" or path.startswith("/api/"):
            preflight = method == "OPTIONS" and request.headers.get("origin") in settings.allowed_origins
            requested = request.headers.get("access-control-request-method") if preflight else method
            mutable = requested == "POST" and path in _CHAT or requested == "GET" and _PDF.fullmatch(path)
            if mutable and not preflight:
                allowed, retry = rate.admit(request.client.host if request.client else "unknown")
                if not allowed:
                    return JSONResponse({"error": {"code": "demo_rate_limit", "message": "Please try again shortly."}}, 429,
                                        headers={**_SECURITY_HEADERS, "Retry-After": str(retry)})
            elif not mutable and (requested != "GET" or path not in _READ):
                return JSONResponse({"error": {"code": "not_found"}}, 404, headers=_SECURITY_HEADERS)
        response = await call_next(request)
        response.headers.update(_SECURITY_HEADERS)
        return response

    app.mount("/api", api)
    app.mount("/", StaticFiles(directory=frontend or os.environ["SCA_FRONTEND_DIR"], html=True))
    return app
