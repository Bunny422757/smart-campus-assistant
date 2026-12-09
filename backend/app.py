"""FastAPI application with app-scoped runtime ownership."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Callable
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app_runtime import create_runtime_provider
from backend.api_errors import ERROR_MESSAGES, error_envelope, validation_error_details
from backend.chat_admission import ChatAdmissionController, ChatAdmissionError
from backend.auth import (
    AuthenticatedPrincipal,
    IdentityResolver,
    Role,
    authentication_dependencies,
    authentication_is_configured,
)
from backend.config import Settings, get_settings
from backend.observability import RequestCorrelationMiddleware, request_id_from_scope, structured_event
from backend.runtime_provider import RuntimeProviderError
from backend.request_limits import RequestBodyLimitMiddleware
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ExportPdfRequest,
    HealthResponse,
    MaintenanceResponse,
    TimetableFiltersResponse,
    VectorDbStatus,
)
from backend.service import CampusChatService
from backend.vector_store import VectorStoreUnavailable

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
_SAFE_CATEGORY = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


def _safe_category(value: object, fallback: str) -> str:
    return value if isinstance(value, str) and _SAFE_CATEGORY.fullmatch(value) else fallback


def _safe_operational_event(event: str, **fields: object) -> None:
    """Logging failures must not replace the lifecycle result or exception."""
    try:
        structured_event(event, **fields)
    except Exception:
        return


def _error_response(
    status_code: int,
    code: str,
    *,
    request: Request | None = None,
    headers: dict[str, str] | None = None,
    details: list[dict] | None = None,
) -> JSONResponse:
    if code not in ERROR_MESSAGES:
        code = _status_error_code(status_code)
    request_id = request_id_from_scope(request.scope) if request is not None else None
    response_headers = dict(headers or {})
    if request_id:
        response_headers["X-Request-ID"] = request_id
    return JSONResponse(
        status_code=status_code,
        content=error_envelope(code, details=details, request_id=request_id),
        headers=response_headers,
    )


def _status_error_code(status_code: int) -> str:
    return {
        400: "request_failed",
        401: "authentication_required",
        403: "permission_denied",
        404: "not_found",
        405: "method_not_allowed",
        413: "request_body_too_large",
        422: "validation_error",
        429: "provider_rate_limited",
        500: "internal_server_error",
        502: "provider_request_failed",
        503: "runtime_not_ready",
        504: "provider_timeout",
    }.get(status_code, "request_failed")


def clear_database() -> MaintenanceResponse:
    """Fail closed until an isolated, validated maintenance workflow exists."""
    raise HTTPException(status_code=503, detail={"code": "database_clear_disabled"})


def rebuild_database() -> MaintenanceResponse:
    """Fail closed until staged validation and promotion are implemented."""
    raise HTTPException(status_code=503, detail={"code": "database_rebuild_disabled"})


def create_app(
    settings: Settings | None = None,
    *,
    provider_factory: Callable[[Settings], object] | None = None,
    runtime_factories: dict | None = None,
    identity_resolver: IdentityResolver | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    make_provider = provider_factory or (
        lambda current: create_runtime_provider(current, runtime_factories=runtime_factories)
    )
    runtime_provider = make_provider(app_settings)
    service = CampusChatService(app_settings, runtime_provider)
    chat_admission = ChatAdmissionController(
        max_inflight=app_settings.chat_max_inflight,
        max_waiters=app_settings.chat_max_waiters,
        max_wait_seconds=app_settings.chat_max_wait_seconds,
    )
    require_principal, require_role = authentication_dependencies(
        mode=app_settings.auth_mode,
        resolver=identity_resolver,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Pointer initialization can load a model and open Chroma, so it must
        # never run on the event-loop thread. Startup failures remain inspectable.
        try:
            await asyncio.to_thread(runtime_provider.initialize)
        except Exception as exc:
            snapshot = runtime_provider.snapshot()
            category = _safe_category(
                getattr(snapshot, "failure_category", None) or getattr(exc, "category", None),
                "startup_failed",
            )
            _safe_operational_event("runtime.startup_failed", error_code=category)
        if service.knowledge is not None:
            try:
                await asyncio.to_thread(service.knowledge.get)
            except VectorStoreUnavailable:
                _safe_operational_event("runtime.campus_index_unavailable", error_code="runtime_not_ready")
        try:
            yield
        finally:
            drained = await asyncio.to_thread(chat_admission.close_and_drain, timeout=30.0)
            if not drained:
                _safe_operational_event("runtime.shutdown_drain_timeout", error_code="chat_drain_timeout")
            try:
                shutdown_result = await asyncio.to_thread(runtime_provider.shutdown, timeout=30.0)
                state = getattr(getattr(shutdown_result, "state", None), "value", None)
                cleanup_state = getattr(shutdown_result, "cleanup_state", None)
                active_leases = getattr(shutdown_result, "active_leases", None)
                category = _safe_category(getattr(shutdown_result, "failure_category", None), "")
                if cleanup_state == "drain_timeout" or state == "closing":
                    _safe_operational_event(
                        "runtime.shutdown_drain_timeout",
                        error_code="runtime_drain_timeout",
                        active_leases=active_leases if isinstance(active_leases, int) and active_leases >= 0 else None,
                    )
                elif cleanup_state == "cleanup_failed" or category == "resource_cleanup_failed":
                    _safe_operational_event("runtime.shutdown_cleanup_failed", error_code="resource_cleanup_failed")
                elif shutdown_result is not None:
                    safe_cleanup = cleanup_state if cleanup_state in {
                        "completed", "not_required", "process_scoped_references_released", "draining",
                    } else "unknown"
                    _safe_operational_event(
                        "runtime.shutdown_completed",
                        cleanup_state=safe_cleanup,
                    )
            except Exception as exc:
                category = _safe_category(getattr(exc, "category", None), "shutdown_failed")
                _safe_operational_event("runtime.shutdown_failed", error_code=category)

    application = FastAPI(
        title="Smart Campus Assistant API",
        version="1.0.0",
        description="Document-grounded GRIET campus assistant API.",
        lifespan=lifespan,
        docs_url=None if app_settings.environment == "production" else "/docs",
        redoc_url=None if app_settings.environment == "production" else "/redoc",
        openapi_url=None if app_settings.environment == "production" else "/openapi.json",
    )
    application.state.runtime_provider = runtime_provider
    application.state.chat_service = service
    application.state.chat_admission = chat_admission
    application.state.settings = app_settings
    # Add the body limiter before CORS so CORS remains outermost and its
    # headers are included on middleware-generated 400/413 responses.
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_bytes=app_settings.max_request_body_bytes,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    # Outermost user middleware assigns IDs before body-limit responses and
    # adds the response header after CORS/body middleware have run.
    application.add_middleware(RequestCorrelationMiddleware)

    @application.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        code = detail.get("code") if isinstance(detail, dict) else None
        if not isinstance(code, str) or code not in ERROR_MESSAGES:
            code = _status_error_code(exc.status_code)
        return _error_response(exc.status_code, code, request=request, headers=exc.headers)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = validation_error_details(exc.errors())
        return _error_response(422, "validation_error", request=request, details=details)

    @application.exception_handler(VectorStoreUnavailable)
    async def vector_store_error(request: Request, __: VectorStoreUnavailable) -> JSONResponse:
        return _error_response(503, "runtime_not_ready", request=request)

    @application.exception_handler(RuntimeProviderError)
    async def runtime_unavailable(request: Request, __: RuntimeProviderError) -> JSONResponse:
        return _error_response(503, "runtime_not_ready", request=request)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, __: Exception) -> JSONResponse:
        request_id = request_id_from_scope(request.scope)
        state = request.scope.get("state", {})
        route = request.scope.get("route")
        started = state.get("request_started_at")
        duration_ms = round((time.perf_counter() - started) * 1000, 3) if isinstance(started, (int, float)) else None
        structured_event(
            "http.request.failed",
            request_id=request_id,
            method=request.method,
            route=getattr(route, "path", None),
            status=500,
            duration_ms=duration_ms,
            error_code="internal_server_error",
        )
        return _error_response(500, "internal_server_error", request=request)

    @application.get("/live")
    def liveness() -> dict[str, bool]:
        return {"live": True}

    @application.get("/ready")
    def readiness() -> JSONResponse:
        snapshot = runtime_provider.snapshot()
        authentication_ready = authentication_is_configured(
            mode=app_settings.auth_mode,
            resolver=identity_resolver,
        )
        chat_configured = bool(app_settings.groq_api_key)
        legacy_database_state: str | None = None
        if app_settings.index_mode == "legacy":
            # The legacy provider is intentionally lazy. Its cached snapshot
            # becomes chat-ready only after the store and router initialize.
            runtime_ready = snapshot.state.value == "ready" and snapshot.chat_ready is True
            pointer_ready = None
        else:
            runtime_ready = snapshot.runtime_generation_ready and snapshot.chat_ready is True
            pointer_ready = snapshot.pointer_resolution_ready
        overall = runtime_ready and chat_configured and authentication_ready
        if service.knowledge is not None:
            overall = service.knowledge.ready and authentication_ready
        payload = {
            "live": True,
            "ready": overall,
            "state": "ready" if overall else "not_ready",
            "authentication_ready": authentication_ready,
        }
        return JSONResponse(status_code=200 if overall else 503, content=payload)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        snapshot = runtime_provider.snapshot()
        if app_settings.index_mode == "legacy":
            ready = snapshot.state.value == "ready" and snapshot.chat_ready is True
        else:
            ready = snapshot.runtime_generation_ready and snapshot.chat_ready is True
        if service.knowledge is not None:
            ready = service.knowledge.ready
        return HealthResponse(
            status="ok" if ready and (service.knowledge is not None or app_settings.groq_api_key) else "degraded",
            vector_db_ready=ready,
            groq_configured=bool(app_settings.groq_api_key),
        )

    @application.get("/db/verify", response_model=VectorDbStatus)
    def verify_database(_: AuthenticatedPrincipal = Depends(require_role(Role.OPERATOR))) -> VectorDbStatus:
        try:
            ready, count, error = runtime_provider.database_status()
        except Exception as exc:
            raise HTTPException(status_code=503, detail={"code": "database_unavailable"}) from exc
        collection = app_settings.pointer_collection_name if app_settings.index_mode == "pointer" else app_settings.chroma_collection
        return VectorDbStatus(ready=ready, collection=collection, document_count=count, error="database_unavailable" if error else None)

    @application.get("/metadata/timetable-filters", response_model=TimetableFiltersResponse)
    def timetable_filters(_: AuthenticatedPrincipal = Depends(require_principal)) -> TimetableFiltersResponse:
        sections, semesters = service.timetable_filters()
        return TimetableFiltersResponse(sections=sections, semesters=semesters)

    @application.get("/documents")
    def documents(_: AuthenticatedPrincipal = Depends(require_principal)) -> list[dict]:
        return service.knowledge.inventory() if service.knowledge is not None else []

    @application.get("/documents/{document_id}/pdf")
    def source_pdf(document_id: str, _: AuthenticatedPrincipal = Depends(require_principal)) -> Response:
        source = service.knowledge.source(document_id) if service.knowledge is not None and re.fullmatch(r"[a-f0-9]{24}", document_id) else None
        if source is None:
            raise HTTPException(status_code=404, detail={"code": "not_found"})
        filename, payload = source
        return Response(payload, media_type="application/pdf", headers={
            "Content-Disposition": "inline; filename*=UTF-8''" + quote(filename),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @application.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest, _: AuthenticatedPrincipal = Depends(require_principal)) -> ChatResponse:
        try:
            with chat_admission.admit():
                answer, category, sources = service.answer(request)
            return ChatResponse(response=answer, category=category, sources=sources)
        except ChatAdmissionError as exc:
            raise HTTPException(status_code=503, detail={"code": exc.category}) from exc
        except (VectorStoreUnavailable, RuntimeProviderError) as exc:
            raise HTTPException(status_code=503, detail={"code": "runtime_not_ready"}) from exc
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail={"code": "provider_rate_limited"}) from exc
        except APITimeoutError as exc:
            raise HTTPException(status_code=504, detail={"code": "provider_timeout"}) from exc
        except APIConnectionError as exc:
            raise HTTPException(status_code=503, detail={"code": "provider_unavailable"}) from exc
        except APIStatusError as exc:
            if exc.status_code == 408:
                raise HTTPException(status_code=504, detail={"code": "provider_timeout"}) from exc
            if exc.status_code >= 500:
                raise HTTPException(status_code=503, detail={"code": "provider_unavailable"}) from exc
            raise HTTPException(status_code=502, detail={"code": "provider_request_failed"}) from exc
        except RuntimeError as exc:
            if "GROQ_API_KEY" in str(exc):
                raise HTTPException(status_code=503, detail={"code": "provider_not_configured"}) from exc
            structured_event("chat.request_failed", error_code="internal_server_error")
            raise HTTPException(status_code=500, detail={"code": "internal_server_error"}) from exc
        except Exception as exc:
            structured_event("chat.request_failed", error_code="internal_server_error")
            raise HTTPException(status_code=500, detail={"code": "internal_server_error"}) from exc

    @application.post("/db/clear", response_model=MaintenanceResponse)
    def clear_route() -> MaintenanceResponse:
        return clear_database()

    @application.post("/db/rebuild", response_model=MaintenanceResponse)
    def rebuild_route() -> MaintenanceResponse:
        return rebuild_database()

    @application.post("/export/pdf")
    def export_pdf(request: ExportPdfRequest, _: AuthenticatedPrincipal = Depends(require_principal)) -> Response:
        """Generate an in-memory PDF; no server-side chat file is retained."""
        if len(request.messages) > app_settings.max_pdf_messages:
            raise HTTPException(status_code=422, detail={"code": "pdf_message_limit_exceeded"})
        if sum(len(message.content) for message in request.messages) > app_settings.max_pdf_total_chars:
            raise HTTPException(status_code=422, detail={"code": "pdf_total_text_limit_exceeded"})
        from fpdf import FPDF, XPos, YPos

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, "GRIET Smart Campus Assistant - Chat History", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.ln(4)
        for message in request.messages:
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 7, message.role.title(), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", "", 10)
            safe_content = re.sub(r"[^\x00-\xff]", "?", message.content)
            pdf.multi_cell(0, 6, safe_content, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(3)
        data = pdf.output()
        return Response(content=bytes(data), media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=campus-chat.pdf"})

    return application


# Preserve ``from backend.app import app`` and ``uvicorn main:app`` compatibility.
# The app object owns a provider, but no runtime is initialized until lifespan.
app = create_app()
