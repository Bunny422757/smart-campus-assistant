"""Client-safe, bounded API error response helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from backend.observability import error_code_var, request_id_var


ERROR_MESSAGES = {
    "invalid_content_length": "The request content length is invalid.",
    "request_body_too_large": "The request body exceeds the allowed size.",
    "validation_error": "Request data is invalid.",
    "authentication_unavailable": "Authentication is temporarily unavailable.",
    "authentication_required": "Authentication is required.",
    "invalid_identity": "Authentication is required.",
    "permission_denied": "You do not have permission to perform this action.",
    "chat_capacity_exhausted": "Chat service is busy. Try again later.",
    "chat_admission_timeout": "Chat service is busy. Try again later.",
    "chat_shutting_down": "Chat service is temporarily unavailable.",
    "runtime_not_ready": "The service is temporarily unavailable.",
    "provider_rate_limited": "The answer provider is rate limited. Try again later.",
    "provider_timeout": "The answer provider did not respond in time.",
    "provider_unavailable": "The answer provider is temporarily unavailable.",
    "provider_request_failed": "The answer could not be generated.",
    "provider_not_configured": "Chat service is not configured.",
    "pdf_message_limit_exceeded": "The PDF contains too many messages.",
    "pdf_total_text_limit_exceeded": "The PDF text exceeds the allowed size.",
    "database_unavailable": "The database is temporarily unavailable.",
    "database_clear_disabled": "Database clear is disabled.",
    "database_rebuild_disabled": "Database rebuild is disabled.",
    "not_found": "The requested resource was not found.",
    "method_not_allowed": "This method is not allowed for the requested resource.",
    "request_failed": "The request could not be completed.",
    "internal_server_error": "An unexpected server error occurred.",
}

_SAFE_VALIDATION_TYPES = {
    "json_invalid",
    "missing",
    "string_type",
    "string_too_short",
    "string_too_long",
    "literal_error",
    "list_type",
    "list_too_short",
    "list_too_long",
    "dict_type",
    "model_type",
    "model_attributes_type",
    "int_parsing",
    "float_parsing",
    "bool_parsing",
    "value_error",
    "extra_forbidden",
    "greater_than",
    "greater_than_equal",
    "less_than",
    "less_than_equal",
    "none_required",
}
_SAFE_LOCATION_PARTS = {
    "body", "query", "path", "header", "cookie", "message", "category",
    "section", "semester", "messages", "role", "content",
}


def error_envelope(
    code: str,
    *,
    details: Sequence[Mapping[str, Any]] | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Return an envelope containing only allowlisted codes and safe details."""
    if code not in ERROR_MESSAGES:
        code = "request_failed"
    error: dict[str, Any] = {
        "code": code,
        "message": ERROR_MESSAGES[code],
        "request_id": request_id if request_id is not None else request_id_var.get(),
    }
    error_code_var.set(code)
    if details:
        error["details"] = list(details[:8])
    return {"error": error}


def error_json_bytes(code: str) -> bytes:
    return json.dumps(error_envelope(code), separators=(",", ":")).encode("utf-8")


def validation_error_details(errors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep bounded field paths and known error types; omit input/context/msg."""
    details: list[dict[str, Any]] = []
    for error in errors[:8]:
        raw_location = error.get("loc", ())
        location: list[str | int] = []
        if isinstance(raw_location, (list, tuple)):
            for part in raw_location[:6]:
                if isinstance(part, int) and not isinstance(part, bool) and 0 <= part <= 1_000_000:
                    location.append(part)
                elif isinstance(part, str) and part in _SAFE_LOCATION_PARTS:
                    location.append(part)
                else:
                    location.append("field")
        raw_type = error.get("type")
        kind = raw_type if isinstance(raw_type, str) and raw_type in _SAFE_VALIDATION_TYPES else "invalid_value"
        details.append({"location": location, "kind": kind})
    return details
