"""Application configuration loaded from environment variables."""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    college_name: str = "Gokaraju Rangaraju Institute of Engineering and Technology (GRIET)"
    college_short: str = "GRIET"
    chroma_directory: Path = PROJECT_ROOT / "vector_db_dir"
    chroma_collection: str = "campus_documents_v3"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    groq_model: str = "llama-3.1-8b-instant"
    groq_api_key: str | None = None
    admin_api_key: str | None = None
    allowed_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    index_mode: str = "legacy"
    pointer_index_root: Path | None = None
    pointer_collection_name: str | None = None
    pointer_embedding_model_identifier: str | None = None
    pointer_embedding_model_revision: str | None = None
    pointer_embedding_dimension: int | None = None
    pointer_metadata_schema_version: int | None = None
    pointer_configuration_failure: str | None = None
    environment: str = "production"
    auth_mode: str = "required"
    max_request_body_bytes: int = 16 * 1024 * 1024
    max_pdf_messages: int = 200
    max_pdf_total_chars: int = 2_000_000
    chat_max_inflight: int = 1
    chat_max_waiters: int = 2
    chat_max_wait_seconds: float = 2.0
    groq_timeout_seconds: float = 60.0
    groq_connect_timeout_seconds: float = 5.0
    groq_read_timeout_seconds: float = 60.0
    groq_max_retries: int = 0
    data_first: bool = False

    def __post_init__(self) -> None:
        environment = self.environment.strip().lower() if isinstance(self.environment, str) else ""
        auth_mode = self.auth_mode.strip().lower() if isinstance(self.auth_mode, str) else ""
        if environment not in {"development", "test", "production"}:
            raise ValueError("SCA_ENVIRONMENT must be development, test, or production.")
        if auth_mode not in {"required", "development"}:
            raise ValueError("SCA_AUTH_MODE must be required or development.")
        if environment == "production" and auth_mode != "required":
            raise ValueError("Production requires SCA_AUTH_MODE=required.")
        if auth_mode == "development" and environment != "development":
            raise ValueError("Development authentication is available only in development environment.")
        object.__setattr__(self, "environment", environment)
        object.__setattr__(self, "auth_mode", auth_mode)
        for name, value, maximum in (
            ("max_request_body_bytes", self.max_request_body_bytes, 64 * 1024 * 1024),
            ("max_pdf_messages", self.max_pdf_messages, 200),
            ("max_pdf_total_chars", self.max_pdf_total_chars, 2_000_000),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be an integer between 1 and {maximum}.")
        for name, value, minimum, maximum in (
            ("chat_max_inflight", self.chat_max_inflight, 1, 32),
            ("chat_max_waiters", self.chat_max_waiters, 0, 64),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
        for name, value, minimum, maximum in (
            ("chat_max_wait_seconds", self.chat_max_wait_seconds, 0.0, 30.0),
            ("groq_timeout_seconds", self.groq_timeout_seconds, 1.0, 300.0),
            ("groq_connect_timeout_seconds", self.groq_connect_timeout_seconds, 1.0, 60.0),
            ("groq_read_timeout_seconds", self.groq_read_timeout_seconds, 1.0, 300.0),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be a finite number between {minimum:g} and {maximum:g}.")
        if isinstance(self.groq_max_retries, bool) or not isinstance(self.groq_max_retries, int) or self.groq_max_retries != 0:
            raise ValueError("groq_max_retries must be 0; automatic chat retries are disabled for ambiguous outcomes.")
        mode = self.index_mode.strip().lower() if isinstance(self.index_mode, str) else ""
        if mode not in {"legacy", "pointer"}:
            raise ValueError("SCA_INDEX_MODE must be 'legacy' or 'pointer'.")
        object.__setattr__(self, "index_mode", mode)
        if mode == "pointer":
            if self.pointer_configuration_failure in {
                "pointer_configuration_incomplete",
                "pointer_configuration_invalid",
            }:
                return
            required = (
                self.pointer_index_root,
                self.pointer_collection_name,
                self.pointer_embedding_model_identifier,
                self.pointer_embedding_model_revision,
                self.pointer_embedding_dimension,
                self.pointer_metadata_schema_version,
            )
            if any(value is None or (isinstance(value, str) and not value.strip()) for value in required):
                raise ValueError("Pointer mode requires explicit index and complete embedding/collection compatibility settings.")
            for name, value in (
                ("collection name", self.pointer_collection_name),
                ("embedding model identifier", self.pointer_embedding_model_identifier),
                ("embedding model revision", self.pointer_embedding_model_revision),
            ):
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Pointer {name} must be a non-empty string.")
            if isinstance(self.pointer_embedding_dimension, bool) or not isinstance(self.pointer_embedding_dimension, int) or self.pointer_embedding_dimension < 1:
                raise ValueError("Pointer embedding dimension must be a positive integer.")
            if isinstance(self.pointer_metadata_schema_version, bool) or not isinstance(self.pointer_metadata_schema_version, int) or self.pointer_metadata_schema_version < 1:
                raise ValueError("Pointer metadata schema version must be a positive integer.")
            if self.pointer_embedding_model_revision.strip().casefold() in {"unknown", "unverified", "none"}:
                raise ValueError("Pointer mode requires a verified embedding model revision.")
            if not isinstance(self.pointer_index_root, Path):
                object.__setattr__(self, "pointer_index_root", Path(self.pointer_index_root))

    @property
    def vector_db_exists(self) -> bool:
        return self.chroma_directory.exists() and any(self.chroma_directory.iterdir())


def get_settings() -> Settings:
    """Load settings once per process. ``.env`` takes precedence over config.json."""
    load_dotenv(PROJECT_ROOT / ".env")
    legacy_key = None
    legacy_config = PROJECT_ROOT / "config.json"
    if not os.getenv("GROQ_API_KEY") and legacy_config.exists():
        try:
            legacy_key = json.loads(legacy_config.read_text(encoding="utf-8")).get("GROQ_API_KEY")
            logger.warning("Using deprecated config.json; move GROQ_API_KEY to .env and remove config.json.")
        except (OSError, ValueError, json.JSONDecodeError):
            logger.warning("config.json could not be read; continuing without its credentials.")

    origins = tuple(origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip())
    index_mode = os.getenv("SCA_INDEX_MODE", "legacy").strip().lower()
    environment = os.getenv("SCA_ENVIRONMENT", "production").strip().lower()
    auth_mode = os.getenv("SCA_AUTH_MODE", "required").strip().lower()
    pointer_values: dict[str, object] = {}
    pointer_configuration_failure = None
    if index_mode == "pointer":
        required_environment = {
            "pointer_index_root": "SCA_INDEX_ROOT",
            "pointer_collection_name": "SCA_COLLECTION_NAME",
            "pointer_embedding_model_identifier": "SCA_EMBEDDING_MODEL_IDENTIFIER",
            "pointer_embedding_model_revision": "SCA_EMBEDDING_MODEL_REVISION",
            "pointer_embedding_dimension": "SCA_EMBEDDING_DIMENSION",
            "pointer_metadata_schema_version": "SCA_METADATA_SCHEMA_VERSION",
        }
        missing = [variable for variable in required_environment.values() if not os.getenv(variable, "").strip()]
        if missing:
            pointer_configuration_failure = "pointer_configuration_incomplete"
        else:
            try:
                pointer_values = {
                    "pointer_index_root": Path(os.environ["SCA_INDEX_ROOT"]).expanduser().resolve(),
                    "pointer_collection_name": os.environ["SCA_COLLECTION_NAME"].strip(),
                    "pointer_embedding_model_identifier": os.environ["SCA_EMBEDDING_MODEL_IDENTIFIER"].strip(),
                    "pointer_embedding_model_revision": os.environ["SCA_EMBEDDING_MODEL_REVISION"].strip(),
                    "pointer_embedding_dimension": _positive_integer_environment("SCA_EMBEDDING_DIMENSION"),
                    "pointer_metadata_schema_version": _positive_integer_environment("SCA_METADATA_SCHEMA_VERSION"),
                }
                if pointer_values["pointer_embedding_model_revision"].casefold() in {"unknown", "unverified", "none"}:
                    pointer_configuration_failure = "pointer_configuration_invalid"
            except ValueError:
                pointer_configuration_failure = "pointer_configuration_invalid"
    return Settings(
        chroma_directory=Path(os.getenv("CHROMA_DIR", str(PROJECT_ROOT / "vector_db_dir"))).resolve(),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "campus_documents_v3"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        groq_api_key=os.getenv("GROQ_API_KEY") or legacy_key,
        admin_api_key=os.getenv("ADMIN_API_KEY"),
        allowed_origins=origins,
        index_mode=index_mode,
        environment=environment,
        auth_mode=auth_mode,
        max_request_body_bytes=_bounded_integer_environment("SCA_MAX_REQUEST_BODY_BYTES", 16 * 1024 * 1024, 64 * 1024 * 1024),
        max_pdf_messages=_bounded_integer_environment("SCA_PDF_MAX_MESSAGES", 200, 200),
        max_pdf_total_chars=_bounded_integer_environment("SCA_PDF_MAX_TOTAL_CHARS", 2_000_000, 2_000_000),
        chat_max_inflight=_bounded_integer_environment("SCA_CHAT_MAX_INFLIGHT", 1, 32),
        chat_max_waiters=_bounded_integer_environment("SCA_CHAT_MAX_WAITERS", 2, 64, minimum=0),
        chat_max_wait_seconds=_bounded_float_environment("SCA_CHAT_MAX_WAIT_SECONDS", 2.0, 0.0, 30.0),
        groq_timeout_seconds=_bounded_float_environment("SCA_GROQ_TIMEOUT_SECONDS", 60.0, 1.0, 300.0),
        groq_connect_timeout_seconds=_bounded_float_environment("SCA_GROQ_CONNECT_TIMEOUT_SECONDS", 5.0, 1.0, 60.0),
        groq_read_timeout_seconds=_bounded_float_environment("SCA_GROQ_READ_TIMEOUT_SECONDS", 60.0, 1.0, 300.0),
        groq_max_retries=_zero_only_integer_environment("SCA_GROQ_MAX_RETRIES"),
        pointer_configuration_failure=pointer_configuration_failure,
        data_first=os.getenv("SCA_DATA_FIRST", "0") == "1",
        **pointer_values,
    )


def _positive_integer_environment(name: str) -> int:
    value = os.getenv(name, "")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def _bounded_integer_environment(name: str, default: int, maximum: int, *, minimum: int = 1) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
    return parsed


def _bounded_float_environment(name: str, default: float, minimum: float, maximum: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number between {minimum:g} and {maximum:g}.") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be a finite number between {minimum:g} and {maximum:g}.")
    return parsed


def _zero_only_integer_environment(name: str) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return 0
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be 0; automatic chat retries are disabled.") from exc
    if parsed != 0:
        raise ValueError(f"{name} must be 0; automatic chat retries are disabled.")
    return parsed
