"""Pydantic contracts exposed by the HTTP API."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

SupportedCategory = Literal["Timetable", "Syllabus", "Regulations", "Placements"]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4_000)
    category: SupportedCategory | Literal["All"] | None = None
    section: str | None = Field(default=None, max_length=100)
    semester: str | None = Field(default=None, max_length=100)
    history: list[Annotated[str, Field(min_length=1, max_length=4_000)]] = Field(default_factory=list, max_length=6)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class SourceDocument(BaseModel):
    source_url: str | None = None
    source: str | None = None
    page: int | str | None = None
    doc_type: str | None = None
    document_id: str | None = None
    chunk_id: str | None = None
    filename: str | None = None
    category: str | None = None
    heading: str | None = None
    regulation: str | None = None
    academic_year: str | None = None
    semester: int | None = None
    subject: str | None = None
    excerpt: str | None = None


class ChatResponse(BaseModel):
    response: str
    category: SupportedCategory | None = None
    sources: list[SourceDocument] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    vector_db_ready: bool
    groq_configured: bool


class TimetableFiltersResponse(BaseModel):
    sections: list[str] = Field(default_factory=list)
    semesters: list[str] = Field(default_factory=list)


class VectorDbStatus(BaseModel):
    ready: bool
    collection: str
    document_count: int = 0
    error: str | None = None


class MaintenanceResponse(BaseModel):
    message: str
    document_count: int | None = None


class ExportMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10_000)


class ExportPdfRequest(BaseModel):
    messages: list[ExportMessage] = Field(min_length=1, max_length=200)
