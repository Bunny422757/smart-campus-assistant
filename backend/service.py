"""Document-grounded chat service."""

from __future__ import annotations

import logging
import re
import threading
from typing import TYPE_CHECKING

from backend.config import Settings
from backend.campus.ingest import digest
from backend.campus.runtime import CampusKnowledge
from backend.schemas import ChatRequest, SourceDocument
from backend.retrieval import CATEGORY_DOC_TYPES, NOT_FOUND_TEMPLATE
from utils.regex_patterns import SUBJECT_ALIASES

if TYPE_CHECKING:
    from router import DynamicRouterChain

logger = logging.getLogger(__name__)
OFF_TOPIC = re.compile(r"\b(stock market|cryptocurrency|bitcoin|movie review|recipe|cook|political party|election results|dating advice|relationship)\b", re.I)


class CampusChatService:
    NOT_FOUND = NOT_FOUND_TEMPLATE.format(college_short="GRIET")

    def __init__(self, settings: Settings, vector_store: object):
        self.settings = settings
        self.vector_store = vector_store
        self._router: DynamicRouterChain | None = None
        self._lock = threading.Lock()
        self.knowledge = CampusKnowledge() if settings.data_first else None

    def _category_for(self, request: ChatRequest) -> str | None:
        if request.category and request.category != "All":
            return request.category
        q = request.message.lower()
        if re.search(r"\b(timetable|period|class schedule|monday|tuesday|wednesday|thursday|friday|faculty)\b", q):
            return "Timetable"
        if re.search(r"\b(syllabus|unit|course code|textbook|reference|course outcome|credits?)\b", q):
            return "Syllabus"
        if re.search(r"\b(placement|package|recruiter|recruitment|company)\b", q):
            return "Placements"
        if re.search(r"\b(regulation|attendance|backlog|detention|grading|examination|conduct)\b", q):
            return "Regulations"
        # Course names are syllabus queries even when a student does not use
        # words such as "unit" or "syllabus" (for example, "cloud service
        # models").  The frontend's All category should still find them.
        for alias in SUBJECT_ALIASES:
            if re.search(r"(?:^|\W)" + re.escape(alias) + r"(?:\W|$)", q):
                return "Syllabus"
        return None

    def answer(self, request: ChatRequest) -> tuple[str, str | None, list[SourceDocument]]:
        if self.knowledge is not None and request.category != "Timetable":
            message = request.message
            if request.semester and request.semester.isdecimal() and request.category in ("Syllabus", "All", None):
                message += " semester " + request.semester
            result = self.knowledge.get().answer(message, request.category, request.history)
            sources = [
                SourceDocument(source=c.source, source_url=c.source_url or None, page=c.page or None, doc_type=c.category.lower(), category=c.category,
                               document_id=digest(c.source)[:24], chunk_id=c.id, filename=c.source_title or c.source.rsplit("/", 1)[-1],
                               heading=c.section, regulation=c.regulation or None, academic_year=c.academic_year or None,
                               semester=c.semester or None, subject=c.subject or None, excerpt=c.text)
                for c in result.sources
            ]
            return result.text, result.category, sources
        if OFF_TOPIC.search(request.message):
            return ("I can only answer questions grounded in uploaded GRIET campus documents. Please ask about timetables, syllabus, regulations, or placements.", None, [])
        category = self._category_for(request)
        if category not in CATEGORY_DOC_TYPES:
            return (self.NOT_FOUND, None, [])
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        # Router currently holds conversational state; serializing access prevents
        # concurrent requests from sharing or corrupting that state.
        payload = {
            "question": request.message,
            "chat_history": [],
            "category": category,
            "section": request.section or "All",
            "semester": request.semester or "All",
        }
        if callable(getattr(self.vector_store, "acquire", None)):
            # One lease binds router and store to the same provider-owned runtime.
            with self.vector_store.acquire() as lease:
                with self._lock:
                    result = lease.router.invoke(payload)
        else:
            # Compatibility for direct service construction in older callers/tests.
            with self._lock:
                if self._router is None:
                    from router import DynamicRouterChain

                    self._router = DynamicRouterChain(
                        self.vector_store.get(),
                        self.settings.college_name,
                        self.settings.college_short,
                        groq_api_key=self.settings.groq_api_key,
                        groq_model=self.settings.groq_model,
                        groq_timeout_seconds=self.settings.groq_timeout_seconds,
                        groq_connect_timeout_seconds=self.settings.groq_connect_timeout_seconds,
                        groq_read_timeout_seconds=self.settings.groq_read_timeout_seconds,
                        groq_max_retries=self.settings.groq_max_retries,
                    )
                result = self._router.invoke(payload)
        docs = result.get("source_documents", [])
        sources = [SourceDocument(
            source=d.metadata.get("source_path", d.metadata.get("source")),
            page=d.metadata.get("page_number", d.metadata.get("page")),
            doc_type=d.metadata.get("doc_type"),
        ) for d in docs]
        return result.get("answer", self.NOT_FOUND), category, sources

    def reset(self) -> None:
        """Discard the router after a database rebuild so it reopens fresh data."""
        with self._lock:
            self._router = None

    def timetable_filters(self) -> tuple[list[str], list[str]]:
        if callable(getattr(self.vector_store, "acquire", None)):
            with self.vector_store.acquire() as lease:
                return _filters_from_store(lease.vector_store, getattr(lease, "metadata_schema_version", 1))
        return self.vector_store.timetable_filters()


def _filters_from_store(store: object, metadata_schema_version: int = 1) -> tuple[list[str], list[str]]:
    rows = store._collection.get(include=["metadatas"])
    metadata = rows.get("metadatas", [])
    if metadata_schema_version == 2:
        from backend.metadata_contract import DOCUMENT_POLICIES, RetrievalEligibility

        timetable = [item for item in metadata if item and item.get("doc_type") in DOCUMENT_POLICIES
                     and DOCUMENT_POLICIES[item["doc_type"]].category == "Timetable"
                     and DOCUMENT_POLICIES[item["doc_type"]].retrieval_eligibility is RetrievalEligibility.PRIMARY]
        sections = sorted({str(item["section_code"]).strip() for item in timetable if item.get("section_code")})
        semesters = sorted({str(item["semester_label"]).strip() for item in timetable if item.get("semester_label")})
        return sections, semesters
    if metadata_schema_version != 1:
        raise ValueError("Unsupported metadata schema version.")
    timetable = [item for item in metadata if item and "timetable" in str(item.get("doc_type", "")).lower()]
    sections = sorted({str(item["section"]).strip() for item in timetable if item.get("section")})
    semesters = sorted({str(item["semester"]).strip() for item in timetable if item.get("semester")})
    return sections, semesters
