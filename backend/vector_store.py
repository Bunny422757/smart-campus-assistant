"""ChromaDB lifecycle and metadata helpers."""

from __future__ import annotations

from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import Settings
from backend.observability import structured_event


class VectorStoreUnavailable(RuntimeError):
    """Raised when the local Chroma collection cannot be opened."""


class VectorStoreProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._store: Chroma | None = None

    def get(self) -> Chroma:
        if self._store is not None:
            return self._store
        if not self.settings.vector_db_exists:
            raise VectorStoreUnavailable("Vector database is missing. Run `python vectorize_documents.py` first.")
        try:
            # The index and query embeddings must be the same model. Prefer the
            # local Hugging Face cache so normal API requests never depend on an
            # outbound model download (or fail due to a corporate TLS proxy).
            embeddings = HuggingFaceEmbeddings(
                model_name=self.settings.embedding_model,
                model_kwargs={"local_files_only": True},
            )
            client = chromadb.PersistentClient(
                path=str(self.settings.chroma_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            collection = client.get_collection(self.settings.chroma_collection)
            if collection.count() == 0:
                raise VectorStoreUnavailable("Vector database collection is empty. Run `python vectorize_documents.py` first.")
            self._store = Chroma(client=client, collection_name=self.settings.chroma_collection, embedding_function=embeddings)
            return self._store
        except VectorStoreUnavailable:
            raise
        except Exception as exc:
            structured_event("vector_store.open_failed", error_code="database_unavailable")
            raise VectorStoreUnavailable("Vector database is unavailable. Verify it with GET /db/verify.") from exc

    def status(self) -> tuple[bool, int, str | None]:
        """Check collection availability without loading the embedding model."""
        try:
            if not self.settings.vector_db_exists:
                raise VectorStoreUnavailable("Vector database is missing. Run `python vectorize_documents.py` first.")
            client = chromadb.PersistentClient(
                path=str(self.settings.chroma_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            collection = client.get_collection(self.settings.chroma_collection)
            return True, collection.count(), None
        except (VectorStoreUnavailable, Exception) as exc:
            return False, 0, str(exc)

    def timetable_filters(self) -> tuple[list[str], list[str]]:
        store = self.get()
        rows = store._collection.get(include=["metadatas"])
        metas = rows.get("metadatas", [])
        timetable = [m for m in metas if m and "timetable" in str(m.get("doc_type", "")).lower()]
        sections = sorted({str(m["section"]).strip() for m in timetable if m.get("section")})
        semesters = sorted({str(m["semester"]).strip() for m in timetable if m.get("semester")})
        return sections, semesters

    def reset(self) -> None:
        """Drop cached clients after an authenticated DB maintenance operation."""
        self._store = None

    def clear(self) -> None:
        """Delete only the configured collection, never the entire directory."""
        client = chromadb.PersistentClient(
            path=str(self.settings.chroma_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        try:
            client.delete_collection(self.settings.chroma_collection)
        except ValueError:
            pass  # Collection is already absent.
        self.reset()
