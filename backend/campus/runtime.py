"""App-scoped knowledge snapshot and authenticated source access helpers."""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from backend.campus.answer import CampusAssistant
from backend.campus.index import CampusIndex, data_path, index_path, public_inventory
from backend.campus.ingest import digest
from backend.vector_store import VectorStoreUnavailable


class CampusKnowledge:
    def __init__(self, path: Path | None = None):
        self.path = path or index_path()
        self._assistant = None
        self._signature = None
        self._lock = threading.Lock()

    def get(self):
        try:
            with self._lock:
                stat = self.path.stat()
                signature = stat.st_mtime_ns, stat.st_size
                if self._assistant is None or signature != self._signature:
                    candidates = int(os.getenv("SCA_RETRIEVAL_CANDIDATES", "18"))
                    words = int(os.getenv("SCA_CONTEXT_WORDS", "1400"))
                    if not 5 <= candidates <= 80 or not 300 <= words <= 3500:
                        raise ValueError("Invalid campus retrieval limits")
                    assistant = CampusAssistant(CampusIndex(self.path), candidates=candidates, context_words=words)
                    assistant.index.embed("campus documents")
                    self._assistant, self._signature = assistant, signature
                return self._assistant
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error) as exc:
            with self._lock:
                self._signature = None
            raise VectorStoreUnavailable("The campus index or embedding model is unavailable.") from exc

    @property
    def ready(self):
        return self._signature is not None

    def inventory(self):
        return public_inventory(self.get().index.rows)

    def source(self, document_id):
        rows = self.get().index.rows
        row = next((row for row in rows if row["id"] == document_id and row["status"] == "indexed"), None)
        if row is None:
            return None
        root = data_path()
        try:
            relative = row["source"].removeprefix("data/")
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or path.suffix.lower() != ".pdf":
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if digest(data) != row["sha256"]:
            return None
        return row["filename"], data
