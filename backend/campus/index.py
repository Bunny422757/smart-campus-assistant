"""Build and load a transactional local retrieval snapshot."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from backend.campus.ingest import SCHEMA, Chunk, inventory

ROOT = Path(__file__).resolve().parents[2]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
DIMENSION = 384


def index_path() -> Path:
    load_dotenv(ROOT / ".env")
    configured = Path(os.getenv("SCA_CAMPUS_INDEX", "campus.db")).expanduser()
    return (ROOT / configured).resolve()


def data_path() -> Path:
    return (ROOT / Path(os.getenv("SCA_DATA_DIR", "data")).expanduser()).resolve()


def embedding_revision():
    backend = os.getenv("SCA_CAMPUS_ENCODER", "torch")
    if backend == "onnx-int8":
        return REVISION + ":onnx-int8-avx2-v1"
    if backend != "torch":
        raise ValueError("Unknown campus embedding backend.")
    return REVISION


def encoder():
    if embedding_revision() != REVISION:
        from backend.campus.onnx_encoder import OnnxMiniLM

        return OnnxMiniLM(Path(os.environ["SCA_ONNX_MODEL_DIR"]))

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, revision=REVISION, local_files_only=True, device="cpu")


def _connect(path, readonly=False):
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path, timeout=30)


def build(root: Path, path: Path) -> list[dict]:
    root, path = root.resolve(), path.resolve()
    if not root.is_dir():
        raise ValueError("Campus source directory is unavailable.")
    if path.is_relative_to(root.resolve()):
        raise ValueError("Index must be outside the data directory.")
    with closing(_connect(path)) as db, db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables - {"snapshot", "vectors"}:
            raise ValueError("The selected file is not a campus index.")
        db.execute("CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY CHECK(id = 1), schema INTEGER, model TEXT, manifest TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT PRIMARY KEY, embedding BLOB NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT schema, model, manifest FROM snapshot WHERE id=1").fetchone()
        compatible = old and old[:2] == (SCHEMA, embedding_revision())
        previous = {row["source"]: row for row in json.loads(old[2])} if compatible else {}
        rows = inventory(root, previous)
        if not compatible:
            db.execute("DELETE FROM vectors")
        present = {row[0] for row in db.execute("SELECT id FROM vectors")}
        chunks = [Chunk(**chunk) for row in rows for chunk in row["chunks"]]
        current = {chunk.id for chunk in chunks}
        missing = [chunk for chunk in chunks if chunk.id not in present]
        if missing:
            vectors = np.asarray(encoder().encode([c.search_text for c in missing], batch_size=16,
                                                  normalize_embeddings=True), dtype="<f4")
            if vectors.shape != (len(missing), DIMENSION) or not np.isfinite(vectors).all():
                raise ValueError("The embedding model returned invalid vectors.")
            db.executemany("INSERT INTO vectors VALUES (?, ?)",
                           [(c.id, v.astype("<f4").tobytes()) for c, v in zip(missing, vectors, strict=True)])
        db.executemany("DELETE FROM vectors WHERE id=?", [(key,) for key in present - current])
        db.execute("INSERT OR REPLACE INTO snapshot VALUES (1, ?, ?, ?)", (SCHEMA, embedding_revision(), json.dumps(rows)))
    return public_inventory(rows)


def public_inventory(rows):
    inventory = []
    for row in rows:
        docs = row["chunks"]
        inventory.append({**{key: value for key, value in row.items() if key != "chunks"},
                          "chunk_count": len(docs),
                          "semesters": sorted({c["semester"] for c in docs if c["semester"]} | set(row.get("documented_semesters", []))),
                          "academic_years": sorted({c["academic_year"] for c in docs if c["academic_year"]}
                                                   | ({row["academic_year"]} if row.get("academic_year") else set())),
                          "course_count": sum(c["kind"] in {"course", "programme_course"} for c in docs)})
    return inventory


class CampusIndex:
    def __init__(self, path: Path):
        with closing(_connect(path, readonly=True)) as db:
            db.execute("BEGIN")
            schema, revision, manifest = db.execute("SELECT schema, model, manifest FROM snapshot WHERE id=1").fetchone()
            if (schema, revision) != (SCHEMA, embedding_revision()):
                raise ValueError("Incompatible campus index")
            self.rows = json.loads(manifest)
            vectors = dict(db.execute("SELECT id, embedding FROM vectors"))
        self.chunks = tuple(Chunk(**chunk) for row in self.rows for chunk in row["chunks"])
        if not self.chunks:
            raise ValueError("Campus index is empty")
        self.vectors = np.stack([np.frombuffer(vectors[c.id], dtype="<f4") for c in self.chunks])
        if self.vectors.shape != (len(self.chunks), DIMENSION) or not np.isfinite(self.vectors).all():
            raise ValueError("Invalid campus embeddings")
        self._encoder = None
        self._lock = threading.Lock()

    @lru_cache(maxsize=128)
    def embed(self, query):
        with self._lock:
            if self._encoder is None:
                self._encoder = encoder()
            return self._encoder.encode(query, normalize_embeddings=True)
