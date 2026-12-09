"""Verify the separately approved public corpus before opening a demo index."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath

from filelock import FileLock

from backend.acquisition.validate import inspect_pdf
from backend.campus.index import SCHEMA, build, data_path, embedding_revision, index_path
from backend.campus.ingest import digest


def verify_corpus(root: Path, manifest: Path) -> dict[str, str]:
    if not root.is_dir() or not manifest.is_file() or manifest.is_relative_to(root):
        raise ValueError("A separate public corpus and approval manifest are required.")
    records = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if not isinstance(records, list) or not 1 <= len(records) <= 200:
        raise ValueError("The public approval manifest must list between 1 and 200 files.")
    expected = {}
    for record in records:
        relative = PurePosixPath(record["path"])
        sha = record["sha256"]
        if (relative.is_absolute() or len(relative.parts) != 2 or ".." in relative.parts
                or relative.parts[0] not in {"placements", "regulations", "syllabus"}
                or "\\" in record["path"] or relative.suffix != ".pdf"
                or relative.as_posix() in expected or not re.fullmatch(r"[a-f0-9]{64}", sha)):
            raise ValueError("Invalid or duplicate public corpus entry.")
        expected[relative.as_posix()] = sha

    paths = list(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Symlinks are prohibited in the public corpus.")
    actual = {p.relative_to(root).as_posix(): p for p in paths if p.is_file()}
    if actual.keys() != expected.keys():
        raise ValueError("The public corpus files must exactly match the approval manifest.")
    for name, path in actual.items():
        if path.stat().st_size > 15 * 1024 * 1024 or digest(path.read_bytes()) != expected[name]:
            raise ValueError("A public file exceeds its size limit or differs from its approved hash.")
    return {"data/" + name: sha for name, sha in expected.items()}


def matching_index(path: Path, approved: dict[str, str]) -> bool:
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT schema, model, manifest FROM snapshot WHERE id = 1").fetchone()
            if row is None or row[:2] != (SCHEMA, embedding_revision()):
                return False
            inventory = json.loads(row[2])
            return (len(inventory) == len(approved)
                    and {item["source"]: item["sha256"] for item in inventory} == approved
                    and all(item["status"] in {"indexed", "duplicate"} for item in inventory)
                    and any(item["status"] == "indexed" for item in inventory)
                    and all(c["source"] == item["source"] and not c.get("source_url")
                            for item in inventory for c in item["chunks"]))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        return False


def prepare() -> None:
    root, index = data_path(), index_path()
    approval = Path(os.environ["SCA_PUBLIC_CORPUS_MANIFEST"]).resolve()
    if index.is_relative_to(root):
        raise ValueError("Store the public index outside its PDF directory.")
    approved = verify_corpus(root, approval)
    if matching_index(index, approved):
        return
    if os.getenv("SCA_BUILD_PUBLIC_INDEX", "0") != "1":
        raise ValueError("The verified public index is unavailable. Build it before serving.")
    index.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index) + ".lock", timeout=600):
        if matching_index(index, approved):
            return
        for source in approved:
            inspect_pdf((root / source.removeprefix("data/")).read_bytes())
        build(root, index)
        if not matching_index(index, approved):
            raise ValueError("Public index contents failed validation.")


if __name__ == "__main__":
    prepare()
