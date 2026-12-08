"""Stage immutable revisions and promote only exact, reviewed file hashes."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from uuid import uuid4

from filelock import FileLock
from pypdf.errors import PdfReadError

from backend.acquisition.classify import ACTIVE
from backend.acquisition.html import public_placement_highlights, public_year_table
from backend.acquisition.site import FetchError, official_url
from backend.acquisition.validate import validate_html, validate_pdf

SUBDIR = "_acquisition"
MANIFEST_NAME = "manifest.json"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def _atomic_json(path, value):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(_json(value))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _target(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Path outside the campus directory")
    return path


def _immutable(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_bytes(payload)
        os.link(temp, path)
    except FileExistsError:
        if sha(path.read_bytes()) != sha(payload):
            raise ValueError("Existing path contains different bytes")
    finally:
        temp.unlink(missing_ok=True)


def manifest(root):
    path = _target(root, f"{SUBDIR}/{MANIFEST_NAME}")
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _lock(root):
    directory = _target(root, SUBDIR)
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(str(directory / ".lock"), timeout=30)


def _date():
    return datetime.now(timezone.utc).date().isoformat()


def _original_hashes(root):
    return {sha(p.read_bytes()): p.relative_to(root).as_posix() for p in root.rglob("*.pdf")
            if p.is_file() and p.resolve().is_relative_to(root) and p.relative_to(root).parts[0] != SUBDIR}


def synchronize(root, site, candidates):
    root = root.resolve()
    with _lock(root):
        rows = manifest(root)
        known = _original_hashes(root)
        known.update({r["sha256"]: r["local_path"] for r in rows
                      if r.get("sha256") and r.get("local_path") and r["validation_status"] == "validated"})
        results = []
        for candidate in candidates:
            address = official_url(candidate["url"])
            prior = next((r for r in reversed(rows) if address in {r.get("source_url"), r.get("request_url")}
                          and r["validation_status"] in {"validated", "duplicate"}), None)
            conditional = {}
            prior_path = _target(root, prior["local_path"]) if prior and prior.get("local_path") else None
            if prior_path and prior_path.is_file() and sha(prior_path.read_bytes()) == prior["sha256"] and not candidate.get("public_data_url"):
                conditional = {key: prior[field] for key, field in
                               (("If-None-Match", "etag"), ("If-Modified-Since", "last_modified")) if prior.get(field)}
            try:
                response = site.get(address, headers=conditional, limit=24_000_000 if candidate["format"] == "pdf" else 2_000_000)
                if response.status == 304:
                    if not prior:
                        raise ValueError("Unexpected conditional response")
                    results.append({"url": address, "status": "not_modified", "id": prior["id"]})
                    continue
                if candidate["format"] == "pdf":
                    metadata, payload = validate_pdf(response, candidate)
                    extension = "pdf"
                else:
                    data_source = candidate.get("public_data_url")
                    blocks = None
                    if data_source:
                        url = official_url(data_source)
                        path = urlsplit(url).path
                        if not re.fullmatch(r"/assets/(?:Regulations|Placements)Page-[\w-]+\.js", path):
                            raise ValueError("Unrecognized public data source")
                        extract = public_year_table if path.startswith("/assets/Regulations") else public_placement_highlights
                        blocks = extract(site.get(url, limit=500_000).text)
                    metadata, blocks = validate_html(response, candidate, blocks)
                    payload = _json({"title": metadata["title"], "blocks": blocks, "source_url": response.url,
                                     "public_data_url": official_url(data_source) if data_source else None})
                    extension = "json"
                digest = sha(payload)
                if prior and prior["sha256"] == digest:
                    if prior_path is None or prior["validation_status"] == "duplicate" and not prior_path.exists():
                        raise ValueError("The canonical duplicate is missing")
                    _immutable(prior_path, payload)
                    prior.update(etag=response.headers.get("etag"), last_modified=response.headers.get("last-modified"))
                    results.append({"url": address, "status": "unchanged_hash", "id": prior["id"]})
                    continue
                identity = sha((response.url + "\n" + digest).encode())[:20]
                if any(row["id"] == identity for row in rows):
                    results.append({"url": address, "status": "existing_revision", "id": identity})
                    continue
                status = "duplicate" if digest in known else "validated"
                relative = known.get(digest) or f"{SUBDIR}/staging/{metadata['category']}/{identity}.{extension}"
                if status == "validated":
                    _immutable(_target(root, relative), payload)
                    known[digest] = relative
                row = {**metadata, "id": identity, "source_url": response.url, "request_url": address,
                       "discovered_from": candidate.get("discovered_from"), "local_path": relative, "format": extension,
                       "download_date": _date(), "sha256": digest, "validation_status": status,
                       "indexing_status": "duplicate" if status == "duplicate" else "staged",
                       "etag": response.headers.get("etag"), "last_modified": response.headers.get("last-modified")}
                rows.append(row)
                _atomic_json(root / SUBDIR / MANIFEST_NAME, rows)
                results.append({"url": address, "status": status, "id": identity})
            except (FetchError, ValueError, OSError, PdfReadError, RecursionError) as exc:
                identity = sha(("rejected\n" + address).encode())[:20]
                rejected = {"id": identity, "request_url": address, "source_url": address,
                            "title": candidate["title"], "category": candidate["category"],
                            "local_path": None, "sha256": None, "download_date": None, "publication_date": None,
                            "department": None, "academic_year": None, "regulation_version": None,
                            "validation_status": "rejected", "indexing_status": "excluded", "error": str(exc)}
                rows = [row for row in rows if row["id"] != identity] + [rejected]
                results.append({"url": address, "status": "rejected", "error": str(exc)})
            if results[-1]["status"] == "rejected" and "HTTP 429" in results[-1]["error"]:
                break
        _atomic_json(root / SUBDIR / MANIFEST_NAME, rows)
        return results


def approve(root, identities):
    root = root.resolve()
    with _lock(root):
        rows = manifest(root)
        selected = [row for row in rows if row["id"] in identities]
        if len(selected) != len(set(identities)):
            raise ValueError("One or more document IDs are unknown")
        prepared = []
        for row in selected:
            if (row["validation_status"] != "validated" or row["category"] not in ACTIVE
                    or row.get("review_warnings") or row.get("format") not in {"pdf", "json"}
                    or not re.fullmatch(r"[a-f0-9]{20}", row["id"])):
                raise ValueError(f"{row['id']} is not a validated document in an enabled category")
            if row["indexing_status"] in {"approved", "indexed"}:
                continue
            payload = _target(root, row["local_path"]).read_bytes()
            if sha(payload) != row["sha256"]:
                raise ValueError(f"{row['id']} no longer matches its validated hash")
            relative = f"{row['category']}/official/{row['id']}.{row['format']}"
            prepared.append((row, relative, payload))
        for row, relative, payload in prepared:
            _immutable(_target(root, relative), payload)
            for older in rows:
                if older is not row and older["source_url"] == row["source_url"] and older["indexing_status"] in {"approved", "indexed"}:
                    older["indexing_status"] = "superseded"
            row.update(local_path=relative, indexing_status="approved", approved_date=_date())
        _atomic_json(root / SUBDIR / MANIFEST_NAME, rows)
    return [row["id"] for row, _, _ in prepared]


def mark_index(root, indexed_sources):
    if not (root / SUBDIR / MANIFEST_NAME).exists():
        return
    with _lock(root):
        rows = manifest(root)
        for row in rows:
            if row["indexing_status"] not in {"approved", "indexed"}:
                continue
            digest = indexed_sources.get("data/" + row["local_path"])
            row["indexing_status"] = "indexed" if digest == row["sha256"] else "approved"
        _atomic_json(root / SUBDIR / MANIFEST_NAME, rows)
