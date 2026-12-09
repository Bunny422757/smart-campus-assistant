from hashlib import sha256
from io import BytesIO
import json

from fastapi.testclient import TestClient
from pypdf import PdfReader
import pytest

from backend.public_app import RateLimit, create_public_app
from backend.public_corpus import verify_corpus


def corpus(tmp_path):
    root = tmp_path / "data"
    source = root / "syllabus" / "sample.pdf"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"public test data")
    approval = tmp_path / "approval.json"
    approval.write_text(json.dumps({"files": [
        {"path": "syllabus/sample.pdf", "sha256": sha256(source.read_bytes()).hexdigest()}]}))
    return root, source, approval


def test_corpus_rejects_unapproved_and_modified_files(tmp_path):
    root, source, approval = corpus(tmp_path)
    assert list(verify_corpus(root, approval)) == ["data/syllabus/sample.pdf"]
    extra = root / "notes.txt"
    extra.write_text("outside scope")
    with pytest.raises(ValueError, match="exactly match"):
        verify_corpus(root, approval)
    extra.unlink()
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="approved hash"):
        verify_corpus(root, approval)


def test_corpus_rejects_traversal(tmp_path):
    root, _, approval = corpus(tmp_path)
    approval.write_text(json.dumps({"files": [{"path": "syllabus/../private.pdf", "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="Invalid"):
        verify_corpus(root, approval)


def test_public_rate_limit_is_per_peer_and_global():
    limiter = RateLimit(1, 2)
    assert limiter.admit("first")[0]
    assert not limiter.admit("first")[0]
    assert limiter.admit("second")[0]
    assert not limiter.admit("third")[0]


def test_public_surface_blocks_maintenance_and_debug(monkeypatch, tmp_path):
    monkeypatch.setenv("SCA_ENVIRONMENT", "production")
    monkeypatch.setenv("SCA_AUTH_MODE", "required")
    monkeypatch.setenv("SCA_DATA_FIRST", "1")
    monkeypatch.setenv("SCA_INDEX_MODE", "legacy")
    monkeypatch.setenv("CORS_ORIGINS", "https://frontend.example")
    monkeypatch.setenv("SCA_CAMPUS_INDEX", str(tmp_path / "missing.db"))
    monkeypatch.setattr("backend.public_app.prepare", lambda: None)
    (tmp_path / "index.html").write_text("<h1>Campus demo</h1>")
    with TestClient(create_public_app(tmp_path)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/live").status_code == 200
        assert client.get("/api/ready").status_code == 503
        assert client.post("/api/db/rebuild").status_code == 404
        assert client.get("/api/documents").status_code == 404
        assert client.get("/api/openapi.json").status_code == 404
        headers = {"Origin": "https://frontend.example", "Access-Control-Request-Method": "POST"}
        assert client.options("/api/chat", headers=headers).headers["access-control-allow-origin"] == headers["Origin"]
        assert client.options("/api/db/rebuild", headers=headers).status_code == 404

        export = client.post("/api/export/pdf", json={"messages": [
            {"role": "user", "content": "What is the documented policy?"},
            {"role": "assistant", "content": "Check the cited section. " * 50},
        ]})
        assert export.status_code == 200
        assert export.headers["content-type"] == "application/pdf"
        text = " ".join(page.extract_text() for page in PdfReader(BytesIO(export.content)).pages)
        assert "What is the documented policy?" in text
        assert " ".join(text.split()).count("Check the cited section.") == 50



def test_quantized_and_default_snapshots_are_not_interchangeable(monkeypatch, tmp_path):
    import json
    import sqlite3

    from backend.campus.index import REVISION, SCHEMA, embedding_revision
    from backend.public_corpus import matching_index

    source = "data/placements/sample.pdf"
    approved = {source: "a" * 64}
    index = tmp_path / "lookup.db"
    with sqlite3.connect(index) as connection:
        connection.execute("CREATE TABLE snapshot (id INTEGER, schema INTEGER, model TEXT, manifest TEXT)")
        records = [{"source": source, "sha256": approved[source], "status": "indexed", "chunks": []}]
        connection.execute("INSERT INTO snapshot VALUES (1, ?, ?, ?)", (SCHEMA, REVISION, json.dumps(records)))

    monkeypatch.delenv("SCA_CAMPUS_ENCODER", raising=False)
    assert matching_index(index, approved)
    monkeypatch.setenv("SCA_CAMPUS_ENCODER", "onnx-int8")
    assert not matching_index(index, approved)
    with sqlite3.connect(index) as connection:
        connection.execute("UPDATE snapshot SET model=?", (embedding_revision(),))
    assert matching_index(index, approved)
    monkeypatch.delenv("SCA_CAMPUS_ENCODER")
    assert not matching_index(index, approved)
