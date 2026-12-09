"""Acquisition transport, extraction, and promotion safety regressions."""
import json
from pathlib import Path

import pytest

from backend.acquisition.discovery import discover
from backend.acquisition.html import Page
from backend.acquisition.site import FetchError, ORIGIN, Response, Site, official_url
from backend.acquisition.store import approve, manifest, synchronize
from backend.acquisition.validate import inspect_pdf
from backend.campus.ingest import inventory
from backend.index_builder import discover_source_paths


def test_normalize_official_urls_and_reject_other_origins():
    assert official_url("/file name.pdf?utm_source=x#page=2") == ORIGIN + "/file%20name.pdf"
    for address in ("http://griet.ac.in/file.pdf", "https://griet.ac.in.evil.test/file.pdf",
                    "https://griet.ac.in/a?token=x", "https://user@griet.ac.in/a", "/accounts/login"):
        with pytest.raises(ValueError):
            official_url(address)


def test_robots_and_external_redirect_fail_before_fetching(monkeypatch):
    site = Site(delay=2)
    asked = []

    def request(url, **kwargs):
        asked.append(url)
        if url.endswith("robots.txt"):
            return Response(url, 200, {}, b"User-agent: *\nDisallow: /closed\n")
        return Response(url, 302, {"location": "https://external.test/file.pdf"}, b"")

    monkeypatch.setattr(site, "_request", request)
    with pytest.raises(FetchError, match="Disallowed"):
        site.get(ORIGIN + "/closed/file.pdf")
    with pytest.raises(ValueError, match="official GRIET"):
        site.get(ORIGIN + "/redirect")
    assert asked == [ORIGIN + "/robots.txt", ORIGIN + "/redirect"]


def test_html_extraction_preserves_table_and_drops_navigation():
    result = Page("<nav><p>Navigation</p></nav><main><h1>Regulations</h1><table>"
                  "<tr><th>Year</th><th>Version</th></tr><tr><td>2024–25</td><td>GR24</td></tr>"
                  "</table><h2>Conditions</h2><p>" + "Official course requirements. " * 10 + "</p></main>")
    blocks = result.content()
    assert blocks[0] == {"section": "Regulations", "text": "Year | Version"}
    assert blocks[1]["text"] == "2024–25 | GR24"
    assert blocks[2]["section"] == "Conditions"
    assert not any("Navigation" in row["text"] for row in blocks)
    with pytest.raises(ValueError, match="declines"):
        Page('<meta name="robots" content="noarchive"><main><p>' + 'a ' * 200 + "</p></main>").content()


class FixtureSite:
    delay = 2.0

    def __init__(self):
        self.requests = []
        self.text = {
            "/sitemap.xml": "<urlset><url><loc>https://griet.ac.in/academics/syllabus</loc></url></urlset>",
            "/": '<script type="module" src="/assets/index-abc.js"></script>',
            "/academics/syllabus": '<a href="/syllabus/gr25.pdf">GR25 syllabus</a>',
            "/assets/index-abc.js": 'import("./academicPdfs-abc.js")',
            "/assets/academicPdfs-abc.js": "const x={label:`CSE`,url:`/syllabus/extra.pdf`}",
        }

    def policy(self, host):
        return self

    def site_maps(self):
        return [ORIGIN + "/sitemap.xml"]

    def get(self, url, **kwargs):
        self.requests.append(url)
        path = url.removeprefix(ORIGIN)
        content = self.text[path].encode()
        return Response(url, 200, {"content-type": "text/html"}, content)


def test_dry_run_discovers_public_files_without_downloading_them():
    site = FixtureSite()
    report = discover(site)
    assert {item["url"] for item in report["candidates"] if item["format"] == "pdf"} == {
        ORIGIN + "/syllabus/gr25.pdf", ORIGIN + "/syllabus/extra.pdf"}
    assert all(not request.endswith(".pdf") for request in site.requests)


def test_pdf_validation_rejects_error_pages_corrupt_and_active_files():
    from io import BytesIO
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject

    for payload in (b"<html>Access denied</html>", b"%PDF-1.7\nbroken"):
        with pytest.raises(ValueError):
            inspect_pdf(payload)
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.root_object[NameObject("/OpenAction")] = DictionaryObject({
        NameObject("/S"): NameObject("/JavaScript"),
        NameObject("/JS"): TextStringObject("void 0;"),
    })
    stream = BytesIO()
    writer.write(stream)
    with pytest.raises(ValueError, match="unsupported active"):
        inspect_pdf(stream.getvalue())


def test_staging_deduplication_approval_and_conditional_requests(tmp_path):
    original = Path("data/placements/UG_Placement.pdf").read_bytes()
    url = ORIGIN + "/placements/report.pdf"
    candidate = dict(url=url, category="placements", title="Yearly placements report", format="pdf")

    class PdfSite:
        def get(self, url, headers, **kwargs):
            if headers.get("If-None-Match") == '"v1"':
                return Response(url, 304, {}, b"")
            return Response(url, 200, {"content-type": "application/pdf", "etag": '"v1"'}, original)

    site = PdfSite()
    first = synchronize(tmp_path, site, [candidate])[0]
    assert first["status"] == "validated"
    assert synchronize(tmp_path, site, [candidate])[0]["status"] == "not_modified"
    duplicate = synchronize(tmp_path, site, [dict(candidate, url=ORIGIN + "/placements/copy.pdf")])[0]
    assert duplicate["status"] == "duplicate"
    assert inventory(tmp_path, {}) == []
    assert discover_source_paths(tmp_path) == []
    approve(tmp_path, [first["id"]])
    doc = next(d for d in manifest(tmp_path) if d["id"] == first["id"])
    assert (tmp_path / doc["local_path"]).read_bytes() == original
    assert doc["indexing_status"] == "approved"
    indexed = inventory(tmp_path, {})[0]
    assert indexed["source_url"] == url and indexed["status"] == "indexed"
    assert discover_source_paths(tmp_path) == []


def test_future_categories_and_changed_bytes_cannot_be_promoted(tmp_path):
    from backend.acquisition.store import SUBDIR, MANIFEST_NAME, sha
    directory = tmp_path / SUBDIR
    directory.mkdir()
    payload = b'{}'
    (directory / "staged.json").write_bytes(payload)
    row = {"id": "a" * 20, "local_path": f"{SUBDIR}/staged.json", "sha256": sha(payload),
           "validation_status": "validated", "indexing_status": "staged", "category": "scholarships", "format": "json"}
    registry = directory / MANIFEST_NAME
    registry.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="enabled category"):
        approve(tmp_path, [row["id"]])
    row["category"] = "regulations"
    registry.write_text(json.dumps([row]), encoding="utf-8")
    (directory / "staged.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="validated hash"):
        approve(tmp_path, [row["id"]])
