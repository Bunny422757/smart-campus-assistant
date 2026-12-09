"""Project verified handbook facts and build the public, link-only Pages corpus."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from backend.campus.ingest import Chunk
from backend.campus.programmes import DETAIL
from deploy.export_pages_campus import MODULES, ROOT
from deploy.render_free_model import FILES, install

FACT_KINDS = {"programme_course", "curriculum"}
TITLE = re.compile(r"[\w\s&#'’().,:/\-–+]{1,160}")
CODE = re.compile(r"(?:GR\d{2}[A-Z0-9]+)?")


def require_url(value):
    url = urlsplit(value)
    if (url.scheme != "https" or url.netloc not in {"griet.ac.in", "www.griet.ac.in"}
            or not url.path.lower().endswith(".pdf") or url.fragment or url.query):
        raise ValueError(f"Invalid official PDF URL: {value}")
    return value


def title(value):
    value = " ".join(value.split())
    if not TITLE.fullmatch(value):
        raise ValueError(f"Not a short course title: {value}")
    return value


def project(args):
    from backend.campus.index import CampusIndex

    checks = json.loads(args.verification.read_text(encoding="utf-8"))
    snapshot = CampusIndex(args.index)
    documents = []
    for row in snapshot.rows:
        source = row["source"]
        if source not in checks:
            continue
        official = checks[source]
        url = require_url(official["url"])
        local = args.data / source.removeprefix("data/")
        remote = args.official / Path(urlsplit(url).path).name
        sha = row["sha256"]
        if any(hashlib.sha256(file.read_bytes()).hexdigest() != sha for file in (local, remote)):
            raise ValueError(f"Source bytes differ: {source}")
        facts = []
        for c in map(lambda record: Chunk(**record), row["chunks"]):
            if c.kind not in FACT_KINDS:
                continue
            base = {"id": c.id, "page": c.page, "branch": c.branch, "semester": c.semester,
                    "regulation": c.regulation, "year": c.academic_year, "kind": c.kind}
            if c.kind == "programme_course":
                detail = DETAIL.search(" ".join(c.text.split()))
                if not detail or not CODE.fullmatch(c.code):
                    continue
                base.update(code=c.code, name=title(c.subject), credits=c.credits,
                            hours=list(detail.groups()[1:4]))
            else:
                courses = []
                for fact in c.curriculum:
                    code = "".join(fact["code"].split())
                    if not CODE.fullmatch(code):
                        raise ValueError(f"Invalid course code: {fact['code']}")
                    courses.append([title(fact["name"]), code, fact["credits"], fact["group"],
                                    bool(fact.get("outside_subtotal"))])
                base.update(courses=courses, subtotal=c.curriculum_total, complete=c.complete)
            facts.append(base)
        if not facts:
            raise ValueError(f"No eligible facts: {source}")
        documents.append({"id": row["id"], "source": source, "filename": local.name,
                          "url": url, "sha256": sha, "pages": row["pages"], "facts": facts})
    if set(checks) != {item["source"] for item in documents}:
        raise ValueError("The verification list contains files absent from the reviewed index")
    args.facts.write_text(json.dumps(documents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def to_chunk(doc, fact):
    url = require_url(doc["url"])
    if fact["kind"] not in FACT_KINDS or not 1 <= fact["page"] <= doc["pages"]:
        raise ValueError("Invalid fact kind or PDF page")
    term = fact["semester"]
    chunk = Chunk(fact["id"], doc["source"], fact["page"], "Syllabus", "", "", doc["source"],
                  branch=fact["branch"], semester=term, academic_year=fact["year"], regulation=fact["regulation"],
                  kind=fact["kind"], source_url=url)
    if fact["kind"] == "programme_course":
        name = title(fact["name"])
        code = fact["code"]
        if not code or not CODE.fullmatch(code):
            raise ValueError("Invalid course code")
        hours = "/".join(str(float(n)).removesuffix(".0") for n in fact["hours"])
        credits = fact["credits"]
        return replace(chunk, subject=name, code=code, credits=credits, section="Course details",
                       text=f"{name}\nCourse Code: {code} L/T/P/C: {hours}/{credits}\nSemester {term}")
    curriculum = tuple(dict(order=i, name=title(name), code=code, credits=credits, group=group,
                            outside_subtotal=outside)
                       for i, (name, code, credits, group, outside) in enumerate(fact["courses"], 1))
    if any(not CODE.fullmatch(row["code"]) for row in curriculum):
        raise ValueError("Invalid curriculum course code")
    summary = f"Semester {term} credits and course identifiers. " + ", ".join(
        f"{row['code']} ({row['credits']} credits)" for row in curriculum if row["code"])
    return replace(chunk, section=f"Semester {term} course structure", text=summary,
                   curriculum=curriculum, complete=fact["complete"], curriculum_total=fact["subtotal"])


def build(args):
    from backend.campus.onnx_encoder import OnnxMiniLM

    documents = json.loads(args.facts.read_text(encoding="utf-8"))
    if not documents:
        raise ValueError("An empty Pages corpus cannot be released")
    destination = args.output / "campus"
    destination.mkdir(parents=True, exist_ok=False)
    if args.model is None:
        install(destination)
    else:
        for name, digest in FILES.values():
            source = args.model / name
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError("The local MiniLM assets do not match the pinned model")
            shutil.copyfile(source, destination / name)
    rows, chunks = [], []
    for doc in documents:
        records = [to_chunk(doc, fact) for fact in doc["facts"]]
        chunks.extend(records)
        rows.append({key: doc[key] for key in ("id", "source", "filename", "pages")}
                    | {"chunks": [asdict(c) for c in records]})
    assets = {"documents": rows, "releaseAuthorized": True, "officialLinksOnly": True}
    (destination / "index.pack").write_bytes(gzip.compress(
        json.dumps(assets, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0))
    encoder = OnnxMiniLM(destination)
    encoder.encode([c.search_text for c in chunks]).astype("<f4").tofile(destination / "vectors.f32")
    with ZipFile(destination / "search.zip", "w", ZIP_DEFLATED) as bundle:
        for source in MODULES:
            bundle.write(ROOT / source, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    projection = modes.add_parser("project")
    for name in ("data", "official", "verification", "index", "facts"):
        projection.add_argument("--" + name, required=True, type=Path)
    output = modes.add_parser("build")
    output.add_argument("--facts", required=True, type=Path)
    output.add_argument("--output", required=True, type=Path)
    output.add_argument("--model", type=Path)
    args = parser.parse_args()
    (project if args.mode == "project" else build)(args)
