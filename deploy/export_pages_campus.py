"""Package a reviewed campus SQLite snapshot for offline browser validation."""
import argparse
import gzip
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from backend.campus.index import CampusIndex
from backend.public_corpus import verify_corpus
from deploy.render_free_model import FILES

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "backend/campus/answer.py", "backend/campus/ingest.py", "backend/campus/placement.py",
    "backend/campus/policy.py", "backend/campus/programmes.py", "backend/campus/retrieval.py",
    "backend/metadata_contract.py", "utils/regex_patterns.py", "deploy/pages_runtime.py",
)


def export(args):
    approval_file = json.loads(args.manifest.read_text(encoding="utf-8"))
    approved = verify_corpus(args.data, args.manifest)
    if args.release and any(not record.get("permission_reference", "").strip() for record in approval_file["files"]):
        raise ValueError("A release requires a rights-holder permission reference for each PDF and its excerpts.")
    for name, digest in FILES.values():
        with (args.model / name).open("rb") as model_file:
            if hashlib.file_digest(model_file, "sha256").hexdigest() != digest:
                raise ValueError(f"Browser MiniLM checksum mismatch: {name}")

    snapshot = CampusIndex(args.index)
    indexed = {row["source"]: row for row in snapshot.rows if row["status"] == "indexed"}
    if any(indexed.get(name, {}).get("sha256") != sha for name, sha in approved.items()):
        raise ValueError("The SQLite snapshot does not match the selected source PDFs.")
    positions = defaultdict(list)
    for i, chunk in enumerate(snapshot.chunks):
        if chunk.source in approved:
            positions[chunk.source].append(i)
    rows = [row for row in snapshot.rows if row["source"] in approved]
    if not rows or any(not positions[row["source"]] for row in rows):
        raise ValueError("Each exported document must have indexed evidence.")

    destination = args.output / "campus"
    destination.mkdir(parents=True, exist_ok=False)
    for row in rows:
        relative = Path(row["source"].removeprefix("data/"))
        target = destination / "pdfs" / row["id"] / relative.name
        target.parent.mkdir(parents=True)
        shutil.copyfile(args.data / relative, target)
    for name in ("model.onnx", "tokenizer.json"):
        shutil.copyfile(args.model / name, destination / name)
    assets = {
        "documents": rows,
        "releaseAuthorized": args.release,
    }
    (destination / "index.pack").write_bytes(gzip.compress(
        json.dumps(assets, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0))
    vector_rows = [i for row in rows for i in positions[row["source"]]]
    snapshot.vectors[vector_rows].astype("<f4").tofile(destination / "vectors.f32")
    with ZipFile(destination / "search.zip", "w", ZIP_DEFLATED) as bundle:
        for source in MODULES:
            bundle.write(ROOT / source, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "manifest", "index", "model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--release", action="store_true")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
