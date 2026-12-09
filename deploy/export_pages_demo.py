"""Export static assets from the isolated, prebuilt synthetic demo image."""
import json
import shutil
import sys
from pathlib import Path

from backend.campus.index import CampusIndex
from backend.public_corpus import verify_corpus, matching_index
from deploy.render_free_corpus import DOCUMENTS


def export(destination: Path) -> None:
    demo = Path("/opt/sca/demo-corpus")
    data = demo / "data"
    index = demo / "campus.db"
    approval = verify_corpus(data, demo / "approval.json")
    if set(approval) != {"data/" + source for source in DOCUMENTS} or not matching_index(index, approval):
        raise ValueError("Pages only accepts the bundled synthetic snapshot.")

    snapshot = CampusIndex(index)
    documents = {row["source"]: row for row in snapshot.rows}
    directory = destination / "synthetic"
    directory.mkdir(parents=True, exist_ok=True)
    for row in documents.values():
        shutil.copyfile(demo / row["source"], directory / (row["id"] + ".pdf"))
    for name in ("tokenizer.json", "model.onnx"):
        shutil.copyfile(Path("/opt/sca/demo-model") / name, directory / name)

    evidence = []
    for chunk, vector in zip(snapshot.chunks, snapshot.vectors, strict=True):
        if not chunk.kind and not chunk.unit and not chunk.subject:
            continue
        row = documents[chunk.source]
        evidence.append({
            "id": chunk.id, "documentId": row["id"], "filename": row["filename"], "page": chunk.page,
            "category": chunk.category, "heading": chunk.section, "text": chunk.text,
            "subject": chunk.subject, "code": chunk.code, "unit": chunk.unit, "credits": chunk.credits,
            "kind": chunk.kind, "year": chunk.academic_year, "search": chunk.search_text, "vector": vector.tolist(),
        })
    (directory / "index.json").write_text(json.dumps(evidence, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
