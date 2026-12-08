"""Build the local scope-aware index and optionally export the document inventory."""
import argparse
import json
from pathlib import Path

from backend.campus.index import ROOT, build, data_path, index_path
from backend.acquisition.store import mark_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = data_path()
    rows = build(root, index_path())
    if root == ROOT / "data" and index_path() == ROOT / "campus.db":
        mark_index(root, {row["source"]: row["sha256"] for row in rows if row["status"] == "indexed"})
    for row in rows:
        print(f"{row['status']:18} {row['pages']:3} pages {row['chunk_count']:4} chunks  {row['source']}")
    if args.report:
        path = args.report.resolve()
        if path.is_relative_to(root) or path == index_path():
            parser.error("Report must be separate from the corpus and index")
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(any(row["status"] == "failed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
