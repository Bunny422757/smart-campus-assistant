"""Discover public campus sources and manage reviewed, incremental acquisition."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3

from backend.acquisition.discovery import discover
from backend.acquisition.site import ORIGIN, Site, official_url
from backend.acquisition.store import approve, manifest, sha, synchronize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    commands = parser.add_subparsers(dest="command", required=True)
    dry_run = commands.add_parser("discover", help="Write a dry-run report without downloading documents")
    dry_run.add_argument("--report", type=Path, default=Path("docs/campus-discovery.json"))
    dry_run.add_argument("--pages", type=int, choices=range(3, 31), default=10)
    sync = commands.add_parser("sync", help="Validate and stage only explicitly selected discovery URLs")
    sync.add_argument("--discovery", type=Path, default=Path("docs/campus-discovery.json"))
    sync.add_argument("--url", action="append", required=True)
    sync.add_argument("--report", type=Path, default=Path("docs/campus-acquisition-run.json"))
    promotion = commands.add_parser("approve", help="Promote explicitly reviewed revisions in enabled categories")
    promotion.add_argument("--id", action="append", required=True)
    preview = commands.add_parser("preview", help="Test reviewed revisions in an isolated corpus and SQLite index")
    preview.add_argument("--id", action="append", required=True)
    preview.add_argument("--directory", type=Path, required=True)
    commands.add_parser("verify", help="Check that manifest artifacts match their validated hashes")
    commands.add_parser("manifest", help="Print validation and indexing status")
    args = parser.parse_args()
    if args.command == "manifest":
        print(json.dumps(manifest(args.data_root), indent=2, ensure_ascii=True))
        return 0
    if args.command == "approve":
        print(json.dumps({"approved": approve(args.data_root, args.id)}))
        return 0
    if args.command == "verify":
        root = args.data_root.resolve()
        rows = [row for row in manifest(root) if row["validation_status"] == "validated"]
        errors = []
        for row in rows:
            path = (root / row["local_path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha(path.read_bytes()) != row["sha256"]:
                errors.append(row["id"])
        print(json.dumps({"verified": len(rows) - len(errors), "hash_failures": errors}))
        return int(bool(errors))
    if args.command == "preview":
        from backend.campus.index import build, index_path

        scratch = args.directory.resolve()
        if scratch.is_relative_to(args.data_root.resolve()) or scratch.exists():
            parser.error("Use a new preview directory outside the live data folder")
        clone = scratch / "data"
        shutil.copytree(args.data_root, clone)
        approve(clone, args.id)
        index = scratch / "campus.db"
        original = index_path()
        if original.exists():
            with closing(sqlite3.connect(original.as_uri() + "?mode=ro", uri=True)) as old, closing(sqlite3.connect(index)) as new:
                old.backup(new)
        rows = build(clone, index)
        (scratch / "inventory.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"preview_index": str(index), "indexed": sum(r["status"] == "indexed" for r in rows)}))
        return int(any(r["status"] == "failed" for r in rows))
    if args.command == "sync":
        prior = json.loads(args.discovery.read_text(encoding="utf-8"))
        if prior.get("origin") != ORIGIN or prior.get("crawl_blocked") or any(
                status != "read" for status in prior.get("terms", {}).values()):
            parser.error("The discovery report must have completed its site terms checks")
        urls = set(map(official_url, args.url))
        selected = [item for item in prior["candidates"] if item["url"] in urls]
        if {item["url"] for item in selected} != urls or len(urls) > 12:
            parser.error("Select up to 12 exact URLs listed in the discovery report")
        report = {"mode": "sync", "results": synchronize(args.data_root, Site(args.delay), selected)}
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=True))
        return int(any(row["status"] == "rejected" for row in report["results"]))
    report = discover(Site(args.delay), args.pages)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Dry run: {len(report['candidates'])} candidate URLs; see {args.report}")
    return int(report["crawl_blocked"])


if __name__ == "__main__":
    raise SystemExit(main())
