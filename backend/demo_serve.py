"""Fail closed when a public demo runtime cannot enforce its isolation contract."""
import os
from pathlib import Path


def verify_runtime() -> None:
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    caps = ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")
    if (os.getuid(), os.getgid()) != (10001, 10001) or any(int(status[key], 16) for key in caps):
        raise RuntimeError("Synthetic demo requires UID/GID 10001 and all capabilities dropped.")
    if status["NoNewPrivs"].strip() != "1":
        raise RuntimeError("Synthetic demo requires no-new-privileges.")
    corpus = Path("/opt/sca/demo-corpus")
    expected_paths = {
        "SCA_DATA_DIR": corpus / "data",
        "SCA_PUBLIC_CORPUS_MANIFEST": corpus / "approval.json",
        "SCA_CAMPUS_INDEX": corpus / "campus.db",
    }
    if any(os.environ.get(key) != str(path) for key, path in expected_paths.items()):
        raise RuntimeError("Synthetic demo requires the bundled corpus and index.")
    if any(entry.is_symlink() or not (entry.is_dir() or entry.is_file()) or os.access(entry, os.W_OK)
           for entry in [corpus, *corpus.rglob("*")]):
        raise RuntimeError("Synthetic demo corpus and index must be read-only to the service user.")


if __name__ == "__main__":
    import runpy

    verify_runtime()
    runpy.run_module("backend.serve", run_name="__main__")
