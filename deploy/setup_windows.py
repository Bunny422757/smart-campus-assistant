"""Install project dependencies, verified GRIET PDFs, and the local index."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".sca-local"


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def node_and_npm():
    def find():
        candidates = [shutil.which("node")]
        for directory in ("ProgramFiles", "LocalAppData"):
            if os.getenv(directory):
                candidates.append(str(Path(os.environ[directory]) / "nodejs" / "node.exe"))
        for path in filter(None, candidates):
            node = Path(path)
            npm = node.parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
            if node.is_file() and npm.is_file():
                version = subprocess.check_output([node, "-p", "process.versions.node"], text=True)
                if tuple(map(int, version.strip().split("."))) >= (22, 12, 0):
                    return node, npm
        return None

    installed = find()
    if not installed:
        print("Installing Node.js LTS using Windows Package Manager...", flush=True)
        run("winget", "install", "--exact", "--id", "OpenJS.NodeJS.LTS", "--source", "winget")
        installed = find()
    if not installed:
        raise RuntimeError("Node.js 22.12 or later is required. Open a new terminal after installation and rerun Setup.bat.")
    return installed


def configure_local():
    os.environ.update(HF_HOME=str(STATE / "models"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", SCA_CAMPUS_ENCODER="torch",
                      SCA_CAMPUS_INDEX=str(STATE / "campus.db"), SCA_DATA_DIR=str(ROOT / "data"))


def download_corpus():
    from backend.acquisition.site import FetchError, Site

    manifest = json.loads((ROOT / "deploy" / "windows-sources.json").read_text(encoding="utf-8"))
    site = Site()
    for document in manifest:
        target = ROOT / "data" / document["path"]
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != document["sha256"]:
                print(f"Keeping your existing {document['path']} (different from the pinned official edition).")
            continue
        print(f"Downloading {document['path']} from GRIET...", flush=True)
        try:
            response = site.get(document["url"], limit=5_000_000)
        except FetchError as error:
            print(f"Unavailable: {document['url']} ({error}). You can add the PDF manually.")
            continue
        if not response.body.startswith(b"%PDF-") or hashlib.sha256(response.body).hexdigest() != document["sha256"]:
            print(f"Edition changed or invalid PDF: {document['url']}. No file was saved.")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as file:
                file.write(response.body)
        except FileExistsError:
            continue


def build_index():
    from backend.campus.index import CampusIndex, build, data_path, index_path

    inventory = build(data_path(), index_path())
    for row in inventory:
        if row["status"] == "failed":
            print(f"Could not index {row['source']}: {row.get('warnings', [])}")
    if not any(row["chunk_count"] for row in inventory):
        raise RuntimeError("No usable documents. Add the official PDFs under data and rerun setup.")
    CampusIndex(index_path()).embed("campus documents")
    print(f"Indexed {sum(row['chunk_count'] for row in inventory)} sections.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-launch", action="store_true", help="Prepare the installation without opening it.")
    parser.add_argument("--reindex", action="store_true", help="Rebuild from local data without downloading anything.")
    args = parser.parse_args()
    STATE.mkdir(exist_ok=True)
    configure_local()
    if not args.reindex:
        node, npm = node_and_npm()
        run(sys.executable, "-m", "pip", "install", "torch==2.13.0", "--index-url", "https://download.pytorch.org/whl/cpu")
        run(sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt"))
        download_corpus()
        # Import Hugging Face in a fresh process with networking enabled during setup only.
        command = ("from huggingface_hub import snapshot_download; "
                   "from backend.campus.index import MODEL, REVISION; "
                   "snapshot_download(MODEL, revision=REVISION, "
                   "allow_patterns=['*.json','*.txt','model.safetensors'])")
        env = os.environ | {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        subprocess.run([sys.executable, "-c", command], cwd=ROOT, env=env, check=True)
        os.environ.pop("VITE_API_URL", None)
        run(node, npm, "ci", cwd=ROOT / "frontend")
        run(node, npm, "run", "build", "--", "--mode", "desktop", cwd=ROOT / "frontend")
    build_index()
    (STATE / "ready").touch()
    print("Setup complete. Use Launch.bat to open Smart Campus Assistant.", flush=True)
    if not args.no_launch and not args.reindex:
        run(sys.executable, "-m", "backend.local_app")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
