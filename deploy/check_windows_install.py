"""Exercise the clean installation and deny external network connections at runtime."""
import hashlib
import json
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from backend.local_app import URL
from deploy.setup_windows import ROOT


def request(path, payload=None, headers=None):
    headers = dict(headers or {})
    data = None if payload is None else json.dumps(payload).encode()
    if data is not None:
        headers["Content-Type"] = "application/json"
    with urlopen(Request(URL + path, data=data, headers=headers), timeout=15) as response:
        return response.read()


def main():
    manifest = json.loads((ROOT / "deploy/windows-sources.json").read_text(encoding="utf-8"))
    for doc in manifest:
        assert hashlib.sha256((ROOT / "data" / doc["path"]).read_bytes()).hexdigest() == doc["sha256"], doc["path"]
    # The interpreter's audit hook applies to its worker threads too.
    bootstrap = """
import runpy, sys
def loopback_only(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in {"127.0.0.1", "::1"}:
        raise RuntimeError("Unexpected outbound network request")
sys.addaudithook(loopback_only)
sys.argv = ["backend.local_app", "--no-browser"]
runpy.run_module("backend.local_app", run_name="__main__")
"""
    with subprocess.Popen([sys.executable, "-c", bootstrap], cwd=ROOT) as server:
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    request("/api/ready")
                    break
                except (URLError, TimeoutError):
                    if time.monotonic() >= deadline or server.poll() is not None:
                        raise
                    time.sleep(1)
            html = request("/").decode()
            assert "Smart Campus Assistant" in html and "fonts.googleapis.com" not in html
            question = "What courses are in GR22 CSE semester 3?"
            answer = json.loads(request("/api/chat", {"message": question}))
            assert "GR22A2067" in answer["response"], answer
            source = answer["sources"][0]
            assert source["page"] > 0
            assert request(f"/api/documents/{source['document_id']}/pdf").startswith(b"%PDF-")
            followup = json.loads(request("/api/chat", {"message": "How many credits are there?", "history": [question]}))
            assert "20 credits" in followup["response"], followup
            for headers, status in (({"Origin": "https://example.org"}, 403), ({"Host": "example.org"}, 400)):
                try:
                    request("/api/ready", headers=headers)
                except HTTPError as error:
                    assert error.code == status
                else:
                    raise AssertionError("The localhost request guard did not reject the request")
            print("Offline chat, context, cited PDF, and localhost request guards passed.")
        finally:
            server.terminate()


if __name__ == "__main__":
    main()
