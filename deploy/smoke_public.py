"""Smoke-test the offline retrieval and public route boundary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection
import json
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = sys.argv[1].rstrip("/")


def request(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    try:
        with urlopen(Request(ROOT + path, data=data, headers={"Content-Type": "application/json"}), timeout=20) as result:
            return result.status, result.read()
    except HTTPError as error:
        return error.code, error.read()


for _ in range(60):
    try:
        if request("/api/ready")[0] == 200:
            break
    except OSError:
        pass
    time.sleep(3)
else:
    raise SystemExit("Production readiness probe timed out")

assert request("/")[0] == 200
assert request("/api/live")[0] == request("/api/health")[0] == 200
for route in ("/api/documents", "/api/db/verify", "/api/openapi.json", "/.env", "/api/documents/not-an-id/pdf"):
    assert request(route)[0] == 404, route
assert request("/api/db/rebuild", {})[0] == 404
url = urlsplit(ROOT)
connection_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
with closing(connection_type(url.hostname, url.port, timeout=10)) as connection:
    connection.request("POST", "/api/chat", headers={"Content-Type": "application/json",
                                                    "Content-Length": "300000", "Expect": "100-continue"})
    assert connection.getresponse().status == 413
year = sys.argv[3] if len(sys.argv) > 3 else "2015-16"
query = {"message": f"How many students were placed in {year}?"}
with ThreadPoolExecutor(max_workers=3) as pool:
    statuses = [code for code, _ in pool.map(lambda _: request("/api/chat", query), range(3))]
assert 200 in statuses and set(statuses) <= {200, 503}
status, content = request("/api/chat", query)
answer = json.loads(content)
assert status == 200 and sys.argv[2] in answer["response"] and answer["sources"]
source = answer["sources"][0]
code, data = request(f"/api/documents/{source['document_id']}/pdf")
assert source["page"] == 1 and code == 200 and data.startswith(b"%PDF-")
status, data = request("/api/chat", {"message": "And in the same year?", "history": [query["message"]]})
assert status == 200 and sys.argv[2] in json.loads(data)["response"]
status, data = request("/api/export/pdf", {"messages": [
    {"role": "user", "content": "Campus chat export test."},
    {"role": "assistant", "content": "The export includes both messages."},
]})
assert status == 200 and data.startswith(b"%PDF-")
print("Frontend, health, scoped chat, concurrent requests, follow-up, PDF citation, PDF export and private-route exclusions passed.")
