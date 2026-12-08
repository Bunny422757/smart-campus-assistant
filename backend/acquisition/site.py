"""Official-origin HTTP transport with robots and per-request pacing."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from urllib.parse import parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests

ORIGIN = "https://griet.ac.in"
HOSTS = {"griet.ac.in", "www.griet.ac.in"}
AGENT = "GRIETCampusKnowledge/1.0"
REDIRECTS = {301, 302, 303, 307, 308}


def official_url(value: str, base: str = ORIGIN) -> str:
    if any(ord(c) < 32 or c == "\\" for c in value):
        raise ValueError("Invalid URL")
    url = urlsplit(urljoin(base, value))
    if url.scheme != "https" or url.hostname not in HOSTS or url.username is not None or url.port not in (None, 443):
        raise ValueError("Only public HTTPS URLs on the official GRIET host are supported")
    path = quote(unquote(url.path or "/"), safe="/!$&'()*+,;=:@-._~")
    if any(p in {".", ".."} for p in path.split("/")):
        raise ValueError("Noncanonical path")
    if re.search(r"(?:^|[/_.-])(?:login|signin|sign-in|auth|account|portal|ecap|gcap|admin)(?:$|[/_.-])", path, re.I):
        raise ValueError("Restricted route")
    query = [(k, v) for k, v in parse_qsl(url.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid"}]
    if any(k.lower() in {"token", "key", "session", "signature", "password", "code", "access_token"} for k, _ in query):
        raise ValueError("Credential-like URL parameter")
    return urlunsplit(("https", url.hostname, path, urlencode(sorted(query)), ""))


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Response:
    url: str
    status: int
    headers: dict
    body: bytes

    @property
    def text(self):
        return self.body.decode("utf-8-sig", errors="replace")


class Site:
    def __init__(self, delay=2.0, *, session=None):
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.delay = max(2.0, delay)
        self.last_request = None
        self.robots = {}
        self.paused = False

    def _request(self, url, *, headers=None, limit=3_000_000, allow=()):
        if self.paused:
            raise FetchError("Site requested a pause after a rate-limit or retry response")
        if self.last_request is not None:
            time.sleep(max(0, self.last_request + self.delay - time.monotonic()))
        self.last_request = time.monotonic()
        try:
            self.session.cookies.clear()
            with self.session.get(url, headers={"User-Agent": AGENT, **(headers or {})}, stream=True,
                                  timeout=(8, 18), allow_redirects=False) as r:
                fields = {key.lower(): value for key, value in r.headers.items()}
                if r.status_code == 429 or r.status_code == 503 and "retry-after" in fields:
                    self.paused = True
                if r.status_code in REDIRECTS or r.status_code in allow or r.status_code == 304:
                    return Response(url, r.status_code, fields, b"")
                if r.status_code != 200:
                    raise FetchError(f"HTTP {r.status_code}")
                length = fields.get("content-length", "")
                if length.isdecimal() and int(length) > limit:
                    raise FetchError("Response exceeds byte limit")
                content = bytearray()
                deadline = time.monotonic() + 60
                for part in r.iter_content(65536):
                    content.extend(part)
                    if len(content) > limit or time.monotonic() > deadline:
                        raise FetchError("Response exceeded byte or time limit")
                return Response(url, 200, fields, bytes(content))
        except requests.RequestException as exc:
            raise FetchError(type(exc).__name__) from exc

    def policy(self, host):
        if host in self.robots:
            return self.robots[host]
        url = f"https://{host}/robots.txt"
        r = self._request(url, limit=512_000, allow=(404, 410))
        if r.status in REDIRECTS:
            target = official_url(r.headers.get("location", ""), url)
            if urlsplit(target).path != "/robots.txt" or target == url:
                raise FetchError("Unverified robots redirect")
            r = self._request(target, limit=512_000, allow=(404, 410))
        parser = RobotFileParser(r.url)
        if r.status in {404, 410}:
            parser.allow_all = True
        elif r.status == 200 and re.search(r"^\s*user-agent\s*:", r.text, re.M | re.I):
            if re.search(r"^\s*(?:allow|disallow)\s*:[^#\r\n]*[*$]", r.text, re.M | re.I):
                raise FetchError("Robots wildcard policy requires review")
            parser.parse(r.text.splitlines())
            rate = parser.request_rate(AGENT)
            self.delay = max(self.delay, parser.crawl_delay(AGENT) or 0, rate.seconds / rate.requests if rate and rate.requests else 0)
        else:
            raise FetchError("Robots rules unavailable or unrecognized")
        self.robots[host] = parser
        return parser

    def get(self, url, **kwargs):
        url = official_url(url)
        for _ in range(4):
            policy = self.policy(urlsplit(url).hostname)
            rules = [entry for entry in (policy.entries or ()) if entry.applies_to(AGENT)]
            if not rules and policy.default_entry:
                rules = [policy.default_entry]
            # Treat ambiguous overlapping rules conservatively.
            if not policy.can_fetch(AGENT, url) or any(not entry.allowance(urlsplit(url).path) for entry in rules):
                raise FetchError("Disallowed by robots.txt")
            r = self._request(url, **kwargs)
            if r.status not in REDIRECTS:
                if "noarchive" in r.headers.get("x-robots-tag", "").lower() or "noindex" in r.headers.get("x-robots-tag", "").lower():
                    raise FetchError("Response declines archive or indexing")
                return r
            url = official_url(r.headers.get("location", ""), url)
        raise FetchError("Redirect limit reached")
