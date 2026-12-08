"""Discover candidates from sitemap, HTML links, and public SPA link data."""
from __future__ import annotations

import re
from pathlib import PurePosixPath
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlsplit

from backend.acquisition.classify import ACTIVE, proposed
from backend.acquisition.html import Page
from backend.acquisition.site import FetchError, ORIGIN, official_url

MODULE = re.compile(r"\b([A-Za-z][\w-]+\.js)\b")
PUBLIC_MODULE = re.compile(r"^(?:academicPdfs|SyllabusPage|RegulationsPage|PlacementsPage|CodeOfConductPage|AcademicCalendarPage|"
                           r"ScholarshipsPage|FinishingSchoolPage|AdmissionProcedurePage|ExamBranchDownloadsPage|"
                           r"Departments?Page|CollegeLayout|.*DepartmentPage)-", re.I)
PDF_LINK = re.compile(r"[`\x22\x27]([/](?!/)[^`\x22\x27<>\n]{1,250}\.pdf|https://(?:www\.)?griet\.ac\.in/[^`\x22\x27<>\n]{1,250}\.pdf)[`\x22\x27]", re.I)
LABEL = re.compile(r"label\s*:\s*[`\x22\x27]([^`\x22\x27]{1,120})[`\x22\x27]\s*,\s*url\s*:\s*$")
TERMS = re.compile(r"terms(?:[-/ ]of[-/ ](?:use|service)|[-/ ]and[-/ ]conditions)|acceptable.use|privacy.policy", re.I)
NO_CRAWL = re.compile(r"\b(?:must not|may not|prohibit\w*)\s+(?:use\s+)?(?:automated|scrap\w*|crawl\w*)", re.I)


def is_pdf(url):
    return urlsplit(url).path.casefold().endswith(".pdf")


def proposed_path(category, url):
    basename = unquote(PurePosixPath(urlsplit(url).path).stem).lower()
    name = re.sub(r"[^a-z0-9]+", "-", basename).strip("-")[:70] or "document"
    return f"_acquisition/staging/{category}/{name}-<hash>.{'pdf' if is_pdf(url) else 'json'}"


def discover(site, page_budget=12):
    policy = site.policy("griet.ac.in")
    candidates = {}
    pages = {}
    terms = {}
    issues = []
    modules = {}
    navigation = []
    linked_services = []
    sitemap_urls = []
    crawl_blocked = False

    def normalized(raw, base):
        try:
            return official_url(raw, base)
        except ValueError:
            return None

    def record(url, title, source, category=None):
        category = category or proposed(title, url)
        if not category:
            return
        previous = candidates.get(url, {})
        if previous.get("title") and not title:
            return
        title = title or unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        candidates[url] = dict(url=url, title=title, category=category, discovered_from=source,
                               format="pdf" if is_pdf(url) else "html",
                               proposed_path=proposed_path(category, url),
                               index_eligible=category in ACTIVE)

    for sitemap in (policy.site_maps() or [ORIGIN + "/sitemap.xml"])[:3]:
        url = normalized(sitemap, ORIGIN)
        if not url:
            continue
        try:
            data = site.get(url, limit=512_000).body
            if re.search(br"<!DOCTYPE|<!ENTITY", data, re.I):
                raise ValueError("Unsupported sitemap markup")
            xml = ET.fromstring(data)
            for item in xml.findall(".//{*}loc")[:1500]:
                link = normalized(item.text or "", url)
                if link:
                    sitemap_urls.append(link)
                    record(link, "", url)
        except (FetchError, ET.ParseError, ValueError) as exc:
            issues.append({"url": url, "error": str(exc)})

    prioritized = sorted((c for c in candidates.values() if c["format"] == "html"),
                         key=lambda c: (not c["index_eligible"], c["url"].count("/"), c["url"]))
    department_pages = [u for u in sitemap_urls if re.search(r"/(?:departments?|cse|ece|eee|civil|mechanical|csbs)(?:/|$)", u)]
    targets = [ORIGIN + "/", *(u for u in sitemap_urls if TERMS.search(u)), *department_pages[:2],
               *(c["url"] for c in prioritized)]
    todo = list(dict.fromkeys(targets))
    while todo and len(pages) < page_budget and not crawl_blocked:
        addr = todo.pop(0)
        if addr in pages:
            continue
        pages[addr] = {"state": "requested"}
        try:
            reply = site.get(addr, limit=1_500_000)
            page = Page(reply.text)
            pages[addr] = {"title": page.title, "links": len(page.links), "state": "read"}
            if TERMS.search(addr):
                body = " ".join(block["text"] for block in page.content())
                prohibited = bool(NO_CRAWL.search(body))
                terms[addr] = "restricts_automation" if prohibited else "read"
                crawl_blocked |= prohibited
            for href, label in page.links:
                link = normalized(href, reply.url)
                if not link:
                    continue
                if TERMS.search(label + " " + link) and link not in pages:
                    todo.insert(0, link)
                record(link, label, addr)
                if not is_pdf(link) and proposed(label, link) and link not in pages:
                    todo.append(link)
            for raw in page.modules:
                link = normalized(raw, reply.url)
                if link and urlsplit(link).path.startswith("/assets/"):
                    modules[link] = None
        except (FetchError, ValueError) as exc:
            pages[addr] = {"state": "failed", "error": str(exc)}
            if TERMS.search(addr):
                terms[addr] = "unavailable"

    # The main HTML is a SPA shell. Read only link literals in public modules
    # shipped for the relevant routes, without evaluating any JavaScript.
    seen = set()
    for url in list(modules)[:2]:
        if crawl_blocked:
            break
        try:
            reply = site.get(url, limit=1_500_000)
            seen.add(url)
            for name in dict.fromkeys(MODULE.findall(reply.text)):
                if PUBLIC_MODULE.match(name):
                    modules.setdefault(normalized(name, url), None)
            navigation.extend(sorted(set(re.findall(r"[`\x22\x27](/(?:departments|academics|admissions|placements)[\w/-]*)[`\x22\x27]", reply.text))))
            for route in re.findall(r"[`\x22\x27](/[\w/-]+)[`\x22\x27]", reply.text):
                if TERMS.search(route):
                    terms.setdefault(normalized(route, ORIGIN), "requires_review")
        except FetchError as exc:
            issues.append({"url": url, "error": str(exc)})
    for url in list(modules)[:22]:
        if crawl_blocked or not url or url in seen:
            continue
        try:
            reply = site.get(url, limit=1_000_000)
            basename = PurePosixPath(urlsplit(url).path).name
            if basename.startswith("CollegeLayout-"):
                for label, href in re.findall(r'"([^"]{4,100})":`(https?://[^\x60]+)`', reply.text):
                    host = urlsplit(href).hostname or ""
                    if host.endswith(".griet.ac.in") and host != "www.griet.ac.in":
                        category = "circulars" if "notification" in label.casefold() else "department"
                        linked_services.append(dict(title=label, url=href, category=category,
                                                    status="outside_crawl_origin", discovered_from=url))
            if basename.startswith("RegulationsPage-"):
                address = ORIGIN + "/academics/regulations"
                record(address, "Regulations by academic year", url, "regulations")
                candidates[address]["public_data_url"] = url
            elif basename.startswith("PlacementsPage-"):
                address = ORIGIN + "/placements"
                record(address, "Yearwise placement highlights", url, "placements")
                candidates[address]["public_data_url"] = url
            for m in PDF_LINK.finditer(reply.text):
                link = normalized(m[1], reply.url)
                label = LABEL.search(reply.text[max(0, m.start() - 160):m.start()])
                if link:
                    record(link, label[1] if label else "", url, proposed(basename, link))
        except FetchError as exc:
            issues.append({"url": url, "error": str(exc)})
    return dict(mode="dry-run", origin=ORIGIN, robots_url=ORIGIN + "/robots.txt", min_request_seconds=site.delay,
                sitemap_url_count=len(set(sitemap_urls)), department_pages=department_pages, navigation_routes=sorted(set(navigation)),
                linked_services=linked_services,
                terms=terms, crawl_blocked=crawl_blocked, pages=pages, issues=issues,
                candidates=sorted(candidates.values(), key=lambda c: (not c["index_eligible"], c["category"], c["url"])))
