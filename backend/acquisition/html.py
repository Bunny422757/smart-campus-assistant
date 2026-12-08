"""Read article text and table rows without running scripts."""
from __future__ import annotations

from html.parser import HTMLParser
import re


class Page(HTMLParser):
    SKIP = {"header", "nav", "footer", "aside", "script", "style", "form", "svg", "noscript", "template"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    BLOCK = {"p", "li", "dd", "dt", "pre", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "th", "td", "title"}

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.blocks = []
        self.links = []
        self.modules = []
        self.meta = {}
        self.heading = ""
        self.capture = None
        self.anchor = None
        self.row = None
        self.title = ""
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        inside = bool(set(self.stack) & {"main", "article"})
        if tag not in self.VOID:
            self.stack.append(tag)
        if tag == "meta":
            key = attrs.get("property") or attrs.get("name")
            if key:
                self.meta[key.lower()] = attrs.get("content") or ""
        if tag == "script" and attrs.get("type") == "module" and attrs.get("src"):
            self.modules.append(attrs["src"])
        if tag == "a" and attrs.get("href"):
            self.anchor = (attrs["href"], [])
        if tag == "tr" and not self.SKIP.intersection(self.stack):
            self.row = []
        if tag in self.BLOCK and not self.SKIP.intersection(self.stack):
            self._flush()
            self.capture = (tag, inside, [])

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.anchor and tag == "a":
            url, parts = self.anchor
            self.links.append((url, " ".join(" ".join(parts).split())))
            self.anchor = None
        if self.capture and self.capture[0] == tag:
            self._flush()
        if tag == "tr" and self.row is not None:
            if any(self.row):
                self.blocks.append((bool(set(self.stack) & {"main", "article"}), self.heading, " | ".join(self.row)))
            self.row = None
        if tag in self.stack:
            while self.stack.pop() != tag:
                pass

    def handle_data(self, data):
        if self.capture and not self.SKIP.intersection(self.stack):
            self.capture[2].append(data)
        if self.anchor:
            self.anchor[1].append(data)

    def _flush(self):
        if self.capture is None:
            return
        tag, inside, items = self.capture
        self.capture = None
        text = " ".join(" ".join(items).split())
        if tag in {"th", "td"} and self.row is not None:
            self.row.append(text)
        elif text and tag == "title":
            self.title = text
        elif text and tag.startswith("h"):
            self.heading = text
            if tag == "h1":
                self.title = text
        elif text:
            self.blocks.append((inside, self.heading, text))

    def content(self):
        if re.search(r"\b(?:noindex|noarchive)\b", self.meta.get("robots", ""), re.I):
            raise ValueError("HTML page declines archive or indexing")
        focus = any(inside for inside, _, _ in self.blocks)
        result = [{"section": heading, "text": text} for inside, heading, text in self.blocks if inside or not focus]
        if sum(len(block["text"]) for block in result) < 120:
            raise ValueError("No substantial HTML main content (client-rendered or empty)")
        return result


REGULATION_ROW = re.compile(r"\{sno:\d+,year:`(\d{4}-\d{2})`,i:`([A-Z0-9]*)`,ii:`([A-Z0-9]*)`,iii:`([A-Z0-9]*)`,iv:`([A-Z0-9]*)`\}")


def public_year_table(script):
    """Read the literal data used by the site's public Regulations table."""
    result = []
    for year, *values in REGULATION_ROW.findall(script):
        result.append({"section": "Regulations by academic year",
                       "text": " | ".join([f"Academic year {year}", *(f"Year {i} {v}" for i, v in enumerate(values, 1) if v)])})
    if len(result) < 5 or len({row["text"].split(" | ")[0] for row in result}) != len(result):
        raise ValueError("Unrecognized public regulations table")
    return result


def public_placement_highlights(script):
    pattern = re.compile(r"(20\d{2}):\{highest:\x60([\d.]+ LPA)\x60,highestCo:\x60([^\x60]{1,80})\x60,total:")
    rows = pattern.findall(script)
    if not rows or len({y for y, _, _ in rows}) != len(rows):
        raise ValueError("Unrecognized public placement highlights")
    return [{"section": f"{year} placement highlights", "text": f"{year} batch highest package | {amount} | {company}",
             "academic_year": year} for year, amount, company in rows]
