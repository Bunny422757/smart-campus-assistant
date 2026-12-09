"""Parse the campus PDFs into page-addressable, section-scoped records."""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

from backend.metadata_contract import parse_roman_numeral
from backend.campus.programmes import EXTRACTION_VERSION

SCHEMA = 3
CATEGORIES = {"placements": "Placements", "syllabus": "Syllabus", "regulations": "Regulations"}
COURSE = re.compile(r"^Course\s*Code\s*:?\s*([A-Z0-9]+)\s+L\s*/\s*T\s*/\s*P\s*/\s*C\s*:\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)", re.I)
TERM = re.compile(r"^([IV]+)\s+Year\s+([IV]+)\s+Semester", re.I)
SECTION = re.compile(
    r"^(?:(UNIT\s*[-–:]?\s*([IVX]+)\b)|"
    r"(TEXT\s*(?:BOOKS?\s*(?:AND|/|&)\s*|/\s*)REFERENCE(?:\s+BOOKS?|S)?)\b|"
    r"(Course\s+(?:Outcomes?|Objectives?)|Pre\s*-?\s*requisites?|"
    r"Text\s*Books?|Reference(?:\s*Books?|s)|Teaching\s+Methodolog\w*)\b)", re.I)
PERIOD = re.compile(r"^(Placements|Higher Studies)\s+(20\d{2})\s*[-–—]\s*(\d{2})(?=:)", re.I)
COMPANIES = {
    "Tata Consultancy Services": ("tcs",), "Deloitte": (), "Tech Mahindra": (), "IBM": (),
    "Amazon": (), "Capgemini": (), "Wipro": (), "Hyundai Mobis": (), "Hyundai": (),
    "CtrlS": (), "Progress Software": (), "Cognizant": (), "Accenture": (),
    "L&T": ("l and t", "l&t infotech"), "Teradata": (),
}


def mention(phrase: str, text: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I) is not None


def company_mentions(text: str) -> tuple[str, ...]:
    return tuple(name for name, aliases in COMPANIES.items()
                 if any(mention(term, text) for term in (name, *aliases))
                 and (name != "Hyundai" or mention(name, re.sub(r"Hyundai Mobis", "", text, flags=re.I))))


def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    category: str
    section: str
    text: str
    parent: str
    subject: str = ""
    code: str = ""
    semester: int = 0
    credits: int | float | None = None
    elective: str = ""
    academic_year: str = ""
    regulation: str = ""
    branch: str = ""
    unit: int = 0
    kind: str = ""
    companies: tuple[str, ...] = ()
    source_url: str = ""
    source_title: str = ""
    pathway: str = ""
    curriculum: tuple[dict, ...] = ()
    curriculum_total: int | float | None = None
    complete: bool = True

    @property
    def search_text(self) -> str:
        return " ".join(filter(None, (self.category, self.subject, self.code, self.academic_year,
                                      self.regulation, self.branch, self.section, *self.companies, self.text)))


def _lines(page) -> list[str]:
    return [" ".join(line.replace("\uf0b7", "•").split())
            for line in (page.extract_text() or "").splitlines() if line.strip()]


def extract(payload: bytes, source: str, category: str):
    import pdfplumber

    records: list[Chunk] = []
    warnings: list[str] = []
    with pdfplumber.open(BytesIO(payload)) as pdf:
        course: dict = {}
        section = ""
        for number, page in enumerate(pdf.pages, 1):
            lines = _lines(page)
            if not lines:
                warnings.append(f"PDF page {number} has no extractable text")
                continue

            def emit(heading, lines, **metadata):
                body = "\n".join(lines).strip()
                if not body:
                    return
                parent = f"{source}:{metadata.get('code') or heading}"
                identity = digest(f"{source}\n{number}\n{heading}\n{body}\n{metadata}")[:24]
                records.append(Chunk(identity, source, number, category, heading, body, parent, **metadata))

            if category == "Syllabus":
                lines = [line for line in lines if not line.isdecimal() and not line.startswith(
                    "GOKARAJU RANGARAJU INSTITUTE OF ENGINEERING AND TECHNOLOGY")]
                header = next((i for i, line in enumerate(lines) if COURSE.match(line)), None)
                if header is not None:
                    fields = COURSE.match(lines[header])
                    term = TERM.match(lines[header + 1]) if len(lines) > header + 1 else None
                    titles = lines[:header]
                    elective = titles.pop().strip("()") if titles and "ELECTIVE" in titles[-1] else ""
                    if not titles or term is None:
                        raise ValueError(f"Incomplete course header on PDF page {number}")
                    course = dict(subject=" ".join(titles), code=fields[1].upper(),
                                  credits=int(fields[5]), elective=elective,
                                  semester=2 * (parse_roman_numeral(term[1]) - 1) + parse_roman_numeral(term[2]))
                    emit("Course details", lines[:header + 2], kind="course", **course)
                    lines = lines[header + 2:]
                    section = "Overview"
                elif not course or any(re.match(r"^Course\s*Code", line, re.I) for line in lines):
                    raise ValueError(f"Unrecognized course header on PDF page {number}")
                group = []
                for line in [*lines, None]:
                    marker = SECTION.match(line) if line else None
                    if marker or line is None:
                        unit = re.fullmatch(r"UNIT\s*[-–:]?\s*([IVX]+)", section, re.I)
                        emit(section, group, unit=parse_roman_numeral(unit[1]) if unit else 0, **course)
                        group = []
                        if marker:
                            if marker[1]:
                                section = f"UNIT {marker[2].upper()}"
                            elif marker[3]:
                                section = "Textbooks and References"
                            else:
                                section = marker[4].strip()
                    if line is not None:
                        group.append(line)
            elif category == "Placements":
                group = []
                for line in [*lines, None]:
                    if line is None or PERIOD.match(line) or line == "Overall Summary:":
                        period = PERIOD.match(section)
                        kind = period[1].lower() if period else ""
                        emit(section or "Report title", group, kind=kind,
                             academic_year=f"{period[2]}-{period[3]}" if period else "",
                             companies=company_mentions(" ".join(group)) if kind == "placements" else ())
                        section, group = line or "", []
                    if line is not None:
                        # The source renders the currency symbol as a black box.
                        group.append(re.sub(r"\bn(?=\d)", "", line))
            else:
                group = []
                for line in [*lines, None]:
                    clause = re.match(r"^(\d+)\.\s", line or "")
                    if clause or line is None:
                        emit(section or "Code of conduct", group, kind="clause" if section.startswith("Clause ") else "")
                        group = []
                        if clause:
                            section = f"Clause {clause[1]}"
                    if line is not None:
                        group.append(line)

            for table in page.extract_tables():
                rows = [" | ".join(" ".join((cell or "").split()) for cell in row) for row in table]
                emit("Table", rows, **(course if category == "Syllabus" else {}))
        return list({record.id: record for record in records}.values()), len(pdf.pages), warnings


def _approved_chunks(payload, source, record):
    from backend.acquisition.classify import LABELS
    from backend.acquisition.parse import approved_blocks
    from backend.acquisition.site import official_url

    url = official_url(record["source_url"])
    return [Chunk(digest(f"{record['sha256']}:{page}:{heading}:{body}:{url}")[:24],
                  source, page, LABELS[category], heading, body, source,
                  regulation=record.get("regulation_version") or "", branch=record.get("branch") or "",
                  academic_year=year, semester=term, kind="official_reference", source_url=url, source_title=record["title"])
            for page, heading, body, year, term, category in approved_blocks(payload, record) if body.strip()]


def inventory(root: Path, previous: dict) -> list[dict]:
    import pdfplumber
    from pypdf.errors import PdfReadError

    from backend.acquisition.site import official_url
    from backend.acquisition.store import SUBDIR, manifest
    from backend.campus.programmes import calendar_metadata, programme

    rows = []
    primary = {}
    approved = {record["local_path"]: record for record in manifest(root)
                if record["validation_status"] == "validated" and record["indexing_status"] in {"approved", "indexed"}}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            continue
        relative = path.relative_to(root)
        if relative.parts[0] == SUBDIR:
            continue
        source = "data/" + relative.as_posix()
        category = CATEGORIES.get(relative.parts[0].lower())
        official = len(relative.parts) > 2 and relative.parts[1] == "official"
        record = approved.get(relative.as_posix()) if official else None
        if official and record is None:
            continue
        row = dict(id=digest(source)[:24], source=source, filename=path.name, category=category,
                   status="out_of_scope", pages=0, chunks=[], warnings=[])
        if not category:
            row["warnings"].append("Existing timetable retained in the legacy workflow" if relative.parts[0] == "timetables"
                                   else "Repository guidance or unclassified source")
        try:
            payload = path.read_bytes()
            row["sha256"] = digest(payload)
            if record:
                if row["sha256"] != record["sha256"] or relative.parts[0] != record["category"]:
                    raise ValueError("Approved file differs from its manifest")
                row.update(filename=record["title"], source_url=official_url(record["source_url"]),
                           format=record["format"], pages=record["pages"])
                cached = previous.get(source, {})
                if cached.get("sha256") == row["sha256"] and cached.get("source_url") == row["source_url"] and cached.get("status") == "indexed":
                    row.update(cached)
                else:
                    chunks = _approved_chunks(payload, source, record)
                    row.update(status="indexed" if chunks else "failed",
                               chunks=[asdict(chunk) for chunk in {c.id: c for c in chunks}.values()])
                rows.append(row)
                continue
            if path.suffix.lower() == ".pdf":
                if not payload.startswith(b"%PDF-"):
                    raise ValueError("Invalid PDF signature")
                if relative.parts[0] == "academic_calendars":
                    row.update(calendar_metadata(payload))
                    rows.append(row)
                    continue
                if category:
                    key = category, row["sha256"]
                    cached = previous.get(source, {})
                    if key in primary:
                        row.update(status="duplicate", duplicate_of=primary[key]["source"], pages=primary[key]["pages"])
                    elif (cached.get("sha256") == row["sha256"] and cached.get("status") == "indexed"
                          and (not cached.get("extraction") or cached.get("extraction_version") == EXTRACTION_VERSION)):
                        row.update(cached)
                    else:
                        handbook = programme(payload, source) if category == "Syllabus" else None
                        if handbook:
                            chunks, metadata = handbook
                            row.update(metadata)
                            row.update(status="indexed", chunks=[asdict(c) for c in chunks])
                        else:
                            chunks, pages, warnings = extract(payload, source, category)
                            row.update(status="indexed" if chunks else "failed", pages=pages,
                                       chunks=[asdict(c) for c in chunks], warnings=warnings)
                    if row["status"] == "indexed":
                        primary[key] = row
                else:
                    with pdfplumber.open(BytesIO(payload)) as pdf:
                        row["pages"] = len(pdf.pages)
            elif category:
                row.update(status="unsupported_format", warnings=["Supported format for this index is PDF"])
        except (OSError, ValueError, PdfReadError, pdfplumber.utils.exceptions.PdfminerException) as exc:
            row.update(status="failed", warnings=[str(exc) if isinstance(exc, ValueError) else type(exc).__name__])
        rows.append(row)
    return rows
