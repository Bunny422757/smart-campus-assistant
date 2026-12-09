"""Parse the published programme handbooks without assigning scope from filenames."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from decimal import Decimal
from io import BytesIO
import re
from dataclasses import replace

from backend.metadata_contract import parse_roman_numeral

BRANCH_NAMES = {
    "CSE": "Computer Science and Engineering", "CSE-AI": "Computer Science and Engineering (AI)",
    "CSE-DS": "Computer Science and Engineering (Data Science)", "AI/ML": "Computer Science and Engineering (AI and ML)",
    "ECE": "Electronics and Communication Engineering", "EEE": "Electrical and Electronics Engineering",
    "ME": "Mechanical Engineering", "CE": "Civil Engineering", "CSBS": "Computer Science and Business Systems",
    "IT": "Information Technology",
}
BRANCH_PATTERNS = {
    "AI/ML": r"\b(?:CSE|computer science and engineering)\s*[-(]?\s*(?:aiml|ai\s*(?:&|and|/)\s*ml|artificial intelligence and machine learning)\b|\baiml\b|\bai\s*(?:&|and|/)\s*ml\b",
    "CSE-DS": r"\bcse[\s(-]*(?:ds|data science)\b|\bcomputer science and engineering\s*\(data science\)",
    "CSE-AI": r"\bcse[\s(-]+ai\b(?!\s*(?:&|and|/)\s*ml)|\bcomputer science and engineering\s*\(artificial intelligence\s*\)",
    "CSBS": r"\bcsbs\b|\bcomputer science and business systems?\b",
    "CSE": r"\bcse\b|\bcomputer science(?: and engineering)?\b",
    "IT": r"\bIT\b|\b(?i:information technology)\b",
    "ECE": r"\bece\b|\belectronics and communication(?: engineering)?\b",
    "EEE": r"\beee\b|\belectrical and electronics(?: engineering)?\b",
    "ME": r"\bME\b|\b(?i:mech|mechanical(?: engineering)?)\b",
    "CE": r"\bCE\b|\b(?i:civil(?: engineering)?)\b",
}
EXTRACTION_VERSION = 2
NUMBER = r"\d+(?:\.\d+)?"
CODE = re.compile(r"\bGR\d{2}[A-Z]?\d{4}\b", re.I)
DETAIL = re.compile(r"Course\s*Code\s*:?\s*(" + CODE.pattern + r")\s+L\s*/\s*T\s*/\s*P\s*/\s*C\s*:\s*("
                    + NUMBER + r")\s*/\s*(" + NUMBER + r")\s*/\s*(" + NUMBER + r")\s*/\s*(" + NUMBER + r")", re.I)
DEGREE_TERM = re.compile(r"\b([IV]+|[1-4])\s+(?:B\.?\s*Tech\.?\s*[^–—-]{0,55}\s*[-–—]\s*|Year\s+)(II|I)\s+Semester\b", re.I)
PROGRAMME_TERM = re.compile(r"^([IV]+|[1-4])\s+B\.?\s*Tech\.?\s*(?:\([^)]{1,35}\)|CSE\s*\([^)]{1,35}\))?\s*[-–—]\s*(II|I)\s+Semester\b", re.I)
REGULATION = re.compile(r"\bGR\d{2}\b", re.I)
COHORT = re.compile(r"(?:admitted\s+from|academic year)\s+(?:the\s+academic year\s+)?(20\d{2}\s*[-–]\s*\d{2})", re.I)
TRACK = re.compile(r"Academic Regulations for .*?\b(Regular|Lateral Entry|Honours?|Minors?)\b", re.I)
POLICY_HEADING = re.compile(r"^\d{1,2}\.\s+[A-Z][^:]{2,75}(?::|$)")
CALENDAR = re.compile(r"(?:Revised\s+)?Academic Calendar\s+(20\d{2}-\d{2})", re.I)


def branch_mentions(text):
    occupied = []
    matched = []
    for key, pattern in BRANCH_PATTERNS.items():
        for m in re.finditer(pattern, text, 0 if key in {"IT", "ME", "CE"} else re.I):
            if any(m.start() < end and start < m.end() for start, end in occupied):
                continue
            occupied.append(m.span())
            matched.append((key, m.start(), m.end()))
    return tuple(matched)


def branch_names(text):
    return tuple(dict.fromkeys(key for key, _, _ in branch_mentions(text)))


def clean(text):
    return " ".join((text or "").split())


def number(value):
    n = Decimal(value)
    return int(n) if n == n.to_integral_value() else float(n)


def semester(match):
    def numeral(s):
        return int(s) if s.isdecimal() else parse_roman_numeral(s.upper())
    return 2 * (numeral(match[1]) - 1) + numeral(match[2])


def _table_rows(grid):
    """Join vertically split cells using serial and credit column boundaries."""
    header = next(((i, j) for i, row in enumerate(grid) for j, cell in enumerate(row)
                   if j >= 3 and len(row) >= j + 6 and clean(cell).casefold() == "course code"), None)
    if header is None:
        return None
    header, code_col = header
    entries = []
    current = None
    pending = None
    printed = None
    uncertain = 0
    outside = False
    for row in grid[header + 1:]:
        if len(row) < code_col + 6:
            continue
        rid, bos = map(clean, row[:2])
        group, code, title, *values = map(clean, row[code_col - 1:])
        credits = tuple(values[:4])
        numeric = all(re.fullmatch(NUMBER, value) for value in credits)
        if any(clean(c).casefold() in {"total", "grand total", "total credits"} for c in row[:code_col + 2]):
            if numeric:
                printed = number(credits[3])
            outside = True
            continue
        if rid.isdecimal():
            if current:
                entries.append(current)
            prefix, earlier, prior_code, prior_group = pending or ("", (), "", "")
            current = {"order": int(rid), "code": code or prior_code, "name": clean(prefix + " " + title),
                       "group": group or prior_group, "credits_tuple": credits if numeric else earlier,
                       "outside_subtotal": outside}
            pending = None
        elif not rid and (code or bos or group) and (code or title):
            pending = (title, credits if numeric else (), code, group)
        elif pending and title and not rid:
            prefix, earlier, prior_code, prior_group = pending
            pending = (clean(prefix + " " + title), credits if numeric else earlier, prior_code, prior_group)
        elif current and not rid and numeric and not current["credits_tuple"] and row[0] is None:
            current["credits_tuple"] = credits
            current["name"] = clean(current["name"] + " " + title)
        elif not rid and numeric and not code and title:
            pending = (title, credits, "", "")
        elif current and not rid and not (bos or group or code) and title:
            current["name"] = clean(current["name"] + " " + title)
        elif current and not rid and not code and numeric and not current["credits_tuple"]:
            current["credits_tuple"] = credits
        elif rid and not rid.isdecimal() and (code or title):
            uncertain += 1
    if current:
        entries.append(current)
    uncertain += bool(pending)
    if not entries:
        return None
    complete = not uncertain and [r["order"] for r in entries] == list(range(1, len(entries) + 1))
    verified = []
    for row in entries:
        values = row.pop("credits_tuple")
        if not row["name"] or not values or sum(Decimal(v) for v in values[:3]) != Decimal(values[3]):
            complete = False
            continue
        if row["code"] and not CODE.fullmatch(row["code"]):
            complete = False
        verified.append({**row, "credits": number(values[3]), "hours": "/".join(values[:3])})
    total = sum(Decimal(str(row["credits"])) for row in verified if not row["outside_subtotal"])
    complete &= printed is not None and total == Decimal(str(printed))
    return verified, printed, complete


def programme(payload, source):
    import pdfplumber
    from pypdf import PdfReader

    from backend.acquisition.validate import inspect_pdf

    from backend.campus.ingest import Chunk, SECTION, digest

    file = PdfReader(BytesIO(payload), strict=True)
    cover = clean(file.pages[0].extract_text())
    if not all(re.search(marker, cover, re.I) for marker in (r"academic regulations", r"programme structure", r"detailed syllabus")):
        return None
    inspect_pdf(payload)
    version = REGULATION.search(cover)
    cohort = COHORT.search(cover)
    branches = branch_names(cover)
    if not version or not cohort or len(branches) != 1:
        raise ValueError("The programme cover does not identify one branch, cohort and regulation")
    branch = branches[0]
    version = version[0].upper()
    cohort = re.sub(r"\s+", "", cohort[1]).replace("–", "-")
    title = f"{version} {BRANCH_NAMES[branch]} programme handbook"
    records = []
    blanks = []
    warnings = []
    term_tables = {}
    course = None
    section = "Overview"
    pathway = "regular"
    policy_section = "Academic regulations"
    policy_year = cohort
    started_syllabus = False

    def emit(page, category, heading, body, **meta):
        if not body.strip():
            return
        key = digest(f"{source}\n{page}\n{heading}\n{body}\n{meta}")[:24]
        records.append(Chunk(key, source, page, category, heading, body, f"{source}:{meta.get('code') or heading}",
                             branch=branch, regulation=version, source_title=title, **meta))

    with pdfplumber.open(BytesIO(payload)) as tables:
        for page, item in enumerate(file.pages, 1):
            lines = [clean(line) for line in (item.extract_text() or "").splitlines() if clean(line)]
            if not lines:
                blanks.append(page)
                course = None
                continue
            if page <= 3:
                continue
            if any(PROGRAMME_TERM.match(line) for line in lines) and page <= 45:
                started_syllabus = True
                course = None
                pdfpage = tables.pages[page - 1]
                term_positions = [(line["top"], m) for line in pdfpage.extract_text_lines()
                                  if (m := PROGRAMME_TERM.match(clean(line["text"])))]
                for table in pdfpage.find_tables():
                    grid = table.extract()
                    parsed = _table_rows(grid)
                    if not parsed:
                        continue
                    nearby = [m for top, m in term_positions if top < table.bbox[1]]
                    if not nearby:
                        warnings.append(f"Page {page} has an unassigned course-structure grid")
                        continue
                    term = semester(nearby[-1])
                    if term in term_tables:
                        warnings.append(f"Multiple course-structure grids for semester {term}")
                        continue
                    rows, total, complete = parsed
                    term_tables[term] = complete
                    if not complete:
                        warnings.append(f"Semester {term} course structure on page {page} has unreconciled rows or credits")
                    body = "\n".join(" | ".join(clean(cell) for cell in row).strip() for row in grid if any(row))
                    emit(page, "Syllabus", f"Semester {term} course structure", body, academic_year=cohort, semester=term,
                         kind="curriculum", curriculum=rows, curriculum_total=total, complete=complete)
                continue

            if not started_syllabus:
                track = next((m for line in lines[:12] if (m := TRACK.search(line))), None)
                if track:
                    pathway = track[1].lower()
                    policy_section = track[0]
                    applicable = next((m for line in lines[:14] if (m := COHORT.search(line))), None)
                    policy_year = re.sub(r"\s+", "", applicable[1]).replace("–", "-") if applicable else cohort
                group = []
                for line in [*lines, None]:
                    if line is None or POLICY_HEADING.match(line):
                        if group:
                            emit(page, "Regulations", policy_section, "\n".join(group), academic_year=policy_year,
                                 kind="programme_policy", pathway=pathway)
                        group = []
                        if line:
                            policy_section = line.split(":")[0]
                    if line and not re.fullmatch(r"[ivxlcdm]+|\d+", line, re.I):
                        group.append(line)
                continue

            headers = [i for i, line in enumerate(lines) if re.match(r"^Course\s*Code\s*:", line, re.I)]
            if headers:
                at = headers[0]
                lead = lines[:at]
                names = [x for x in lead if not re.fullmatch(r"\d+", x)
                         and not re.search(r"gokaraju rangaraju|^\(autonomous\)|^Bachupally", x, re.I)]
                details = DETAIL.search(" ".join(lines[at:at + 3]))
                term = next((m for line in lines[at:at + 6] if (m := DEGREE_TERM.search(line))), None)
                elective = names.pop().strip("()") if names and re.match(r"^\(?(?:professional|open) elective", names[-1], re.I) else ""
                course = None
                if details and term and names:
                    course = dict(subject=clean(" ".join(names)), code=details[1].upper(), credits=number(details[5]),
                                  semester=semester(term), elective=elective, academic_year=cohort)
                    section = "Overview"
                    end = next(i for i in range(at, min(at + 6, len(lines))) if DEGREE_TERM.search(lines[i]))
                    emit(page, "Syllabus", "Course details", "\n".join(lines[:end + 1]), kind="programme_course", **course)
                    lines = lines[end + 1:]
            elif any(re.fullmatch(r"\d*\s*[IV]+\s+YEAR\s+(?:II|I)\s+SEMESTER", line, re.I) for line in lines):
                course = None

            if not course:
                emit(page, "Syllabus", "Programme syllabus", "\n".join(lines), academic_year=cohort, kind="programme_page")
                continue
            group = []
            for line in [*lines, None]:
                heading = SECTION.match(line) if line else None
                if heading or line is None:
                    unit = re.fullmatch(r"UNIT\s+([IVX]+)", section, re.I)
                    emit(page, "Syllabus", section, "\n".join(group), kind="programme_section",
                         unit=parse_roman_numeral(unit[1]) if unit else 0, **course)
                    group = []
                    if heading:
                        section = f"UNIT {heading[2].upper()}" if heading[1] else "Textbooks and References" if heading[3] else heading[4]
                if line:
                    group.append(line)

    missing = sorted(set(range(1, 9)) - set(term_tables))
    if missing:
        warnings.append("No unambiguous course structure for semesters " + ", ".join(map(str, missing)))
    if blanks:
        warnings.append("No extractable text on PDF pages " + ", ".join(map(str, blanks)))
    course_count = sum(c.kind == "programme_course" for c in records)
    if not term_tables or not course_count:
        raise ValueError("Expected programme structure or detailed syllabus was not detected")
    titles = {(c.semester, c.code): c.subject for c in records if c.kind == "programme_course"}
    records = [replace(c, curriculum=[{**r, "name": titles.get((c.semester, r["code"]), r["name"])}
                                     for r in c.curriculum]) if c.kind == "curriculum" else c for c in records]
    return list({c.id: c for c in records}.values()), dict(
        filename=title, title=title, pages=len(file.pages), department=BRANCH_NAMES[branch],
        branch=branch, regulation_version=version, academic_year=cohort, publication_date=None,
        categories=["Syllabus", "Regulations"], warnings=warnings, extraction_version=EXTRACTION_VERSION,
        extraction={"course_headers": course_count, "complete_curriculum_semesters": sorted(k for k, v in term_tables.items() if v),
                    "chunk_kinds": dict(Counter(c.kind for c in records))})


def calendar_metadata(payload):
    from backend.acquisition.validate import inspect_pdf

    content, pages, _ = inspect_pdf(payload)
    body = clean(content)
    match = CALENDAR.search(body)
    if not match:
        raise ValueError("No formal academic-calendar heading in the document")
    dates = re.findall(r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+20\d{2}\b", body[:match.start()])
    publication = None
    for value in reversed(dates):
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                publication = datetime.strptime(value, fmt).date().isoformat()
                break
            except ValueError:
                continue
        if publication:
            break
    terms = sorted({semester(m) for m in re.finditer(
        r"\b([IV]+)\s+B\.?\s*Tech\.?\s*[-–]\s*(II|I)\s+Semester\b",
        re.sub(r"\bFirst Semester\b", "I Semester", re.sub(r"\bSecond Semester\b", "II Semester", body)), re.I)})
    return dict(pages=pages, title=match[0], academic_year=match[1], publication_date=publication,
                category="Academic Calendars", status="deferred", documented_semesters=terms,
                warnings=["Academic Calendars remain outside the enabled search categories"])
