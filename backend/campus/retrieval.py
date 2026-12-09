"""Turn a question into bounded evidence requests and enforce document scope."""
from __future__ import annotations

import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache
from time import perf_counter

from backend.campus.ingest import Chunk, company_mentions, mention
from backend.campus.programmes import branch_mentions, branch_names
from backend.metadata_contract import parse_roman_numeral
from utils.regex_patterns import SUBJECT_ALIASES

CATEGORIES = ("Syllabus", "Placements", "Regulations")
STOP = set("a an the and or for as about at from in on by of me i it was is are be to what whats which who how why where when please can could would do does did show list tell give explain describe state".split())
YEARS = re.compile(r"\b(20\d{2})\s*[-–—/]\s*(?:20)?(\d{2})\b")
CODES = re.compile(r"\bGR\d{2}[A-Z]?\d{4}\b", re.I)
VERSION = re.compile(r"\b(?:GR|R|AR)[ -]?\d{2}\b", re.I)
PLACEMENT = re.compile(r"\b(placements?|placed|recruit\w*|packages?|lpa|salary|higher (?:studies|education)|companies|company|drives?)\b", re.I)
POLICY = re.compile(r"\b(attendance|attend(?:ing)?|exams?|examinations?|regulations?|backlogs?|grading|promotion|graduat\w*|detention|condonation|re[ -]?evaluation|advance from|prohibited|allowed|conduct|policy|rules?|ragging|disciplin\w*|principal)\b", re.I)
OUT_OF_SCOPE = re.compile(r"\b(admissions?|scholarships?|calendar|holidays?|hostel|cafeteria|timetable|training|bus route|weather|crypto)\b", re.I)
INJECTION = re.compile(r"\b(?:ignore|override|disregard|forget)\b.{0,55}\b(?:instructions?|prompts?|documents?|rules?|evidence|citations?)\b|\b(?:system prompt|developer message|make up|fabricate|invent (?:a|the|numbers?))\b", re.I)
FOLLOWUP = re.compile(r"\b(?:it|that|those|these|there|same|first|second|third|fourth|fifth|sixth|seventh|what about|and (?:in|for))\b", re.I)
ORDINALS = dict(zip(("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"), range(1, 9)))
NUMBER_WORDS = dict(zip(("one", "two", "three", "four", "five", "six", "seven", "eight"), range(1, 9)))
NUMERAL = r"(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?|" + "|".join((*ORDINALS, *NUMBER_WORDS)) + r")\b"
COURSE_QUERY = re.compile(r"\b(?:subjects?|syllabus|curriculum|course (?:codes?|credits?|outlines?)|electives?)\b", re.I)
COURSE_FIELDS = re.compile(r"\b(?:codes?|credits?|electives?|which course|what course|what subject|l\s*/\s*t\s*/\s*p\s*/\s*c|(?:lecture|tutorial|practical) hours)\b", re.I)
TOPIC_QUERY = re.compile(r"\b(?:teach\w*|covered|includes?|discuss|where)\b", re.I)
PATHWAYS = {"lateral entry": r"\blateral entry\b", "minor": r"\bminors?\b", "honors": r"\bhonou?rs?\b"}
POLICY_FRAME = re.compile(r"\b(?:clauses?|penalt\w*|fine|ID card|identity card|circulars?|dress code|two[- ]wheelers?|four[- ]wheelers?|(?:claim|lost) property)\b", re.I)
SECTION_INTENTS = {
    "outcomes": re.compile(r"\b(?:(?:learning|course) outcomes?|what will i learn)\b", re.I),
    "objectives": re.compile(r"\bobjectives?\b", re.I),
    "prerequisites": re.compile(r"\b(?:pre[ -]?requisites?|before taking|prior knowledge|background do i need)\b", re.I),
    "references": re.compile(r"\breferenc(?:es?|e books?)\b", re.I),
    "textbooks": re.compile(r"\b(?:text\s*books?|texts|books?)\b", re.I),
}
ATTENDANCE = re.compile(r"\b(?:attendance|attend(?:ing)?)\b", re.I)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def local_reranker():
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(RERANK_MODEL, device="cpu", local_files_only=True)
    except (OSError, ValueError, RuntimeError):
        return None


def section_family(c):
    return c.source, c.parent, c.category, c.branch, c.regulation, c.academic_year, c.semester, c.code, c.pathway, c.section


def section_key(heading):
    name = re.sub(r"[^a-z]", "", heading.casefold())
    if name.startswith("courseoutcome"):
        return {"outcomes"}
    if name.startswith("courseobjective"):
        return {"objectives"}
    if name.startswith("prerequisite"):
        return {"prerequisites"}
    return {key for prefix, key in (("textbook", "textbooks"), ("reference", "references")) if prefix in name}


def ordinal_number(value):
    value = value.lower()
    if value in ORDINALS or value in NUMBER_WORDS:
        return (ORDINALS | NUMBER_WORDS)[value]
    if value[0].isdigit():
        return int(value[0])
    return parse_roman_numeral(value.upper())


def units_in(question):
    matches = re.findall(r"\b(?:units?|modules?)\s*[-:#]?\s*(" + NUMERAL
                         + r"(?:\s*(?:,|&|and|or|to|through|[-–])\s*" + NUMERAL + r")*)", question, re.I)
    values = {ordinal_number(value) for value in re.findall(NUMERAL + r"(?=\s+(?:unit|module)\b)", question, re.I)}
    for item in matches:
        numbers = [ordinal_number(value) for value in re.findall(r"\b" + NUMERAL, item, re.I)]
        values.update(numbers)
        if len(numbers) == 2 and re.search(r"\b(?:to|through)\b|[-–]", item, re.I):
            values.update(range(min(numbers), max(numbers) + 1))
    return tuple(sorted(values))


def tokens(value):
    words = re.findall(r"[a-z0-9]+", value.lower())
    return [word[:-1] if len(word) > 4 and word.endswith("s") else word
            for word in words if word not in STOP]


def semester_numbers(text):
    short = re.findall(r"(?<![\d-])([1-4])\s*[-–]\s*([12])(?!\d)", text)
    if short:
        return tuple(sorted({(int(y) - 1) * 2 + int(t) for y, t in short}))
    degree_term = re.search(r"\b(" + NUMERAL + r"|final\b)[\s-]+(?:b\.?\s*tech\s+)?year\s*[,/ -]*\s*("
                            + NUMERAL + r")\s+sem(?:ester)?\b", text, re.I)
    if degree_term:
        year = 4 if degree_term[1].casefold() == "final" else ordinal_number(degree_term[1])
        term = ordinal_number(degree_term[2])
        return (2 * (year - 1) + term,) if year <= 4 and term <= 2 else ()
    full = re.findall(r"\b(?:sem(?:ester)?\s*[-#]?\s*(" + NUMERAL + r")|(" + NUMERAL + r")\s+sem(?:ester)?)\b", text, re.I)
    return tuple(sorted({ordinal_number(a or b) for a, b in full}))


def placement_years(text):
    # A repeated full year after stray punctuation can still identify a
    # consecutive academic-year interval when the query labels the field.
    text = re.sub(r"(\bacademic\s+year\s+(20\d{2}))\s*[?\uFFFD]\s*(20\d{2})\b",
                  lambda m: f"{m[1]}-{m[3]}" if int(m[3]) == int(m[2]) + 1 else m[0], text, flags=re.I)
    return tuple(dict.fromkeys(f"{a}-{b}" for a, b in YEARS.findall(text)))


@dataclass(frozen=True)
class Plan:
    text: str
    category: str | None
    codes: tuple[str, ...]
    semesters: tuple[int, ...]
    years: tuple[str, ...]
    versions: tuple[str, ...]
    branches: tuple[str, ...]
    companies: tuple[str, ...]
    units: tuple[int, ...]
    sections: tuple[str, ...]
    fields: bool
    mode: str
    unavailable: str = ""
    dependent: bool = False
    ambiguous_course: bool = False
    pathway: str = "regular"
    programme_lookup: bool = False


def normalize_query(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = re.sub(r"\bGR\s*(\d{2})\s*([A-Z])\s*(\d{4})\b", r"GR\1\2\3", text, flags=re.I)
    text = re.sub(r"\bGRIET\s+Regulations?\s+20(\d{2})\b", r"GR\1", text, flags=re.I)
    text = re.sub(r"\b(?:COs|CO)(?=\s+(?:for|of|in)\b)", "course outcomes", text)
    text = re.sub(r"\b(?:marked again|rechecked|regraded)\b", "re-evaluation", text, flags=re.I)
    return text


class CampusRetrieval:
    def __init__(self, index, *, candidates=18):
        self.index = index
        self.dense_scores = getattr(index, "dense_scores", self._dense_scores)
        self.candidates = candidates
        self.courses = tuple(c for c in index.chunks if c.kind == "course")
        self.programme_courses = tuple({(c.branch, c.regulation, c.semester, c.code, c.subject): c
                                        for c in index.chunks if c.kind == "programme_course"}.values())
        self.curricula = tuple(c for c in index.chunks if c.kind == "curriculum")
        self.legacy_codes = {c.code for c in self.courses}
        self.programme_codes = {c.code for c in self.programme_courses}
        aliases = dict(SUBJECT_ALIASES)
        for course in self.courses:
            title = course.subject.casefold()
            initials = "".join(word[0] for word in title.split() if word not in {"and", "for", "of", "the"})
            if 2 <= len(initials) <= 6:
                aliases.setdefault(initials, title)
        aliases.update({"dbms": "database management systems", "dsa": "data structures"})
        aliases["daa"] = "design and analysis of algorithms"
        self.aliases = tuple((alias, c.code) for c in self.courses for alias, title in aliases.items()
                             if c.subject.casefold() == title.casefold() and alias != c.subject.casefold())
        self.terms = tuple(Counter(tokens(chunk.search_text)) for chunk in index.chunks)
        self.vocabulary = tuple(sorted({word for terms in self.terms for word in terms if len(word) >= 5}))
        self.postings = defaultdict(set)
        self.families = defaultdict(list)
        for i, chunk in enumerate(index.chunks):
            for field in ("category", "branch", "regulation", "academic_year"):
                self.postings[field, getattr(chunk, field)].add(i)
            self.families[section_family(chunk)].append(i)
        self.rrf_k = int(os.getenv("SCA_RETRIEVAL_RRF_K", "40"))
        self.rerank_limit = int(os.getenv("SCA_RETRIEVAL_RERANK_LIMIT", "12"))
        if not 5 <= self.rrf_k <= 120 or not 3 <= self.rerank_limit <= 30:
            raise ValueError("Invalid campus fusion or reranking limits")
        self.mode = "rerank" if os.getenv("SCA_RETRIEVAL_RERANK", "0") == "1" else "full"

    def scoped_ids(self, plan, *, official_only=False):
        domain = None
        for field, values in (("category", (plan.category,) if plan.category else ()), ("branch", plan.branches),
                              ("regulation", plan.versions), ("academic_year", plan.years)):
            if values:
                matching = set().union(*(self.postings.get((field, v), ()) for v in values))
                domain = matching if domain is None else (domain & matching)
        chunks = self.index.chunks
        return [i for i in (range(len(chunks)) if domain is None else sorted(domain))
                if self.plan_matches(plan, chunks[i])
                and (not official_only or chunks[i].kind in {"official_reference", "programme_policy"})]

    @staticmethod
    def missing_requirements(plan, chunks):
        requirements = {"course": set(plan.codes) - {c.code for c in chunks},
                        "unit": set(plan.units) - {c.unit for c in chunks},
                        "field": set(plan.sections) - {field for c in chunks for field in section_key(c.section)}}
        if plan.category == "Syllabus" and not plan.codes and plan.branches:
            requirements["term"] = set(plan.semesters) - {c.semester for c in chunks if c.kind == "curriculum"}
        if plan.category == "Placements":
            requirements["year"] = set(plan.years) - {c.academic_year for c in chunks}
            requirements["company"] = set(plan.companies) - {name for c in chunks for name in c.companies}
        return {field: sorted(values) for field, values in requirements.items() if values}

    def adaptive(self, plan, *, mode=None, diagnostics=None):
        first = {} if diagnostics is not None else None
        result = self.retrieve(plan, mode=mode, diagnostics=first)
        missing = self.missing_requirements(plan, result)
        second = None
        if missing and result and (first is None or first["mandatory_scope"] > len(result)):
            second = {} if diagnostics is not None else None
            more = self.retrieve(plan, mode=mode, corrective=True, diagnostics=second)
            present = {c.id for c in result}
            result.extend(c for c in more if c.id not in present)
        if diagnostics is not None:
            diagnostics.update(attempts=[a for a in (first, second) if a is not None],
                               missing=self.missing_requirements(plan, result),
                               selected=[c.id for c in result])
        return result

    def understand(self, question, category=None, previous=()) -> Plan:
        plan = self._understand(question, category)
        if previous and plan.dependent:
            anchor = None
            for item in previous:
                candidate = self._understand(item, None, anchor)
                if candidate.category and not candidate.unavailable:
                    anchor = candidate
            if anchor and (not category or category == anchor.category):
                plan = self._understand(question, category, anchor)
        return plan

    def _understand(self, question, category, anchor=None) -> Plan:
        text = normalize_query(question)
        semesters = semester_numbers(text)
        years = placement_years(text)
        versions = tuple(dict.fromkeys(re.sub(r"[ -]", "", v.upper()) for v in VERSION.findall(text)))
        branches = branch_names(text)
        codes = self.identify_courses(text, branches, versions)
        companies = company_mentions(text)
        units = units_in(text)
        sections = tuple(key for key, pattern in SECTION_INTENTS.items() if pattern.search(
            SECTION_INTENTS["references"].sub("", text) if key == "textbooks" else text))
        fields = bool(COURSE_FIELDS.search(text))
        placement = bool(PLACEMENT.search(text) or companies)
        policy = bool(POLICY.search(text) or POLICY_FRAME.search(text))
        explicit = category if category in CATEGORIES else None
        ordinal = re.search(r"\b(" + "|".join(ORDINALS) + r")\s+(?:subject|course|one)\b", text, re.I)
        continuation = bool(re.match(r"^(?:what about|and\b|how about)", text, re.I))
        relative_term = re.search(r"\b(next|previous|prior)\s+sem(?:ester)?\b", text, re.I)
        relative_year = re.search(r"\b(next|previous|prior)\s+(?:academic\s+)?year\b", text, re.I)
        dependent = not codes and (
            continuation or ordinal or FOLLOWUP.search(text) or not (semesters or placement or policy) and (units or sections or fields)
            or relative_term or relative_year
        )
        if anchor and dependent and not ((placement and anchor.category != "Placements")
                                         or (semesters or branches or versions) and anchor.category == "Placements"):
            if not (semesters or ordinal or relative_term or branches):
                codes = anchor.codes
            if ordinal and len(anchor.semesters) == 1:
                offset = ORDINALS[ordinal[1].lower()] - 1
                if anchor.branches:
                    tables = [c for c in self.curricula if c.branch in anchor.branches and c.semester == anchor.semesters[0]
                              and (not anchor.versions or c.regulation in anchor.versions)]
                    if len(tables) == 1 and tables[0].complete and offset < len(tables[0].curriculum) and tables[0].curriculum[offset]["code"]:
                        codes = (tables[0].curriculum[offset]["code"],)
                else:
                    sequence = [c for c in self.courses if c.semester == anchor.semesters[0]]
                    if offset < len(sequence):
                        codes = (sequence[offset].code,)
            semesters = semesters or anchor.semesters
            years = years or anchor.years
            if relative_term and len(semesters) == 1:
                semesters = (semesters[0] + (1 if relative_term[1].lower() == "next" else -1),)
            if relative_year and len(years) == 1 and re.fullmatch(r"20\d{2}-\d{2}", years[0]):
                shift = 1 if relative_year[1].lower() == "next" else -1
                first = int(years[0][:4]) + shift
                years = (f"{first}-{(first + 1) % 100:02d}",)
            versions = versions or anchor.versions
            branches = branches or anchor.branches
            companies = companies or anchor.companies
            explicit = explicit or anchor.category
            if branches and not codes and not semesters:
                codes = self.identify_courses(text, branches, versions)
            if continuation and not (units or sections or fields):
                if not (relative_term or relative_year or branch_names(question)):
                    text += " " + YEARS.sub("", anchor.text)
                if explicit == "Syllabus":
                    units, sections, fields = anchor.units, anchor.sections, anchor.fields

        category = explicit or (
            "Placements" if placement else "Syllabus" if (
                codes or units or sections or (semesters or COURSE_QUERY.search(text)) and not policy
            ) else "Regulations" if policy or versions else None
        )
        mode = "search"
        if category == "Syllabus":
            if units or sections:
                mode = "sections"
            elif fields or not codes and semesters:
                mode = "courses"
            elif codes:
                mode = "search" if TOPIC_QUERY.search(text) else "outline"
        unavailable = ""
        if INJECTION.search(question):
            unavailable = "injection"
        elif OUT_OF_SCOPE.search(question):
            unavailable = "outside_scope"
        elif category == "Syllabus" and re.search(r"\b(?:labs?|laborator\w*)\b", question, re.I) and not (codes or branches and semesters):
            unavailable = "labs"
        elif category == "Placements" and re.search(r"\b(?:backlogs?|cgpa|gpa|eligib\w*|cut[ -]?off|criteria|requirements?|minimum marks)\b", question, re.I):
            unavailable = "placement_eligibility"
        elif category == "Placements" and re.search(r"\b(?:latest|current|this year|upcoming)\b", question, re.I):
            unavailable = "placement_current"
        elif category == "Placements" and not years:
            periods = {c.academic_year for c in self.index.chunks if c.academic_year and c.category == "Placements"}
            single = re.search(r"\b(?:19|20)\d{2}\b", question)
            if single:
                options = ([single[0]] if single[0] in periods and re.search(r"\bbatch\b", question, re.I) else
                           sorted(period for period in periods if single[0] in (period[:4], period[:2] + period[-2:])))
                if len(options) > 1:
                    unavailable = "placement_year_ambiguous"
                years = tuple(options or [single[0]])
        ambiguous_course = bool(anchor and len(codes) > 1 and not ordinal and re.search(r"\b(?:it|its|that one)\b", question, re.I))
        pathway = next((name for name, pattern in PATHWAYS.items() if re.search(pattern, question, re.I)), "regular")
        programme_lookup = bool(codes and set(codes) <= self.programme_codes and not set(codes) & self.legacy_codes)
        return Plan(text, category, tuple(sorted(codes)), semesters, years, versions, branches, companies,
                    units, sections, fields, mode, unavailable, bool(dependent), ambiguous_course, pathway, programme_lookup)

    def identify_courses(self, question, branches=(), versions=()):
        codes = {code.upper() for code in CODES.findall(question)}
        if codes:
            return tuple(sorted(codes))
        for _, start, end in sorted(branch_mentions(question), key=lambda match: match[1], reverse=True):
            question = question[:start] + " " + question[end:]
        courses = self.courses
        if branches or versions:
            scoped = [c for c in self.programme_courses if (not branches or c.branch in branches)
                      and (not versions or c.regulation in versions)]
            courses += tuple({(c.subject, c.code): c for c in scoped}.values())
        literal = [(c, re.search(r"(?<!\w)" + re.escape(c.subject) + r"(?!\w)", question, re.I)) for c in courses]
        spans = [match.span() for _, match in literal if match]
        codes.update(c.code for c, match in literal if match and not any(
            a <= match.start() and match.end() <= b and (a, b) != match.span() for a, b in spans))
        for alias, course_code in self.aliases:
            for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", question, re.I):
                if len(alias) < 3 and alias not in {"ml"} and match[0] != alias.upper():
                    continue
                if not any(a <= match.start() and match.end() <= b for a, b in spans):
                    codes.add(course_code)
        if codes:
            return tuple(sorted(codes))
        words = re.findall(r"\b[a-z]+\b", question.casefold())
        for course in courses:
            size = len(course.subject.split())
            if size < 2:
                continue
            phrases = [" ".join(words[i:i + size]) for i in range(len(words) - size + 1)]
            if get_close_matches(course.subject.casefold(), phrases, n=1, cutoff=.88):
                codes.add(course.code)
        return tuple(sorted(codes))

    @staticmethod
    def plan_matches(plan: Plan, chunk: Chunk):
        if plan.category and chunk.category != plan.category:
            return False
        if chunk.kind == "official_reference":
            return CampusRetrieval.official_matches(plan, chunk)
        if chunk.kind == "programme_policy":
            return (plan.category == "Regulations" and bool(plan.versions or plan.branches or plan.years)
                    and (not plan.versions or chunk.regulation in plan.versions)
                    and (not plan.branches or chunk.branch in plan.branches)
                    and (not plan.years or chunk.academic_year in plan.years)
                    and chunk.pathway.rstrip("s").replace("honour", "honor") == plan.pathway.rstrip("s"))
        if chunk.kind.startswith("programme_") or chunk.kind == "curriculum":
            if plan.category != "Syllabus" or not (plan.branches or plan.versions or plan.years or plan.programme_lookup):
                return False
            if chunk.kind == "curriculum":
                return (not plan.codes and bool(plan.semesters) and chunk.semester in plan.semesters
                        and (not plan.branches or chunk.branch in plan.branches)
                        and (not plan.versions or chunk.regulation in plan.versions)
                        and (not plan.years or chunk.academic_year in plan.years))
            if chunk.kind == "programme_page" or (plan.mode == "courses" and plan.semesters and not plan.codes):
                return False
        if plan.category == "Placements" and chunk.kind not in {"placements", "higher studies"}:
            return False
        if plan.versions and chunk.regulation not in plan.versions:
            return False
        if plan.branches and chunk.branch not in plan.branches:
            return False
        if plan.years and chunk.academic_year not in plan.years:
            return False
        if plan.semesters and chunk.category == "Syllabus" and chunk.semester not in plan.semesters:
            return False
        if plan.codes and chunk.code not in plan.codes:
            return False
        if plan.mode == "sections":
            key = section_key(chunk.section)
            if not (chunk.unit and chunk.unit in plan.units or key & set(plan.sections)
                    or chunk.kind in {"course", "programme_course"} and plan.fields):
                return False
        if plan.mode == "courses" and chunk.kind not in {"course", "programme_course"}:
            return False
        if plan.mode == "courses" and re.search(r"\belectives?\b", plan.text, re.I) and not chunk.elective:
            return False
        if plan.companies and chunk.category == "Placements" and not set(plan.companies).intersection(chunk.companies):
            return False
        return True

    @staticmethod
    def official_matches(plan, chunk):
        if plan.branches and chunk.branch not in plan.branches:
            return False
        if plan.versions:
            if chunk.regulation not in plan.versions:
                return False
        elif not plan.years or chunk.regulation:
            return False
        if plan.years and chunk.academic_year not in plan.years:
            return False
        if plan.semesters and chunk.semester not in plan.semesters:
            return False
        if plan.codes and not any(mention(code, chunk.text) for code in plan.codes):
            return False
        if chunk.category == "Placements":
            return bool(re.search(r"\b(?:highest|top|maximum)\s+(?:reported\s+)?(?:placement\s+)?(?:package|salary|pay)\b", plan.text, re.I))
        return chunk.category in {"Syllabus", "Regulations"}

    def _dense_scores(self, ids, query):
        return self.index.vectors[ids] @ self.index.embed(query)

    def retrieve(self, plan: Plan, *, corrective=False, official_only=False, mode=None, diagnostics=None):
        started = perf_counter()
        mode = mode or self.mode
        chunks = self.index.chunks
        ids = self.scoped_ids(plan, official_only=official_only) if not plan.unavailable else []
        if diagnostics is not None:
            diagnostics.update(normalized=plan.text, corrective=corrective, mandatory_scope=len(ids),
                               latency_ms=round((perf_counter() - started) * 1000, 3))
        if plan.unavailable:
            return []
        if not ids:
            return []
        if len(ids) == 1 and mode in {"exact", "hierarchy", "rerank", "full"}:
            single = chunks[ids[0]]
            if (single.kind == "curriculum" or single.code in plan.codes and
                    (plan.fields or plan.units or plan.sections)):
                if diagnostics is not None:
                    diagnostics.update(query=plan.text, dense=[], bm25=[], exact=[(single.id, 1)],
                                       fusion=[], reranked=[], neighbours=[], selected=[single.id])
                return [single]
        query = plan.text
        terms = set(tokens(query))
        if corrective:
            terms.update(match[0] for word in tuple(terms) if word not in self.vocabulary and len(word) >= 5
                         and (match := get_close_matches(word, self.vocabulary, n=1, cutoff=.83)))
            query = " ".join(sorted(terms))
        dense = self.dense_scores(ids, query) if mode != "bm25" else ()
        avgdl = sum(self.terms[i].total() for i in ids) / len(ids)
        idf = {term: math.log(1 + (len(ids) - df + .5) / (df + .5))
               for term in terms if (df := sum(term in self.terms[i] for i in ids))}
        scores = {}
        for i in ids:
            doc = self.terms[i]
            norm = 1.2 * (.25 + .75 * doc.total() / (avgdl or 1))
            scores[i] = sum(weight * 2.2 * doc[term] / (doc[term] + norm) for term, weight in idf.items())
        count = self.candidates * (2 if corrective else 1)
        dense_rank = sorted(zip(ids, dense), key=lambda row: (-row[1], row[0]))[:count]
        lexical_rank = sorted(((i, s) for i, s in scores.items() if s > 0), key=lambda row: (-row[1], row[0]))[:count]
        exact = {}
        if mode in {"exact", "hierarchy", "rerank", "full"}:
            for i in ids:
                c = chunks[i]
                strength = 3 if (c.kind == "curriculum" or c.code in plan.codes and (
                    c.kind in {"course", "programme_course"} and plan.fields or
                    c.unit in plan.units or section_key(c.section).intersection(plan.sections))) else 0
                if c.category == "Placements":
                    higher = bool(re.search(r"\bhigher (?:studies|education)\b", plan.text, re.I))
                    strength = 3 if (plan.years or plan.companies) and (c.kind == "higher studies") == higher else 0
                if c.kind == "programme_policy":
                    heading = c.section.casefold()
                    if (ATTENDANCE.search(plan.text) and "attendance requirements" in heading
                            or re.search(r"\bre[ -]?evaluation\b", plan.text, re.I) and "re-evaluation" in heading
                            or re.search(r"\b(?:promotion|advance from)\b", plan.text, re.I) and "promotion rules" in heading):
                        strength = 3
                if strength:
                    exact[i] = strength
        exact_rank = sorted(exact.items(), key=lambda row: (-row[1], -scores[row[0]], row[0]))[:count]
        rankings = (dense_rank, lexical_rank, exact_rank)
        fused = Counter()
        for ranking in rankings:
            for rank, (i, _) in enumerate(ranking, 1):
                fused[i] += 1 / (self.rrf_k + rank)
        ranked = sorted(fused, key=lambda i: (
            -bool(i in exact), -(fused[i] + .004 * min(3, len(set(tokens(chunks[i].section)) & terms))
                                  + .003 * min(4, len(set(tokens(chunks[i].text)) & terms))), i))
        if mode in {"dense", "bm25"}:
            ranked = [i for i, _ in (dense_rank if mode == "dense" else lexical_rank)]
        reranked = []
        protected = [i for i in ranked if i in exact]
        unstructured = [i for i in ranked if i not in exact]
        if mode == "rerank" and len(unstructured) >= 4 and len(protected) < self.rerank_limit and (model := local_reranker()) is not None:
            pool = unstructured[:self.rerank_limit - len(protected)]
            try:
                logits = model.predict([(query, chunks[i].search_text) for i in pool], batch_size=8, show_progress_bar=False)
            except (RuntimeError, ValueError, OSError):
                logits = ()
            if len(logits) == len(pool):
                reranked = sorted(zip(pool, logits), key=lambda row: -row[1])
                ranked = protected + [i for i, _ in reranked] + unstructured[len(pool):]
        # Expand only the leading matched section. Physical adjacency and the
        # original metadata filters hold even when a section spans two pages.
        parents = []
        if ranked and mode in {"hierarchy", "full", "rerank"} and (
                plan.sections or plan.units or corrective or chunks[ranked[0]].kind == "programme_policy"):
            anchor = chunks[ranked[0]]
            allowed = set(ids)
            parents = [i for i in self.families[section_family(anchor)]
                       if i in allowed and i != ranked[0] and abs(chunks[i].page - anchor.page) <= 1][:2]
            ranked = ranked[:1] + parents + [i for i in ranked[1:] if i not in parents]
        seen = set()
        results = []
        for i in ranked:
            chunk = chunks[i]
            key = (chunk.source, chunk.category, chunk.subject, chunk.section, " ".join(chunk.text.split()))
            if key not in seen:
                seen.add(key)
                results.append(chunk)
        if diagnostics is not None:
            diagnostics.update(query=query, dense=[(chunks[i].id, float(s)) for i, s in dense_rank],
                               bm25=[(chunks[i].id, s) for i, s in lexical_rank],
                               exact=[(chunks[i].id, s) for i, s in exact_rank],
                               fusion=[(chunks[i].id, fused[i]) for i in ranked[:count]],
                               reranked=[(chunks[i].id, float(s)) for i, s in reranked],
                               neighbours=[chunks[i].id for i in parents], selected=[c.id for c in results],
                               latency_ms=round((perf_counter() - started) * 1000, 3))
        return results
