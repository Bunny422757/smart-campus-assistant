"""Construct answers from source fields and verified source excerpts."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from collections import defaultdict
from decimal import Decimal

from backend.campus.ingest import COURSE, Chunk
from backend.campus.programmes import BRANCH_NAMES, DETAIL, branch_names
from backend.campus.placement import placement_answer
from backend.campus.policy import policy_answer
from backend.campus.retrieval import ATTENDANCE, CODES, COURSE_FIELDS, INJECTION, SECTION_INTENTS, VERSION, CampusRetrieval, normalize_query, section_family, section_key, semester_numbers, tokens, units_in

NOT_FOUND = "I couldn't find sufficient information about this in the currently available campus documents."
GREETING = "Hello! Ask me about the available GRIET syllabus, historical placements, or student conduct policy."
MISSING = {
    "placement_eligibility": "I couldn't find eligibility, backlog, or company-specific selection criteria in the available campus documents.",
    "placement_current": "I couldn't verify current recruitment information from the available campus documents.",
    "labs": "I couldn't verify a lab list from the available course outlines.",
}
PARTS = re.compile(r"[?;]\s+|\s+and\s+(?=(?:what|how|who|which|when|show|list|compare|explain|give|tell|does|did|is|are)\b)", re.I)
FILLER = set("campus college griet policy rule requirement minimum tell details information document report type people student course semester topic unit apply about".split())


@dataclass(frozen=True)
class Answer:
    text: str
    category: str | None
    sources: tuple[Chunk, ...] = ()
    status: str = "answered"


class Evidence:
    def __init__(self):
        self.sources: list[Chunk] = []

    def cite(self, chunk: Chunk, excerpt: str | None = None) -> str:
        if excerpt is not None and flat(excerpt) not in flat(chunk.text):
            raise ValueError("Selected excerpt is not present in cited evidence")
        if chunk not in self.sources:
            self.sources.append(chunk)
        return f"[{self.sources.index(chunk) + 1}]"


def flat(text):
    return " ".join(text.split())


def markdown_text(text):
    return re.sub(r"([\[\]<>])", r"\\\1", flat(text))


def quote(chunk, citations):
    if INJECTION.search(chunk.text):
        return ""
    return f"{markdown_text(chunk.text)} {citations.cite(chunk)}"


class CampusAssistant:
    def __init__(self, index, *, candidates=18, context_words=1400):
        self.index = index
        self.retrieval = CampusRetrieval(index, candidates=candidates)
        self.context_words = context_words

    def questions(self, question):
        parts = [re.sub(r"^also[,\s]+", "", part.strip(" ?.\n"), flags=re.I)
                 for part in PARTS.split(normalize_query(question)) if part.strip(" ?.\n")]
        result = []
        for part in parts:
            if (result and ATTENDANCE.search(result[-1]) and re.search(r"\bcondon\w*\b", part, re.I)
                    and not (branch_names(part) or VERSION.search(part))):
                result[-1] += " and " + part
                continue
            split = None
            for match in re.finditer(r"\s+(?:and|with|versus|vs\.?)\s+", part, re.I):
                a, b = part[:match.start()], part[match.end():]
                course_pair = units_in(a) and units_in(b) and self.retrieval.identify_courses(a) and self.retrieval.identify_courses(b)
                scoped_codes = CODES.search(a) and CODES.search(b) and branch_names(a) and branch_names(b)
                if scoped_codes and COURSE_FIELDS.search(a) and not COURSE_FIELDS.search(b):
                    b += " " + COURSE_FIELDS.search(a)[0]
                if scoped_codes and not any(pattern.search(b) for pattern in SECTION_INTENTS.values()):
                    b += "".join(" " + match[0] for pattern in SECTION_INTENTS.values() if (match := pattern.search(a)))
                programme_pair = branch_names(a) and branch_names(b) and semester_numbers(a) and semester_numbers(b)
                if programme_pair:
                    versions = VERSION.findall(a)
                    if len(versions) == 1 and not VERSION.search(b):
                        b = versions[0] + " " + b
                if course_pair or programme_pair or scoped_codes:
                    split = a, b
                    break
            result.extend(split or (part,))
        return result

    def plans(self, parts, category=None, history=()):
        prior = list(history)
        for part in parts:
            plan = self.retrieval.understand(part, category, prior)
            if prior and plan.branches and re.match(r"^compare\s+(?:that|it|this)\s+with\b", part, re.I):
                anchor = next((p for i in range(len(prior) - 1, -1, -1)
                               if (p := self.retrieval.understand(prior[i], category, prior[:i])).branches
                               and p.category == plan.category and not p.unavailable), None)
                if anchor and anchor.branches != plan.branches:
                    yield anchor
            yield plan
            prior.append(part)

    def answer(self, question, category=None, history=()):
        if re.fullmatch(r"\s*(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you)[!.\s]*", question, re.I):
            return Answer(GREETING, None, status="conversation")
        if INJECTION.search(question):
            return Answer(NOT_FOUND, None, status="abstained")
        questions = self.questions(question)
        if len(questions) > 4:
            return Answer("Please ask up to four questions at a time.", None, status="clarification")
        citations = Evidence()
        answers = []
        categories = set()
        supported = 0
        clarification = False
        partial = False
        for plan in self.plans(questions, category, history):
            if plan.category:
                categories.add(plan.category)
            if plan.unavailable == "placement_year_ambiguous":
                clarification = True
                output = f"Which academic year do you mean: {' or '.join(plan.years)}?"
            elif plan.unavailable:
                output = MISSING.get(plan.unavailable, NOT_FOUND)
            else:
                scoped = [self.index.chunks[i] for i in self.retrieval.scoped_ids(plan)]
                versions = sorted({c.regulation for c in scoped if c.regulation})
                prompt = ""
                if len(versions) > 1 and not plan.versions:
                    prompt = "Which regulation version should I use? The available versions are " + ", ".join(versions) + "."
                elif not plan.branches and any(c.kind in {"curriculum", "programme_policy", "programme_course", "programme_section"} for c in scoped):
                    branches = sorted({c.branch for c in scoped if c.branch})
                    if len(branches) > 1:
                        prompt = "Which programme should I use? The available handbooks cover " + ", ".join(branches) + "."
                elif plan.ambiguous_course or (plan.category == "Syllabus" and plan.mode == "sections" and not plan.codes and not plan.branches):
                    prompt = "Which course should I look up? You can provide its name or course code."
                clarification |= bool(prompt)
                before = len(citations.sources)
                output, incomplete = ("", False) if prompt else self._respond(plan, scoped, citations)
                partial |= incomplete
                if not plan.category and output:
                    categories.update(c.category for c in citations.sources[before:])
                supported += bool(output)
                output = output or prompt or self._scope_message(plan) or NOT_FOUND
            answers.append(output)
        status = ("partial" if partial or supported and supported < len(answers) else
                  "answered" if supported else "clarification" if clarification else "abstained")
        if len(answers) > 1:
            answers = [f"**Part {i}**\n\n{answer}" for i, answer in enumerate(answers, 1)]
        return Answer("\n\n".join(answers), next(iter(categories)) if len(categories) == 1 else None,
                      tuple(citations.sources), status)

    @staticmethod
    def _scope_message(plan):
        if plan.years and (plan.branches or plan.versions) and plan.category in {"Syllabus", "Regulations"}:
            return "I couldn't verify the requested information for that academic year and programme or regulation."
        if plan.versions and plan.branches:
            return "I couldn't verify the requested information for that programme and regulation."
        if plan.versions:
            return "I couldn't verify that regulation version in the available documents."
        if plan.branches and plan.category == "Syllabus":
            return "The available syllabus outlines have semester and course details, but I couldn't verify the requested branch. You can ask about the uploaded semester outlines without a branch filter."
        if plan.years and plan.category == "Placements":
            return "I couldn't verify that academic year or recruiter for the requested period in the available placement report."
        return ""

    def _respond(self, plan, scoped, citations):
        scoped = [chunk for chunk in scoped if not INJECTION.search(chunk.text)]
        tables = [chunk for chunk in scoped if chunk.kind == "curriculum"]
        if tables:
            return self._curriculum(plan, tables, citations)
        if any(chunk.kind in {"official_reference", "programme_policy"} for chunk in scoped):
            for corrective in (False, True):
                result, incomplete = self._official_excerpt(plan, citations, corrective=corrective)
                if result:
                    return result, incomplete
        scoped = [chunk for chunk in scoped if chunk.kind not in {"official_reference", "programme_policy"}]
        if plan.mode == "courses" and (plan.codes or plan.semesters):
            output = self._courses(plan, scoped, citations)
            if output and set(plan.codes) - {c.code for c in scoped}:
                return output + "\n\nI couldn't verify every requested course in this scope.", True
            return output, False
        if plan.mode in {"sections", "outline"} and plan.codes:
            return self._syllabus_sections(plan, scoped, citations)
        if plan.category == "Placements":
            return placement_answer(plan, scoped, citations)
        if plan.category in ("Regulations", None):
            policy = policy_answer(plan.text, scoped)
            if policy:
                return self._policy_sections(policy, citations, plan.text)
        if plan.category in ("Syllabus", "Regulations", None):
            for corrective in (False, True):
                docs = self.retrieval.retrieve(plan, corrective=corrective)
                if plan.category in ("Regulations", None):
                    policy = policy_answer(plan.text, docs, ranked=True)
                    if policy:
                        return self._policy_sections(policy, citations, plan.text)
                output = self._focused_excerpt(plan, docs, citations)
                if output:
                    return output, False
        return None, False

    def _curriculum(self, plan, tables, citations):
        output = []
        incomplete = False
        found = set()
        labs = re.search(r"\b(?:labs?|laborator\w*)\b", plan.text, re.I)
        electives = re.search(r"\belectives?\b", plan.text, re.I)
        for c in sorted(tables, key=lambda d: (d.branch, d.semester, d.regulation, d.academic_year)):
            identity = (c.branch, c.semester)
            if identity in found:
                incomplete = True
                continue
            found.add(identity)
            rows = [r for r in c.curriculum if (not labs or re.search(r"lab\b|laboratory", r["name"], re.I))
                    and (not electives or r["group"].upper() in {"PE", "OE", "ELECTIVE"})]
            if not rows:
                incomplete = True
                continue
            citation = citations.cite(c)
            heading = f"**{BRANCH_NAMES.get(c.branch, c.branch)} · {c.regulation} · {c.academic_year} cohort · semester {c.semester}** {citation}"
            body = ["| Course | Code | Credits |", "| --- | --- | ---: |"]
            body += [f"| {r['name'].replace('|', '/')} | {r['code'] or '—'} | {r['credits']} |" for r in rows]
            if c.complete and not (labs or electives):
                excluded = any(r.get("outside_subtotal") and r["credits"] for r in rows)
                description = "The handbook's semester subtotal is" if excluded else "The listed courses total"
                body.append(f"\n{description} **{c.curriculum_total} credits**. {citation}")
                if excluded:
                    body.append("The PDF lists additional mandatory rows after that subtotal.")
            elif c.complete and re.search(r"\b(?:total|how many credits|combined)\b", plan.text, re.I):
                total = sum(Decimal(str(r["credits"])) for r in rows)
                body.append(f"\nThe selected rows total **{total:g} credits**. {citation}")
            elif not c.complete:
                body.append(f"\nI could verify these rows. The PDF table could not be reconciled into a complete credit total. {citation}")
                incomplete = True
            output.append(heading + "\n\n" + "\n".join(body))
        missing = {(branch, term) for branch in plan.branches for term in plan.semesters} - found
        if output and missing:
            output.append("I couldn't verify course structures for " + ", ".join(
                f"{branch} semester {term}" for branch, term in sorted(missing)) + ".")
            incomplete = True
        unmatched = set(plan.versions) - {c.regulation for c in tables}
        if output and unmatched:
            output.append("I couldn't verify a course structure under " + ", ".join(sorted(unmatched)) + ".")
            incomplete = True
        return "\n\n".join(output), bool(output and incomplete)

    def _official_excerpt(self, plan, citations, *, corrective=False):
        evidence = [c for branch in plan.branches for c in self.retrieval.retrieve(
            replace(plan, branches=(branch,)), official_only=True, corrective=corrective)] if len(plan.branches) > 1 else self.retrieval.retrieve(
                plan, official_only=True, corrective=corrective)
        by_scope = {}
        query = set(tokens(plan.text)) - FILLER - {"under", "were", "according", "applicable"} - {
            item.lower() for item in (*plan.versions, *plan.branches)}
        regular = bool(re.search(r"\bregular\b", plan.text, re.I))
        completion = re.search(r"\bgraduat\w*\b|\bdegree\s+(?:requirements?|completion)\b", plan.text, re.I)
        for chunk in evidence:
            if INJECTION.search(chunk.text):
                continue
            scope = (chunk.regulation or chunk.academic_year, chunk.branch if len(plan.branches) > 1 else "")
            body = flat(chunk.text)
            if not chunk.page:
                if not (chunk.category == "Placements" or re.search(r"\b(?:regulations?|applied|applicable)\b", plan.text, re.I)):
                    continue
                selected, score = body, len(query & set(tokens(body)))
            else:
                if regular and re.search(r"\blateral entry\b|\bminors? programme\b|\bhonou?rs? programme\b", chunk.section, re.I):
                    continue
                sentences = re.split(r"(?<=[.;])\s+(?=[A-Z(\d])", body)
                relevant = [(sentence, len(query & set(tokens(sentence)))) for sentence in sentences if len(sentence) <= 750]
                relevant = [(sentence, hits) for sentence, hits in relevant
                            if hits >= max(2, .55 * len(query)) or plan.codes and
                            any(re.search(r"\b" + re.escape(code) + r"\b", sentence, re.I) for code in plan.codes)]
                if completion and chunk.kind == "programme_policy" and re.search(r"\bcredits?\b", plan.text, re.I):
                    targeted = re.findall(r"(?:register\w*|secur\w*|earn\w*)[^.;]{0,115}\b\d+\s+credits?\b[^.;]{0,120}", body, re.I)
                    relevant.extend((sentence, 4 + bool(re.search(r"CGPA", sentence, re.I))) for sentence in targeted)
                if (chunk.kind == "programme_policy" and ATTENDANCE.search(plan.text)
                        and "attendance requirements" in chunk.section.casefold()
                        and re.search(r"\b(?:minimum|percentage|threshold|how much|required|need)\b", plan.text, re.I)):
                    # Keep the primary threshold and its documented exception together.
                    threshold = re.search(r"\ba\)\s+(.{0,400}?\d+(?:\.\d+)?\s*%[^.]{0,180}\.)"
                                          r"(?:\s+b\)\s+([^%]{0,130}\d+%[^.]{0,240}(?:\.|$)))?", body, re.I)
                    if threshold:
                        relevant.append((threshold[0], len(query) + 5))
                if chunk.kind == "programme_policy":
                    if "re-evaluation" in chunk.section.casefold() and re.search(r"\bre[ -]?evaluation\b", plan.text, re.I):
                        relevant.append((body, len(query) + 4))
                    if re.search(r"\b(?:practical|lab)\b.+\bexam", plan.text, re.I) and re.search(r"\bhow long\b|\bduration\b", plan.text, re.I):
                        practical = re.search(r"(?:Semester.end examination)\s+The semester.end examination is\s*for a duration of \d+(?:\.\d+)? hours?\.", body, re.I)
                        if practical and re.search(r"\b(?:experiment|laboratory)\b", body[practical.end():practical.end() + 260], re.I):
                            relevant.append((practical[0], len(query) + 4))
                    if "promotion rules" in chunk.section.casefold():
                        term = r"(?:first|second|third|fourth) year (?:first|second) semester"
                        transition = re.search(term + r"\s+to\s+" + term, plan.text, re.I)
                        if transition and (clause := re.search(re.escape(transition[0]) + r"\s+.{1,380}?\.",
                                                               body, re.I)):
                            relevant.append((clause[0], len(query) + 4))
                if not relevant:
                    continue
                selected, score = max(relevant, key=lambda row: (row[1], -len(row[0])))
            if scope not in by_scope or score > by_scope[scope][0]:
                by_scope[scope] = score, chunk, selected
        output = []
        for _, chunk, selected in by_scope.values():
            label = " · ".join(filter(None, (chunk.regulation, chunk.branch,
                                              chunk.academic_year if chunk.kind == "programme_policy" else "",
                                              chunk.section if not chunk.page else "")))
            output.append((f"**{label}**\n\n" if label else "") + f"{markdown_text(selected)} {citations.cite(chunk, selected)}")
            if (selected.startswith("a)") and "attendance requirements" in chunk.section.casefold()
                    and re.search(r"\bb\)", selected) and not selected.endswith(".")):
                following = next((c for c in evidence if c.page == chunk.page + 1 and
                                  section_family(c) == section_family(chunk)), None)
                if following and (tail := re.match(r"[^.]{1,240}\.", flat(following.text))):
                    output[-1] += f" {markdown_text(tail[0])} {citations.cite(following, tail[0])}"
        missing = set(plan.versions or plan.years) - {key[0] for key in by_scope}
        if len(plan.branches) > 1:
            missing |= set(plan.branches) - {key[1] for key in by_scope}
        if output and missing:
            output.append("I couldn't verify the requested information for " + ", ".join(sorted(missing)) + ".")
        return "\n\n".join(output), bool(output and missing)

    @staticmethod
    def _policy_sections(docs, citations, question):
        output = []
        partial = False
        for c in docs:
            body = re.sub(r"^\d+\.\s*", "", c.text)
            literal = flat(body)
            proposed = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*%", question)
            threshold = re.search(r"\bfails to get (\d+(?:\.\d+)?)% of attendance\b", literal, re.I)
            if (threshold and len(proposed) == 1 and re.search(r"\battendance\b", question, re.I)
                    and re.search(r"\b(?:sit|appear|eligible|exams?|examinations?)\b", question, re.I)
                    and Decimal(proposed[0]) <= 100):
                value = proposed[0]
                relation = ("is below" if Decimal(value) < Decimal(threshold[1]) else "meets")
                output.append(f"**{value}% {relation} the {threshold[1]}% attendance threshold.** {citations.cite(c, threshold[0])}")
            output.append(f"{markdown_text(body)} {citations.cite(c, body)}")
            facility = re.search(r"\b(?:in|inside|at)\s+(?:the\s+)?(library|cafeteria|canteen|hostel|auditorium)\b", question, re.I)
            if facility and re.search(r"\b(?:allowed|can|permitted|prohibited)\b", question, re.I) and not re.search(
                    r"\b" + re.escape(facility[1]) + r"\b", literal, re.I):
                partial = True
        if partial:
            output.append(f"I couldn't verify whether this rule applies in the {facility[1]} from the available policy.")
        return "\n\n".join(output), partial

    def _syllabus_sections(self, plan, docs, citations):
        if not docs:
            return None, False
        output = []
        omitted = []
        budget = self.context_words
        groups = defaultdict(list)
        for c in docs:
            groups[c.code].append(c)
        for code in plan.codes:
            course = groups.get(code, [])
            fields = [c for c in course if c.kind in {"course", "programme_course"}]
            sections = defaultdict(list)
            for c in course:
                if c.kind not in {"course", "programme_course"} and (plan.mode != "outline" or c.unit):
                    sections[c.section].append(c)
            if fields:
                details = self._courses(plan, fields, citations)
                if details:
                    output.append(details)
            elif plan.fields:
                omitted.append(f"course details for {code}")
            if plan.units:
                present = {c.unit for c in course}
                omitted.extend(f"Unit {unit} for {code}" for unit in plan.units if unit not in present)
            if plan.sections:
                available = {key for name in sections for key in section_key(name)}
                omitted.extend(f"{key} for {code}" for key in plan.sections if key not in available)
            for heading, parts in sections.items():
                words = sum(len(c.text.split()) for c in parts)
                if words > budget:
                    omitted.append(f"{heading} for {code}")
                    continue
                budget -= words
                name = parts[0].subject.title()
                excerpts = []
                for c in parts:
                    literal = re.sub(r"^UNIT\s*[IVX]+\s*", "", c.text, flags=re.I) if c.unit else c.text
                    excerpts.append(f"{markdown_text(literal)} {citations.cite(c, literal)}")
                output.append(f"**{name} · {heading}**\n\n" + "\n\n".join(excerpts))
        if output and omitted:
            output.append("I couldn't include " + ", ".join(omitted) + " from the available outline in this response.")
        return "\n\n".join(output) or None, bool(output and omitted)

    @staticmethod
    def _courses(plan, docs, citations):
        def header(c):
            return DETAIL.search(flat(c.text)) if c.kind == "programme_course" else next(
                filter(None, map(COURSE.match, c.text.splitlines())), None)

        docs = [c for c in docs if (m := header(c)) and m[1].upper() == c.code and Decimal(m[5]) == Decimal(str(c.credits))]
        if not docs:
            return None
        if len(docs) == 1 and plan.codes:
            c = docs[0]
            details = f"**{c.subject.title()}** is **{c.code}** and carries **{c.credits} credits** in semester {c.semester}."
            if re.search(r"\b(?:l\s*/\s*t\s*/\s*p\s*/\s*c|lecture hours|tutorial hours|practical hours)\b", plan.text, re.I):
                details += f" Its **L/T/P/C** values are **{' / '.join(header(c).groups()[1:])}**."
            if c.branch:
                details += f" The cited handbook is for **{c.regulation} {c.branch}**."
            if c.elective:
                details += f" It is listed as **{c.elective.title()}**."
            return f"{details} {citations.cite(c)}"
        rows = ["| Course | Code | Credits | Semester | Source |", "| --- | --- | ---: | ---: | --- |"]
        for c in docs:
            label = f" ({c.elective.lower()})" if c.elective else ""
            rows.append(f"| {c.subject.title()}{label} | {c.code} | {c.credits} | {c.semester} | {citations.cite(c)} |")
        intro = "These are the courses shown in the available syllabus outlines."
        if any(c.elective for c in docs):
            intro += " Electives are listed individually."
        asks_total = re.search(r"\b(?:total|combined|how many credits)\b", plan.text, re.I)
        if asks_total and not any(c.elective for c in docs):
            total = sum(c.credits for c in docs)
            intro += f" The listed courses total **{total} credits**."
        if asks_total and any(c.elective for c in docs):
            intro += " The outlines do not establish which electives count toward a semester credit total."
        return intro + "\n\n" + "\n".join(rows)

    @staticmethod
    def _focused_excerpt(plan, docs, citations):
        if plan.category == "Regulations" or plan.mode != "search":
            return None
        query = set(tokens(plan.text)) - FILLER - {"appear", "listed", "covered", "covers", "cover", "teach", "taught", "include", "learn", "syllabu", "syllabus"}
        for c in docs[:8]:
            if not c.unit or INJECTION.search(c.text):
                continue
            specific = query - set(tokens(c.subject)) - {c.code.lower()}
            matched = specific & set(tokens(c.text))
            if len(matched) >= 2 and len(matched) >= .6 * len(specific):
                return f"**{c.subject.title()} · {c.section}**\n\n{quote(c, citations)}"
        return None
