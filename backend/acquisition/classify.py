"""Category and metadata hints from official labels and validated content."""
from __future__ import annotations

import re

ACTIVE = {"placements", "syllabus", "regulations"}
LABELS = {"placements": "Placements", "syllabus": "Syllabus", "regulations": "Regulations"}

CATEGORY = [
    ("scholarships", r"scholarship|financial aid"),
    ("academic-calendars", r"academic.calendar|almanac"),
    ("circulars", r"circular|notifications|notices"),
    ("admissions", r"admissions?|admission.procedure|last.rank|fee.structure"),
    ("training", r"finishing.school|skill.(?:series|development)|training.program"),
    ("placements", r"placements?|recruit(?:ment|ers)|higher.studies"),
    ("syllabus", r"\bsyllab|\bcurricul|course.structure"),
    ("regulations", r"regulat|code.of.conduct|student.conduct"),
]


def proposed(title, url):
    value = (title + " " + url).lower()
    return next((kind for kind, pattern in CATEGORY if re.search(pattern, value)), None)


BRANCHES = (
    ("AI/ML", r"\b(?:CSE\s*\(AI\s*(?:&|AND)\s*ML\)|CSE.AIML|cse-ai-and-ml)\b|\bAI\s*(?:&|AND)\s*ML\b"),
    ("CSBS", r"computer science (?:and|&) business system|\bcsbs\b"),
    ("CSE-DS", r"\bCSE\s*\(Data Science\)|cse-data-science"),
    ("CSE", r"computer science and engineering|\bcse\b"),
    ("ECE", r"electronics and communication engineering|\bece\b"),
    ("EEE", r"electrical and electronics engineering|\beee\b"),
    ("CE", r"civil engineering|civil-engineering"),
    ("ME", r"mechanical engineering|mechanical-engineering"),
    ("IT", r"information technology|information-technology"),
)


def classify(content, title, url, hint):
    lead = " ".join(content.split())
    kinds = []
    if re.search(r"\bacademic regulations\b|\bregulations by academic year\b|\bcode of conduct (?:for )?students\b", lead[:12000], re.I):
        kinds.append("regulations")
    if re.search(r"\bdetailed syllabus\b|\b(?:course|subject) code\b|\bsyllabus\b.*\bunits?\b", lead, re.I):
        kinds.append("syllabus")
    if re.search(r"\b(?:placements?|placed|recruiters?|recruited)\b", lead[:12000], re.I):
        kinds.append("placements")
    if hint not in ACTIVE and hint:
        pattern = dict(CATEGORY).get(hint)
        if pattern and re.search(pattern, lead[:12000], re.I):
            kinds.insert(0, hint)
    category = hint if hint in kinds else next(iter(kinds), None)
    if category is None:
        raise ValueError("No relevant content evidence for the proposed category")
    # Prefer a cover heading over an incidental version in a policy cross-reference.
    version = re.search(r"\b(?:under|regulations?\s*[-:])\s*(GR\s*\d{2})\b", lead[:4500], re.I)
    # A branch enumerated in a general regulations table is not the document branch.
    branch = next((key for key, expr in BRANCHES if re.search(expr, title + " " + url, re.I) and
                   re.search(expr, lead, re.I)), None)
    year = re.search(r"\b(?:batches admitted from|academic year)\s*(20\d{2})\s*[-–]\s*(\d{2})\b", lead[:6000], re.I)
    return dict(category=category, categories=list(dict.fromkeys(kinds)), department=branch, branch=branch,
                academic_year=f"{year[1]}-{year[2]}" if year else None,
                regulation_version=re.sub(r"\s+", "", version[1]).upper() if version else None)
