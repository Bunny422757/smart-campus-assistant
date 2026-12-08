"""Select policy evidence using clause structure and concept vocabulary."""
from __future__ import annotations

import re

from backend.campus.retrieval import INJECTION, tokens


# Vocabulary connects conversational language to the terms used in policy text.
# It does not contain answers or document locations.
CONCEPTS = {
    "identity card": (r"\b(?:student id|id card|identity card|identity \(id\))\b", r"\bidentity \(id\) card\b"),
    "phone": (r"\b(?:mobile phones?|phones?|cellphones?)\b", r"\bmobile phones?\b"),
    "attendance": (r"\battendance\b", r"\battendance\b"),
    "punctuality": (r"\b(?:leave class|arrive|punctual|period ends?|class timings?)\b", r"\b(?:entire class period|arrive to class)\b"),
    "notices": (r"\b(?:notices?|circulars?)\b", r"\b(?:notices?/circulars?|notice board)\b"),
    "corridor": (r"\b(?:corridors?|wandering)\b", r"\bcorridors?\b"),
    "property misuse": (r"\b(?:misuse|unauthori[sz]ed use)\b", r"\b(?:misuse|unauthori[sz]ed use)\b"),
    "dress": (r"\b(?:dress|t[- ]?shirts?|jeans|clothing)\b", r"\b(?:dress|t[- ]?shirts?|jeans)\b"),
    "ragging": (r"\bragging\b", r"\bragging\b"),
    "parking": (r"\b(?:park(?:ing|ed)?|parking spot)\b", r"\bparked\b"),
    "vehicle safety": (r"\b(?:two[- ]wheelers?|four[- ]wheelers?|helmet|seat[ -]?belts?)\b", r"\b(?:helmet|seat belt)\b"),
    "vehicle theft": (r"\b(?:vehicle|car|bike)\b.*\b(?:stolen|theft|damage|liable)\b|\b(?:stolen|liable)\b.*\bvehicle\b", r"\btheft\b.*\bvehicles\b"),
    "vehicle speed": (r"\b(?:speed|overspeeding|speeding)\b", r"\bmoderate speed\b"),
    "refreshments": (r"\b(?:food|snacks?|beverages?|drinks?)\b", r"\bfood and beverages\b"),
    "substances": (r"\b(?:drugs|alcohol|smoking)\b", r"\b(?:alcohol|drugs)\b"),
    "meeting": (r"\b(?:invite|speaker|meetings?|association|society)\b", r"\b(?:address a meeting|prior permission)\b"),
    "lost property": (r"\b(?:lost property|claim.*lost|lost item)\b", r"\blost property\b"),
    "disciplinary authority": (r"\b(?:final say|ultimate|disciplinary authority|who.*disciplin\w*)\b", r"\bultimate disciplinary authority\b"),
}
MISSING_FIELDS = re.compile(r"\b(?:grading|promotion|condonation|detention|backlogs?|gpa|cgpa|appeal|exceptions?|credit requirements?|pass criteria|fine|penalty amount)\b", re.I)
CONSEQUENCE = re.compile(r"\b(?:penalt\w*|consequences?|what happens)\b", re.I)
CLAUSE = re.compile(r"\bclauses?\s+([1-9]\d?(?:(?:\s*[,/&]\s*|\s+and\s+)\d{1,2})*)\b", re.I)


def policy_answer(question, docs, *, ranked=False):
    clauses = [c for c in docs if c.kind == "clause" and not INJECTION.search(c.text)]
    if MISSING_FIELDS.search(question):
        return []
    numbers = CLAUSE.search(question)
    if numbers:
        wanted = {int(n) for n in re.findall(r"\d+", numbers[1])}
        return [c for c in clauses if int(c.section.split()[-1]) in wanted]

    requested = [evidence for query, evidence in CONCEPTS.values() if re.search(query, question, re.I)]
    if re.search(r"\balcohol\b", question, re.I):
        requested = [key for key in requested if key != r"\bfood and beverages\b"]
    if CONSEQUENCE.search(question):
        clauses = [c for c in clauses if re.search(r"\b(?:disciplinary action|penal action|adverse consequences)\b", c.text, re.I)]
        if not requested:
            return []
    if requested:
        chosen = []
        for pattern in requested:
            exact = next((c for c in clauses if re.search(pattern, " ".join(c.text.split()), re.I)), None)
            if exact and exact not in chosen:
                chosen.append(exact)
        return chosen

    if not ranked:
        return []
    terms = set(tokens(question)) - {"campus", "student", "rule", "policy", "griet", "college", "conduct", "requirement"}
    if not terms:
        return []
    for c in clauses[:5]:
        hits = set(tokens(c.text)) & terms
        if len(hits) >= 2 and len(hits) >= .45 * len(terms):
            return [c]
    return []
