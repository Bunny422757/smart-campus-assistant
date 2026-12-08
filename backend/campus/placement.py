"""Read and compare documented placement statistics without model arithmetic."""
from __future__ import annotations

import re
from collections import defaultdict

from backend.campus.ingest import company_mentions
from backend.campus.retrieval import INJECTION

COUNT = re.compile(r"\b(?:how many|count\w*|headcount|number|total|statistics|figures|how much higher)\b", re.I)
COUNT_CLAIM = re.compile(r"\b(?:(approximately|around|about)\s+)?(\d+) students\b", re.I)
SALARY = re.compile(r"\b(?:salary|packages?|lpa|pay|paid|compensation)\b", re.I)
RECRUITERS = re.compile(r"\b(?:companies|recruiters|participat\w*)\b", re.I)
HIGHER = re.compile(r"\bhigher (?:studies|education)\b", re.I)
COMPARE = re.compile(r"\b(?:compare|comparison|versus|vs\.?|more|fewer|difference|change|higher|lower)\b", re.I)
ORG = r"(?:griet|the college|the institute|the institution)"
YEAR = r"(?:19|20)\d{2}\b"
COMPANY_VOLUME = re.compile(
    r"\b(?:how many|number of|total)\s+(?:companies|recruiters|offers|drives|interviews|applications|jobs|roles)\b|"
    r"\b(?:students|candidates|graduates|people)\b.+\b(?:at|by|with|for|from|into)\s+(?!" + ORG + r"\b|" + YEAR + r"|(?:each|all) (?:academic )?years?\b)\w", re.I)
AGENCY = re.compile(r"\b(?:did|has|had)\s+(.+?)\s+(?:recruit|hire|place)(?:ed|d)?\b", re.I)


def split_sentences(text):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z\d])", " ".join(text.split()))


def placement_answer(plan, docs, citations):
    """Return a draft plus whether one or more requested facts are missing."""
    question = plan.text
    higher = bool(HIGHER.search(question))
    compare = bool(COMPARE.search(re.sub(HIGHER, "", question)))
    placements = bool(re.search(r"\b(?:placements?|placed|recruit\w*)\b", question, re.I))
    salary = bool(SALARY.search(question))
    recruiters = bool(RECRUITERS.search(question))
    counts = bool(COUNT.search(question)) or (compare and not (salary or recruiters or plan.companies))
    destinations = higher and bool(re.search(r"\b(?:universit\w*|destinations?|where|institutions?)\b", question, re.I))
    if salary and not plan.companies and re.search(r"\b(?:salary|package)\s+(?:at|from|offered by|for)\s+(?!" + ORG + r"\b|" + YEAR + r")\w", question, re.I):
        return "", False
    if counts:
        agency = AGENCY.search(question)
        if COMPANY_VOLUME.search(question) or agency and not re.fullmatch(ORG, agency[1], re.I):
            return "", False
        if not higher and not agency and not compare and re.search(r"\b(?:students|candidates|graduates|people)\b", question, re.I) and not re.search(
            r"\b(?:students|candidates|graduates|people)\s+(?:(?:were|got|have been)\s+)?(?:placed|recruited)\b", question, re.I):
            return "", False
    if not (counts or salary or recruiters or higher or plan.companies or re.search(r"\b(?:historical|overview|report|outcomes?)\b", question, re.I)):
        return "", False
    both = higher and placements and (compare or re.search(r"\bplacements? and higher\b", question, re.I))
    kinds = {"higher studies", "placements"} if both else {"higher studies" if higher else "placements"}
    docs = [chunk for chunk in docs if chunk.kind in kinds and not INJECTION.search(chunk.text)]
    output = []
    metrics = defaultdict(dict)
    covered = set()
    company_years = set()
    expected_years = {(year, kind) for year in plan.years for kind in kinds}

    for c in sorted(docs, key=lambda item: (item.academic_year, item.kind != "placements")):
        year, kind = c.academic_year, c.kind
        body = " ".join(c.text.split()).removeprefix(c.section).strip()
        sentences = split_sentences(body)
        extracts = []
        if plan.companies and not counts:
            relevant = [(s, set(plan.companies) & set(company_mentions(s))) for s in sentences]
            if salary:
                relevant = [(s, names) for s, names in relevant if re.search(r"\boffering\b.*\bLPA\b", s, re.I)]
            names = [name for name in plan.companies if any(name in matched for _, matched in relevant)]
            if names:
                company_years.update((year, name) for name in names)
                if salary:
                    extracts.extend(s for s, matches in relevant if matches)
                else:
                    output.append(f"- **{year}** · The report lists **{', '.join(names)}** among the recruiters. {citations.cite(c)}")
                    covered.add((year, kind))
        elif not plan.companies:
            if counts or not (salary or recruiters or destinations):
                sentence = next((s for s in sentences if COUNT_CLAIM.search(s)), "")
                match = COUNT_CLAIM.search(sentence)
                if match:
                    marker = citations.cite(c, match[0])
                    description = "students pursued higher studies" if kind == "higher studies" else "students were placed"
                    approximation = (match[1].capitalize() + " ") if match[1] else ""
                    extracts.append(f"{approximation}{match[2]} {description}.")
                    metrics[kind][year] = (int(match[2]), marker, bool(match[1]))
            if salary:
                extracts.extend(s for s in sentences if SALARY.search(s))
            if recruiters:
                extracts.extend(s for s in sentences if RECRUITERS.search(s) or re.search(r"\bcompanies such as\b", s, re.I))
            if destinations:
                extracts.extend(s for s in sentences if re.search(r"\b(?:universit\w*|institutions|destinations)\b", s, re.I))
        if extracts:
            output.append(f"- **{year}** · {' '.join(dict.fromkeys(extracts))} {citations.cite(c)}")
            covered.add((year, kind))

    for kind in kinds:
        figures = metrics[kind]
        if len(figures) < 2:
            continue
        if re.search(r"\b(?:combined|total|across all|sum)\b", question, re.I) and not (expected_years - covered):
            number = sum(value for value, _, _ in figures.values())
            qualifier = "Approximately " if any(flag for _, _, flag in figures.values()) else ""
            markers = " ".join(marker for _, marker, _ in figures.values())
            output.append(f"**Combined total:** {qualifier}{number} students {markers}")
        elif len(figures) == 2 and compare:
            a, b = sorted(figures, key=lambda year: figures[year][0])
            difference = figures[b][0] - figures[a][0]
            qualifier = "approximately " if any(flag for _, _, flag in figures.values()) else ""
            output.append(f"**Difference:** {b} recorded {qualifier}{difference} more students than {a}. {figures[b][1]} {figures[a][1]}")

    missing_periods = expected_years - covered
    missing_companies = {(year, c) for year in plan.years for c in plan.companies} - company_years if plan.years else {
        ("", c) for c in plan.companies if c not in {name for _, name in company_years}}
    partial = bool(output and (missing_periods or missing_companies))
    if partial:
        if missing_companies:
            labels = [f"{name} ({year})" if year else name for year, name in sorted(missing_companies)]
        else:
            labels = [f"{kind} in {year}" for year, kind in sorted(missing_periods)]
        output.append("I couldn't verify " + ", ".join(labels) + " in the available report.")
    return "\n".join(output), partial
