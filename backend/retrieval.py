"""Shared, schema-aware retrieval filters for chat and offline evaluation.

The caller owns the vector store. Schema v1 remains the default for existing
runtime callers; schema v2 must be selected explicitly by the generation
runtime. Scope filters are never removed for fallback searches.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from utils.regex_patterns import ROMAN_MAP
from backend.metadata_contract import (
    DOCUMENT_POLICIES, RETRIEVABLE_CATEGORIES, REGULATION_SECTION_ALIASES,
    REGULATION_SECTION_REGISTRY, SUBJECT_REGISTRY,
    SUBJECT_ALIASES, MetadataNormalizationError,
    normalize_course_code, normalize_section, parse_academic_year,
    parse_roman_numeral, parse_semester, parse_unit, validate_record_metadata,
)
from backend.metadata_versions import require_metadata_schema, validate_metadata_source
from backend.timetable_metadata import canonicalize_semester


LEGACY_CATEGORY_DOC_TYPES = {
    "Timetable": ["timetable_day", "timetable_faculty", "timetable_metadata", "timetable_almanac"],
    "Syllabus": ["syllabus"], "Regulations": ["regulations"], "Placements": ["placements"],
}
# Kept for router compatibility; v2 policy lookup is derived from the contract.
CATEGORY_DOC_TYPES = LEGACY_CATEGORY_DOC_TYPES
NOT_FOUND_TEMPLATE = (
    "This information is not available in the campus documents currently uploaded. "
    "Please contact the {college_short} administration for further details."
)
_ALMANAC_KEYWORDS = re.compile(r'\b(exam|holiday|intern|assessment|event|almanac|fest|convocation|calendar|vacation|break)\b', re.I)
_SUBJECT_STOPWORDS = {'what','how','many','the','for','is','in','of','and','tell','me','about','unit','units','syllabus','subject','topics','topic','course','code','credits','textbooks','books','references','outcomes','prerequisites','semester','year','list','give','show','are','does','do','can','which','where','when','who','whom','has','have','had','will','would','could','should','get','name','names','with','from','this','that','these','those','all','any','each','every','full','complete','entire'}
_ROMAN_OR_ORDINAL = re.compile(r"^(VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?)$", re.I)
_EXPLICIT_COURSE_CODE = re.compile(r"\b(?=[A-Z0-9/-]{5,}\b)(?=[A-Z0-9/-]*[A-Z])(?=[A-Z0-9/-]*\d)[A-Z0-9]+(?:[-/][A-Z0-9]+)*\b", re.I)


def _matched_subject_aliases(question: str) -> list[str]:
    """Match reviewed aliases; two-letter codes require uppercase user evidence."""
    matches = []
    for alias in sorted(SUBJECT_ALIASES, key=len, reverse=True):
        if not re.search(r"(?:^|\W)" + re.escape(alias) + r"(?:\W|$)", question.casefold()):
            continue
        if len(alias) <= 2 and not re.search(r"(?:^|\W)" + re.escape(alias.upper()) + r"(?:\W|$)", question):
            continue
        matches.append(alias)
    return matches


@dataclass(frozen=True)
class RetrievalResult:
    documents: tuple[Any, ...]
    category: str
    query: str
    filters: Any = None
    k: int = 8
    route: str | None = None
    clarification_required: bool = False


class SharedRetrieval:
    """Production retrieval behavior with explicit v1/v2 metadata contracts."""

    def __init__(self, vectorstore, *, metadata_schema_version: int = 1):
        self.metadata_schema_version = require_metadata_schema(metadata_schema_version)
        self.vectorstore = vectorstore
        self._subject_list = None

    @property
    def category_doc_types(self):
        if self.metadata_schema_version == 1:
            return LEGACY_CATEGORY_DOC_TYPES
        mapping: dict[str, list[str]] = {}
        for kind, policy in DOCUMENT_POLICIES.items():
            if policy.category in RETRIEVABLE_CATEGORIES and policy.retrieval_eligibility.value == "primary":
                mapping.setdefault(policy.category, []).append(kind)
        return mapping

    @staticmethod
    def _legacy_subjects(vectorstore):
        rows = vectorstore._collection.get(include=["metadatas"])
        subjects = set()
        for meta in rows.get("metadatas", []) or []:
            subj = (meta or {}).get("subject")
            if isinstance(subj, str) and subj.strip() and subj.casefold() != "unknown subject":
                subj = re.sub(r'\bMA\s+NAGEMENT\b', 'MANAGEMENT', subj, flags=re.I)
                subj = re.sub(r'\bCOMP\s+ILER\b', 'COMPILER', subj, flags=re.I)
                subjects.add(subj.strip())
        return list(subjects)

    def extract_subject(self, question: str):
        """Resolve legacy subjects compatibly; v2 uses exact reviewed aliases only."""
        if self.metadata_schema_version == 1:
            if self._subject_list is None:
                try:
                    self._subject_list = self._legacy_subjects(self.vectorstore)
                except Exception:
                    return None, 0.0
            q = question.lower()
            for alias in sorted(SUBJECT_ALIASES, key=len, reverse=True):
                if re.search(r'(?:^|\W)' + re.escape(alias) + r'(?:\W|$)', q):
                    target = SUBJECT_ALIASES[alias].lower()
                    for subject in self._subject_list:
                        if target in subject.lower() or subject.lower() in target:
                            return subject, 1.0
                    break
            for subject in sorted(self._subject_list, key=len, reverse=True):
                if subject.lower() in q:
                    return subject, .95
            q_words = set(re.findall(r'[a-z0-9]+', q)) - _SUBJECT_STOPWORDS
            if not q_words:
                return None, 0.0
            best, best_score, best_overlap = None, 0, 0
            for subject in self._subject_list:
                words = set(re.findall(r'[a-z0-9]+', subject.lower())) - _SUBJECT_STOPWORDS
                overlap = len(q_words.intersection(words))
                if not words or (overlap < 2 and not (len(words) == 1 and overlap == 1)):
                    continue
                score = overlap / len(words)
                if score > best_score or (score == best_score and overlap > best_overlap):
                    best, best_score, best_overlap = subject, score, overlap
            return best, min(best_score * .90, .90) if best else 0.0

        if self._subject_list is None:
            # A failed metadata read must not turn an explicit subject request
            # into an unfiltered syllabus search.
            rows = self.vectorstore._collection.get(include=["metadatas"])
            self._subject_list = [dict(row) for row in (rows.get("metadatas") or []) if isinstance(row, dict)]
        q = question.casefold()
        for alias in _matched_subject_aliases(question):
            target = " ".join(str(SUBJECT_REGISTRY.resolve(alias)).casefold().split())
            matches = [m for m in self._subject_list
                       if " ".join(str(m.get("subject_name", "")).casefold().split()) == target]
            if not matches:
                return None, 0.0
            identities = {(m.get("subject_id"), m.get("course_code"), m.get("subject_name")) for m in matches}
            if len(identities) != 1:
                return None, 0.0
            row = matches[0]
            if row.get("subject_id"):
                return ("subject_id", row["subject_id"]), 1.0
            if row.get("course_code"):
                return ("course_code", row["course_code"]), 1.0
            return ("subject_name", row["subject_name"]), 1.0

        # A literal canonical name is accepted only by exact metadata equality.
        names = {" ".join(str(m.get("subject_name", "")).casefold().split()): m.get("subject_name")
                 for m in self._subject_list if isinstance(m.get("subject_name"), str)}
        exact = [name for folded, name in names.items() if folded and re.search(r'(?:^|\W)' + re.escape(folded) + r'(?:\W|$)', q)]
        if len(set(exact)) == 1:
            row = next(m for m in self._subject_list if m.get("subject_name") == exact[0])
            if row.get("subject_id"):
                return ("subject_id", row["subject_id"]), 1.0
            if row.get("course_code"):
                return ("course_code", row["course_code"]), 1.0
            return ("subject_name", row["subject_name"]), 1.0
        return None, 0.0

    @staticmethod
    def syllabus_query_type(question: str) -> str:
        q = question.lower()
        if re.search(r'\b(course\s*code|subject\s*code)\b', q): return 'course_code'
        if re.search(r'\b(course\s*outcomes?|learning\s*outcomes?|cos?\s+of)\b', q): return 'course_outcomes'
        if re.search(r'\bunit\s*(?:\d+|[ivxlcdm]+)\b', q): return 'unit_query'
        if re.search(r'\b(textbooks?|references?|books?|author|authors)\b', q): return 'book_query'
        if re.search(r'\b(topics?|main topics?|what is taught|what is covered|covered in)\b', q): return 'topics_query'
        return 'full_syllabus'

    @staticmethod
    def extract_unit(question: str):
        try:
            return parse_unit(re.search(r"\bunit\s*(?:[-:]?\s*)(VIII|VII|VI|IV|V|III|II|I|[1-8])\b", question, re.I).group(0)).unit_number
        except (AttributeError, MetadataNormalizationError):
            return None

    @staticmethod
    def normalize_timetable_semester(value: str) -> str:
        """Legacy v1 display normalization retained for old generations."""
        return canonicalize_semester(value)

    @staticmethod
    def _identity_number(value, *, kind: str):
        if isinstance(value, bool):
            raise ValueError(f"Invalid {kind} filter.")
        if isinstance(value, int):
            number = value
        elif isinstance(value, str) and value.strip():
            token = value.strip()
            if token.isdecimal():
                number = int(token)
            elif _ROMAN_OR_ORDINAL.fullmatch(token):
                if token.upper() in {"I", "II", "III", "IV", "V", "VI", "VII", "VIII"}:
                    number = parse_roman_numeral(token)
                else:
                    number = int(re.match(r"[1-8]", token).group(0))
                    suffix = token[len(str(number)):].casefold()
                    expected = "st" if number == 1 else "nd" if number == 2 else "rd" if number == 3 else "th"
                    if suffix and suffix != expected:
                        raise ValueError(f"Invalid {kind} ordinal filter.")
            else:
                if kind == "semester":
                    identity = parse_semester(token)
                    number = identity.semester_number
                elif kind == "unit":
                    identity = parse_unit(token if re.search(r"\b(?:unit|module)\b", token, re.I) else "Unit " + token)
                    number = identity.unit_number
                else:
                    match = re.fullmatch(r"\s*(VIII|VII|VI|IV|V|III|II|I|[1-4](?:st|nd|rd|th)?)\s*(?:B\s*\.?\s*Tech|Year)\s*", token, re.I)
                    if not match:
                        raise ValueError("Degree-year filter requires an explicit degree-year value.")
                    numeral = match.group(1)
                    number = parse_roman_numeral(numeral) if numeral.upper() in {"I","II","III","IV","V","VI","VII","VIII"} else int(re.match(r"[1-4]", numeral).group(0))
        else:
            raise ValueError(f"Invalid {kind} filter.")
        if not 1 <= number <= 8:
            raise ValueError(f"{kind.capitalize()} filter must be from 1 through 8.")
        return number

    def _scope_filters(self, *, section, semester, degree_year, academic_year, unit):
        conditions = []
        all_value = lambda value: isinstance(value, str) and value.strip().casefold() == "all"
        for name, value in (("section", section), ("semester", semester),
                            ("degree year", degree_year), ("academic year", academic_year), ("unit", unit)):
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"Empty {name} filter is invalid; omit it or use 'All'.")
        if section is not None and not all_value(section):
            normalized = normalize_section(section)
            conditions.append({"section_code" if self.metadata_schema_version == 2 else "section": normalized})
        if semester is not None and not all_value(semester):
            if self.metadata_schema_version == 2:
                number = self._identity_number(semester, kind="semester")
                conditions.append({"semester_number": number})
            else:
                if isinstance(semester, str) and semester.strip().isdecimal():
                    normalized = semester.strip()
                else:
                    normalized = self.normalize_timetable_semester(semester)
                conditions.append({"semester": normalized})
        if degree_year is not None and not all_value(degree_year):
            if self.metadata_schema_version == 2:
                number = self._identity_number(degree_year, kind="degree year")
                if number > 4:
                    raise ValueError("Degree-year filter must be from 1 through 4.")
                conditions.append({"degree_year_number": number})
            else:
                raise ValueError("Degree-year filtering requires metadata schema v2.")
        if academic_year is not None and not all_value(academic_year):
            if self.metadata_schema_version != 2:
                raise ValueError("Academic-year filtering requires metadata schema v2.")
            year = parse_academic_year(academic_year)
            conditions.append({"academic_year_start": year.academic_year_start})
        if unit is not None and not all_value(unit):
            number = self._identity_number(unit, kind="unit")
            conditions.append({"unit_number": number} if self.metadata_schema_version == 2
                              else {"$or": [{"unit": f"UNIT {ROMAN_MAP.get(str(number), str(number))}"},
                                           {"unit": f"UNIT-{ROMAN_MAP.get(str(number), str(number))}"},
                                           {"unit": f"UNIT -{ROMAN_MAP.get(str(number), str(number))}"}]})
        return conditions

    @staticmethod
    def _filter(conditions):
        return {"$and": conditions} if len(conditions) > 1 else conditions[0]

    def _doc_types(self, category, *, almanac=False):
        if self.metadata_schema_version == 1:
            return (["timetable_almanac", "timetable_metadata"] if almanac
                    else ["timetable_day", "timetable_faculty", "timetable_metadata"])
        if category == "Timetable":
            if almanac:
                return [kind for kind in self.category_doc_types[category] if kind == "timetable_almanac"]
            return [kind for kind in self.category_doc_types[category] if kind not in {"timetable_almanac"}]
        return self.category_doc_types.get(category, [])

    def _query_scope(self, question):
        """Extract only explicit, parseable v2 scope from the natural query."""
        if self.metadata_schema_version != 2:
            return {}
        scope = {}
        invalid_or_explicit_semester = re.search(
            r"\b(?:semester\s*(?:number|no\.?|#)?\s*[0-9]+|[0-9]+\s+semester|"
            r"semester\s*(?:number|no\.?|#)?\s*[IVXLCDM]+|[IVXLCDM]+\s+semester)\b",
            question, re.I,
        )
        semester_tokens = re.findall(
            r"\b(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?)\s+semester\b|"
            r"\bsemester\s*(?:number|no\.?|#)?\s*(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th)?)\b",
            question, re.I,
        )
        explicit_semester_tokens = re.findall(
            r"\bsemester\s*(?:number|no\.?|#)?\s*(VIII|VII|VI|IV|V|III|II|I|[IVXLCDM]+|\d+)\b|"
            r"\b(VIII|VII|VI|IV|V|III|II|I|[IVXLCDM]+|\d+)\s+semester\b",
            question, re.I,
        )
        explicit_numbers = set()
        for before, after in explicit_semester_tokens:
            token = before or after
            if token.upper() in {"I", "II", "III", "IV", "V", "VI", "VII", "VIII"}:
                explicit_numbers.add(parse_roman_numeral(token))
            elif token.isdecimal():
                number = int(token)
                if not 1 <= number <= 8:
                    raise ValueError("Query contains an invalid or unsupported semester scope.")
                explicit_numbers.add(number)
            else:
                raise ValueError("Query contains a malformed semester numeral.")
        if explicit_numbers:
            if len(explicit_numbers) > 1:
                raise ValueError("Query contains conflicting semester scopes.")
            identity = parse_semester(question)
            scope["semester"] = next(iter(explicit_numbers))
            if identity.degree_year_number:
                scope["degree_year"] = identity.degree_year_number
        elif semester_tokens:
            identity = parse_semester(question)
            scope["semester"] = identity.semester_number
            if identity.degree_year_number:
                scope["degree_year"] = identity.degree_year_number
        elif invalid_or_explicit_semester:
            raise ValueError("Query contains an invalid or unsupported semester scope.")
        degree_tokens = re.findall(r"\b(?:[IVXLCDM]+|\d+(?:st|nd|rd|th)?)\s*(?:B\s*\.?\s*Tech|Year)\b", question, re.I)
        if degree_tokens and "degree_year" not in scope:
            parsed_years = set()
            for token in degree_tokens:
                match = re.match(r"([IVXLCDM]+|\d+)", token, re.I)
                numeral = match.group(1)
                if numeral.isdecimal():
                    number = int(numeral)
                else:
                    number = parse_roman_numeral(numeral)
                if number not in {1, 2, 3, 4}:
                    raise ValueError("Query contains an invalid degree-year scope.")
                parsed_years.add(number)
            if len(parsed_years) > 1:
                raise ValueError("Query contains conflicting degree-year scopes.")
            scope["degree_year"] = next(iter(parsed_years))
        year_tokens = re.findall(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", question)
        if year_tokens:
            years = {parse_academic_year(token).academic_year_start for token in year_tokens}
            if len(years) != 1:
                raise ValueError("Query contains conflicting academic-year scopes.")
            scope["academic_year"] = f"{next(iter(years))}-{(next(iter(years)) + 1) % 100:02d}"
        section_tokens = re.findall(
            r"\bsection\s+([A-Za-z0-9]+)\b|\b([A-Za-z]{2,}\s+[A-Za-z])\s+section\b",
            question, re.I,
        )
        sections = {normalize_section(first or second) for first, second in section_tokens}
        if len(sections) > 1:
            raise ValueError("Query contains conflicting section scopes.")
        if sections:
            scope["section"] = next(iter(sections))
        return scope

    def _apply_query_scope(self, question, section, semester, degree_year, academic_year):
        inferred = self._query_scope(question)
        current = {"section": section, "semester": semester,
                   "degree_year": degree_year, "academic_year": academic_year}
        for key, value in inferred.items():
            supplied = current[key]
            is_unset = supplied is None or (isinstance(supplied, str) and supplied.strip().casefold() == "all")
            if not is_unset:
                normalized = supplied
                if key == "section":
                    normalized = normalize_section(supplied)
                elif key in {"semester", "degree_year"}:
                    normalized = self._identity_number(supplied, kind=key)
                elif key == "academic_year":
                    normalized = parse_academic_year(supplied).academic_year_start
                inferred_normalized = value
                if key == "academic_year":
                    inferred_normalized = parse_academic_year(value).academic_year_start
                if normalized != inferred_normalized:
                    raise ValueError(f"Explicit {key.replace('_', ' ')} filter conflicts with the query scope.")
            else:
                current[key] = value
        return current["section"], current["semester"], current["degree_year"], current["academic_year"]

    def _validated_results(self, docs):
        for doc in docs or ():
            metadata = getattr(doc, "metadata", None)
            if self.metadata_schema_version == 2:
                validate_record_metadata(metadata)
            else:
                validate_metadata_source(metadata, 1)
        return tuple(docs or ())

    def retrieve(self, question: str, category: str, *, section="All", semester="All",
                 degree_year=None, academic_year=None, unit=None) -> RetrievalResult:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A non-empty retrieval query is required.")
        if category in {"Timetable", "Syllabus", "Examinations"}:
            section, semester, degree_year, academic_year = self._apply_query_scope(
                question, section, semester, degree_year, academic_year
            )
        if category == "Examinations":
            if unit is not None and not (isinstance(unit, str) and unit.strip().casefold() == "all"):
                raise ValueError("Unit filtering is not defined for examination retrieval.")
            return self._retrieve_examination(question, section=section, semester=semester,
                                              degree_year=degree_year, academic_year=academic_year)
        if category not in RETRIEVABLE_CATEGORIES or category not in self.category_doc_types:
            return RetrievalResult((), category, question, None, 8)
        has_section = section is not None and not (isinstance(section, str) and section.strip().casefold() == "all")
        has_semester = semester is not None and not (isinstance(semester, str) and semester.strip().casefold() == "all")
        has_degree_year = degree_year is not None and not (isinstance(degree_year, str) and degree_year.strip().casefold() == "all")
        has_academic_year = academic_year is not None and not (isinstance(academic_year, str) and academic_year.strip().casefold() == "all")
        has_unit = unit is not None and not (isinstance(unit, str) and unit.strip().casefold() == "all")
        if category == "Timetable" and has_unit:
            raise ValueError("Unit filtering is supported only for syllabus retrieval.")
        if category == "Syllabus" and has_section:
            raise ValueError("Section filtering is not defined for syllabus records.")
        if category not in {"Timetable", "Syllabus"} and any(
            (has_section, has_semester, has_degree_year, has_academic_year, has_unit)
        ):
            raise ValueError("The requested scope filter is not defined for this category.")
        filt, k, query_type, subject_filter = None, 8, None, None
        if category == "Timetable":
            almanac = bool(_ALMANAC_KEYWORDS.search(question))
            conditions = [{"doc_type": {"$in": self._doc_types(category, almanac=almanac)}}]
            if self.metadata_schema_version == 2:
                conditions.append({"category": "Timetable"})
            conditions.extend(self._scope_filters(section=section, semester=semester,
                                                   degree_year=degree_year, academic_year=academic_year,
                                                   unit=None))
            day = re.search(r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', question, re.I)
            if day:
                conditions.append({"weekday" if self.metadata_schema_version == 2 else "day": day.group(1).upper()})
            primary_filter = self._filter(conditions)
            filt = primary_filter
        elif category == "Syllabus":
            subject_filter, confidence = self.extract_subject(question)
            if confidence < .55:
                subject_filter = None
            query_type = self.syllabus_query_type(question)
            explicit_code_match = _EXPLICIT_COURSE_CODE.search(question) if query_type == "course_code" else None
            k = {'unit_query':2,'book_query':2,'course_code':1,'course_outcomes':2,'topics_query':4,'full_syllabus':8}.get(query_type, 8)
            conditions = [{"doc_type": "syllabus"}]
            if self.metadata_schema_version == 2:
                conditions.append({"category": "Syllabus"})
            if subject_filter:
                field, value = subject_filter if self.metadata_schema_version == 2 else ("subject", subject_filter)
                conditions.append({field: value})
            elif (self.metadata_schema_version == 2 and explicit_code_match is None
                  and _matched_subject_aliases(question)):
                return RetrievalResult((), category, question, None, k, "clarification_required", True)
            if query_type == 'unit_query':
                unit_number = self.extract_unit(question)
                if unit_number is None:
                    return RetrievalResult((), category, question, None, k, "clarification_required", True)
                if self.metadata_schema_version == 2:
                    conditions.append({"unit_number": unit_number})
                else:
                    roman = ROMAN_MAP[str(unit_number)]
                    conditions.append({"$or": [{"unit": f"UNIT {roman}"}, {"unit": f"UNIT-{roman}"}, {"unit": f"UNIT -{roman}"}]})
            if query_type == "course_code":
                raw_code = explicit_code_match
                if raw_code is not None:
                    try:
                        code = normalize_course_code(raw_code.group(0))
                    except MetadataNormalizationError:
                        return RetrievalResult((), category, question, None, k, "clarification_required", True)
                    conditions.append({"course_code": code})
                elif subject_filter is None:
                    # A request for a course's code needs an exact subject
                    # identity. Never replace it with an unrestricted search.
                    return RetrievalResult((), category, question, None, k, "clarification_required", True)
            elif query_type == 'book_query':
                q = question.lower(); refs=bool(re.search(r'\breferences?\b',q)); books=bool(re.search(r'\btextbooks?\b',q))
                if refs and not books: conditions.append({"chunk_type":"references"})
                elif books and not refs: conditions.append({"chunk_type":"textbooks"})
                else: conditions.append({"$or":[{"chunk_type":"textbooks"},{"chunk_type":"references"}]})
            conditions.extend(self._scope_filters(section=None, semester=semester,
                                                   degree_year=degree_year, academic_year=academic_year,
                                                   unit=unit))
            filt = self._filter(conditions)
        elif category == "Regulations":
            detected_alias = next((alias for alias in sorted(REGULATION_SECTION_ALIASES, key=len, reverse=True)
                                   if re.search(r'\b'+re.escape(alias)+r'\b', question.casefold())), None)
            detected_id = REGULATION_SECTION_REGISTRY.resolve(detected_alias) if detected_alias else None
            conditions = [{"doc_type":"regulations"}]
            if self.metadata_schema_version == 2:
                conditions.append({"category": "Regulations"})
            if detected_id:
                if self.metadata_schema_version == 2:
                    conditions.append({"regulation_section_id": detected_id})
                else:
                    conditions.append({"section": detected_id.replace("_", " ").title()})
            filt = self._filter(conditions)
        elif category == "Placements":
            filt, k = ({"$and": [{"doc_type":"placements"}, {"category":"Placements"}]}
                       if self.metadata_schema_version == 2 else {"doc_type":"placements"}), 4
        if not filt:
            return RetrievalResult((), category, question, filt, k)
        docs = self.vectorstore.max_marginal_relevance_search(question, k=k, fetch_k=30, filter=filt)
        docs = self._validated_results(docs)
        if not docs and category == "Timetable" and self.metadata_schema_version == 2:
            # Secondary page fallback runs only after primary retrieval misses;
            # all caller/query-derived scope remains in the filter.
            fallback_conditions = list(conditions)
            fallback_conditions[0] = {"doc_type": "timetable_page_fallback"}
            fallback = self._filter(fallback_conditions)
            docs = self._validated_results(self.vectorstore.max_marginal_relevance_search(
                question, k=k, fetch_k=30, filter=fallback))
        return RetrievalResult(docs, category, question, filt, k)

    def _retrieve_examination(self, question: str, *, section, semester, degree_year=None, academic_year=None) -> RetrievalResult:
        """Reviewed examination intents with exact scope and no widening fallback."""
        exam = bool(re.search(r'\b(?:exams?|examinations?)\b', question, re.I))
        policy = exam and bool(re.search(r'\battendance\b', question, re.I)) and bool(re.search(r'\b(?:eligib\w*|shortfall|percentage|percent|threshold)\b', question, re.I))
        schedule = exam and bool(re.search(r'\bmid[ -]?term\b', question, re.I)) and bool(re.search(r'\b(?:when|dates?|schedule)\b', question, re.I))
        excluded = bool(re.search(r'\b(?:results?|marks?|fees?|registration|revaluation|recounting)\b', question, re.I))
        scoped = bool(re.search(r'\b(?:first|second|[12](?:st|nd)?)\s+mid[ -]?term\b', question, re.I)) and bool(re.search(r'\b(?:i{1,3}|iv|v|vi|vii|viii|[1-8])\s+semester\b|\bsemester\s+[1-8]\b', question, re.I)) and bool(re.search(r'\b[a-z]\s+section\b|\bsection\s+[a-z]\b', question, re.I)) and bool(re.search(r'\b20\d{2}[-/]\d{2,4}\b', question))
        if excluded or (policy and schedule) or (schedule and not scoped):
            return RetrievalResult((), "Examinations", question, route="clarification_required", clarification_required=True)
        if policy:
            if any(value is not None and not (isinstance(value, str) and value.strip().casefold() == "all")
                   for value in (section, semester, degree_year, academic_year)):
                return RetrievalResult((), "Examinations", question, route="clarification_required", clarification_required=True)
            route, conditions = "examination_attendance_policy", [{"doc_type": "regulations"}]
            if self.metadata_schema_version == 2:
                conditions.append({"category": "Regulations"})
        elif schedule:
            route = "examination_midterm_almanac"
            conditions = [{"doc_type": "timetable_almanac"}]
        else:
            return RetrievalResult((), "Examinations", question, route="clarification_required", clarification_required=True)
        if schedule:
            conditions.extend(self._scope_filters(section=section, semester=semester,
                                                   degree_year=degree_year, academic_year=academic_year,
                                                   unit=None))
            if self.metadata_schema_version == 2:
                conditions.append({"category": "Timetable"})
        filt = self._filter(conditions)
        docs = self._validated_results(self.vectorstore.max_marginal_relevance_search(question, k=8, fetch_k=30, filter=filt))
        return RetrievalResult(docs, "Examinations", question, filt, 8, route)
