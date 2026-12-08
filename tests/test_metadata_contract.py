import unittest

from backend.metadata_contract import (
    AmbiguousAliasError,
    CATEGORIES,
    DOCUMENT_POLICIES,
    REQUIRED_FIELDS_BY_DOC_TYPE,
    RETRIEVABLE_CATEGORIES,
    RECORD_SCHEMA_VERSION,
    MetadataContractError,
    MetadataNormalizationError,
    MetadataValidationError,
    RegulationSectionRegistry,
    RetrievalEligibility,
    SubjectRegistry,
    normalize_course_code,
    normalize_section,
    normalize_source_path,
    parse_academic_year,
    parse_roman_numeral,
    parse_semester,
    parse_unit,
    semester_label,
    timetable_fallback_preserves_scope,
    unparsed_value,
    validate_record_metadata,
)


class RomanAndSemesterTests(unittest.TestCase):
    def test_roman_equivalents_require_explicit_semester_context(self):
        for form in ("II Semester", "Ii Semester", "ii semester", "semester II"):
            with self.subTest(form=form):
                parsed = parse_semester(form)
                self.assertEqual(parsed.semester_number, 2)
                self.assertEqual(parsed.semester_label, "II Semester")
        with self.assertRaises(MetadataNormalizationError):
            parse_semester("II")

    def test_roman_numerals_are_strict_and_bounded(self):
        self.assertEqual(parse_roman_numeral("VIII"), 8)
        for invalid in ("IIII", "IIX", "IX", "VIIII", ""):
            with self.subTest(invalid=invalid):
                with self.assertRaises(MetadataNormalizationError):
                    parse_roman_numeral(invalid)

    def test_semester_boundaries_and_ordinal_suffixes(self):
        self.assertEqual(parse_semester("1st Semester").semester_number, 1)
        self.assertEqual(parse_semester("Semester 8").semester_number, 8)
        self.assertEqual(semester_label(1), "I Semester")
        self.assertEqual(semester_label(8), "VIII Semester")
        for invalid in ("Semester 0", "Semester 9", "1nd Semester", "IX Semester"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(MetadataNormalizationError):
                    parse_semester(invalid)

    def test_degree_year_and_semester_are_separate(self):
        parsed = parse_semester("III B.Tech II Semester")
        self.assertEqual(
            (parsed.semester_number, parsed.degree_year_number, parsed.degree_program),
            (2, 3, "B.Tech"),
        )
        self.assertEqual(parsed.original_text, "III B.Tech II Semester")

    def test_conflicting_semester_and_degree_expressions_rejected(self):
        for value in ("II Semester, III Semester", "II B.Tech III Year II Semester"):
            with self.subTest(value=value):
                with self.assertRaises(MetadataNormalizationError):
                    parse_semester(value)


class UnitSectionAndAcademicYearTests(unittest.TestCase):
    def test_unit_identity_boundaries_and_context(self):
        self.assertEqual((parse_unit("UNIT I").unit_number, parse_unit("Unit 1").unit_label), (1, "UNIT I"))
        self.assertEqual(parse_unit("Module VIII").unit_number, 8)
        for invalid in ("UNIT 0", "UNIT 9", "UNIT IX", "III"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(MetadataNormalizationError):
                    parse_unit(invalid)

    def test_section_normalization_preserves_identity_distinctions(self):
        values = [normalize_section(value) for value in (" a ", "CSE   A", "Section A")]
        self.assertEqual(values, ["A", "CSE A", "SECTION A"])
        self.assertEqual(len(set(values)), 3)
        for sentinel in ("All", "Unknown", "General", "  "):
            with self.subTest(sentinel=sentinel):
                with self.assertRaises(MetadataNormalizationError):
                    normalize_section(sentinel)

    def test_academic_year_requires_consecutive_years(self):
        expected = {
            "2025-26": (2025, "2025-26"),
            "2025/2026": (2025, "2025-26"),
            "1999-00": (1999, "1999-00"),
            "2099-00": (2099, "2099-00"),
        }
        for raw, expected_value in expected.items():
            with self.subTest(raw=raw):
                parsed = parse_academic_year(raw)
                self.assertEqual(
                    (parsed.academic_year_start, parsed.academic_year_label),
                    expected_value,
                )
        for invalid in ("2025-27", "2025-2027", "25-26", "2025"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(MetadataNormalizationError):
                    parse_academic_year(invalid)


class IdentityAndPathTests(unittest.TestCase):
    def test_course_code_normalization_is_conservative(self):
        self.assertEqual(normalize_course_code(" gr22a1005 "), "GR22A1005")
        self.assertEqual(normalize_course_code("GR22-A1005"), "GR22-A1005")
        for ambiguous in ("GR 22 A1005", "../GR22A1005", ""):
            with self.subTest(ambiguous=ambiguous):
                with self.assertRaises(MetadataNormalizationError):
                    normalize_course_code(ambiguous)

    def test_aliases_are_exact_and_ambiguous_aliases_fail(self):
        subjects = SubjectRegistry({"daa": "course:GR22A3047", "design and analysis": "course:GR22A3047"})
        sections = RegulationSectionRegistry({"attendance": "attendance"})
        self.assertEqual(subjects.resolve(" DAA "), "course:GR22A3047")
        self.assertIsNone(subjects.resolve("daa algorithms"))
        self.assertEqual(sections.resolve("ATTENDANCE"), "attendance")
        with self.assertRaises(AmbiguousAliasError):
            SubjectRegistry({"systems": {"course:one", "course:two"}}).resolve("systems")

    def test_source_paths_are_relative_posix_and_safe(self):
        self.assertEqual(normalize_source_path("syllabus/sem4.pdf"), "syllabus/sem4.pdf")
        self.assertEqual(normalize_source_path(r"syllabus\sem4.pdf"), "syllabus/sem4.pdf")
        for invalid in (
            "../sem4.pdf", "syllabus/../sem4.pdf", "/data/sem4.pdf",
            r"C:\data\sem4.pdf", r"\\server\share\file.pdf",
            "syllabus//sem4.pdf", "syllabus\\sem4.pdf/mixed.pdf", "./sem4.pdf",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(MetadataNormalizationError):
                    normalize_source_path(invalid)

    def test_unparsed_values_retain_original_without_identity(self):
        value = unparsed_value("Semester IX", "unsupported_range")
        self.assertEqual(value.original_text, "Semester IX")
        self.assertEqual(value.reason, "unsupported_range")


class RegistryAndRecordValidationTests(unittest.TestCase):
    def _record(self, doc_type, **values):
        policy = DOCUMENT_POLICIES[doc_type]
        return {
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "source_path": "synthetic/sample.pdf",
            "doc_type": doc_type,
            "category": policy.category,
            **values,
        }

    def test_registry_and_retrieval_eligibility(self):
        self.assertIn("Notices", CATEGORIES)
        self.assertNotIn("Notices", RETRIEVABLE_CATEGORIES)
        self.assertEqual(DOCUMENT_POLICIES["notices"].retrieval_eligibility, RetrievalEligibility.DISABLED)
        self.assertEqual(DOCUMENT_POLICIES["timetable_page_fallback"].retrieval_eligibility, RetrievalEligibility.SECONDARY)
        self.assertTrue(DOCUMENT_POLICIES["timetable_page_fallback"].scope_preserving_fallback)
        self.assertEqual(set(REQUIRED_FIELDS_BY_DOC_TYPE), set(DOCUMENT_POLICIES))

    def test_scope_preserving_fallback_never_drops_explicit_constraints(self):
        primary = {"semester_number": 2, "section_code": "C", "academic_year_start": 2025}
        self.assertTrue(timetable_fallback_preserves_scope(primary, dict(primary)))
        self.assertFalse(timetable_fallback_preserves_scope(primary, {"section_code": "C"}))
        self.assertFalse(timetable_fallback_preserves_scope(primary, {**primary, "section_code": "A"}))

    def test_required_fields_validate_for_every_document_subtype(self):
        valid_rows = {
            "syllabus": self._record("syllabus", chunk_type="subject_meta"),
            "regulations": self._record("regulations"),
            "placements": self._record("placements"),
            "notices": self._record("notices"),
            "timetable_header": self._record("timetable_header"),
            "timetable_officials": self._record("timetable_officials"),
            "timetable_day": self._record("timetable_day", weekday="MONDAY"),
            "timetable_faculty": self._record("timetable_faculty"),
            "timetable_almanac": self._record("timetable_almanac"),
            "timetable_page_fallback": self._record("timetable_page_fallback", page_number=1),
        }
        for doc_type, row in valid_rows.items():
            with self.subTest(doc_type=doc_type):
                self.assertEqual(validate_record_metadata(row), row)
                missing = dict(row)
                missing.pop(next(iter(REQUIRED_FIELDS_BY_DOC_TYPE[doc_type] - {
                    "record_schema_version", "source_path", "doc_type", "category",
                }), "category"))
                with self.assertRaises(MetadataValidationError):
                    validate_record_metadata(missing)

    def test_syllabus_unit_requires_integer_and_derived_label(self):
        valid = self._record("syllabus", chunk_type="unit", unit_number=3, unit_label="UNIT III")
        self.assertEqual(validate_record_metadata(valid), valid)
        for changes in (
            {"unit_number": 9, "unit_label": "UNIT IX"},
            {"unit_number": 3},
            {"unit_number": True, "unit_label": "UNIT III"},
        ):
            invalid = self._record("syllabus", chunk_type="unit", **changes)
            with self.subTest(changes=changes), self.assertRaises(MetadataValidationError):
                validate_record_metadata(invalid)

    def test_unknown_types_sentinels_and_duplicate_subtype_field_are_rejected(self):
        for row in (
            {
                "record_schema_version": 2,
                "source_path": "synthetic/sample.pdf",
                "doc_type": "timetable_unknown",
                "category": "Timetable",
            },
            self._record("timetable_day", weekday="MONDAY", section_code="All"),
            self._record("timetable_day", weekday="MONDAY", timetable_subtype="day_schedule"),
            self._record("timetable_day", weekday="MONDAY", category="Examinations"),
        ):
            with self.subTest(row=row), self.assertRaises(MetadataContractError):
                validate_record_metadata(row)

    def test_canonical_cross_field_values_are_enforced(self):
        invalid_rows = (
            self._record("syllabus", chunk_type="unit", unit_number=3, unit_label="Unit 3"),
            self._record("timetable_day", weekday="monday", semester_number=2, semester_label="Ii Semester"),
            self._record("regulations", regulation_section_id="unknown"),
            self._record("regulations", regulation_version="r22"),
            self._record("timetable_page_fallback", page_number=0),
            self._record("timetable_day", weekday="MONDAY", degree_program="BTech"),
            self._record("placements", record_schema_version=True),
        )
        for row in invalid_rows:
            with self.subTest(row=row), self.assertRaises(MetadataContractError):
                validate_record_metadata(row)


if __name__ == "__main__":
    unittest.main()
