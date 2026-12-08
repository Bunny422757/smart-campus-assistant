import unittest
from types import SimpleNamespace

from backend.evaluation_adapter import RetrievalEvaluationAdapter, normalize_source_id
from backend.rag_evaluation import load_dataset, RetrievedItem, evaluate
from backend.retrieval import SharedRetrieval
from tests.test_shared_retrieval import FakeStore


def v2_record(doc_type, source_path, **fields):
    category = {
        "syllabus": "Syllabus", "regulations": "Regulations", "placements": "Placements",
        "timetable_day": "Timetable", "timetable_almanac": "Timetable",
        "timetable_page_fallback": "Timetable",
    }[doc_type]
    row = {"record_schema_version": 2, "source_path": source_path,
           "doc_type": doc_type, "category": category, **fields}
    if doc_type == "syllabus":
        row.setdefault("chunk_type", "unit")
        row.setdefault("unit_number", 3)
        row.setdefault("unit_label", "UNIT III")
    if doc_type == "timetable_day":
        row.setdefault("weekday", "MONDAY")
    if doc_type == "timetable_page_fallback":
        row.setdefault("page_number", 1)
    return SimpleNamespace(metadata=row)


class V2Store(FakeStore):
    def __init__(self, pages=None, metadata=None):
        super().__init__(pages)
        self.metadata_rows = list(metadata or [])
        self._collection = SimpleNamespace(get=lambda **_: {"metadatas": self.metadata_rows})


class RetrievalSchemaCompatibilityTests(unittest.TestCase):
    def test_shared_subject_alias_registry_is_the_legacy_export(self):
        from backend.metadata_contract import SUBJECT_ALIASES as canonical_aliases
        from utils.regex_patterns import SUBJECT_ALIASES as compatibility_aliases
        self.assertEqual(dict(canonical_aliases), dict(compatibility_aliases))

    def test_two_letter_subject_alias_requires_explicit_uppercase_and_avoids_ordinary_is(self):
        store = V2Store(metadata=[{"subject_name": "Operating Systems", "course_code": "GR22A4102"}])
        SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is OS course code?", "Syllabus")
        self.assertIn({"course_code": "GR22A4102"}, store.calls[0][1]["filter"]["$and"])

    def test_schema_version_is_explicit_and_unsupported_versions_fail_closed(self):
        store = V2Store()
        with self.assertRaises(ValueError):
            SharedRetrieval(store, metadata_schema_version=3)
        self.assertEqual(store.calls, [])

    def test_v2_timetable_uses_integer_scope_and_contract_category(self):
        doc = v2_record("timetable_day", "timetables/synthetic.pdf", semester_number=2,
                        semester_label="II Semester", section_code="C", degree_year_number=3,
                        degree_program="B.Tech", academic_year_start=2025,
                        academic_year_label="2025-26")
        store = V2Store([[doc]])
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "Classes Monday", "Timetable", semester="Ii Semester", section=" c ",
            degree_year="III B.Tech", academic_year="2025/26")
        self.assertEqual(result.documents, (doc,))
        self.assertEqual(store.calls[0][1]["filter"], {"$and": [
            {"doc_type": {"$in": ["timetable_header", "timetable_officials", "timetable_day", "timetable_faculty"]}},
            {"category": "Timetable"}, {"section_code": "C"}, {"semester_number": 2},
            {"degree_year_number": 3}, {"academic_year_start": 2025}, {"weekday": "MONDAY"},
        ]})

    def test_v2_section_identity_preserves_distinct_codes(self):
        for raw, expected in (("A", "A"), ("CSE A", "CSE A"), ("Section A", "SECTION A")):
            with self.subTest(raw=raw):
                store = V2Store()
                SharedRetrieval(store, metadata_schema_version=2).retrieve("classes", "Timetable", section=raw)
                self.assertIn({"section_code": expected}, store.calls[0][1]["filter"]["$and"])

    def test_v2_timetable_full_label_and_legacy_case_normalize_to_integer_identity(self):
        for value in ("II", "Ii", "ii", "II Semester", "III B.Tech II Semester"):
            with self.subTest(value=value):
                store = V2Store()
                SharedRetrieval(store, metadata_schema_version=2).retrieve(
                    "classes", "Timetable", semester=value)
                self.assertIn({"semester_number": 2}, store.calls[0][1]["filter"]["$and"])

    def test_v2_syllabus_uses_semester_and_unit_number_fields(self):
        store = V2Store(metadata=[{"subject_name": "Design and Analysis of Algorithms", "course_code": "GR22A4101"}])
        SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "Which topic is in Unit III of DAA for III B.Tech II Semester?", "Syllabus")
        filters = store.calls[0][1]["filter"]["$and"]
        self.assertIn({"unit_number": 3}, filters)
        self.assertIn({"semester_number": 2}, filters)
        self.assertIn({"degree_year_number": 3}, filters)

    def test_invalid_v2_filters_reject_instead_of_broadening(self):
        for kwargs in ({"semester": "9"}, {"semester": "not a semester"},
                       {"section": ""}, {"degree_year": "V Year"},
                       {"academic_year": "2025-28"}, {"unit": 9}):
            store = V2Store()
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SharedRetrieval(store, metadata_schema_version=2).retrieve("classes", "Timetable", **kwargs)
            self.assertEqual(store.calls, [])

    def test_v2_unit_and_reviewed_subject_alias_use_exact_identity(self):
        metadata = [{"subject_name": "Design and Analysis of Algorithms", "course_code": "GR22A4101"}]
        store = V2Store([[v2_record("syllabus", "syllabus/sem4.pdf", subject_name="Design and Analysis of Algorithms",
                                  course_code="GR22A4101")]], metadata)
        retrieval = SharedRetrieval(store, metadata_schema_version=2)
        retrieval.retrieve("Which topic is in Unit III of DAA?", "Syllabus")
        filters = store.calls[0][1]["filter"]["$and"]
        self.assertIn({"category": "Syllabus"}, filters)
        self.assertIn({"course_code": "GR22A4101"}, filters)
        self.assertIn({"unit_number": 3}, filters)

    def test_unresolved_v2_alias_does_not_fall_back_to_unfiltered_syllabus(self):
        store = V2Store(metadata=[])
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve("Tell me about DAA syllabus", "Syllabus")
        self.assertTrue(result.clarification_required)
        self.assertEqual(result.documents, ())
        self.assertEqual(store.calls, [])

    def test_explicit_course_code_uses_exact_code_filter(self):
        store = V2Store()
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is the syllabus for course code GR22A4101?", "Syllabus")
        self.assertFalse(result.clarification_required)
        self.assertIn({"course_code": "GR22A4101"}, store.calls[0][1]["filter"]["$and"])

    def test_named_course_code_question_resolves_subject_without_guessing(self):
        metadata = [{"subject_name": "Machine Learning", "course_code": "GR22A4107"}]
        store = V2Store(metadata=metadata)
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is the course code for Machine Learning?", "Syllabus")
        self.assertFalse(result.clarification_required)
        self.assertIn({"course_code": "GR22A4107"}, store.calls[0][1]["filter"]["$and"])

    def test_ordinal_or_semester_number_is_not_mistaken_for_explicit_course_code(self):
        store = V2Store(metadata=[{"subject_name": "Machine Learning", "course_code": "GR22A4107"}])
        SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is the course code for Machine Learning in semester 2nd?", "Syllabus")
        filters = store.calls[0][1]["filter"]["$and"]
        self.assertIn({"course_code": "GR22A4107"}, filters)

    def test_v2_course_code_answer_comes_from_retrieved_metadata(self):
        from handlers.syllabus_handler import try_syllabus_direct_answer
        doc = SimpleNamespace(
            page_content="Machine Learning syllabus description without a code.",
            metadata={"subject_name": "Machine Learning", "course_code": "GR22A4107"},
        )
        answer = try_syllabus_direct_answer(
            "What is the course code for Machine Learning?", [doc], metadata_schema_version=2)
        self.assertIn("GR22A4107", answer)

    def test_v2_course_code_answer_does_not_infer_from_text_without_metadata(self):
        from handlers.syllabus_handler import try_syllabus_direct_answer
        doc = SimpleNamespace(
            page_content="Machine Learning Course Code: GUESS123",
            metadata={"subject_name": "Machine Learning"},
        )
        answer = try_syllabus_direct_answer(
            "What is the course code for Machine Learning?", [doc], metadata_schema_version=2)
        self.assertIn("couldn't verify one course code", answer)
        self.assertNotIn("GUESS123", answer)

    def test_duplicate_subject_name_with_different_codes_requires_clarification(self):
        metadata = [
            {"subject_name": "Machine Learning", "course_code": "GR22A4107"},
            {"subject_name": "Machine Learning", "course_code": "GR22A4207"},
        ]
        store = V2Store(metadata=metadata)
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is the course code for Machine Learning?", "Syllabus")
        self.assertTrue(result.clarification_required)
        self.assertEqual(store.calls, [])

    def test_course_code_question_without_subject_or_code_fails_closed(self):
        store = V2Store(metadata=[])
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "What is the course code?", "Syllabus")
        self.assertTrue(result.clarification_required)
        self.assertEqual(store.calls, [])

    def test_v2_regulation_filter_matches_ingestion_registry_identity(self):
        from backend.ingestion_metadata import extraction_metadata
        row = extraction_metadata({"source": "regulations/fixture.pdf", "doc_type": "regulations",
                                   "section": "ATTENDANCE"})
        store = V2Store([[v2_record("regulations", "regulations/fixture.pdf", **{
            key: value for key, value in row.items()
            if key not in {"record_schema_version", "source_path", "doc_type", "category"}
        })]])
        SharedRetrieval(store, metadata_schema_version=2).retrieve("attendance requirements", "Regulations")
        self.assertIn({"regulation_section_id": row["regulation_section_id"]},
                      store.calls[0][1]["filter"]["$and"])

    def test_timetable_secondary_fallback_keeps_all_explicit_scope(self):
        fallback = v2_record("timetable_page_fallback", "timetables/fallback.pdf",
                             semester_number=2, semester_label="II Semester", section_code="C",
                             degree_year_number=3, degree_program="B.Tech",
                             academic_year_start=2025, academic_year_label="2025-26", page_number=1)
        store = V2Store([[], [fallback]])
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve(
            "classes Monday", "Timetable", section="C", semester="II", degree_year=3,
            academic_year="2025-26")
        self.assertEqual(result.documents, (fallback,))
        self.assertEqual(len(store.calls), 2)
        primary = store.calls[0][1]["filter"]["$and"]
        secondary = store.calls[1][1]["filter"]["$and"]
        self.assertEqual(secondary[0], {"doc_type": "timetable_page_fallback"})
        self.assertEqual(secondary[1:], primary[1:])
        self.assertIn({"semester_number": 2}, secondary)
        self.assertIn({"section_code": "C"}, secondary)
        self.assertIn({"degree_year_number": 3}, secondary)
        self.assertIn({"academic_year_start": 2025}, secondary)

    def test_notices_remain_disabled(self):
        store = V2Store()
        result = SharedRetrieval(store, metadata_schema_version=2).retrieve("notice", "Notices")
        self.assertEqual(result.documents, ())
        self.assertEqual(store.calls, [])

    def test_invalid_v2_result_metadata_fails_closed(self):
        malformed = SimpleNamespace(metadata={"record_schema_version": 2, "source_path": "../escape.pdf",
                                              "doc_type": "placements", "category": "Placements"})
        store = V2Store([[malformed]])
        with self.assertRaises(ValueError):
            SharedRetrieval(store, metadata_schema_version=2).retrieve("placement report", "Placements")

    def test_v1_and_v2_records_are_not_silently_cross_read(self):
        v1 = SimpleNamespace(metadata={"source": "placements/a.pdf", "doc_type": "placements"})
        v2 = v2_record("placements", "placements/a.pdf")
        with self.assertRaises(ValueError):
            SharedRetrieval(V2Store([[v2]]), metadata_schema_version=1).retrieve("placement report", "Placements")
        with self.assertRaises(ValueError):
            SharedRetrieval(V2Store([[v1]]), metadata_schema_version=2).retrieve("placement report", "Placements")

    def test_adapter_uses_v2_source_path_and_rejects_schema_mismatch(self):
        doc = v2_record("placements", "placements/synthetic.pdf")
        store = V2Store([[doc]])
        shared = SharedRetrieval(store, metadata_schema_version=2)
        item, = RetrievalEvaluationAdapter(shared)("placement report", "Placements")
        self.assertEqual(item.source_id, "data/placements/synthetic.pdf")
        self.assertEqual(item.doc_type, "placements")
        self.assertEqual(normalize_source_id("data/placements/synthetic.pdf"), item.source_id)
        with self.assertRaises(ValueError):
            RetrievalEvaluationAdapter(shared, metadata_schema_version=1)

    def test_v2_evaluation_adapter_maps_explicit_query_scope_to_canonical_filters(self):
        store = V2Store()
        adapter = RetrievalEvaluationAdapter(SharedRetrieval(store, metadata_schema_version=2))
        adapter("For III B.Tech II Semester, Section C, IT, academic year 2025-26, show Monday classes.", "Timetable")
        filters = store.calls[0][1]["filter"]["$and"]
        self.assertIn({"semester_number": 2}, filters)
        self.assertIn({"degree_year_number": 3}, filters)
        self.assertIn({"academic_year_start": 2025}, filters)
        self.assertIn({"section_code": "C"}, filters)

    def test_historical_fixtures_and_document_type_coverage_remain_compatible(self):
        dataset = load_dataset("evaluation/fixtures/campus_v1.json")
        self.assertEqual(len(dataset.cases), 9)
        self.assertEqual(normalize_source_id("syllabus/sem4.pdf"), "data/syllabus/sem4.pdf")
        self.assertEqual(normalize_source_id("data/syllabus/sem4.pdf"), "data/syllabus/sem4.pdf")
        records = (
            v2_record("regulations", "regulations/rules.pdf"),
            v2_record("syllabus", "syllabus/course.pdf"),
        )
        # A cross-document query remains measurably diverse at source/doc-type level.
        adapter = RetrievalEvaluationAdapter(SharedRetrieval(V2Store([list(records)]), metadata_schema_version=2))
        one_case = type(dataset)(dataset.version, (dataset.cases[0],), dataset.source_inventory)
        report = evaluate(one_case, adapter, retrieval_config_id="compat-v2", evaluated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual({row["doc_type"] for row in report["cases"][0]["retrieved"]}, {"regulations", "syllabus"})

    def test_v2_timetable_filter_options_use_canonical_metadata_fields(self):
        from backend.service import _filters_from_store

        store = SimpleNamespace(_collection=SimpleNamespace(get=lambda **_: {"metadatas": [
            {"doc_type": "timetable_day", "category": "Timetable", "section_code": "C",
             "semester_number": 2, "semester_label": "II Semester"},
            {"doc_type": "timetable_page_fallback", "category": "Timetable", "section_code": "X",
             "semester_number": 3, "semester_label": "III Semester"},
            {"doc_type": "notices", "category": "Notices", "section_code": "N",
             "semester_number": 1, "semester_label": "I Semester"},
        ]}))
        self.assertEqual(_filters_from_store(store, 2), (["C"], ["II Semester"]))

    def test_pointer_router_factory_uses_descriptor_metadata_schema(self):
        from unittest.mock import patch
        from backend.app_runtime import _default_runtime_factories
        from backend.config import Settings

        factories = _default_runtime_factories(Settings(environment="test", auth_mode="required"))
        descriptor = SimpleNamespace(metadata_schema_version=2)
        with patch("router.DynamicRouterChain") as factory:
            factories["router_factory"](object(), descriptor)
        self.assertEqual(factory.call_args.kwargs["metadata_schema_version"], 2)

    def test_v2_metadata_is_available_to_router_and_direct_handlers(self):
        from unittest.mock import patch
        from handlers.timetable_handler import try_timetable_direct_answer
        from router import DynamicRouterChain
        from utils.query_normalizer import scope_chunks_to_subject

        day = v2_record("timetable_day", "timetables/day.pdf", weekday="MONDAY")
        day.page_content = "- 9:00-9:50 AM: Design and Analysis of Algorithms"
        self.assertIn("Monday", try_timetable_direct_answer("Show Monday classes", [day]))
        syllabus = v2_record("syllabus", "syllabus/course.pdf", subject_name="Design and Analysis of Algorithms")
        syllabus.page_content = "Unit III contents"
        self.assertEqual(scope_chunks_to_subject("design and analysis of algorithms", [syllabus]), [syllabus])

        store = V2Store()
        store.as_retriever = lambda **_: SimpleNamespace(vectorstore=store)
        with patch("router.ChatGroq"):
            router = DynamicRouterChain(store, "Synthetic", "S", metadata_schema_version=2)
        self.assertEqual(router.shared_retrieval.metadata_schema_version, 2)
        self.assertEqual(router._doc_type_vote([day])[0], "timetable_mode")


if __name__ == "__main__":
    unittest.main()
