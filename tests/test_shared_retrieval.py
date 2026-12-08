import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.evaluation_adapter import RetrievalEvaluationAdapter, normalize_source_id
from backend.rag_evaluation import RetrievedItem, UnsupportedRetrievalCase, load_dataset, evaluate
from backend.retrieval import SharedRetrieval


class FakeStore:
    def __init__(self, pages=None):
        self.calls = []
        self.pages = list(pages or [])
        self._collection = SimpleNamespace(get=lambda **_: {"metadatas": []})

    def max_marginal_relevance_search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.pages.pop(0) if self.pages else []


class SharedRetrievalTests(unittest.TestCase):
    def test_timetable_filter_and_mmr_parameters_preserved(self):
        doc = SimpleNamespace(metadata={"source": "timetables/a.pdf", "doc_type": "timetable_day"})
        store = FakeStore([[doc]])
        result = SharedRetrieval(store).retrieve("classes Monday", "Timetable", section="CSE", semester="6")
        self.assertEqual(result.documents, (doc,))
        self.assertEqual(result.k, 8)
        self.assertEqual(store.calls[0][1], {
            "k": 8, "fetch_k": 30,
            "filter": {"$and": [
                {"doc_type": {"$in": ["timetable_day", "timetable_faculty", "timetable_metadata"]}},
                {"section": "CSE"}, {"semester": "6"}, {"day": "MONDAY"},
            ]},
        })

    def test_timetable_full_semester_label_normalizes_to_ingestion_value(self):
        stored_metadata = {"semester": "II Semester", "section": "C"}
        doc = SimpleNamespace(metadata={"source": "timetables/a.pdf", "doc_type": "timetable_metadata", **stored_metadata})
        store = FakeStore([[doc]])
        result = SharedRetrieval(store).retrieve(
            "For III B.Tech II Semester, Section C, what are the exam dates?",
            "Timetable", section=" c ", semester="III B.Tech II Semester")
        self.assertEqual(result.documents, (doc,))
        self.assertEqual(store.calls[0][0], "For III B.Tech II Semester, Section C, what are the exam dates?")
        self.assertEqual(store.calls[0][1]["filter"], {"$and": [
            {"doc_type": {"$in": ["timetable_almanac", "timetable_metadata"]}},
            {"section": stored_metadata["section"]}, {"semester": stored_metadata["semester"]},
        ]})

    def test_timetable_canonical_semester_remains_unchanged(self):
        store = FakeStore([[SimpleNamespace(metadata={"source":"timetables/a.pdf", "doc_type":"timetable_metadata"})]])
        SharedRetrieval(store).retrieve("semester question", "Timetable", semester="II Semester")
        self.assertEqual(store.calls[0][1]["filter"]["$and"][1], {"semester": "II Semester"})

    def test_semester_normalizer_handles_other_full_labels_and_unknown_values(self):
        normalize = SharedRetrieval.normalize_timetable_semester
        self.assertEqual(normalize("II Semester"), "II Semester")
        self.assertEqual(normalize("III B.Tech II Semester"), "II Semester")
        self.assertEqual(normalize("IV B.Tech 1st Semester"), "1st Semester")
        self.assertEqual(normalize("Semester 6"), "Semester 6")

    def test_ingestion_and_retrieval_share_roman_semester_canonicalization(self):
        from backend.timetable_metadata import canonicalize_semester, parse_timetable_header

        for raw, expected in (("II Semester", "II Semester"),
                              ("Ii Semester", "II Semester"),
                              ("III B.Tech II Semester", "II Semester"),
                              ("IV B.Tech 1st Semester", "1st Semester")):
            with self.subTest(raw=raw):
                self.assertEqual(canonicalize_semester(raw), expected)
                self.assertEqual(SharedRetrieval.normalize_timetable_semester(raw), expected)
        metadata = parse_timetable_header(
            "III B.Tech II Semester (IT) - C Section Time Table 2025-26")
        self.assertEqual(metadata, {"semester": "II Semester", "section": "C"})

    def test_syllabus_unit_miss_does_not_remove_explicit_unit_scope(self):
        store = FakeStore([[], [SimpleNamespace(metadata={"source":"syllabus/a.pdf", "doc_type":"syllabus"})]])
        result = SharedRetrieval(store).retrieve("unit 3", "Syllabus")
        self.assertEqual(result.documents, ())
        self.assertEqual(len(store.calls), 1)
        self.assertEqual(store.calls[0][1]["filter"], {"$and": [
            {"doc_type":"syllabus"}, {"$or":[{"unit":"UNIT III"}, {"unit":"UNIT-III"}, {"unit":"UNIT -III"}]}
        ]})
        self.assertEqual(store.calls[0][1]["fetch_k"], 30)

    def test_regulation_section_miss_does_not_drop_explicit_section_scope(self):
        store = FakeStore([[], [SimpleNamespace(metadata={"source":"regulations/a.pdf", "doc_type":"regulations"})]])
        result = SharedRetrieval(store).retrieve("attendance policy", "Regulations")
        self.assertEqual(result.documents, ())
        self.assertEqual(store.calls[0][1]["filter"], {"$and": [{"doc_type":"regulations"}, {"section":"Attendance"}]})
        self.assertEqual(len(store.calls), 1)

    def test_empty_and_unsupported_retrieval_do_not_search(self):
        store = FakeStore()
        self.assertEqual(SharedRetrieval(store).retrieve("q", "Facilities").documents, ())
        self.assertEqual(store.calls, [])


class EvaluationAdapterTests(unittest.TestCase):
    def test_exact_source_normalization(self):
        self.assertEqual(normalize_source_id("syllabus/sem6.pdf"), "data/syllabus/sem6.pdf")
        self.assertEqual(normalize_source_id("data/syllabus/sem6.pdf"), "data/syllabus/sem6.pdf")
        for unsafe in ("../secret.pdf", "C:\\data\\x.pdf", "/data/x.pdf", "a//b.pdf"):
            with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                normalize_source_id(unsafe)

    def test_preserves_metadata_rank_and_does_not_fabricate_ids_or_scores(self):
        doc = SimpleNamespace(metadata={"source":"syllabus/sem6.pdf", "doc_type":"syllabus", "page":7})
        adapter = RetrievalEvaluationAdapter(SimpleNamespace(retrieve=lambda *_args, **_kwargs: SimpleNamespace(documents=(doc,))))
        item, = adapter("q", "Syllabus")
        self.assertEqual((item.source_id, item.doc_type, item.page, item.rank), ("data/syllabus/sem6.pdf", "syllabus", 7, 1))
        self.assertIsNone(item.chunk_id)
        self.assertIsNone(item.score)

    def test_unsupported_category_is_separate_from_empty_retrieval(self):
        adapter = RetrievalEvaluationAdapter(SimpleNamespace(retrieve=lambda *_args, **_kwargs: SimpleNamespace(documents=())))
        with self.assertRaises(UnsupportedRetrievalCase):
            adapter("q", "Facilities")

    def test_evaluator_marks_unsupported_categories_without_scoring_them_as_misses(self):
        dataset = load_dataset("evaluation/fixtures/campus_v1.json")
        adapter = RetrievalEvaluationAdapter(SimpleNamespace(retrieve=lambda *_args, **_kwargs: SimpleNamespace(documents=())))
        report = evaluate(dataset, adapter, retrieval_config_id="adapter-test", evaluated_at="2026-01-01T00:00:00+00:00")
        unsupported = {row["category"] for row in report["cases"] if row["retrieval_status"] == "unsupported"}
        self.assertEqual({"All", "Facilities", "Administration"}, unsupported)
        self.assertTrue(all("recall" not in row for row in report["cases"] if row["retrieval_status"] == "unsupported"))

    def test_evaluator_reports_source_coverage_and_type_breakdown(self):
        dataset = load_dataset("evaluation/fixtures/campus_v1.json")
        case = dataset.cases[0]
        item = RetrievedItem(case.expected_sources[0].identifier if case.expected_sources else "unknown", None, "regulations", None, 1)
        # A minimal one-case dataset preserves the source-level judgment shape.
        one = type(dataset)(dataset.version, (case,), dataset.source_inventory)
        report = evaluate(one, lambda *_: (item,), retrieval_config_id="test", evaluated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(report["cases"][0]["distinct_source_count"], 1)
        self.assertEqual(report["cases"][0]["source_coverage"], 1.0)
        self.assertIn("regulations", report["document_type_metrics"])
        self.assertIn("Regulations", report["category_document_type_metrics"])

    def test_production_router_uses_shared_retrieval_and_keeps_response_contract(self):
        from router import DynamicRouterChain

        document = SimpleNamespace(page_content="A grounded synthetic regulation passage. " * 8,
                                   metadata={"source":"regulations/rules.pdf", "doc_type":"regulations", "section":"Attendance"})
        store = FakeStore([[document]])
        store.as_retriever = lambda **_: object()
        with patch("router.ChatGroq") as llm_factory, patch("router.try_regulation_direct_answer", return_value=None):
            llm_factory.return_value.invoke.return_value = SimpleNamespace(content="Synthetic answer")
            router = DynamicRouterChain(store, "Synthetic Campus", "SC", groq_api_key="test-only")
            result = router.invoke({"question":"attendance requirement", "category":"Regulations"})
        self.assertEqual(result["answer"], "Synthetic answer")
        self.assertEqual(result["source_documents"], [document])
        self.assertEqual(store.calls[0][1]["k"], 8)
        self.assertEqual(store.calls[0][1]["fetch_k"], 30)


if __name__ == "__main__":
    unittest.main()
