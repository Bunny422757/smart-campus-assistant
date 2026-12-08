import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.evaluation_adapter import RetrievalEvaluationAdapter
from backend.rag_evaluation import UnsupportedRetrievalCase, load_dataset
from backend.retrieval import SharedRetrieval
from tests.test_shared_retrieval import FakeStore


class ExaminationRetrievalTests(unittest.TestCase):
    def test_reviewed_cases_use_separate_constrained_routes(self):
        dataset = load_dataset(Path(__file__).resolve().parents[1] / 'evaluation/fixtures/campus_v2.json')
        cases = [c for c in dataset.cases if c.category == 'Examinations']
        self.assertEqual(len(cases), 2)
        for case in cases:
            kind = 'regulations' if 'attendance' in case.question.lower() else 'timetable_almanac'
            doc = SimpleNamespace(metadata={'source': case.expected_sources[0].identifier,
                                            'doc_type': kind, 'page': 1})
            store = FakeStore([[doc]])
            result = SharedRetrieval(store).retrieve(case.question, case.category)
            self.assertEqual(result.filters, {'doc_type': kind})
            self.assertEqual(result.category, 'Examinations')
            self.assertFalse(result.clarification_required)
            self.assertIs(result.documents[0], doc)
            self.assertTrue(result.route.startswith('examination_'))
            self.assertEqual(store.calls, [(case.question, {'k': 8, 'fetch_k': 30, 'filter': {'doc_type': kind}})])

    def test_ambiguous_mixed_and_unreviewed_intents_do_not_search(self):
        questions = ['When are exams?', 'When is the first mid-term exam?',
                     'Exam results please', 'What are exam fees?',
                     'Attendance eligibility and when are mid-term examinations?',
                     'What is the examination registration deadline?', 'Tell me about examinations',
                     'Which semester and section have first mid-term exams in 2025-26?']
        for question in questions:
            store = FakeStore()
            result = SharedRetrieval(store).retrieve(question, 'Examinations')
            self.assertEqual(result.documents, ())
            self.assertTrue(result.clarification_required)
            self.assertEqual(store.calls, [])

    def test_empty_result_never_widens_or_retries(self):
        for question in ['What attendance percentage establishes exam eligibility?',
                         'For III B.Tech II Semester IT C Section 2025-26, when are first mid-term exams?']:
            store = FakeStore([[], ['must not retrieve']])
            result = SharedRetrieval(store).retrieve(question, 'Examinations')
            self.assertEqual(result.documents, ())
            self.assertEqual(len(store.calls), 1)

    def test_schedule_preserves_explicit_filters(self):
        store = FakeStore()
        result = SharedRetrieval(store).retrieve(
            'For III B.Tech II Semester IT C Section 2025-26, when are first mid-term exams?',
            'Examinations', section='C', semester='6')
        self.assertEqual(result.filters, {'$and': [{'doc_type': 'timetable_almanac'},
                                                  {'section': 'C'}, {'semester': '6'}]})

    def test_adapter_preserves_source_page_type_and_rank(self):
        metadata = {'source': 'regulations/rules.pdf', 'doc_type': 'regulations', 'page': 1}
        store = FakeStore([[SimpleNamespace(metadata=metadata)]])
        item, = RetrievalEvaluationAdapter(SharedRetrieval(store))(
            'What attendance percentage establishes exam eligibility?', 'Examinations')
        self.assertEqual((item.source_id, item.doc_type, item.page, item.rank),
                         ('data/regulations/rules.pdf', 'regulations', 1, 1))
        self.assertIsNone(item.score)
        self.assertIsNone(item.chunk_id)
        self.assertEqual(metadata['source'], 'regulations/rules.pdf')

    def test_unsupported_categories_and_placement_regression(self):
        store = FakeStore()
        adapter = RetrievalEvaluationAdapter(SharedRetrieval(store))
        for category in ['Facilities', 'Administration', 'All']:
            with self.assertRaises(UnsupportedRetrievalCase):
                adapter('exam attendance eligibility', category)
        self.assertEqual(store.calls, [])
        SharedRetrieval(store).retrieve('placement statistics', 'Placements')
        self.assertEqual(store.calls[0][1], {'k': 4, 'fetch_k': 30, 'filter': {'doc_type': 'placements'}})


if __name__ == '__main__':
    unittest.main()
