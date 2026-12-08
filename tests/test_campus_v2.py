import json
import unittest
from dataclasses import replace
from pathlib import Path

from backend.evaluation_adapter import RetrievalEvaluationAdapter
from backend.rag_evaluation import RetrievedItem, UnsupportedRetrievalCase, evaluate, load_dataset
from evaluation.dataset_quality import audit_dataset

ROOT = Path(__file__).resolve().parents[1]


class CampusV2Tests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(ROOT / 'evaluation/fixtures/campus_v2.json')

    def test_original_cases_preserved_exactly(self):
        old = json.loads((ROOT / 'evaluation/fixtures/campus_v1.json').read_text())
        new = json.loads((ROOT / 'evaluation/fixtures/campus_v2.json').read_text())
        self.assertEqual(new['cases'][:9], old['cases'])
        self.assertEqual(old['dataset_version'], 'campus-v1')
        self.assertEqual(new['schema_version'], old['schema_version'])
        self.assertEqual(new['dataset_version'], 'campus-v2')

    def test_source_integrity_and_reviewed_evidence(self):
        result = audit_dataset(self.dataset, source_root=ROOT)
        self.assertTrue(result['valid'], result['issues'])
        self.assertEqual(result['case_count'], 24)
        self.assertEqual(result['answerability_distribution'],
                         {'answerable': 18, 'unanswerable': 3, 'ambiguous': 3})
        for case in self.dataset.cases[9:]:
            self.assertIsNone(case.expected_chunks)
            self.assertTrue(case.provenance)
            self.assertTrue(all(e.page and e.evidence_note for e in case.provenance))
        multi = next(c for c in self.dataset.cases if c.case_id == 'multi-placement-and-software')
        self.assertEqual(len(multi.expected_sources), 2)
        self.assertEqual({j.identifier for j in multi.expected_sources}, {p.source_id for p in multi.provenance})

    def test_coverage_with_injected_sources_and_actual_category_boundary(self):
        by_question = {c.question: c for c in self.dataset.cases}
        def search(question, category):
            if category not in RetrievalEvaluationAdapter.SUPPORTED:
                raise UnsupportedRetrievalCase()
            return [RetrievedItem(j.identifier) for j in by_question[question].expected_sources or ()]
        report = evaluate(self.dataset, search, retrieval_config_id='judgment-replay-not-quality-measurement')
        groups = report['coverage_reporting']['groups']
        for name, count in {'supported_answerable': 16, 'unsupported_answerable': 2,
                            'scoped_unanswerable': 3, 'ambiguous': 3, 'unsupported_categories': 4}.items():
            self.assertEqual(groups[name]['case_count'], count)
        self.assertEqual(groups['supported_answerable']['source_metric_denominator'], 16)
        self.assertEqual(groups['scoped_unanswerable']['source_metric_denominator'], 0)
        self.assertEqual(groups['unsupported_answerable']['source_metric_denominator'], 0)

    def test_invalid_page_and_unanswerable_judgments_rejected(self):
        first = self.dataset.cases[9]
        mutations = [replace(first, provenance=(replace(first.provenance[0], page=99),)),
                     replace(first, answerability='unanswerable', unanswerable_reason='scoped')]
        for case, code in zip(mutations, ['provenance_page_out_of_range', 'unanswerable_positive_judgments']):
            report = audit_dataset(replace(self.dataset, cases=(case,)), source_root=ROOT)
            self.assertIn(code, {i['code'] for i in report['issues']})


if __name__ == '__main__':
    unittest.main()
