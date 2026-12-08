"""Pure injected-retriever checks; no database or model imports."""
import unittest
from dataclasses import replace
from pathlib import Path

from backend.rag_evaluation import (
    EvaluationDataset, RelevanceJudgment, RetrievedItem, UnsupportedRetrievalCase,
    evaluate, load_dataset,
)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(Path(__file__).resolve().parents[1] /
                                    "evaluation/fixtures/campus_v1.json")

    def replay(self, question, category):
        if category in {"Examinations", "All", "Facilities", "Administration"}:
            raise UnsupportedRetrievalCase()
        case = next(c for c in self.dataset.cases if c.question == question)
        source = case.expected_sources[0].identifier
        return [RetrievedItem(source) for _ in range(8 if category == "Timetable" else 1)]

    def test_baseline_groups_and_four_answerable_scores(self):
        report = evaluate(self.dataset, self.replay, retrieval_config_id="injected-baseline")
        groups = report["coverage_reporting"]["groups"]
        for group, count in {"supported_answerable": 4, "unsupported_answerable": 2,
                             "scoped_unanswerable": 2, "ambiguous": 1,
                             "unsupported_categories": 4}.items():
            self.assertEqual(groups[group]["case_count"], count)
        supported = groups["supported_answerable"]
        self.assertEqual(supported["source_metric_denominator"], 4)
        self.assertEqual(supported["coverage_denominator"], 4)
        self.assertEqual(supported["returned_chunk_count"], 4)
        self.assertEqual(supported["distinct_retrieved_source_count"], 3)
        self.assertEqual(supported["source_metrics"]["mrr"], 1)
        self.assertEqual(supported["source_metrics"]["expected_source_coverage"], 1)
        for k in (1, 3, 5):
            metrics = supported["source_metrics"]["by_k"][str(k)]
            for key in ("recall", "hit_rate", "ndcg"):
                self.assertEqual(metrics[key], 1)
            self.assertAlmostEqual(metrics["precision"], 1 / k)
        self.assertEqual(groups["ambiguous"]["returned_chunk_count"], 8)
        self.assertEqual(groups["ambiguous"]["distinct_retrieved_source_count"], 1)
        for group in ("unsupported_answerable", "scoped_unanswerable", "unsupported_categories"):
            self.assertEqual(groups[group]["source_metric_denominator"], 0)
            self.assertIsNone(groups[group]["source_metrics"]["mrr"])
        # Historical raw aggregates deliberately retain their original scope.
        self.assertEqual(report["aggregate_metrics"]["judged_cases"], 5)
        self.assertAlmostEqual(report["aggregate_metrics"]["source_coverage"], 5 / 7)
        self.assertEqual(report["coverage_reporting"]["categories"]["Timetable"]
                         ["supported_answerable"]["case_count"], 0)

    def run_cases(self, cases, search):
        return evaluate(EvaluationDataset("test", tuple(cases)), search,
                        retrieval_config_id="injected")

    def test_empty_partial_and_missing_judgments_denominators(self):
        base = self.dataset.cases[0]
        cases = [replace(base, case_id="empty", question="empty"),
                 replace(base, case_id="partial", question="partial",
                         expected_sources=(RelevanceJudgment("a", 3), RelevanceJudgment("b", 1))),
                 replace(base, case_id="missing", question="missing", expected_sources=None)]
        report = self.run_cases(cases, lambda q, c: [RetrievedItem("a")] if q == "partial" else [])
        group = report["coverage_reporting"]["groups"]["supported_answerable"]
        self.assertEqual(group["case_count"], 3)
        self.assertEqual(group["source_metric_denominator"], 2)
        self.assertEqual(group["source_metrics"]["by_k"]["1"]["recall"], .25)
        self.assertEqual(group["source_metrics"]["expected_source_coverage"], .25)

    def test_source_deduplication_and_chunk_judgments_are_separate(self):
        case = replace(self.dataset.cases[0], expected_sources=(RelevanceJudgment("b", 3),),
                       expected_chunks=(RelevanceJudgment("target", 3),))
        report = self.run_cases([case], lambda *_: [RetrievedItem("a", "x"),
                                                  RetrievedItem("a", "y"),
                                                  RetrievedItem("b", "target")])
        row = report["cases"][0]
        self.assertEqual(row["deduplicated_source_ranks"], [
            {"source_id": "a", "rank": 1, "first_chunk_rank": 1},
            {"source_id": "b", "rank": 2, "first_chunk_rank": 3}])
        self.assertEqual(row["source_metrics"]["3"]["reciprocal_rank"], .5)
        self.assertAlmostEqual(row["mrr"], 1 / 3)

    def test_supported_unanswerable_is_separate_not_a_miss(self):
        case = replace(self.dataset.cases[0], answerability="unanswerable", expected_sources=())
        report = self.run_cases([case], lambda *_: [])
        groups = report["coverage_reporting"]["groups"]
        self.assertEqual(groups["supported_answerable"]["case_count"], 0)
        self.assertEqual(groups["scoped_unanswerable"]["completed_retrieval_count"], 1)
        self.assertEqual(groups["scoped_unanswerable"]["source_metric_denominator"], 0)

    def test_missing_chunk_ids_does_not_mean_unsupported_category(self):
        case = replace(self.dataset.cases[0], expected_chunks=(RelevanceJudgment("x", 1),))
        report = self.run_cases([case], lambda *_: [RetrievedItem(case.expected_sources[0].identifier)])
        groups = report["coverage_reporting"]["groups"]
        self.assertEqual(groups["unsupported_categories"]["case_count"], 0)
        self.assertEqual(groups["supported_answerable"]["source_metric_denominator"], 1)

    def test_empty_dataset_has_null_metrics(self):
        report = self.run_cases([], lambda *_: [])
        group = report["coverage_reporting"]["groups"]["supported_answerable"]
        self.assertEqual(group["case_count"], 0)
        self.assertIsNone(group["source_metrics"]["by_k"]["1"]["recall"])


if __name__ == "__main__":
    unittest.main()
