import json
import tempfile
import unittest
from pathlib import Path

from backend.rag_evaluation import (
    DatasetValidationError,
    EvaluationError,
    EvaluationDataset,
    EvaluationCase,
    RelevanceJudgment,
    RetrievedItem,
    _metric_values,
    evaluate,
    load_dataset,
    validate_new_output_path,
)


FIXTURE = Path(__file__).resolve().parents[1] / "evaluation" / "fixtures" / "synthetic_v1.json"


class DatasetTests(unittest.TestCase):
    def test_synthetic_dataset_loads_in_stable_order(self):
        dataset = load_dataset(FIXTURE)
        self.assertEqual(dataset.version, "synthetic-v1")
        self.assertEqual(dataset.cases[0].case_id, "tt-rank-2")
        self.assertEqual(len(dataset.cases), 7)

    def _mutated_dataset(self, mutate):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        mutate(data)
        temporary = tempfile.TemporaryDirectory()
        path = Path(temporary.name) / "dataset.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return temporary, path

    def test_duplicate_case_id_rejected(self):
        temporary, path = self._mutated_dataset(lambda data: data["cases"].append(dict(data["cases"][0])))
        with temporary:
            with self.assertRaises(DatasetValidationError):
                load_dataset(path)

    def test_unsupported_schema_and_missing_case_fields_rejected(self):
        for mutation in (
            lambda data: data.__setitem__("schema_version", 99),
            lambda data: data["cases"][0].pop("question"),
        ):
            temporary, path = self._mutated_dataset(mutation)
            with temporary:
                with self.assertRaises(DatasetValidationError):
                    load_dataset(path)

    def test_invalid_category_and_answerability_rejected(self):
        for field, value in (("category", "Notices"), ("answerability", "maybe")):
            temporary, path = self._mutated_dataset(lambda data, f=field, v=value: data["cases"][0].__setitem__(f, v))
            with temporary:
                with self.assertRaises(DatasetValidationError):
                    load_dataset(path)

    def test_malformed_or_duplicate_judgments_rejected(self):
        mutations = (
            lambda case: case.__setitem__("expected_chunks", [{"id": "x", "grade": 0}]),
            lambda case: case.__setitem__("expected_sources", [{"id": "x", "grade": 1}, {"id": "x", "grade": 2}]),
            lambda case: case.__setitem__("expected_chunks", [{"id": "../x", "grade": 1}, {"bad": "shape"}]),
        )
        for mutate in mutations:
            temporary, path = self._mutated_dataset(lambda data, m=mutate: m(data["cases"][0]))
            with temporary:
                with self.assertRaises(DatasetValidationError):
                    load_dataset(path)


class MetricTests(unittest.TestCase):
    def test_recall_precision_hit_rate_mrr_and_ndcg(self):
        result = _metric_values((RelevanceJudgment("rel", 3),), ["noise", "rel", "other"], 3)
        self.assertEqual(result["recall"], 1.0)
        self.assertAlmostEqual(result["precision"], 1 / 3)
        self.assertEqual(result["hit_rate"], 1.0)
        self.assertEqual(result["reciprocal_rank"], 0.5)
        self.assertAlmostEqual(result["ndcg"], 1 / 1.584962500721156)

    def test_graded_ndcg_rewards_better_order(self):
        judgments = (RelevanceJudgment("best", 3), RelevanceJudgment("less", 1))
        ideal = _metric_values(judgments, ["best", "less"], 2)
        reversed_order = _metric_values(judgments, ["less", "best"], 2)
        self.assertEqual(ideal["ndcg"], 1.0)
        self.assertLess(reversed_order["ndcg"], ideal["ndcg"])

    def test_empty_relevance_is_not_scored_and_empty_retrieval_is_safe(self):
        self.assertEqual(_metric_values((RelevanceJudgment("x", 1),), [], 3)["recall"], 0.0)
        self.assertEqual(_metric_values((RelevanceJudgment("x", 1),), [], 3)["reciprocal_rank"], 0.0)

    def test_invalid_k_rejected(self):
        dataset = load_dataset(FIXTURE)
        for ks in ((), (0,), (-1,), (True,), (1, 1)):
            with self.subTest(ks=ks), self.assertRaises(EvaluationError):
                evaluate(dataset, lambda *_: (), k_values=ks, retrieval_config_id="test")

    def test_evaluation_timestamp_must_be_timezone_aware(self):
        with self.assertRaises(EvaluationError):
            evaluate(load_dataset(FIXTURE), lambda *_: (), retrieval_config_id="test", evaluated_at="2026-01-01T00:00:00")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(FIXTURE)
        self.results = {
            "tt-rank-2": (RetrievedItem("s0", "noise"), RetrievedItem("source:atlas-timetable", "chunk:tt-atlas-2")),
            "syllabus-graded": (RetrievedItem("source:birch-syllabus", "chunk:syl-birch-main"), RetrievedItem("source:birch-syllabus", "chunk:syl-birch-extra")),
            "regulation-empty-retrieval": (),
            "placement-rank-3": (RetrievedItem("s1", "n1"), RetrievedItem("s2", "n2"), RetrievedItem("source:delta-placements", "chunk:place-delta-company")),
            "metadata-filter-miss": (RetrievedItem("s3", "wrong-filter"),),
            "unanswerable-no-evidence": (),
            "unjudged-example": (),
        }

    def _run(self):
        case_by_question = {case.question: case.case_id for case in self.dataset.cases}
        return evaluate(
            self.dataset,
            lambda question, _category: self.results[case_by_question[question]],
            retrieval_config_id="synthetic-test-v1",
            generation_id="synthetic-generation",
            evaluated_at="2026-01-01T00:00:00+00:00",
            abstention_fn=lambda _case, retrieved: not retrieved,
        )

    def test_synthetic_end_to_end_metrics_and_category_aggregates(self):
        report = self._run()
        self.assertEqual(report["case_count"], 7)
        self.assertEqual(report["skipped_cases"], 2)
        self.assertEqual(report["cases"][0]["metrics"]["3"]["recall"], 1.0)
        self.assertEqual(report["cases"][0]["metrics"]["3"]["reciprocal_rank"], 0.5)
        self.assertEqual(report["cases"][2]["metrics"]["3"]["recall"], 0.0)
        self.assertEqual(report["cases"][4]["metrics"]["3"]["recall"], 0.0)
        self.assertIn("Timetable", report["category_metrics"])
        self.assertIn("3", report["aggregate_metrics"]["by_k"])
        self.assertIsNotNone(report["aggregate_metrics"]["answerability_accuracy"])

    def test_deterministic_report_for_fixed_timestamp_and_inputs(self):
        self.assertEqual(self._run(), self._run())

    def test_missing_relevance_judgments_are_skipped(self):
        report = self._run()
        self.assertEqual(report["cases"][-1]["skip_reason"], "missing_relevance_judgments")
        self.assertNotIn("recall", report["cases"][-1])

    def test_malformed_retriever_output_rejected(self):
        with self.assertRaises(EvaluationError):
            evaluate(self.dataset, lambda *_: ["not a record"], retrieval_config_id="test")

    def test_safe_output_path_requires_new_external_file(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as output:
            project = Path(root)
            report = Path(output) / "report.json"
            self.assertEqual(validate_new_output_path(report, project_root=project), report)
            report.touch()
            with self.assertRaises(EvaluationError):
                validate_new_output_path(report, project_root=project)
            with self.assertRaises(EvaluationError):
                validate_new_output_path(project / "inside.json", project_root=project)

    def test_cli_runs_explicit_synthetic_fixture_and_writes_new_report(self):
        from evaluate_rag import main
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "benchmark.json"
            self.assertEqual(main(["--fixture", "synthetic", "--output", str(path)]), 0)
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(report["retrieval_config_id"], "synthetic-fixed-results-v1")
            self.assertEqual(report["case_count"], 7)
            self.assertNotIn("question", report["cases"][0])


if __name__ == "__main__":
    unittest.main()
