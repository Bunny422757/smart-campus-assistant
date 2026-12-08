import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from backend.rag_evaluation import DatasetValidationError, load_dataset
from evaluation.dataset_quality import audit_dataset


ROOT = Path(__file__).resolve().parents[1]
CAMPUS_DATASET = ROOT / "evaluation" / "fixtures" / "campus_v1.json"
SYNTHETIC_DATASET = ROOT / "evaluation" / "fixtures" / "synthetic_v1.json"
REQUIRED_CATEGORIES = ("Regulations", "Examinations", "Syllabus", "Facilities", "Administration", "Timetable", "All")


class CampusDatasetTests(unittest.TestCase):
    def test_campus_dataset_passes_schema_and_source_quality_audit(self):
        dataset = load_dataset(CAMPUS_DATASET)
        report = audit_dataset(dataset, source_root=ROOT, required_categories=REQUIRED_CATEGORIES)
        self.assertTrue(report["valid"], report["issues"])
        self.assertEqual(report["case_count"], 9)
        self.assertEqual(report["answerable_count"], 6)
        self.assertEqual(report["unanswerable_count"], 2)
        self.assertEqual(report["ambiguous_count"], 1)
        self.assertEqual(report["source_inventory_count"], 10)
        self.assertEqual(report["missing_relevance_judgment_cases"], [])
        self.assertEqual(report["invalid_source_references"], [])
        self.assertEqual(report["source_hash_mismatches"], [])

    def test_category_and_provenance_coverage(self):
        dataset = load_dataset(CAMPUS_DATASET)
        self.assertEqual(
            {case.category for case in dataset.cases},
            set(REQUIRED_CATEGORIES),
        )
        multi = next(case for case in dataset.cases if case.case_id == "multi-doc-regulation-and-syllabus")
        self.assertEqual(len(multi.expected_sources), 2)
        self.assertEqual({entry.source_id for entry in multi.provenance}, {entry.identifier for entry in multi.expected_sources})
        self.assertIsNone(multi.expected_chunks, "Exact Chroma chunk IDs are intentionally unjudged.")

    def test_unanswerable_reason_and_ambiguous_clarification_are_required(self):
        raw = json.loads(CAMPUS_DATASET.read_text(encoding="utf-8"))
        raw["cases"][6].pop("unanswerable_reason")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_dataset(path)

    def test_invalid_provenance_source_reference_is_reported(self):
        dataset = load_dataset(CAMPUS_DATASET)
        case = replace(dataset.cases[0], provenance=(replace(dataset.cases[0].provenance[0], source_id="data/missing.pdf"),))
        bad_dataset = replace(dataset, cases=(case,) + dataset.cases[1:])
        report = audit_dataset(bad_dataset, source_root=ROOT, required_categories=REQUIRED_CATEGORIES)
        self.assertFalse(report["valid"])
        self.assertEqual(report["invalid_source_references"][0]["source_id"], "data/missing.pdf")

    def test_duplicate_questions_are_flagged(self):
        dataset = load_dataset(CAMPUS_DATASET)
        duplicate = replace(dataset.cases[1], case_id="duplicate-case", question=f"  {dataset.cases[0].question.upper()}  ")
        bad_dataset = replace(dataset, cases=dataset.cases + (duplicate,))
        report = audit_dataset(bad_dataset, source_root=ROOT)
        self.assertIn("duplicate-case", report["duplicate_question_cases"])

    def test_synthetic_dataset_and_schema_remain_compatible(self):
        synthetic = load_dataset(SYNTHETIC_DATASET)
        self.assertEqual(synthetic.version, "synthetic-v1")
        self.assertEqual(len(synthetic.cases), 7)
        self.assertEqual(synthetic.source_inventory, ())


if __name__ == "__main__":
    unittest.main()
