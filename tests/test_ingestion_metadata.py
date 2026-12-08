import unittest
from types import SimpleNamespace
from unittest.mock import patch
from backend.ingestion_metadata import make_document
from backend.metadata_contract import validate_record_metadata, DOCUMENT_POLICIES, RetrievalEligibility
import vectorize_documents as ingestion


class ExtractionMetadataTests(unittest.TestCase):
    def check(self, document):
        self.assertEqual(validate_record_metadata(document.metadata), document.metadata)
        self.assertNotIn("source", document.metadata)
        self.assertNotIn("timetable_subtype", document.metadata)
        return document.metadata

    def test_all_timetable_construction_shapes(self):
        for kind, extra in (
            ("timetable_metadata", {"metadata_section": "header"}),
            ("timetable_metadata", {"metadata_section": "officials"}),
            ("timetable_day", {"day": "monday"}),
            ("timetable_faculty", {}),
            ("timetable_almanac", {}),
            ("timetable_full_backup", {"page": 1}),
        ):
            with self.subTest(kind=kind, extra=extra):
                row = self.check(make_document(page_content="Synthetic", metadata={
                    "source": r"timetables\fixture.pdf", "doc_type": kind,
                    "semester_info": "III B.Tech Ii Semester 2025-26",
                    "section": "C", **extra,
                }))
                self.assertEqual(row["semester_number"], 2)
                self.assertEqual(row["degree_year_number"], 3)
                self.assertEqual(row["academic_year_start"], 2025)
                self.assertEqual(row["source_path"], "timetables/fixture.pdf")

    def test_header_and_page_extractors(self):
        doc, parsed = ingestion._extract_header_metadata(
            source_filename="timetables/fixture.pdf",
            raw_header_text="Synthetic Institute\nIII B.Tech Ii Semester - C Section 2025-26",
        )
        row = self.check(doc)
        self.assertEqual(row["doc_type"], "timetable_header")
        self.assertEqual(row["semester_label"], "II Semester")
        page = SimpleNamespace(extract_text=lambda: "Synthetic timetable page")
        self.check(ingestion._extract_full_page_backup(page, 1, "timetables/fixture.pdf", parsed))

    def test_syllabus_variants_and_original_unit(self):
        for unit in ("UNIT-III", "Unit 3", "UNIT iii", "General"):
            row = self.check(make_document(page_content="Synthetic syllabus", metadata={
                "source": "syllabus/fixture.pdf", "doc_type": "syllabus",
                "subject": "Unknown Subject", "course_code": "Unknown", "unit": unit,
            }))
            self.assertNotIn("subject_id", row)
            self.assertNotIn("course_code", row)
            if unit == "General":
                self.assertNotIn("unit_number", row)
            else:
                self.assertEqual(row["unit_number"], 3)
                self.assertEqual(row["unit_heading_original"], unit)

    def test_alternate_syllabus_extractor(self):
        docs = ingestion.extract_syllabus_chunks(
            "II Semester\nSubject: Synthetic Algorithms\nCourse Code: TEST101\n"
            "UNIT III\nSynthetic algorithms and analysis content with sufficient explanation.",
            "syllabus/fixture.pdf",
        )
        self.assertTrue(docs)
        for doc in docs:
            self.check(doc)

    def test_active_syllabus_extractor(self):
        text = ("II Semester\nSYNTHETIC ALGORITHMS\nCourse Code: TEST101\n"
                + "Synthetic introductory context. " * 12
                + "\nUNIT III\n" + "Synthetic algorithm analysis. " * 12)
        docs = ingestion.split_syllabus_into_subjects(text, "syllabus/fixture.pdf")
        self.assertTrue(docs)
        for doc in docs:
            self.check(doc)

    def test_regulations_do_not_invent_version(self):
        docs = ingestion.extract_regulation_chunks(
            "ATTENDANCE\nSynthetic attendance rules with sufficient explanatory text.",
            "regulations/fixture.pdf", "regulations",
        )
        self.assertTrue(docs)
        for doc in docs:
            self.assertNotIn("regulation_version", self.check(doc))

    def test_regulation_section_identity_uses_exact_reviewed_heading_registry(self):
        mapped = make_document(page_content="Synthetic attendance rules.", metadata={
            "source": "regulations/fixture.pdf", "doc_type": "regulations", "section": "ATTENDANCE",
        })
        row = self.check(mapped)
        self.assertEqual(row["regulation_section_id"], "attendance")
        self.assertEqual(row["regulation_section_label"], "Attendance")
        self.assertEqual(row["regulation_heading_original"], "ATTENDANCE")

        unmapped = make_document(page_content="Synthetic section.", metadata={
            "source": "regulations/fixture.pdf", "doc_type": "regulations", "section": "ATTENDANCE REQUIREMENTS",
        })
        self.assertNotIn("regulation_section_id", self.check(unmapped))

    def test_placements_and_notices_registry(self):
        for kind in ("placements", "notices"):
            self.check(make_document(page_content="Synthetic content", metadata={
                "source": f"{kind}/fixture.pdf", "doc_type": kind, "total_pages": 1,
            }))
        self.assertEqual(DOCUMENT_POLICIES["notices"].retrieval_eligibility, RetrievalEligibility.DISABLED)

    def test_pdf_loader_placements_uses_v2_without_filesystem_reads(self):
        reader = SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: "Synthetic placement report. " * 20)])
        with patch.object(ingestion.os, "walk", return_value=[("synthetic-root/placements", [], ["report.pdf"])]), \
             patch.object(ingestion, "PdfReader", return_value=reader):
            docs, specialized = ingestion.load_pdf_documents("synthetic-root")
        self.assertEqual(len(docs), 1)
        self.assertEqual(specialized, [])
        self.assertEqual(self.check(docs[0])["source_path"], "placements/report.pdf")

    def test_conflicting_semester_is_preserved_without_identity(self):
        heading = "II Semester and III Semester"
        row = self.check(make_document(page_content=heading, metadata={
            "source": "syllabus/fixture.pdf", "doc_type": "syllabus", "semester": heading,
        }))
        self.assertNotIn("semester_number", row)
        self.assertEqual(row["semester_heading_original"], heading)

    def test_unknown_paths_and_missing_day_fail_closed(self):
        for metadata in (
            {"source": "../escape.pdf", "doc_type": "placements"},
            {"source": "fixture.pdf", "doc_type": "timetable_day"},
        ):
            with self.assertRaises((ValueError, KeyError)):
                make_document(page_content="Synthetic", metadata=metadata)


if __name__ == "__main__":
    unittest.main()
