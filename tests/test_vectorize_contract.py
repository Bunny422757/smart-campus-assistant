"""Mocked contract tests for the vectorization-to-builder boundary."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import vectorize_documents
from backend.index_builder import build_staging_index


class VectorizeBuilderContractTests(unittest.TestCase):
    def test_legacy_placement_reader_preserves_text_from_both_pdf_pages(self):
        from fpdf import FPDF

        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "placements" / "sample.pdf"
            target.parent.mkdir()
            pdf = FPDF()
            pdf.set_font("Helvetica", size=11)
            for label in ("Placement introduction", "Recruitment summary"):
                pdf.add_page()
                pdf.multi_cell(0, 7, (label + " for this synthetic fixture. ") * 6)
            pdf.output(str(target))

            documents, _ = vectorize_documents.load_pdf_documents(temporary)
            self.assertEqual(len(documents), 1)
            content = " ".join(documents[0].page_content.split())
            self.assertIn("Placement introduction", content)
            self.assertIn("Recruitment summary", content)

    def test_main_blocks_v2_before_any_persistence_even_with_mocked_builder(self):
        with (
            patch.object(vectorize_documents, "validate_staging_target") as validate,
            patch.object(vectorize_documents, "create_staging_generation") as create,
            patch.object(vectorize_documents, "build_staging_index") as build,
            patch.object(vectorize_documents, "load_pdf_documents") as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "metadata-schema-version 2 explicitly"):
                vectorize_documents.main(["--staging-target", "unused-synthetic-target"])
            for operation in (validate, create, build, load):
                operation.assert_not_called()

    def test_v1_cli_selection_fails_closed_and_v2_must_be_explicit(self):
        with self.assertRaisesRegex(RuntimeError, "cannot be persisted as schema v1"):
            vectorize_documents._require_v2_cli_schema("1")
        self.assertEqual(vectorize_documents._require_v2_cli_schema("2"), 2)

    def test_invalid_complete_v2_record_set_never_creates_generation(self):
        from langchain_core.documents import Document

        invalid = Document(page_content="Synthetic", metadata={
            "record_schema_version": 2, "source_path": "placements/a.pdf",
            "doc_type": "placements", "category": "Syllabus",
        })
        with patch.object(vectorize_documents, "create_staging_generation") as create:
            with self.assertRaises(ValueError):
                vectorize_documents._create_v2_generation_after_preparation(
                    staging_target="unused", source_root="unused", documents=[invalid],
                    source_hashes={}, preparation_tracker=Mock(), chunking_config={},
                )
            create.assert_not_called()

    def test_source_snapshot_failure_prevents_generation_creation(self):
        from langchain_core.documents import Document

        document = Document(page_content="Synthetic", metadata={
            "record_schema_version": 2, "source_path": "placements/a.pdf",
            "doc_type": "placements", "category": "Placements",
        })
        preparation = Mock()
        preparation.verify_unchanged_sources.side_effect = ValueError("changed")
        with patch.object(vectorize_documents, "create_staging_generation") as create:
            with self.assertRaisesRegex(ValueError, "changed"):
                vectorize_documents._create_v2_generation_after_preparation(
                    staging_target="unused", source_root="unused", documents=[document],
                    source_hashes={"placements/a.pdf": "0" * 64},
                    preparation_tracker=preparation, chunking_config={},
                )
            create.assert_not_called()

    def test_complete_record_validation_precedes_generation_creation(self):
        import tempfile
        from pathlib import Path
        from langchain_core.documents import Document

        document = Document(page_content="Synthetic", metadata={
            "record_schema_version": 2, "source_path": "placements/a.pdf",
            "doc_type": "placements", "category": "Placements",
        })
        with tempfile.TemporaryDirectory() as temporary:
            events = []
            create_calls = []
            tracker = Mock()
            tracker.manifest = {"sources": []}
            tracker_factory = Mock(return_value=tracker)
            def validate(*args, **kwargs):
                events.append("validate")
                from backend.metadata_versions import validate_document_set
                return validate_document_set(*args, **kwargs)
            def create(**kwargs):
                events.append("create")
                create_calls.append(kwargs)
                return Path(temporary)
            with patch.object(vectorize_documents, "validate_document_set", side_effect=validate), \
                 patch.object(vectorize_documents, "create_staging_generation", side_effect=create), \
                 patch.object(vectorize_documents, "SourceOutcomeTracker", tracker_factory):
                vectorize_documents._create_v2_generation_after_preparation(
                    staging_target="unused", source_root=temporary, documents=[document],
                    source_hashes={}, preparation_tracker=Mock(), chunking_config={},
                )
            self.assertEqual(events, ["validate", "create"])
            create_call = create_calls[0]
            self.assertEqual(create_call["metadata_schema_version"], 2)
            self.assertEqual(create_call["documents"], [document])

    def test_generation_manifest_records_explicit_embedding_revision(self):
        from backend.index_builder import create_staging_generation, validate_manifest

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "sources"
            source_root.mkdir()
            (source_root / "fixture.pdf").write_bytes(b"synthetic test fixture")
            active = root / "active"
            active.mkdir()
            target = root / "staging" / "generation-pinned"
            target.parent.mkdir()

            generation = create_staging_generation(
                staging_target=target,
                source_root=source_root,
                collection_name="campus_documents_v3",
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                model_revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                chunking={"schema_version": 1, "test": True},
                active_path=active,
                protected_roots=(),
            )

            manifest = validate_manifest(generation / "manifest.json")
            self.assertEqual(
                manifest["embedding"]["model_revision"],
                "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            )


if __name__ == "__main__":
    unittest.main()
