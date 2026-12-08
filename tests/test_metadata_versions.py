import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from backend.metadata_versions import validate_document_set, validate_metadata_source
from backend.index_builder import (
    create_staging_generation, validate_manifest, SourceOutcomeTracker,
    snapshot_source_files, build_staging_index, validate_staging_generation,
)


def record(**changes):
    return dict(record_schema_version=2, source_path="sample.pdf",
                doc_type="placements", category="Placements", **changes)


class MetadataVersionTests(unittest.TestCase):
    def test_runtime_requirements_select_v2_source_without_downgrading(self):
        from backend.generation_runtime import RuntimeRequirements
        kwargs = dict(collection_name="synthetic", embedding_model_identifier="synthetic",
                      embedding_model_revision="verified", embedding_dimension=2,
                      active_database_path=Path("unused"))
        self.assertEqual(RuntimeRequirements(metadata_schema_version=1, **kwargs).required_metadata_fields,
                         ("source", "doc_type"))
        self.assertEqual(RuntimeRequirements(metadata_schema_version=2, **kwargs).required_metadata_fields,
                         ("source_path", "doc_type"))
        with self.assertRaises(ValueError):
            RuntimeRequirements(metadata_schema_version=3, **kwargs)

    def test_dispatch_rejects_missing_mixed_and_invalid_records(self):
        valid = record()
        self.assertEqual(validate_metadata_source(valid, 2), "sample.pdf")
        self.assertEqual(validate_metadata_source({"source": "sample.pdf", "doc_type": "test"}, 1), "sample.pdf")
        invalid = [
            ({**valid, "record_schema_version": 1}, 2), (valid, 1),
            ({"doc_type": "test"}, 1), ({k: v for k, v in valid.items() if k != "source_path"}, 2),
            ({**valid, "source_path": "../sample.pdf"}, 2),
            ({**valid, "source_path": r"folder\sample.pdf"}, 2),
            ({**valid, "doc_type": "timetable_day", "category": "Timetable"}, 2),
            ({**valid, "category": "Syllabus"}, 2),
            ({**valid, "section_code": "All"}, 2),
            ({**valid, "regulation_section_id": "invented"}, 2),
        ]
        for metadata, version in invalid:
            with self.subTest(metadata=metadata, version=version), self.assertRaises(ValueError):
                validate_metadata_source(metadata, version)
        with self.assertRaises(ValueError):
            validate_document_set([SimpleNamespace(metadata=valid), SimpleNamespace(metadata={"source": "sample.pdf", "doc_type": "test"})], 2)
        with self.assertRaises(ValueError):
            validate_document_set([SimpleNamespace(metadata=valid)], 2, {"other.pdf": 1})

    def test_invalid_v2_fails_before_path_or_generation_operations(self):
        with patch("backend.index_builder.validate_staging_target") as path_check:
            with self.assertRaises(ValueError):
                create_staging_generation(
                    staging_target="unused", source_root="unused", collection_name="test",
                    embedding_model="test", chunking={}, metadata_schema_version=2,
                    documents=[SimpleNamespace(metadata={"doc_type": "placements"})],
                )
            path_check.assert_not_called()

    def test_v2_record_source_mismatch_does_not_create_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = root / "sources"
            sources.mkdir()
            (sources / "present.pdf").write_text("synthetic")
            target = root / "new-generation"
            document = SimpleNamespace(page_content="synthetic", metadata={**record(), "source_path": "missing.pdf"})
            with self.assertRaisesRegex(ValueError, "source is absent"):
                create_staging_generation(
                    staging_target=target, source_root=sources, collection_name="synthetic",
                    embedding_model="synthetic", chunking={}, metadata_schema_version=2,
                    documents=[document], active_path=root / "inactive", protected_roots=(),
                )
            self.assertFalse(target.exists())

    def test_v2_manifest_build_and_paged_validation_with_fakes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            sources = root / "sources"
            sources.mkdir()
            (sources / "sample.pdf").write_text("synthetic")
            active = root / "unopened-active"
            document = SimpleNamespace(page_content="synthetic", metadata=record())
            target = root / "generation"
            generation = create_staging_generation(
                staging_target=target, source_root=sources, collection_name="synthetic",
                embedding_model="synthetic", chunking={"schema_version": 1},
                metadata_schema_version=2, documents=[document],
                active_path=active, protected_roots=(),
            )
            manifest = validate_manifest(generation / "manifest.json")
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual(manifest["metadata_schema_version"], 2)
            for invalid_version in (0, 3, True, 2.0):
                with self.subTest(version=invalid_version), self.assertRaises(ValueError):
                    validate_manifest({**manifest, "metadata_schema_version": invalid_version})
            tracker = SourceOutcomeTracker(generation)
            tracker.start_processing()
            tracker.set_hashes(snapshot_source_files(sources))
            tracker.record("sample.pdf", classification="placements", status="processed",
                           outcome_code="processed", chunks_before_filter=1, chunks_filtered=0, chunks_indexed=1)
            tracker.finish_processing(1)
            client = Mock()
            collection = client.create_collection.return_value
            collection.count.return_value = 1
            embedding = Mock()
            embedding.embed_documents.return_value = [[0.1, 0.2]]
            factory = Mock(return_value=client)
            bad = SimpleNamespace(page_content="synthetic", metadata={**record(), "source_path": "wrong.pdf"})
            with self.assertRaises(ValueError):
                build_staging_index(generation_path=generation, documents=[bad],
                                    embedding_factory=Mock(), client_factory=factory,
                                    active_path=active, protected_roots=())
            self.assertFalse((generation / "chroma").exists())
            factory.assert_not_called()
            build_staging_index(generation_path=generation, documents=[document],
                                embedding_factory=lambda: embedding, client_factory=factory,
                                active_path=active, protected_roots=())
            client.get_collection.return_value = collection
            collection.get.return_value = {"ids": ["doc_0"], "embeddings": [[0.1, 0.2]], "metadatas": [record()]}
            result = validate_staging_generation(generation, client_factory=factory,
                                                active_path=active, protected_roots=())
            self.assertEqual(result["validation_status"], "passed")
            collection.add.assert_called_once()


if __name__ == "__main__":
    unittest.main()
