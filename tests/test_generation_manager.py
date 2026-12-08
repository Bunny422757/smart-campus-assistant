import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from backend.generation_manager import (
    GenerationDescriptor,
    ResolutionRequirements,
    resolve_active_generation,
)
from backend.generation_pointer import ActiveGenerationPointer, GenerationReference, write_pointer
from backend.index_builder import MANIFEST_NAME, MANIFEST_SCHEMA_VERSION


def _stamp():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class GenerationManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.index_root = self.base / "index-root"
        self.generations = self.index_root / "generations"
        self.generations.mkdir(parents=True)
        self.current_path = self.generations / "gen-current"
        self.previous_path = self.generations / "gen-previous"
        self.current_path.mkdir()
        self.previous_path.mkdir()
        self.current = GenerationReference("gen-current", "generations/gen-current")
        self.previous = GenerationReference("gen-previous", "generations/gen-previous")
        self.requirements = ResolutionRequirements(
            collection_name="synthetic_collection",
            embedding_model_identifier="synthetic-model",
            embedding_model_revision="revision-abc",
            embedding_dimension=3,
            metadata_schema_version=1,
        )
        self.write_valid_manifest()
        initial = ActiveGenerationPointer.create(revision=1, current=self.previous)
        write_pointer(self.index_root, initial, expected_revision=None)
        transitioned = ActiveGenerationPointer.create(
            revision=2, current=self.current, previous=self.previous,
        )
        write_pointer(self.index_root, transitioned, expected_revision=1)
        self.pointer_path = self.index_root / "active-generation.json"

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self, generation_id="gen-current", **updates):
        now = _stamp()
        source = {
            "path": "synthetic/source.txt",
            "sha256": hashlib.sha256(b"synthetic").hexdigest(),
            "classification": "synthetic",
            "status": "processed",
            "outcome_code": "processed",
            "chunks_before_filter": 1,
            "chunks_filtered": 0,
            "chunks_indexed": 1,
            "failure_code": None,
        }
        result = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "generation_id": generation_id,
            "created_at": now,
            "updated_at": now,
            "build_status": "succeeded",
            "processing_status": "succeeded",
            "validation_status": "passed",
            "collection_name": "synthetic_collection",
            "source_document_count": 1,
            "chunk_count": 1,
            "chunking": {"schema_version": 1, "implementation": "synthetic"},
            "embedding": {
                "model_identifier": "synthetic-model",
                "model_revision": "revision-abc",
                "dimension": 3,
            },
            "chroma_version": "synthetic-test-only",
            "metadata_schema_version": 1,
            "sources": [source],
            "source_processing_outcomes": {"pending": 0, "processed": 1, "skipped": 0, "failed": 0},
            "validation_results": {
                "collection_exists": True,
                "collection_count": 1,
                "embedding_dimension": 3,
                "ids_unique": True,
                "metadata_valid": True,
                "source_coverage_valid": True,
                "completed_at": now,
            },
            "failure": None,
        }
        result.update(updates)
        return result

    def write_valid_manifest(self, **updates):
        path = self.current_path / MANIFEST_NAME
        path.write_text(json.dumps(self.manifest(**updates)), encoding="utf-8")
        return path

    def resolve(self, **options):
        return resolve_active_generation(self.index_root, self.requirements, **options)

    def rewrite_pointer(self, *, reference=None):
        pointer = ActiveGenerationPointer.create(
            revision=3, current=reference or self.current, previous=self.current,
        )
        payload = asdict(pointer)
        self.pointer_path.write_text(json.dumps(payload), encoding="utf-8")

    def test_valid_pointer_and_manifest_resolve_to_immutable_descriptor(self):
        result = self.resolve()
        self.assertIsInstance(result.descriptor, GenerationDescriptor)
        self.assertEqual(result.descriptor.generation_id, "gen-current")
        self.assertEqual(result.descriptor.generation_path, self.current_path)
        self.assertEqual(result.descriptor.pointer_revision, 2)
        self.assertTrue(result.readiness.pointer_valid)
        self.assertTrue(result.readiness.manifest_valid)
        self.assertTrue(result.readiness.pointer_resolution_ready)
        self.assertEqual(result.readiness.runtime_readiness, "not_assessed")
        self.assertEqual(result.readiness.compatibility_result, "compatible")
        with self.assertRaises(TypeError):
            result.descriptor.manifest["build_status"] = "failed"

    def test_pointer_revision_and_current_identity_are_preserved(self):
        result = self.resolve()
        self.assertEqual(result.readiness.pointer_revision, 2)
        self.assertEqual(result.readiness.expected_generation_id, "gen-current")

    def test_previous_generation_is_never_selected_as_fallback(self):
        # Previous generation intentionally has no manifest.
        result = self.resolve()
        self.assertEqual(result.descriptor.generation_path, self.current_path)
        self.assertNotEqual(result.descriptor.generation_path, self.previous_path)

    def test_missing_pointer_does_not_fall_back_to_vector_db_dir(self):
        (self.index_root / "active-generation.json").unlink()
        fallback = self.base / "vector_db_dir"
        fallback.mkdir()
        (fallback / "marker").write_text("not a generation", encoding="utf-8")
        result = self.resolve()
        self.assertIsNone(result.descriptor)
        self.assertEqual(result.readiness.failure_category, "pointer_missing")
        self.assertFalse(result.readiness.pointer_resolution_ready)
        self.assertTrue((fallback / "marker").exists())

    def test_malformed_and_bad_checksum_pointers_return_safe_failures(self):
        original = self.pointer_path.read_bytes()
        invalid_schema = original.replace(b'"schema_version": 1', b'"schema_version": 99', 1)
        for payload, category in (
            (b"{", "pointer_malformed"),
            (invalid_schema, "pointer_malformed"),
            (original.replace(b'"revision": 2', b'"revision": 3', 1), "pointer_integrity_invalid"),
        ):
            with self.subTest(category=category):
                self.pointer_path.write_bytes(payload)
                result = self.resolve()
                self.assertIsNone(result.descriptor)
                self.assertEqual(result.readiness.failure_category, category)
                self.assertNotIn("revisionX", result.readiness.diagnostic)
        self.pointer_path.write_bytes(original)

    def test_missing_generation_and_protected_path_fail_closed(self):
        missing = GenerationReference("absent", "generations/absent")
        self.rewrite_pointer(reference=missing)
        result = self.resolve()
        self.assertEqual(result.readiness.failure_category, "generation_missing")

    def test_protected_path_is_rejected(self):
        result = self.resolve(additional_protected_paths=(self.current_path,))
        self.assertEqual(result.readiness.failure_category, "unsafe_generation_path")

    def test_missing_malformed_and_mismatched_manifests_are_distinguished(self):
        manifest_path = self.current_path / MANIFEST_NAME
        original = manifest_path.read_bytes()
        manifest_path.unlink()
        self.assertEqual(self.resolve().readiness.failure_category, "manifest_missing")
        manifest_path.write_text("not json", encoding="utf-8")
        self.assertEqual(self.resolve().readiness.failure_category, "manifest_invalid")
        manifest_path.write_text(json.dumps(self.manifest(generation_id="some-other-id")), encoding="utf-8")
        result = self.resolve()
        self.assertEqual(result.readiness.failure_category, "manifest_generation_mismatch")
        self.assertFalse(result.readiness.manifest_valid)
        manifest_path.write_bytes(original)

    def test_build_and_validation_status_must_be_complete(self):
        manifest_path = self.current_path / MANIFEST_NAME
        building = self.manifest(build_status="building", validation_status="pending", validation_results={})
        manifest_path.write_text(json.dumps(building), encoding="utf-8")
        self.assertEqual(self.resolve().readiness.failure_category, "build_incomplete")

        pending = self.manifest(validation_status="pending", validation_results={})
        manifest_path.write_text(json.dumps(pending), encoding="utf-8")
        self.assertEqual(self.resolve().readiness.failure_category, "generation_validation_incomplete")

    def test_unknown_embedding_revision_and_each_incompatibility_fail(self):
        manifest_path = self.current_path / MANIFEST_NAME
        manifest = self.manifest()
        manifest["embedding"]["model_revision"] = "unknown"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self.resolve().readiness.failure_category, "embedding_revision_unknown")
        manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")

        cases = (
            ("collection_name", "other-collection"),
            ("embedding_model_identifier", "other-model"),
            ("embedding_model_revision", "other-revision"),
            ("embedding_dimension", 4),
            ("metadata_schema_version", 2),
        )
        for field, value in cases:
            with self.subTest(field=field):
                self.requirements = replace(self.requirements, **{field: value})
                result = self.resolve()
                self.assertEqual(result.readiness.failure_category, "generation_incompatible")
                self.assertEqual(result.readiness.compatibility_result, "incompatible")
                self.requirements = ResolutionRequirements(
                    collection_name="synthetic_collection",
                    embedding_model_identifier="synthetic-model",
                    embedding_model_revision="revision-abc",
                    embedding_dimension=3,
                    metadata_schema_version=1,
                )

    def test_resolution_does_not_import_chroma_or_embedding_libraries(self):
        check = (
            "import os, sys; before=dict(os.environ); "
            "import backend.generation_manager; "
            "blocked=('chromadb','sentence_transformers','langchain_huggingface','backend.app'); "
            "raise SystemExit(1 if any(name in sys.modules for name in blocked) "
            "or dict(os.environ) != before else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", check], capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        resolution = self.resolve()
        self.assertTrue(resolution.readiness.pointer_resolution_ready)

    def test_resolution_failure_does_not_modify_pointer_or_manifest(self):
        pointer_before = self.pointer_path.read_bytes()
        manifest_path = self.current_path / MANIFEST_NAME
        manifest_before = manifest_path.read_bytes()
        self.requirements = ResolutionRequirements(
            collection_name="wrong", embedding_model_identifier="synthetic-model",
            embedding_model_revision="revision-abc", embedding_dimension=3,
            metadata_schema_version=1,
        )
        result = self.resolve()
        self.assertIsNone(result.descriptor)
        self.assertEqual(self.pointer_path.read_bytes(), pointer_before)
        self.assertEqual(manifest_path.read_bytes(), manifest_before)


if __name__ == "__main__":
    unittest.main()
