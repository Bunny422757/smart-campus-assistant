"""Isolated staging-builder safety tests; all paths are temporary fixtures."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.index_builder import (
    MANIFEST_NAME,
    ManifestValidationError,
    SourceOutcomeTracker,
    StagingBuildError,
    StagingTargetError,
    _atomic_write_manifest,
    _paths_overlap,
    build_staging_index,
    create_staging_generation,
    discover_source_paths,
    snapshot_source_files,
    validate_manifest,
    validate_staging_generation,
    validate_staging_target,
)


class StagingPathValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.active = self.root / "active-index"
        self.active.mkdir()
        self.backup = self.root / "protected-backups"
        self.backup.mkdir()
        self.rehearsal = self.root / "protected-rehearsals"
        self.rehearsal.mkdir()
        self.protected = (self.backup, self.rehearsal)

    def tearDown(self):
        self.temporary.cleanup()

    def validate(self, target):
        return validate_staging_target(
            target,
            active_path=self.active,
            protected_roots=self.protected,
        )

    def test_explicit_staging_target_is_required_before_settings_lookup(self):
        with patch("backend.index_builder.get_settings") as get_settings:
            with self.assertRaises(StagingTargetError):
                validate_staging_target(None)
        get_settings.assert_not_called()

    def test_active_path_and_nested_path_are_rejected(self):
        with self.assertRaises(StagingTargetError):
            self.validate(self.active)
        with self.assertRaises(StagingTargetError):
            self.validate(self.active / "generation")

    def test_target_containing_active_path_is_rejected(self):
        with self.assertRaises(StagingTargetError):
            self.validate(self.root)

    def test_backup_and_rehearsal_paths_and_children_are_rejected(self):
        for protected in self.protected:
            with self.subTest(protected=protected):
                with self.assertRaises(StagingTargetError):
                    self.validate(protected)
                with self.assertRaises(StagingTargetError):
                    self.validate(protected / "generation")

    def test_target_containing_protected_root_is_rejected(self):
        with self.assertRaises(StagingTargetError):
            self.validate(self.root)

    def test_existing_empty_and_nonempty_targets_are_rejected(self):
        empty = self.root / "empty-generation"
        empty.mkdir()
        populated = self.root / "populated-generation"
        populated.mkdir()
        sentinel = populated / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")

        for target in (empty, populated):
            with self.subTest(target=target):
                with self.assertRaises(StagingTargetError):
                    self.validate(target)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_normalization_and_sibling_prefix_are_handled_by_components(self):
        protected = self.root / "stage"
        protected.mkdir()
        sibling = self.root / "stage-copy" / "generation"
        sibling.parent.mkdir()
        result = validate_staging_target(
            sibling,
            active_path=self.active,
            protected_roots=(protected,),
        )
        self.assertEqual(result, sibling.resolve())

        normalized_into_protected = self.root / "stage-copy" / ".." / "stage" / "new"
        with self.assertRaises(StagingTargetError):
            validate_staging_target(
                normalized_into_protected,
                active_path=self.active,
                protected_roots=(protected,),
            )

    def test_windows_path_comparison_is_case_insensitive_and_component_aware(self):
        self.assertTrue(
            _paths_overlap(Path(r"C:\Campus\Vector"), Path(r"c:\campus\vector\new"))
        )
        self.assertFalse(
            _paths_overlap(Path(r"C:\Campus\Vector"), Path(r"C:\Campus\Vector-old"))
        )

    def test_symlink_parent_into_protected_tree_is_rejected_when_supported(self):
        link = self.root / "linked-stage"
        try:
            link.symlink_to(self.backup, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Directory symlinks are unavailable: {exc}")
        with self.assertRaises(StagingTargetError):
            self.validate(link / "generation")

    def test_invalid_target_fails_before_embedding_or_client_factory(self):
        embed_factory = Mock()
        client_factory = Mock()
        with self.assertRaises(StagingTargetError):
            build_staging_index(
                generation_path=self.backup / "generation",
                documents=[SimpleNamespace(page_content="text", metadata={"source": "sample.txt"})],
                embedding_factory=embed_factory,
                active_path=self.active,
                protected_roots=self.protected,
                client_factory=client_factory,
            )
        embed_factory.assert_not_called()
        client_factory.assert_not_called()

    def test_missing_parent_is_rejected_without_creating_it(self):
        parent = self.root / "missing-parent"
        with self.assertRaises(StagingTargetError):
            self.validate(parent / "generation")
        self.assertFalse(parent.exists())


class StagingBuildFailureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.active = self.root / "active-index"
        self.active.mkdir()
        self.active_marker = self.active / "active-marker.txt"
        self.active_marker.write_text("unchanged", encoding="utf-8")
        self.staging_parent = self.root / "staging"
        self.staging_parent.mkdir()
        self.target = self.staging_parent / "generation-001"
        self.document = SimpleNamespace(page_content="sample text", metadata={"doc_type": "test", "source": "sample.pdf"})
        self.source_root = self.root / "sources"
        self.source_root.mkdir()
        (self.source_root / "sample.pdf").write_bytes(b"fixture")

    def tearDown(self):
        self.temporary.cleanup()

    def call_builder(self, *, client_factory, embedding_factory=None):
        generation_path = create_staging_generation(
            staging_target=self.target,
            source_root=self.source_root,
            collection_name="campus_documents_v3",
            embedding_model="test-model",
            chunking={"schema_version": 1, "test": True},
            active_path=self.active,
            protected_roots=(),
        )
        tracker = SourceOutcomeTracker(generation_path)
        tracker.start_processing()
        tracker.set_hashes(snapshot_source_files(self.source_root))
        tracker.record(
            "sample.pdf", classification="test", status="processed", outcome_code="processed",
            chunks_before_filter=1, chunks_filtered=0, chunks_indexed=1,
        )
        tracker.finish_processing(1)
        return build_staging_index(
            generation_path=generation_path,
            documents=[self.document],
            embedding_factory=embedding_factory or Mock(return_value=Mock(embed_documents=Mock(return_value=[[0.1, 0.2]]))),
            active_path=self.active,
            protected_roots=(),
            client_factory=client_factory,
        )

    def read_manifest(self):
        return json.loads((self.target / MANIFEST_NAME).read_text(encoding="utf-8"))

    def test_compatibility_like_failure_is_retained_and_never_deletes(self):
        client_factory = Mock(side_effect=RuntimeError("_type configuration mismatch"))
        with patch("shutil.rmtree") as recursive_delete:
            with self.assertRaises(StagingBuildError):
                self.call_builder(client_factory=client_factory)
        recursive_delete.assert_not_called()
        self.assertTrue(self.target.exists())
        self.assertEqual(self.read_manifest()["build_status"], "failed")
        self.assertEqual(self.read_manifest()["failure"]["code"], "build_error")
        self.assertEqual(self.active_marker.read_text(encoding="utf-8"), "unchanged")

    def test_add_failure_propagates_and_does_not_damage_active_path(self):
        collection = Mock()
        collection.add.side_effect = RuntimeError("injected add failure")
        client = Mock()
        client.create_collection.return_value = collection
        collection_factory = Mock(return_value=client)
        with self.assertRaisesRegex(StagingBuildError, "RuntimeError"):
            self.call_builder(client_factory=collection_factory)
        self.assertEqual(self.read_manifest()["build_status"], "failed")
        self.assertEqual(self.active_marker.read_text(encoding="utf-8"), "unchanged")

    def test_success_uses_new_generation_and_records_status(self):
        collection = Mock()
        collection.count.return_value = 1
        client = Mock()
        client.create_collection.return_value = collection
        embedder = Mock()
        embedder.embed_documents.return_value = [[0.1, 0.2]]

        result = self.call_builder(
            client_factory=Mock(return_value=client),
            embedding_factory=Mock(return_value=embedder),
        )

        self.assertEqual(result.generation_path, self.target)
        self.assertEqual(result.record_count, 1)
        manifest = self.read_manifest()
        self.assertEqual(manifest["build_status"], "succeeded")
        self.assertEqual(manifest["validation_status"], "pending")
        self.assertEqual(manifest["embedding"]["dimension"], 2)
        client.create_collection.assert_called_once_with(name="campus_documents_v3")
        collection.add.assert_called_once()
        self.assertEqual(self.active_marker.read_text(encoding="utf-8"), "unchanged")


class StagingManifestValidationTests(StagingBuildFailureTests):
    def build_valid_generation(self):
        collection = Mock()
        collection.count.return_value = 1
        client = Mock()
        client.create_collection.return_value = collection
        self.call_builder(client_factory=Mock(return_value=client))
        return self.read_manifest()

    def test_manifest_creation_and_schema(self):
        manifest = self.build_valid_generation()
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["generation_id"], self.target.name)
        self.assertEqual(manifest["build_status"], "succeeded")
        self.assertEqual(manifest["validation_status"], "pending")
        self.assertEqual(len(manifest["sources"][0]["sha256"]), 64)
        self.assertEqual(manifest["embedding"]["model_revision"], "unknown")
        validate_manifest(self.target / MANIFEST_NAME, expected_generation_id=self.target.name)

    def test_manifest_rejects_missing_unsupported_and_bad_fields(self):
        valid = self.build_valid_generation()
        with self.assertRaises(ManifestValidationError):
            validate_manifest(self.target / "missing.json")
        cases = []
        unsupported = dict(valid); unsupported["schema_version"] = 99; cases.append(unsupported)
        missing = dict(valid); missing.pop("collection_name"); cases.append(missing)
        bad_status = dict(valid); bad_status["build_status"] = "done"; cases.append(bad_status)
        bad_hash = json.loads(json.dumps(valid)); bad_hash["sources"][0]["sha256"] = "bad"; cases.append(bad_hash)
        bad_path = json.loads(json.dumps(valid)); bad_path["sources"][0]["path"] = "../escape.pdf"; cases.append(bad_path)
        absolute_path = json.loads(json.dumps(valid)); absolute_path["sources"][0]["path"] = "C:/private/a.pdf"; cases.append(absolute_path)
        duplicate = json.loads(json.dumps(valid)); duplicate["sources"].append(dict(duplicate["sources"][0])); duplicate["source_document_count"] = 2; duplicate["source_processing_outcomes"]["processed"] = 2; cases.append(duplicate)
        inconsistent = dict(valid); inconsistent["chunk_count"] = 2; cases.append(inconsistent)
        v1 = dict(valid); v1["schema_version"] = 1; cases.append(v1)
        wrong_generation = dict(valid); wrong_generation["generation_id"] = "different-generation"; cases.append(wrong_generation)
        for item in cases:
            with self.subTest(manifest=item):
                with self.assertRaises(ManifestValidationError):
                    validate_manifest(item, expected_generation_id=self.target.name)

    def test_manifest_rejects_contradictory_statuses_types_and_timestamps(self):
        valid = self.build_valid_generation()
        cases = []
        failed_without_reason = json.loads(json.dumps(valid)); failed_without_reason["build_status"] = "failed"; cases.append(failed_without_reason)
        succeeded_with_failure = json.loads(json.dumps(valid)); succeeded_with_failure["failure"] = {"code": "build_error"}; cases.append(succeeded_with_failure)
        passed_without_checks = json.loads(json.dumps(valid)); passed_without_checks["validation_status"] = "passed"; cases.append(passed_without_checks)
        failed_validation_without_code = json.loads(json.dumps(valid)); failed_validation_without_code["validation_status"] = "failed"; cases.append(failed_validation_without_code)
        bool_count = json.loads(json.dumps(valid)); bool_count["source_document_count"] = True; cases.append(bool_count)
        bool_dimension = json.loads(json.dumps(valid)); bool_dimension["embedding"]["dimension"] = True; cases.append(bool_dimension)
        bad_time = json.loads(json.dumps(valid)); bad_time["created_at"] = "yesterday"; cases.append(bad_time)
        extra_outcome = json.loads(json.dumps(valid)); extra_outcome["source_processing_outcomes"]["unknown"] = 0; cases.append(extra_outcome)
        inconsistent_source = json.loads(json.dumps(valid)); inconsistent_source["sources"][0]["chunks_indexed"] = 0; cases.append(inconsistent_source)
        for item in cases:
            with self.subTest(manifest=item):
                with self.assertRaises(ManifestValidationError):
                    validate_manifest(item, expected_generation_id=self.target.name)

    def test_explicit_source_outcomes_and_partial_vs_complete_filtering(self):
        source_root = self.root / "outcome-fixtures"
        source_root.mkdir()
        outcomes = {
            "01-processed.pdf": ("syllabus", "processed", "processed", 3, 1, 2, None),
            "02-unsupported.docx": (None, "skipped", "unsupported_type", 0, 0, 0, None),
            "03-empty.txt": (None, "skipped", "empty_content", 0, 0, 0, None),
            "04-scanned.pdf": ("regulations", "skipped", "scanned_no_text", 0, 0, 0, None),
            "05-binary.txt": (None, "skipped", "binary_content", 0, 0, 0, None),
            "06-filtered.txt": ("placements", "skipped", "no_chunks_after_filter", 2, 2, 0, None),
            "07-partial.txt": ("placements", "processed", "processed", 4, 1, 3, None),
            "08-short.pdf": ("regulations", "skipped", "insufficient_extracted_text", 0, 0, 0, None),
        }
        for name in outcomes:
            (source_root / name).write_bytes(name.encode("utf-8"))
        target = self.staging_parent / "outcome-generation"
        generation = create_staging_generation(
            staging_target=target, source_root=source_root,
            collection_name="campus_documents_v3", embedding_model="test-model",
            chunking={"schema_version": 1, "test": True}, active_path=self.active, protected_roots=(),
        )
        tracker = SourceOutcomeTracker(generation)
        tracker.start_processing()
        tracker.set_hashes(snapshot_source_files(source_root))
        for path, (classification, status, code, before, filtered, indexed, failure) in outcomes.items():
            tracker.record(path, classification=classification, status=status, outcome_code=code,
                           chunks_before_filter=before, chunks_filtered=filtered,
                           chunks_indexed=indexed, failure_code=failure)
        tracker.finish_processing(5)
        manifest = validate_manifest(generation / MANIFEST_NAME)
        self.assertEqual(manifest["source_processing_outcomes"], {"pending": 0, "processed": 2, "skipped": 6, "failed": 0})
        rows = {row["path"]: row for row in manifest["sources"]}
        self.assertEqual(rows["07-partial.txt"]["chunks_indexed"], 3)
        self.assertEqual(rows["06-filtered.txt"]["chunks_indexed"], 0)

    def test_parser_failure_is_recorded_and_generation_is_preserved(self):
        self.source_root.joinpath("bad.pdf").write_bytes(b"bad fixture")
        target = self.staging_parent / "parser-failure"
        generation = create_staging_generation(
            staging_target=target, source_root=self.source_root,
            collection_name="campus_documents_v3", embedding_model="test-model",
            chunking={"schema_version": 1}, active_path=self.active, protected_roots=(),
        )
        tracker = SourceOutcomeTracker(generation)
        tracker.start_processing()
        tracker.set_hashes(snapshot_source_files(self.source_root))
        tracker.record("bad.pdf", classification="regulations", status="failed", outcome_code="parser_error", failure_code="parser_error")
        tracker.fail_processing("processing_error")
        manifest = validate_manifest(generation / MANIFEST_NAME)
        self.assertEqual(manifest["build_status"], "failed")
        self.assertEqual(manifest["sources"][0]["failure_code"], "parser_error")
        self.assertEqual(manifest["failure"], {"code": "processing_error"})
        self.assertTrue((generation / MANIFEST_NAME).exists())

    def test_initial_manifest_exists_before_mocked_parser_and_survives_failure(self):
        target = self.staging_parent / "before-parser"
        generation = create_staging_generation(
            staging_target=target, source_root=self.source_root,
            collection_name="campus_documents_v3", embedding_model="test-model",
            chunking={"schema_version": 1}, active_path=self.active, protected_roots=(),
        )
        parser = Mock(side_effect=RuntimeError("fixture parser failure"))
        initial = validate_manifest(generation / MANIFEST_NAME)
        self.assertEqual(initial["build_status"], "building")
        self.assertEqual(initial["processing_status"], "pending")
        tracker = SourceOutcomeTracker(generation)
        tracker.start_processing()
        tracker.set_hashes(snapshot_source_files(self.source_root))
        with self.assertRaises(RuntimeError):
            parser()
        tracker.fail_processing("processing_error")
        failed = validate_manifest(generation / MANIFEST_NAME)
        self.assertEqual(failed["build_status"], "failed")
        self.assertTrue(generation.exists())
        parser.assert_called_once()

    def test_processing_and_validation_interruption_remain_incomplete(self):
        generation = create_staging_generation(
            staging_target=self.staging_parent / "incomplete-generation", source_root=self.source_root,
            collection_name="campus_documents_v3", embedding_model="test-model",
            chunking={"schema_version": 1}, active_path=self.active, protected_roots=(),
        )
        tracker = SourceOutcomeTracker(generation)
        tracker.start_processing()
        processing_manifest = validate_manifest(generation / MANIFEST_NAME)
        self.assertEqual(processing_manifest["processing_status"], "running")
        self.assertEqual(processing_manifest["build_status"], "building")

        succeeded = self.build_valid_generation()
        succeeded["validation_results"] = {"status": "running", "started_at": "2026-11-12T10:00:00+00:00"}
        (self.target / MANIFEST_NAME).write_text(json.dumps(succeeded), encoding="utf-8")
        interrupted = validate_manifest(self.target / MANIFEST_NAME)
        self.assertEqual(interrupted["validation_status"], "pending")
        self.assertEqual(interrupted["validation_results"]["status"], "running")

    def test_building_manifest_is_recognized_as_incomplete_not_promotable(self):
        manifest = self.build_valid_generation()
        manifest["build_status"] = "building"
        manifest["validation_status"] = "pending"
        (self.target / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        validate_manifest(manifest, expected_generation_id=self.target.name)
        factory = Mock()
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(), client_factory=factory
            )
        factory.assert_not_called()

    def test_atomic_manifest_failure_preserves_prior_manifest(self):
        self.build_valid_generation()
        original = (self.target / MANIFEST_NAME).read_bytes()
        manifest = self.read_manifest()
        manifest["updated_at"] = "changed"
        with patch("backend.index_builder.os.replace", side_effect=OSError("mock failure")):
            with self.assertRaises(StagingBuildError):
                _atomic_write_manifest(self.target, manifest)
        self.assertEqual((self.target / MANIFEST_NAME).read_bytes(), original)
        self.assertFalse(list(self.target.glob(".manifest-*.tmp")))

    def test_staging_validation_success_checks_collection_and_only_uses_staging_path(self):
        self.build_valid_generation()
        collection = Mock()
        collection.count.return_value = 1
        collection.get.return_value = {
            "ids": ["doc_0"], "embeddings": [[0.1, 0.2]],
            "metadatas": [{"source": "sample.pdf", "doc_type": "test"}],
        }
        client = Mock()
        client.get_collection.return_value = collection
        factory = Mock(return_value=client)
        with patch("backend.index_builder.get_settings", side_effect=AssertionError("runtime config accessed")):
            validated = validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(), client_factory=factory
            )
        self.assertEqual(validated["validation_status"], "passed")
        self.assertEqual(factory.call_args.args[0], self.target / "chroma")
        client.get_collection.assert_called_once_with("campus_documents_v3")

    def test_validation_rejects_count_dimension_duplicate_ids_and_metadata(self):
        self.build_valid_generation()
        invalid_rows = [
            (0, {"ids": ["doc_0"], "embeddings": [[0.1, 0.2]], "metadatas": [{"source": "sample.pdf", "doc_type": "test"}]}),
            (1, {"ids": ["doc_0"], "embeddings": [[0.1]], "metadatas": [{"source": "sample.pdf", "doc_type": "test"}]}),
            (1, {"ids": ["same", "same"], "embeddings": [[0.1, 0.2], [0.1, 0.2]], "metadatas": [{"source": "sample.pdf", "doc_type": "test"}] * 2}),
            (1, {"ids": ["doc_0"], "embeddings": [[0.1, 0.2]], "metadatas": [{"source": "sample.pdf"}]}),
            (1, {"ids": ["doc_0"], "embeddings": [[0.1, 0.2]], "metadatas": [{"source": "other.pdf", "doc_type": "test"}]}),
        ]
        for count, rows in invalid_rows:
            with self.subTest(count=count, rows=rows):
                collection = Mock()
                collection.count.return_value = count
                collection.get.return_value = rows
                client = Mock(); client.get_collection.return_value = collection
                with self.assertRaises(ManifestValidationError):
                    validate_staging_generation(
                        self.target, active_path=self.active, protected_roots=(), client_factory=Mock(return_value=client)
                    )
                self.assertTrue(self.target.exists())
                self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def _prepare_paged_generation(self, count, name):
        self.target = self.staging_parent / name
        self.build_valid_generation()
        manifest = self.read_manifest()
        manifest["chunk_count"] = count
        source = manifest["sources"][0]
        source["chunks_before_filter"] = count
        source["chunks_filtered"] = 0
        source["chunks_indexed"] = count
        _atomic_write_manifest(self.target, manifest)

    @staticmethod
    def _rows(start, end, *, ids=None, embeddings=None, metadatas=None):
        return {
            "ids": ids if ids is not None else [f"doc_{i}" for i in range(start, end)],
            "embeddings": embeddings if embeddings is not None else [[0.1, 0.2] for _ in range(start, end)],
            "metadatas": metadatas if metadatas is not None else [
                {"source": "sample.pdf", "doc_type": "test"} for _ in range(start, end)
            ],
        }

    def _validate_with_pages(self, count, batch_size, *, get_side_effect=None, count_side_effect=None):
        collection = Mock()
        collection.count.side_effect = count_side_effect or [count, count]
        if get_side_effect is None:
            get_side_effect = lambda *, limit, offset, include: self._rows(
                offset, min(offset + limit, count)
            )
        collection.get.side_effect = get_side_effect
        client = Mock()
        client.get_collection.return_value = collection
        factory = Mock(return_value=client)
        result = validate_staging_generation(
            self.target, active_path=self.active, protected_roots=(),
            client_factory=factory, batch_size=batch_size,
        )
        return result, collection, factory

    def test_pagination_handles_small_exact_partial_and_multiple_pages(self):
        for name, count, batch_size, offsets in (
            ("page-small", 2, 3, [0]),
            ("page-exact", 3, 3, [0]),
            ("page-partial", 4, 3, [0, 3]),
            ("page-multiple", 8, 3, [0, 3, 6]),
        ):
            with self.subTest(count=count, batch_size=batch_size):
                self._prepare_paged_generation(count, name)
                result, collection, _ = self._validate_with_pages(count, batch_size)
                self.assertEqual(result["validation_status"], "passed")
                self.assertEqual(result["validation_results"]["collection_count"], count)
                self.assertEqual(collection.count.call_count, 2)
                self.assertEqual(
                    [call.kwargs["offset"] for call in collection.get.call_args_list], offsets
                )
                self.assertTrue(all(
                    call.kwargs["limit"] == batch_size
                    and call.kwargs["include"] == ["embeddings", "metadatas"]
                    for call in collection.get.call_args_list
                ))

    def test_batch_size_must_be_positive_non_boolean_integer(self):
        self._prepare_paged_generation(1, "page-invalid-batch-size")
        factory = Mock()
        for batch_size in (True, False, 0, -1, 1.5, "2", None):
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(ValueError):
                    validate_staging_generation(
                        self.target, active_path=self.active, protected_roots=(),
                        client_factory=factory, batch_size=batch_size,
                    )
        factory.assert_not_called()
        self.assertEqual(self.read_manifest()["validation_status"], "pending")

    def test_duplicate_ids_across_pages_fail_and_record_failure(self):
        self._prepare_paged_generation(4, "page-duplicate-id")
        pages = [
            self._rows(0, 2),
            self._rows(2, 4, ids=["doc_1", "doc_3"]),
        ]
        collection = Mock()
        collection.count.side_effect = [4, 4]
        collection.get.side_effect = pages
        client = Mock(); client.get_collection.return_value = collection
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(),
                client_factory=Mock(return_value=client), batch_size=2,
            )
        self.assertEqual(collection.get.call_count, 2)
        self.assertEqual(self.read_manifest()["validation_status"], "failed")
        self.assertEqual(self.read_manifest()["validation_results"]["status"], "failed")

    def test_invalid_id_type_fails(self):
        self._prepare_paged_generation(1, "page-invalid-id")
        rows = self._rows(0, 1, ids=[7])
        with self.assertRaises(ManifestValidationError):
            self._validate_with_pages(1, 2, get_side_effect=lambda **kwargs: rows)
        self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def test_missing_or_mismatched_page_fields_fail(self):
        malformed_pages = (
            None,
            {"ids": "doc_0", "embeddings": [[0.1, 0.2]], "metadatas": [{"source": "sample.pdf", "doc_type": "test"}]},
            {"ids": ["doc_0"], "embeddings": None, "metadatas": [{"source": "sample.pdf", "doc_type": "test"}]},
            {"ids": ["doc_0"], "embeddings": [[0.1, 0.2]], "metadatas": None},
            {"ids": [], "embeddings": [[0.1, 0.2]], "metadatas": [{"source": "sample.pdf", "doc_type": "test"}]},
        )
        for index, rows in enumerate(malformed_pages):
            with self.subTest(page=index):
                self._prepare_paged_generation(1, f"page-malformed-{index}")
                with self.assertRaises(ManifestValidationError):
                    self._validate_with_pages(1, 2, get_side_effect=lambda **kwargs: rows)
                self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def test_embedding_dimension_numeric_and_finite_values_are_checked(self):
        invalid_vectors = (
            [[0.1]],
            [["not-a-number", 0.2]],
            [[float("nan"), 0.2]],
            [[float("inf"), 0.2]],
            [[True, 0.2]],
        )
        for index, vectors in enumerate(invalid_vectors):
            with self.subTest(vector=vectors):
                self._prepare_paged_generation(1, f"page-invalid-vector-{index}")
                rows = self._rows(0, 1, embeddings=vectors)
                with self.assertRaises(ManifestValidationError):
                    self._validate_with_pages(1, 2, get_side_effect=lambda **kwargs: rows)
                self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def test_metadata_and_source_reconciliation_are_checked(self):
        invalid_metadata = (
            [None],
            [{"source": "sample.pdf"}],
            [{"source": "sample.pdf", "doc_type": 5}],
            [{"source": "missing.pdf", "doc_type": "test"}],
        )
        for index, metadata in enumerate(invalid_metadata):
            with self.subTest(metadata=metadata):
                self._prepare_paged_generation(1, f"page-invalid-metadata-{index}")
                rows = self._rows(0, 1, metadatas=metadata)
                with self.assertRaises(ManifestValidationError):
                    self._validate_with_pages(1, 2, get_side_effect=lambda **kwargs: rows)
                self.assertEqual(self.read_manifest()["validation_status"], "failed")

        self._prepare_paged_generation(2, "page-source-count-mismatch")
        wrong_source_rows = self._rows(0, 2, metadatas=[
            {"source": "other.pdf", "doc_type": "test"},
            {"source": "other.pdf", "doc_type": "test"},
        ])
        with self.assertRaises(ManifestValidationError):
            self._validate_with_pages(2, 2, get_side_effect=lambda **kwargs: wrong_source_rows)
        self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def test_initial_and_final_collection_counts_must_match(self):
        self._prepare_paged_generation(2, "page-initial-count-mismatch")
        collection = Mock(); collection.count.return_value = 3
        client = Mock(); client.get_collection.return_value = collection
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(),
                client_factory=Mock(return_value=client), batch_size=2,
            )
        collection.get.assert_not_called()

        self._prepare_paged_generation(2, "page-final-count-change")
        with self.assertRaises(ManifestValidationError):
            self._validate_with_pages(2, 2, count_side_effect=[2, 3])
        self.assertEqual(self.read_manifest()["validation_status"], "failed")
        self.assertEqual(self.read_manifest()["validation_results"]["status"], "failed")

    def test_empty_collection_is_rejected(self):
        self._prepare_paged_generation(0, "page-empty-collection")
        manifest = self.read_manifest()
        manifest["source_document_count"] = 0
        manifest["sources"] = []
        manifest["source_processing_outcomes"] = {
            "pending": 0, "processed": 0, "skipped": 0, "failed": 0,
        }
        _atomic_write_manifest(self.target, manifest)
        collection = Mock(); collection.count.return_value = 0
        client = Mock(); client.get_collection.return_value = collection
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(),
                client_factory=Mock(return_value=client), batch_size=2,
            )
        collection.get.assert_not_called()
        self.assertEqual(self.read_manifest()["validation_status"], "failed")

    def test_empty_or_short_page_and_later_page_exception_fail_without_pass(self):
        for index, second_page in enumerate((self._rows(2, 2), self._rows(2, 3))):
            with self.subTest(page=index):
                self._prepare_paged_generation(4, f"page-short-{index}")
                collection = Mock(); collection.count.side_effect = [4, 4]
                collection.get.side_effect = [self._rows(0, 2), second_page]
                client = Mock(); client.get_collection.return_value = collection
                with self.assertRaises(ManifestValidationError):
                    validate_staging_generation(
                        self.target, active_path=self.active, protected_roots=(),
                        client_factory=Mock(return_value=client), batch_size=2,
                    )
                self.assertEqual(self.read_manifest()["validation_status"], "failed")
                self.assertEqual(self.read_manifest()["validation_results"]["status"], "failed")

        self._prepare_paged_generation(4, "page-later-exception")
        collection = Mock(); collection.count.side_effect = [4, 4]
        collection.get.side_effect = [self._rows(0, 2), RuntimeError("synthetic page failure")]
        client = Mock(); client.get_collection.return_value = collection
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(
                self.target, active_path=self.active, protected_roots=(),
                client_factory=Mock(return_value=client), batch_size=2,
            )
        self.assertEqual(collection.get.call_count, 2)
        self.assertEqual(self.read_manifest()["validation_status"], "failed")
        self.assertNotEqual(self.read_manifest()["validation_status"], "passed")

    def test_invalid_path_or_manifest_fails_before_chroma_initialization(self):
        factory = Mock()
        with self.assertRaises(StagingTargetError):
            validate_staging_generation(self.active, active_path=self.active, protected_roots=(), client_factory=factory)
        self.assertFalse(factory.called)

        empty_generation = self.staging_parent / "empty"
        empty_generation.mkdir()
        with self.assertRaises(ManifestValidationError):
            validate_staging_generation(empty_generation, active_path=self.active, protected_roots=(), client_factory=factory)
        self.assertFalse(factory.called)

    def test_source_inventory_hashes_relative_files_and_tracks_chunk_outcomes(self):
        from backend.index_builder import discover_source_paths, snapshot_source_files
        source_root = self.root / "sources"
        (source_root / "sample.pdf").write_bytes(b"test source")
        (source_root / "empty.txt").write_bytes(b"unclassified")
        (source_root / "unsupported.docx").write_bytes(b"other")
        self.assertEqual(discover_source_paths(source_root), ["empty.txt", "sample.pdf", "unsupported.docx"])
        snapshot = snapshot_source_files(source_root)
        self.assertEqual(set(snapshot), {"empty.txt", "sample.pdf", "unsupported.docx"})
        self.assertTrue(all(len(value) == 64 for value in snapshot.values()))
        (source_root / "sample.pdf").write_bytes(b"changed during processing")
        self.assertNotEqual(snapshot, snapshot_source_files(source_root))


class LegacyRebuildSafetyTests(unittest.TestCase):
    def test_legacy_rebuild_fails_closed_without_launching_ingestion(self):
        from fastapi import HTTPException
        from backend.app import rebuild_database

        with patch("subprocess.run") as run_process:
            with self.assertRaises(HTTPException) as raised:
                rebuild_database()
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, {"code": "database_rebuild_disabled"})
        run_process.assert_not_called()

    def test_legacy_clear_fails_closed_without_calling_provider(self):
        from fastapi import HTTPException
        from backend.app import clear_database

        with self.assertRaises(HTTPException) as raised:
            clear_database()
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, {"code": "database_clear_disabled"})


if __name__ == "__main__":
    unittest.main()
