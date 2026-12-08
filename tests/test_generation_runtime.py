import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from backend.generation_manager import ResolutionRequirements, resolve_active_generation
from backend.generation_pointer import ActiveGenerationPointer, GenerationReference, write_pointer
from backend.generation_runtime import (
    GenerationHandle,
    GenerationRuntimeBuildError,
    LoadedEmbeddingIdentity,
    RuntimeRequirements,
    build_generation_handle,
)


class ArrayLike:
    """Small NumPy-like fixture: sized and iterable but not a Sequence."""

    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __iter__(self):
        return iter(self.values)


class GenerationRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.index_root = self.base / "index-root"
        self.generation_path = self.index_root / "generations" / "runtime-gen"
        chroma_path = self.generation_path / "chroma"
        chroma_path.mkdir(parents=True)
        (chroma_path / "chroma.sqlite3").write_bytes(b"synthetic persistence marker; not a database")
        self.generation_id = "runtime-gen"
        self.collection_name = "synthetic_collection"
        self.model_id = "synthetic-model"
        self.model_revision = "revision-abc"
        self.dimension = 3
        self.count = 2
        self.legacy_path = self.base / "legacy-vector-db"
        self.backup_path = self.base / "synthetic-backups"
        self.rehearsal_path = self.base / "synthetic-rehearsal"
        for path in (self.legacy_path, self.backup_path, self.rehearsal_path):
            path.mkdir()
        self.requirements = RuntimeRequirements(
            collection_name=self.collection_name,
            embedding_model_identifier=self.model_id,
            embedding_model_revision=self.model_revision,
            embedding_dimension=self.dimension,
            metadata_schema_version=1,
            active_database_path=self.legacy_path,
            protected_roots=(self.legacy_path, self.backup_path, self.rehearsal_path),
            backup_root=self.backup_path,
            restoration_rehearsal_root=self.rehearsal_path,
        )
        self.write_manifest()
        (self.index_root / "generations").mkdir(parents=True, exist_ok=True)
        reference = GenerationReference(self.generation_id, "generations/runtime-gen")
        pointer = ActiveGenerationPointer.create(revision=1, current=reference)
        write_pointer(self.index_root, pointer, expected_revision=None)
        resolution = resolve_active_generation(
            self.index_root,
            ResolutionRequirements(
                collection_name=self.collection_name,
                embedding_model_identifier=self.model_id,
                embedding_model_revision=self.model_revision,
                embedding_dimension=self.dimension,
                metadata_schema_version=1,
            ),
            active_database_path=self.legacy_path,
            backup_root=self.backup_path,
            restoration_rehearsal_root=self.rehearsal_path,
        )
        self.descriptor = resolution.descriptor
        self.assertIsNotNone(self.descriptor)
        self.pointer_bytes = (self.index_root / "active-generation.json").read_bytes()
        self.manifest_path = self.generation_path / "manifest.json"
        self.manifest_bytes = self.manifest_path.read_bytes()
        self.events = []

        self.embedding = SimpleNamespace(embed_query=Mock(return_value=[0.1, 0.2, 0.3]))
        self.collection = Mock()
        self.collection.id = "collection-id-1"
        self.collection.count.return_value = self.count
        self.collection.get.return_value = {
            "ids": ["id-1", "id-2"],
            "embeddings": ArrayLike([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            "metadatas": [
                {"source": "synthetic/source.txt", "doc_type": "synthetic"},
                {"source": "synthetic/source.txt", "doc_type": "synthetic"},
            ],
        }
        self.client = Mock()
        self.client.get_collection.return_value = self.collection
        self.vector_store = SimpleNamespace(
            _client=self.client,
            _collection=SimpleNamespace(id=self.collection.id),
            _embedding_function=self.embedding,
        )
        self.router = SimpleNamespace(
            vectorstore=self.vector_store,
            retriever=SimpleNamespace(vectorstore=self.vector_store),
        )

        def embedding_factory(**kwargs):
            self.events.append(("embedding_factory", kwargs))
            return self.embedding

        def embedding_inspector(embedding):
            self.events.append(("embedding_inspector", embedding))
            return LoadedEmbeddingIdentity(self.model_id, self.model_revision)

        def chroma_factory(path):
            self.events.append(("chroma_factory", path))
            return self.client

        def vectorstore_factory(**kwargs):
            self.events.append(("vector_store_factory", kwargs))
            return self.vector_store

        def router_factory(store, descriptor):
            self.events.append(("router_factory", store, descriptor))
            return self.router

        self.factories = {
            "embedding_factory": embedding_factory,
            "embedding_inspector": embedding_inspector,
            "chroma_client_factory": chroma_factory,
            "vector_store_factory": vectorstore_factory,
            "router_factory": router_factory,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self):
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        return {
            "schema_version": 2,
            "generation_id": self.generation_id,
            "created_at": now,
            "updated_at": now,
            "build_status": "succeeded",
            "processing_status": "succeeded",
            "validation_status": "passed",
            "collection_name": self.collection_name,
            "source_document_count": 1,
            "chunk_count": self.count,
            "chunking": {"schema_version": 1, "implementation": "synthetic"},
            "embedding": {
                "model_identifier": self.model_id,
                "model_revision": self.model_revision,
                "dimension": self.dimension,
            },
            "chroma_version": "synthetic-test-only",
            "metadata_schema_version": 1,
            "sources": [{
                "path": "synthetic/source.txt",
                "sha256": "a" * 64,
                "classification": "synthetic",
                "status": "processed",
                "outcome_code": "processed",
                "chunks_before_filter": self.count,
                "chunks_filtered": 0,
                "chunks_indexed": self.count,
                "failure_code": None,
            }],
            "source_processing_outcomes": {"pending": 0, "processed": 1, "skipped": 0, "failed": 0},
            "validation_results": {
                "collection_exists": True,
                "collection_count": self.count,
                "embedding_dimension": self.dimension,
                "ids_unique": True,
                "metadata_valid": True,
                "source_coverage_valid": True,
                "completed_at": now,
            },
            "failure": None,
        }

    def write_manifest(self):
        path = self.generation_path / "manifest.json"
        path.write_text(json.dumps(self.manifest()), encoding="utf-8")
        return path

    def build(self, **overrides):
        args = dict(self.factories)
        args.update(overrides)
        return build_generation_handle(self.descriptor, self.requirements, **args)

    def test_success_constructs_one_generation_bound_handle_in_order(self):
        handle = self.build()
        self.assertIsInstance(handle, GenerationHandle)
        self.assertEqual(handle.descriptor, self.descriptor)
        self.assertEqual(handle.verified_model_revision, self.model_revision)
        self.assertEqual(handle.verified_embedding_dimension, self.dimension)
        self.assertTrue(handle.readiness.ready)
        self.assertEqual([event[0] for event in self.events], [
            "embedding_factory", "embedding_inspector", "chroma_factory",
            "vector_store_factory", "router_factory",
        ])
        self.assertEqual(self.events[0][1]["local_files_only"], True)
        self.assertEqual(self.events[2][1], self.generation_path / "chroma")
        self.client.get_collection.assert_called_once_with(name=self.collection_name)
        self.collection.get.assert_called_once_with(
            limit=2, offset=0, include=["embeddings", "metadatas"],
        )
        vector_kwargs = self.events[3][1]
        self.assertIs(vector_kwargs["client"], self.client)
        self.assertIs(vector_kwargs["embedding_function"], self.embedding)
        self.assertFalse(vector_kwargs["create_collection_if_not_exists"])
        self.assertEqual(handle.router.vectorstore, handle.vector_store)

    def test_success_and_failure_leave_pointer_and_manifest_bytes_unchanged(self):
        self.build()
        self.assertEqual((self.index_root / "active-generation.json").read_bytes(), self.pointer_bytes)
        self.assertEqual(self.manifest_path.read_bytes(), self.manifest_bytes)
        self.client.get_collection.side_effect = RuntimeError("synthetic collection failure")
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build()
        self.assertEqual((self.index_root / "active-generation.json").read_bytes(), self.pointer_bytes)
        self.assertEqual(self.manifest_path.read_bytes(), self.manifest_bytes)

    def test_changed_manifest_after_resolution_fails_before_factory_calls(self):
        changed = self.manifest()
        changed["collection_name"] = "changed-after-resolution"
        self.manifest_path.write_text(json.dumps(changed), encoding="utf-8")
        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            self.build()
        self.assertIn("changed after descriptor resolution", str(caught.exception.original_exception))
        self.assertEqual(self.events, [])

    def test_invalid_requirements_fail_before_dependency_factories(self):
        for kwargs in (
            {"embedding_model_revision": "unknown"},
            {"embedding_dimension": 0},
            {"sample_size": True},
        ):
            values = {
                "collection_name": self.collection_name,
                "embedding_model_identifier": self.model_id,
                "embedding_model_revision": self.model_revision,
                "embedding_dimension": self.dimension,
                "metadata_schema_version": 1,
                "active_database_path": self.legacy_path,
            }
            values.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RuntimeRequirements(**values)
        self.assertEqual(self.events, [])

    def test_invalid_descriptor_fails_before_factories(self):
        invalid = SimpleNamespace(generation_id="wrong", generation_path=self.generation_path)
        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            build_generation_handle(
                invalid, self.requirements, **self.factories,
            )
        self.assertEqual(caught.exception.original_exception.__class__, ValueError)
        self.assertEqual(self.events, [])

    def test_active_database_overlap_fails_before_factories(self):
        self.requirements = RuntimeRequirements(
            collection_name=self.collection_name,
            embedding_model_identifier=self.model_id,
            embedding_model_revision=self.model_revision,
            embedding_dimension=self.dimension,
            metadata_schema_version=1,
            active_database_path=self.generation_path / "chroma",
            backup_root=self.backup_path,
            restoration_rehearsal_root=self.rehearsal_path,
        )
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build()
        self.assertEqual(self.events, [])

    def test_missing_chroma_persistence_marker_fails_before_factories(self):
        (self.generation_path / "chroma" / "chroma.sqlite3").unlink()
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build()
        self.assertEqual(self.events, [])

    def test_model_loading_failure_propagates_without_handle(self):
        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            self.build(embedding_factory=Mock(side_effect=RuntimeError("model load failed")))
        self.assertEqual(str(caught.exception.original_exception), "model load failed")
        self.assertFalse(any(check.name == "collection_count" for check in caught.exception.completed_checks))

    def test_actual_model_revision_mismatch_fails_before_chroma(self):
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build(embedding_inspector=Mock(return_value=LoadedEmbeddingIdentity(self.model_id, "wrong-revision")))
        self.client.get_collection.assert_not_called()

    def test_embedding_probe_dimension_mismatch_fails_before_chroma(self):
        embedding = SimpleNamespace(embed_query=Mock(return_value=[0.1, 0.2]))
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build(
                embedding_factory=lambda **_: embedding,
                embedding_inspector=lambda _: LoadedEmbeddingIdentity(self.model_id, self.model_revision),
            )
        self.client.get_collection.assert_not_called()

    def test_chroma_open_collection_count_and_sample_failures_do_not_return_handle(self):
        cases = (
            {"chroma_client_factory": Mock(side_effect=RuntimeError("open failed"))},
            {"get_collection_error": RuntimeError("collection missing")},
            {"collection_count": 99},
            {"sample": {"ids": ["id"], "embeddings": [], "metadatas": []}},
            {"sample": {"ids": ["id"], "embeddings": [[1, 2]], "metadatas": [{"source": "x", "doc_type": "x"}]}},
            {"sample": {"ids": ["id"], "embeddings": [[1, 2, 3]], "metadatas": [{"source": "x"}]}},
        )
        for case in cases:
            with self.subTest(case=case):
                self.client.get_collection.side_effect = case.get("get_collection_error")
                self.collection.count.return_value = case.get("collection_count", self.count)
                if "sample" in case:
                    self.collection.get.return_value = case["sample"]
                else:
                    self.collection.get.return_value = {
                        "ids": ["id-1", "id-2"],
                        "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                        "metadatas": [
                            {"source": "synthetic/source.txt", "doc_type": "synthetic"},
                            {"source": "synthetic/source.txt", "doc_type": "synthetic"},
                        ],
                    }
                with self.assertRaises(GenerationRuntimeBuildError):
                    self.build(**{
                        key: value for key, value in case.items()
                        if key == "chroma_client_factory"
                    })

    def test_vector_store_and_router_ownership_are_enforced(self):
        wrong_store = SimpleNamespace(
            _client=object(), _collection=self.collection,
            _embedding_function=self.embedding,
        )
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build(vector_store_factory=lambda **_: wrong_store)
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build(router_factory=lambda _store, _descriptor: SimpleNamespace(vectorstore=object()))
        with self.assertRaises(GenerationRuntimeBuildError):
            self.build(router_factory=lambda store, _descriptor: SimpleNamespace(
                vectorstore=store, retriever=SimpleNamespace(vectorstore=object()),
            ))

    def test_vector_store_factory_failure_cleans_prior_resources(self):
        cleaned = []
        callbacks = {
            name: lambda _resource, resource_name=name: cleaned.append(resource_name)
            for name in ("embedding", "client", "collection")
        }
        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            self.build(
                vector_store_factory=Mock(side_effect=RuntimeError("vector store failed")),
                cleanup_callbacks=callbacks,
            )
        self.assertEqual(str(caught.exception.original_exception), "vector store failed")
        self.assertEqual(cleaned, ["collection", "client", "embedding"])

    def test_runtime_module_does_not_import_live_integrations(self):
        import subprocess
        import sys

        check = (
            "import sys; import backend.generation_runtime; "
            "blocked=('chromadb','langchain_chroma','langchain_huggingface',"
            "'sentence_transformers','backend.app'); "
            "raise SystemExit(1 if any(name in sys.modules for name in blocked) else 0)"
        )
        result = subprocess.run(
            [sys.executable, "-c", check], capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cleanup_runs_in_reverse_order_and_preserves_original_failure(self):
        cleanup_order = []
        callbacks = {
            name: (lambda _resource, resource_name=name: cleanup_order.append(resource_name))
            for name in ("embedding", "client", "collection", "vector_store", "router")
        }
        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            self.build(
                router_factory=Mock(side_effect=RuntimeError("original router failure")),
                cleanup_callbacks=callbacks,
            )
        self.assertEqual(str(caught.exception.original_exception), "original router failure")
        self.assertEqual(cleanup_order, ["vector_store", "collection", "client", "embedding"])

    def test_cleanup_failure_does_not_hide_original_construction_failure(self):
        def failed_cleanup(_resource):
            raise RuntimeError("cleanup failure")

        with self.assertRaises(GenerationRuntimeBuildError) as caught:
            self.build(
                router_factory=Mock(side_effect=ValueError("router construction error")),
                cleanup_callbacks={"vector_store": failed_cleanup},
            )
        self.assertIsInstance(caught.exception.original_exception, ValueError)
        self.assertEqual(len(caught.exception.cleanup_errors), 1)
        self.assertEqual(str(caught.exception.cleanup_errors[0]), "cleanup failure")


if __name__ == "__main__":
    unittest.main()
