import hashlib
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.generation_pointer import (
    ActiveGenerationPointer,
    GenerationPointerError,
    GenerationReference,
    PointerIntegrityError,
    PointerLockTimeoutError,
    PointerNotFoundError,
    PointerPathError,
    PointerSchemaError,
    PointerWriteError,
    StalePointerRevisionError,
    read_pointer,
    validate_generation_reference,
    validate_index_root,
    write_pointer,
)


def _writer_process(index_root, barrier, results):
    """Top-level target so Windows multiprocessing spawn can import it."""
    current = GenerationReference("gen-b", "generations/gen-b")
    previous = GenerationReference("gen-a", "generations/gen-a")
    candidate = ActiveGenerationPointer.create(
        revision=2, current=current, previous=previous,
    )
    try:
        barrier.wait(timeout=10)
        write_pointer(index_root, candidate, expected_revision=1, lock_timeout=5)
        results.put("written")
    except StalePointerRevisionError:
        results.put("stale")
    except Exception as exc:  # pragma: no cover - diagnostic from child process
        results.put(f"error:{type(exc).__name__}")


class GenerationPointerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.index_root = self.base / "index-root"
        self.generations = self.index_root / "generations"
        self.generations.mkdir(parents=True)
        self.gen_a = self.generations / "gen-a"
        self.gen_b = self.generations / "gen-b"
        self.gen_a.mkdir()
        self.gen_b.mkdir()
        self.ref_a = GenerationReference("gen-a", "generations/gen-a")
        self.ref_b = GenerationReference("gen-b", "generations/gen-b")
        self.extra_protected = self.base / "unrelated-stage"
        self.extra_protected.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def pointer(self, revision=1, current=None, previous=None, updated_at=None):
        return ActiveGenerationPointer.create(
            revision=revision,
            current=current or self.ref_a,
            previous=previous,
            updated_at=updated_at,
        )

    def write_initial(self):
        pointer = self.pointer()
        write_pointer(
            self.index_root, pointer, expected_revision=None,
            protected_roots=(self.extra_protected,),
        )
        return pointer

    def raw_payload(self, **updates):
        pointer = self.pointer()
        payload = {
            "schema_version": pointer.schema_version,
            "revision": pointer.revision,
            "current": {"generation_id": pointer.current.generation_id, "path": pointer.current.path},
            "previous": None,
            "updated_at": pointer.updated_at,
        }
        payload.update(updates)
        unsigned = dict(payload)
        payload["content_sha256"] = hashlib.sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return payload

    def put_payload(self, payload):
        (self.index_root / "active-generation.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def test_valid_pointer_round_trip(self):
        pointer = self.write_initial()
        loaded = read_pointer(self.index_root, protected_roots=(self.extra_protected,))
        self.assertEqual(loaded, pointer)
        self.assertEqual(loaded.current, self.ref_a)
        self.assertEqual(loaded.revision, 1)
        self.assertRegex(loaded.content_sha256, r"^[0-9a-f]{64}$")

    def test_missing_pointer_fails_without_fallback_or_temp_recovery(self):
        (self.index_root / ".active-generation.json.orphan.tmp").write_text("{}", encoding="utf-8")
        with self.assertRaises(PointerNotFoundError):
            read_pointer(self.index_root, protected_roots=(self.extra_protected,))

    def test_schema_version_missing_fields_and_types_are_rejected(self):
        invalid = (
            self.raw_payload(schema_version=2),
            self.raw_payload(schema_version=1.0),
            {key: value for key, value in self.raw_payload().items() if key != "previous"},
            self.raw_payload(revision=True),
            self.raw_payload(revision="1"),
            self.raw_payload(current={"generation_id": "gen-a", "path": "generations/gen-a", "extra": 1}),
            self.raw_payload(updated_at="not-a-timestamp"),
            self.raw_payload(updated_at="2026-11-12T12:00:00+05:30"),
        )
        for payload in invalid:
            with self.subTest(payload=payload):
                self.put_payload(payload)
                with self.assertRaises(GenerationPointerError):
                    read_pointer(self.index_root, protected_roots=(self.extra_protected,))

    def test_checksum_and_current_previous_consistency_are_checked(self):
        payload = self.raw_payload()
        payload["revision"] = 2
        self.put_payload(payload)
        with self.assertRaises(PointerIntegrityError):
            read_pointer(self.index_root, protected_roots=(self.extra_protected,))

        same_ref = {"generation_id": "gen-a", "path": "generations/gen-a"}
        payload = self.raw_payload(previous=same_ref)
        self.put_payload(payload)
        with self.assertRaises(PointerSchemaError):
            read_pointer(self.index_root, protected_roots=(self.extra_protected,))

    def test_generation_reference_id_and_path_must_match(self):
        for identifier, relative_path in (
            ("gen-b", "generations/gen-a"),
            ("gen-a", "C:/SCA-Indexes/generations/gen-a"),
            ("gen-a", "//server/share/gen-a"),
            ("gen-a", "generations/../gen-a"),
            ("gen-a", "generations\\gen-a"),
            ("gen-a", "generations//gen-a"),
        ):
            with self.subTest(path=relative_path):
                with self.assertRaises(GenerationPointerError):
                    GenerationReference(identifier, relative_path)

    def test_missing_generation_and_protected_root_overlap_are_rejected(self):
        missing = GenerationReference("missing", "generations/missing")
        with self.assertRaises(PointerPathError):
            validate_generation_reference(
                self.index_root, missing, protected_roots=(self.extra_protected,)
            )
        with self.assertRaises(PointerPathError):
            validate_index_root(
                self.index_root, protected_roots=(self.index_root / "generations" / "gen-a",)
            )
        with self.assertRaises(PointerPathError):
            validate_generation_reference(
                self.index_root, self.ref_a, protected_roots=(self.gen_a,)
            )

    def test_configured_active_database_path_is_protected(self):
        with self.assertRaises(PointerPathError):
            validate_generation_reference(
                self.index_root, self.ref_a, active_database_path=self.gen_a
            )

    def test_named_backup_rehearsal_staging_and_extra_roots_are_protected(self):
        checks = (
            {"backup_root": self.gen_a},
            {"restoration_rehearsal_root": self.gen_a},
            {"staging_roots": (self.gen_a,)},
            {"additional_protected_paths": (self.gen_a,)},
        )
        for options in checks:
            with self.subTest(options=options), self.assertRaises(PointerPathError):
                validate_generation_reference(self.index_root, self.ref_a, **options)

    def test_parent_child_overlap_is_rejected_but_sibling_prefix_is_not(self):
        nested_root = self.base / "nested-index"
        nested_generations = nested_root / "generations"
        nested_generations.mkdir(parents=True)
        nested_generation = nested_generations / "g1"
        nested_generation.mkdir()
        nested_ref = GenerationReference("g1", "generations/g1")
        with self.assertRaises(PointerPathError):
            validate_index_root(nested_root, additional_protected_paths=(nested_generation,))

        sibling_root = self.base / "index-root-sibling"
        (sibling_root / "generations").mkdir(parents=True)
        self.assertEqual(
            validate_index_root(sibling_root, additional_protected_paths=(self.index_root,)),
            sibling_root.resolve(),
        )

    def test_missing_or_unresolved_trusted_roots_fail_closed(self):
        with self.assertRaises(PointerPathError):
            validate_index_root(self.base / "does-not-exist")
        with self.assertRaises(PointerPathError):
            validate_index_root(self.index_root / "missing-child")

    @unittest.skipUnless(os.name == "nt", "Windows path case normalization is platform-specific")
    def test_windows_case_variants_of_protected_path_are_rejected(self):
        variant = Path(str(self.gen_a).swapcase())
        with self.assertRaises(PointerPathError):
            validate_generation_reference(
                self.index_root, self.ref_a, additional_protected_paths=(variant,)
            )

    def test_symlink_generation_is_rejected_when_supported(self):
        link = self.generations / "gen-link"
        try:
            link.symlink_to(self.gen_a, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"Directory symlinks are unavailable: {exc}")
        reference = GenerationReference("gen-link", "generations/gen-link")
        with self.assertRaises(PointerPathError):
            validate_generation_reference(
                self.index_root, reference, protected_roots=(self.extra_protected,)
            )

    def test_atomic_replacement_round_trip_and_previous_identity(self):
        self.write_initial()
        updated = self.pointer(revision=2, current=self.ref_b, previous=self.ref_a)
        written = write_pointer(
            self.index_root, updated, expected_revision=1,
            protected_roots=(self.extra_protected,),
        )
        self.assertEqual(written, updated)
        self.assertEqual(read_pointer(self.index_root, protected_roots=(self.extra_protected,)), updated)
        self.assertEqual(list(self.index_root.glob(".active-generation.json.*.tmp")), [])

    def test_stale_revision_preserves_existing_pointer(self):
        original = self.write_initial()
        original_bytes = (self.index_root / "active-generation.json").read_bytes()
        updated = self.pointer(revision=2, current=self.ref_b, previous=self.ref_a)
        with self.assertRaises(StalePointerRevisionError):
            write_pointer(
                self.index_root, updated, expected_revision=0,
                protected_roots=(self.extra_protected,),
            )
        self.assertEqual((self.index_root / "active-generation.json").read_bytes(), original_bytes)
        self.assertEqual(read_pointer(self.index_root, protected_roots=(self.extra_protected,)), original)
        self.assertEqual(list(self.index_root.glob(".active-generation.json.*.tmp")), [])

    def test_failed_write_fsync_and_replace_preserve_old_pointer_and_retain_temp(self):
        self.write_initial()
        original_bytes = (self.index_root / "active-generation.json").read_bytes()
        updated = self.pointer(revision=2, current=self.ref_b, previous=self.ref_a)
        failure_patches = ("os.write", "os.fsync", "os.replace")
        for target in failure_patches:
            with self.subTest(operation=target):
                with patch(f"backend.generation_pointer.{target}", side_effect=OSError("synthetic failure")):
                    with self.assertRaises(PointerWriteError):
                        write_pointer(
                            self.index_root, updated, expected_revision=1,
                            protected_roots=(self.extra_protected,),
                        )
                self.assertEqual((self.index_root / "active-generation.json").read_bytes(), original_bytes)
                self.assertTrue(list(self.index_root.glob(".active-generation.json.*.tmp")))

    def test_lock_timeout_is_bounded_and_reported(self):
        original = self.write_initial()
        with (
            patch("backend.generation_pointer._try_lock", return_value=False),
            patch("backend.generation_pointer.time.monotonic", side_effect=(10.0, 10.0, 10.0, 10.07)),
            patch("backend.generation_pointer.time.sleep") as sleep,
        ):
            with self.assertRaises(PointerLockTimeoutError):
                write_pointer(
                    self.index_root, self.pointer(revision=2, current=self.ref_b, previous=self.ref_a),
                    expected_revision=1, lock_timeout=0.06,
                )
            sleep.assert_called_once_with(0.05)
        self.assertEqual(read_pointer(self.index_root), original)

    def test_reparse_lock_path_is_rejected(self):
        external_lock = self.base / "outside-lock-target"
        external_lock.write_bytes(b"\0")
        link = self.index_root / ".active-generation.lock"
        try:
            link.symlink_to(external_lock)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"File symlinks are unavailable: {exc}")
        with self.assertRaises(PointerPathError):
            write_pointer(
                self.index_root, self.pointer(), expected_revision=None,
            )

    def test_lock_is_released_after_replace_failure(self):
        self.write_initial()
        updated = self.pointer(revision=2, current=self.ref_b, previous=self.ref_a)
        with patch("backend.generation_pointer.os.replace", side_effect=OSError("injected")):
            with self.assertRaises(PointerWriteError):
                write_pointer(self.index_root, updated, expected_revision=1)
        self.assertEqual(
            write_pointer(self.index_root, updated, expected_revision=1), updated,
        )

    def test_two_process_writers_with_same_revision_yield_one_success(self):
        self.write_initial()
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(2)
        results = context.Queue()
        processes = [
            context.Process(target=_writer_process, args=(str(self.index_root), barrier, results))
            for _ in range(2)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
                self.fail("Concurrent pointer writer did not terminate.")
            self.assertEqual(process.exitcode, 0)
        outcomes = sorted(results.get(timeout=2) for _ in processes)
        self.assertEqual(outcomes, ["stale", "written"])
        final = read_pointer(self.index_root)
        self.assertEqual(final.revision, 2)
        self.assertEqual(final.current, self.ref_b)
        self.assertEqual(final.previous, self.ref_a)
        self.assertTrue((self.index_root / ".active-generation.lock").exists())

    def test_orphan_temp_files_are_ignored_when_reading_pointer(self):
        pointer = self.write_initial()
        orphan = self.index_root / ".active-generation.json.interrupted.tmp"
        orphan.write_text("not a pointer", encoding="utf-8")
        self.assertEqual(read_pointer(self.index_root, protected_roots=(self.extra_protected,)), pointer)
        self.assertTrue(orphan.exists())


if __name__ == "__main__":
    unittest.main()
