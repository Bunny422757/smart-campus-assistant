"""Explicit record-schema dispatch shared by building and runtime sampling."""
from collections import Counter
from collections.abc import Mapping
from backend.metadata_contract import validate_record_metadata, normalize_source_path

SUPPORTED_METADATA_SCHEMAS = frozenset({1, 2})


def require_metadata_schema(version):
    if type(version) is not int or version not in SUPPORTED_METADATA_SCHEMAS:
        raise ValueError("Unsupported metadata schema version.")
    return version


def validate_metadata_source(metadata, version):
    require_metadata_schema(version)
    if not isinstance(metadata, Mapping):
        raise ValueError("Record metadata must be a mapping.")
    if version == 2:
        return validate_record_metadata(metadata)["source_path"]
    if "source_path" in metadata or (
        "record_schema_version" in metadata
        and (type(metadata["record_schema_version"]) is not int or metadata["record_schema_version"] != 1)
    ):
        raise ValueError("Record metadata contradicts schema v1.")
    if not isinstance(metadata.get("source"), str) or not metadata["source"]:
        raise ValueError("Schema v1 requires source.")
    if not isinstance(metadata.get("doc_type"), str) or not metadata["doc_type"]:
        raise ValueError("Schema v1 requires doc_type.")
    return normalize_source_path(metadata["source"].replace("\\", "/"))


def validate_document_set(documents, version, expected_sources=None):
    """Validate every record before a caller performs any filesystem writes."""
    require_metadata_schema(version)
    if not documents:
        raise ValueError("A nonempty record set is required.")
    counts = Counter(validate_metadata_source(document.metadata, version) for document in documents)
    if expected_sources is not None and dict(counts) != dict(expected_sources):
        raise ValueError("Record source counts do not match the manifest inventory.")
    return dict(counts)
