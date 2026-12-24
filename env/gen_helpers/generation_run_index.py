"""Versioned directory-local index for exact generation split-file ownership."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from env.misc_helpers.data_read_and_write import generation_pair_transaction_has_pending_evidence
from env.misc_helpers.lock_manager import dir_lock
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles


GENERATION_RUN_INDEX_FILENAME = "generation_run_index.json"
GENERATION_RUN_INDEX_VERSION = 2
_PUBLICATION_PLATFORM = sys.platform

# This schema is deliberately independent from filename encoding.  Every field
# here can change generated semantic output and is therefore persisted run
# authority; runtime/output mechanics must not be added to it.
PERSISTED_GENERATION_IDENTITY_KEYS = (
    "domain",
    "dependency_option",
    "num_tasks_in_single_sequence",
    "num_sequences",
    "prop_succ_goals",
    "goal_selection_exponent",
    "goal_selection_dep_weight",
    "repla_goal_selection",
    "generation_limit_task",
    "generation_limit_taskseq",
    "failure_mode",
    "min_taskseq_gensuccprop",
    "generation_model",
    "temperature",
    "top_p",
    "max_completion_tokens",
    "manual_task_input",
    "manual_task_dir",
    "manual_task_file",
    "seed",
    "generation_type",
    "enforce_semantic_constraint_groups",
    "planner_model",
    "critic_model",
    "planner_max_retries",
)
_IDENTITY_STRING_FIELDS = {
    "domain", "dependency_option", "generation_model", "manual_task_dir",
    "manual_task_file", "generation_type",
}
_IDENTITY_OPTIONAL_STRING_FIELDS = {"planner_model", "critic_model"}
_IDENTITY_INT_FIELDS = {
    "num_tasks_in_single_sequence", "num_sequences", "generation_limit_task",
    "generation_limit_taskseq", "failure_mode", "max_completion_tokens", "seed",
}
_IDENTITY_OPTIONAL_INT_FIELDS = {"planner_max_retries"}
_IDENTITY_FLOAT_FIELDS = {
    "prop_succ_goals", "goal_selection_dep_weight", "min_taskseq_gensuccprop",
    "temperature", "top_p",
}
_IDENTITY_BOOL_FIELDS = {"repla_goal_selection", "manual_task_input", "enforce_semantic_constraint_groups"}
_POSITIVE_INFINITY = "+Infinity"
_NEGATIVE_INFINITY = "-Infinity"


def _open_directory_for_sync(path: str | Path) -> int:
    return os.open(path, os.O_RDONLY)


def _sync_published_directory(path: str | Path) -> None:
    """Durably publish the directory entry where the platform supports directory fsync.

    The legacy path-based Windows publisher relies on the flushed/fsynced temporary
    file plus atomic ``os.replace``. Directory fsync is not attempted or claimed
    there. Descriptor-bound backfill has no equivalent Windows primitive and fails
    closed before publication; cross-file crash recovery remains a Plan 3 concern.
    """
    if _PUBLICATION_PLATFORM.startswith("win"):
        return
    directory_fd = _open_directory_for_sync(path)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


GenerationRunDirectory = str | Path | GenerationDirectoryHandles


def _run_display_path(run_dir: GenerationRunDirectory) -> Path:
    return run_dir.run_path if isinstance(run_dir, GenerationDirectoryHandles) else Path(run_dir)


def require_owned_regular_file(run_dir: GenerationRunDirectory, path: str | Path, *, label: str) -> Path:
    if isinstance(run_dir, GenerationDirectoryHandles):
        return run_dir.require_run_regular_file(Path(path).name, label=label)
    run_path = Path(run_dir)
    candidate = Path(path)
    try:
        mode = candidate.lstat().st_mode
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} does not exist: {candidate}") from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"{label} must be a regular file and not a symlink: {candidate}")
    if candidate.resolve().parent != run_path.resolve():
        raise ValueError(f"{label} must be owned by generation directory {run_path}")
    return candidate


def _validate_identity_payload(payload: Mapping[str, Any]) -> None:
    expected_keys = set(PERSISTED_GENERATION_IDENTITY_KEYS)
    if set(payload) != expected_keys:
        raise ValueError("generation run index identity has invalid schema")
    if _normalize_identity_values(payload) != dict(payload):
        raise ValueError("generation run index identity is not canonically normalized")


def _normalize_identity_values(source: Mapping[str, Any]) -> dict[str, Any]:
    values = dict(source)
    if "generation_model" not in values and "gpt_model" in values:
        values["generation_model"] = values["gpt_model"]
    missing = [key for key in PERSISTED_GENERATION_IDENTITY_KEYS if key not in values]
    if missing:
        raise ValueError(
            "generation identity is missing persisted semantic keys: " + ", ".join(missing)
        )
    if values["generation_type"] != "future_aware":
        values["planner_model"] = None
        values["critic_model"] = None
        values["planner_max_retries"] = None
    normalized: dict[str, Any] = {}
    for key in PERSISTED_GENERATION_IDENTITY_KEYS:
        value = values[key]
        if key in _IDENTITY_STRING_FIELDS:
            if type(value) is not str:
                raise ValueError(f"generation identity field {key!r} has invalid type")
        elif key in _IDENTITY_OPTIONAL_STRING_FIELDS:
            if value is not None and type(value) is not str:
                raise ValueError(f"generation identity field {key!r} has invalid type")
        elif key in _IDENTITY_INT_FIELDS:
            if type(value) is not int:
                raise ValueError(f"generation identity field {key!r} has invalid type")
        elif key in _IDENTITY_OPTIONAL_INT_FIELDS:
            if value is not None and type(value) is not int:
                raise ValueError(f"generation identity field {key!r} has invalid type")
        elif key in _IDENTITY_FLOAT_FIELDS:
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise ValueError(f"generation identity field {key!r} must be finite numeric")
            value = float(value)
        elif key in _IDENTITY_BOOL_FIELDS:
            if type(value) is not bool:
                raise ValueError(f"generation identity field {key!r} has invalid type")
        elif key == "goal_selection_exponent":
            if value in {_POSITIVE_INFINITY, _NEGATIVE_INFINITY}:
                pass
            elif type(value) in (int, float):
                numeric = float(value)
                if math.isnan(numeric):
                    raise ValueError("generation identity goal selection exponent cannot be NaN")
                value = _POSITIVE_INFINITY if numeric == math.inf else _NEGATIVE_INFINITY if numeric == -math.inf else numeric
            else:
                raise ValueError("generation identity goal selection exponent has invalid type")
        normalized[key] = value
    if normalized["dependency_option"] not in {"required", "full", "random"}:
        raise ValueError("generation identity dependency_option is invalid")
    if normalized["generation_type"] not in {"legacy", "future_aware", "interactive"}:
        raise ValueError("generation identity generation_type is invalid")
    if normalized["failure_mode"] not in {0, 1, 2}:
        raise ValueError("generation identity failure_mode is invalid")
    return normalized


@dataclass(frozen=True)
class GenerationRunIdentityKey:
    canonical_json: str
    digest: str

    @property
    def payload(self) -> dict[str, Any]:
        value = json.loads(self.canonical_json)
        if not isinstance(value, dict):
            raise ValueError("canonical generation identity must be a JSON object")
        return value


@dataclass(frozen=True)
class GenerationRunIndexEntry:
    identity: GenerationRunIdentityKey
    tasks_filename: str
    tasks_info_filename: str


def _canonicalize_json_object(payload: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(
            dict(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("generation identity must contain canonical JSON values") from exc
    decoded = json.loads(canonical)
    if not isinstance(decoded, dict):
        raise ValueError("generation identity must be a JSON object")
    return canonical


def build_generation_run_identity_key(
    source: Namespace | Mapping[str, Any],
) -> GenerationRunIdentityKey:
    values = dict(source) if isinstance(source, Mapping) else vars(source)
    canonical_json = _canonicalize_json_object(_normalize_identity_values(values))
    return GenerationRunIdentityKey(
        canonical_json=canonical_json,
        digest=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
    )


def _validate_basename(filename: str, *, field: str) -> None:
    path = Path(filename)
    if (
        not filename
        or path.is_absolute()
        or path.name != filename
        or "/" in filename
        or "\\" in filename
        or filename in {".", ".."}
    ):
        raise ValueError(f"{field} must be a directory-local basename")


def _validate_entries(
    run_dir: GenerationRunDirectory,
    entries: Sequence[GenerationRunIndexEntry],
    *,
    require_files: bool,
) -> list[GenerationRunIndexEntry]:
    seen_digests: set[str] = set()
    seen_identities: set[str] = set()
    filename_owners: dict[str, str] = {}
    validated: list[GenerationRunIndexEntry] = []
    for entry in entries:
        expected_digest = hashlib.sha256(
            entry.identity.canonical_json.encode("utf-8")
        ).hexdigest()
        if entry.identity.digest != expected_digest:
            raise ValueError("generation run index identity digest disagreement")
        canonical_json = _canonicalize_json_object(entry.identity.payload)
        _validate_identity_payload(entry.identity.payload)
        if canonical_json != entry.identity.canonical_json:
            raise ValueError("generation run index identity is not canonical")
        if entry.identity.digest in seen_digests or canonical_json in seen_identities:
            raise ValueError("generation run index contains duplicate identity mapping")
        seen_digests.add(entry.identity.digest)
        seen_identities.add(canonical_json)
        for field, filename in (
            ("tasks_filename", entry.tasks_filename),
            ("tasks_info_filename", entry.tasks_info_filename),
        ):
            _validate_basename(filename, field=field)
            owner = filename_owners.get(filename)
            if owner is not None and owner != entry.identity.digest:
                raise ValueError(
                    f"generation run index filename {filename!r} is claimed by multiple identities"
                )
            filename_owners[filename] = entry.identity.digest
            if require_files:
                require_owned_regular_file(
                    run_dir,
                    _run_display_path(run_dir) / filename,
                    label="generation run index sibling",
                )
        if entry.tasks_filename == entry.tasks_info_filename:
            raise ValueError("generation run index pair filenames must be distinct")
        validated.append(entry)
    return sorted(validated, key=lambda item: item.identity.digest)


def _entry_document(entry: GenerationRunIndexEntry) -> dict[str, Any]:
    return {
        "identity_digest": entry.identity.digest,
        "identity": entry.identity.payload,
        "tasks_filename": entry.tasks_filename,
        "tasks_info_filename": entry.tasks_info_filename,
    }


def generation_run_index_bytes(
    run_dir: GenerationRunDirectory,
    entries: Sequence[GenerationRunIndexEntry],
    *,
    require_files: bool = True,
) -> bytes:
    """Validate and serialize complete index state for later transactional use."""
    validated = _validate_entries(run_dir, entries, require_files=require_files)
    document = {
        "version": GENERATION_RUN_INDEX_VERSION,
        "entries": [_entry_document(entry) for entry in validated],
    }
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _atomic_publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        require_owned_regular_file(path.parent, path, label="generation run index")
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        _sync_published_directory(path.parent)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _atomic_publish_run_entry(
    run_dir: GenerationRunDirectory, name: str, data: bytes
) -> Path:
    if isinstance(run_dir, GenerationDirectoryHandles):
        if run_dir.run_entry_exists(name):
            run_dir.require_run_regular_file(name, label="generation run index")
        run_dir.atomic_write_run_bytes(name, data)
        return run_dir.run_path / name
    path = Path(run_dir) / name
    _atomic_publish(path, data)
    return path


def _publish_generation_run_index_locked(
    run_dir: GenerationRunDirectory,
    entries: Sequence[GenerationRunIndexEntry],
    *,
    require_files: bool = True,
) -> Path:
    data = generation_run_index_bytes(run_dir, entries, require_files=require_files)
    return _atomic_publish_run_entry(run_dir, GENERATION_RUN_INDEX_FILENAME, data)


def publish_generation_run_index(
    run_dir: str | Path,
    entries: Sequence[GenerationRunIndexEntry],
    *,
    require_files: bool = True,
) -> Path:
    with dir_lock(run_dir):
        from env.gen_helpers.generation_persistence import (
            _recover_generation_pair_transaction_locked,
        )

        _recover_generation_pair_transaction_locked(run_dir)
        return _publish_generation_run_index_locked(
            run_dir, entries, require_files=require_files
        )


def generation_run_index_entries_from_bytes(
    run_dir: GenerationRunDirectory,
    data: bytes,
    *,
    require_files: bool = True,
) -> list[GenerationRunIndexEntry]:
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("generation run index bytes are corrupt") from exc
    if not isinstance(document, dict) or set(document) != {"version", "entries"}:
        raise ValueError("generation run index has invalid schema")
    if type(document["version"]) is not int or document["version"] != GENERATION_RUN_INDEX_VERSION:
        raise ValueError("generation run index has unsupported version")
    raw_entries = document["entries"]
    if not isinstance(raw_entries, list):
        raise ValueError("generation run index entries must be a list")
    entries: list[GenerationRunIndexEntry] = []
    for raw in raw_entries:
        if not isinstance(raw, dict) or set(raw) != {
            "identity_digest",
            "identity",
            "tasks_filename",
            "tasks_info_filename",
        }:
            raise ValueError("generation run index entry has invalid schema")
        if not isinstance(raw["identity"], dict):
            raise ValueError("generation run index identity must be an object")
        if not all(
            isinstance(raw[key], str)
            for key in ("identity_digest", "tasks_filename", "tasks_info_filename")
        ):
            raise ValueError("generation run index entry fields have invalid types")
        canonical_json = _canonicalize_json_object(raw["identity"])
        entries.append(
            GenerationRunIndexEntry(
                GenerationRunIdentityKey(canonical_json, raw["identity_digest"]),
                raw["tasks_filename"],
                raw["tasks_info_filename"],
            )
        )
    return _validate_entries(run_dir, entries, require_files=require_files)


def read_generation_run_index(
    run_dir: GenerationRunDirectory,
    *,
    require_files: bool = True,
) -> list[GenerationRunIndexEntry]:
    run_path = _run_display_path(run_dir)
    index_path = run_path / GENERATION_RUN_INDEX_FILENAME
    require_owned_regular_file(run_dir, index_path, label="generation run index")
    try:
        data = (
            run_dir.read_run_bytes(GENERATION_RUN_INDEX_FILENAME)
            if isinstance(run_dir, GenerationDirectoryHandles)
            else index_path.read_bytes()
        )
    except OSError as exc:
        raise ValueError(f"generation run index is corrupt: {index_path}") from exc
    return generation_run_index_entries_from_bytes(
        run_dir, data, require_files=require_files
    )


def _resolve_generation_run_index_entry_locked(
    run_dir: GenerationRunDirectory,
    identity: GenerationRunIdentityKey,
    *,
    require_files: bool = True,
) -> GenerationRunIndexEntry:
    matches = [
        entry
        for entry in read_generation_run_index(run_dir, require_files=require_files)
        if entry.identity.digest == identity.digest
        and entry.identity.canonical_json == identity.canonical_json
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"generation run index has no exact identity mapping for {identity.digest}"
        )
    return matches[0]


def resolve_generation_run_index_entry(
    run_dir: str | Path,
    identity: GenerationRunIdentityKey,
    *,
    require_files: bool = True,
) -> GenerationRunIndexEntry:
    """Recover interrupted pair state, then resolve one exact mapping."""
    from env.gen_helpers.generation_persistence import (
        recover_generation_pair_transaction,
    )

    while True:
        recover_generation_pair_transaction(run_dir)
        with dir_lock(run_dir, read_only=True):
            if generation_pair_transaction_has_pending_evidence(run_dir):
                continue
            return _resolve_generation_run_index_entry_locked(
                run_dir, identity, require_files=require_files
            )


def _register_generation_run_pair_locked(
    run_dir: str | Path,
    identity: GenerationRunIdentityKey,
    tasks_filename: str,
    tasks_info_filename: str,
) -> Path:
    run_path = Path(run_dir)
    index_path = run_path / GENERATION_RUN_INDEX_FILENAME
    entries = read_generation_run_index(run_path) if index_path.exists() else []
    entries = [entry for entry in entries if entry.identity.digest != identity.digest]
    entries.append(
        GenerationRunIndexEntry(identity, tasks_filename, tasks_info_filename)
    )
    return _publish_generation_run_index_locked(run_path, entries)


def register_generation_run_pair(
    run_dir: str | Path,
    identity: GenerationRunIdentityKey,
    tasks_filename: str,
    tasks_info_filename: str,
) -> Path:
    with dir_lock(run_dir):
        from env.gen_helpers.generation_persistence import (
            _recover_generation_pair_transaction_locked,
        )

        _recover_generation_pair_transaction_locked(run_dir)
        return _register_generation_run_pair_locked(
            run_dir, identity, tasks_filename, tasks_info_filename
        )
