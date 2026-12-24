"""Persistence helpers for generation handler state."""

import asyncio
import copy
import hashlib
import json
import logging
import os
import stat
import uuid
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Optional, Sequence, TypeVar

from env.gen_helpers.generation_costs import _merge_generation_cost_summaries
from env.gen_helpers.generation_directory_handles import (
    GENERATION_PAIR_BACKUP_ROOT,
    GenerationDirectoryHandles,
)
from env.gen_helpers.generation_run_index import (
    GENERATION_RUN_INDEX_FILENAME,
    GenerationRunIndexEntry,
    GenerationRunIdentityKey,
    build_generation_run_identity_key,
    generation_run_index_entries_from_bytes,
    generation_run_index_bytes,
    _publish_generation_run_index_locked,
    read_generation_run_index,
    require_owned_regular_file,
)
from env.gen_helpers.generation_repair import (
    InvalidRepairOutcomeMetadata,
    validate_repair_outcome_metadata,
)
from env.misc_helpers.data_read_and_write import (
    PAIR_TRANSACTION_MANIFEST_FILENAME,
    PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX,
    PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX,
    build_generation_split_documents,
    fsync_directory,
    generation_pair_transaction_has_pending_evidence,
    generation_pair_transaction_manifest_temp_entries,
    is_generation_tasks_document,
    is_generation_tasks_info_document,
    replace_and_fsync,
    unlink_and_fsync,
    write_generation_split_state,
    write_fsynced_bytes,
)
from env.misc_helpers.arg_encoding import LoadedRun
from env.misc_helpers.lock_manager import dir_lock
from env.misc_helpers.gen_cost_tracking import (
    GenerationCostSummary,
    GenerationCostTracker,
    refresh_cost_markdown,
    write_cost_run_json,
)
from env.variables import GEN_KEYS


SEEN_SEQUENCE_KEYS_STATE_KEY = GEN_KEYS.SEEN_SEQUENCE_KEYS

_PERSISTENCE_LOCKS: dict[str, asyncio.Lock] = {}

PAIR_TRANSACTION_VERSION = 2

TValidationArtifact = TypeVar("TValidationArtifact")


@dataclass(frozen=True)
class CommittedGenerationPairView:
    """One isolated pair reread inside the lock-owned transaction boundary."""

    task_path: Path
    task_info_path: Path
    scope_id: str
    identity: GenerationRunIdentityKey
    tasks_run: LoadedRun
    tasks_info_run: LoadedRun


@dataclass(frozen=True)
class CompleteValidationDecision(Generic[TValidationArtifact]):
    accepted: bool
    artifact: TValidationArtifact
    reason: str | None = None


@dataclass(frozen=True)
class CommittedGenerationPairPersistenceResult(Generic[TValidationArtifact]):
    """Artifact and repository-owned identity of one committed pair transaction."""

    artifact: TValidationArtifact
    transaction_id: str


class CompletePairValidationRejected(RuntimeError):
    """Stable typed rejection raised only after a safe rollback when needed."""

    def __init__(self, category: str, *, artifact: object | None = None):
        super().__init__(
            f"complete generation pair validation rejected: {category}"
        )
        self.category = category
        self.artifact = artifact


def _warn_auxiliary_cleanup_failure(label: str, exc: Exception) -> None:
    try:
        logging.getLogger(__name__).warning(
            "generation pair auxiliary cleanup failed for %s (%s)",
            label,
            type(exc).__name__,
        )
    except Exception:
        pass


def _close_owned_descriptors(descriptors: Sequence[tuple[str, int]]) -> None:
    pending_base_exception: BaseException | None = None
    for label, descriptor in descriptors:
        if descriptor < 0:
            continue
        try:
            os.close(descriptor)
        except Exception as exc:
            try:
                _warn_auxiliary_cleanup_failure(label, exc)
            except BaseException as warning_exc:
                if pending_base_exception is None:
                    pending_base_exception = warning_exc
        except BaseException as exc:
            if pending_base_exception is None:
                pending_base_exception = exc
    if pending_base_exception is not None:
        raise pending_base_exception


@dataclass
class _RecoveryArtifactPreflight:
    backup_bytes: tuple[bytes | None, bytes | None, bytes | None]
    restore_stage_bytes: tuple[bytes | None, bytes | None, bytes | None]
    backup_root_fd: int
    backup_transaction_fd: int
    additional_descriptors: tuple[tuple[str, int], ...] = ()

    def adopt_descriptors(
        self, descriptors: Sequence[tuple[str, int]]
    ) -> None:
        if self.additional_descriptors:
            raise RuntimeError("recovery descriptor owner already has adopted descriptors")
        self.additional_descriptors = tuple(descriptors)

    def relinquish_descriptors(self) -> tuple[tuple[str, int], ...]:
        descriptors = (
            ("backup transaction descriptor", self.backup_transaction_fd),
            ("backup root descriptor", self.backup_root_fd),
        ) + self.additional_descriptors
        self.backup_transaction_fd = -1
        self.backup_root_fd = -1
        self.additional_descriptors = ()
        return descriptors

    def close(self) -> None:
        descriptors = self.relinquish_descriptors()
        _close_owned_descriptors(descriptors)


@dataclass
class _PinnedManifestEvidence:
    path: Path
    document: dict[str, Any]
    authenticated_bytes: bytes
    run_dir_fd: int
    file_fd: int
    path_binding_required: bool = True

    def require_authenticated_unchanged(self) -> None:
        try:
            if self.path_binding_required:
                _require_open_entry_unchanged(
                    self.run_dir_fd,
                    self.path.parent.lstat(),
                    directory=True,
                    label="generation pair transaction run directory",
                )
            entry_stat = os.stat(
                self.path.name,
                dir_fd=self.run_dir_fd,
                follow_symlinks=False,
            )
            descriptor_stat = _require_open_entry_unchanged(
                self.file_fd,
                entry_stat,
                directory=False,
                label="generation pair transaction manifest evidence",
            )
            data = _read_all_from_descriptor(self.file_fd)
            final_stat = os.fstat(self.file_fd)
            if (
                not os.path.samestat(descriptor_stat, final_stat)
                or data != self.authenticated_bytes
            ):
                raise ValueError(
                    "generation pair transaction manifest evidence changed"
                )
            _require_open_entry_unchanged(
                self.file_fd,
                os.stat(
                    self.path.name,
                    dir_fd=self.run_dir_fd,
                    follow_symlinks=False,
                ),
                directory=False,
                label="generation pair transaction manifest evidence",
            )
        except OSError as exc:
            raise ValueError(
                "generation pair transaction manifest evidence changed"
            ) from exc

    def relinquish_descriptors(self) -> tuple[tuple[str, int], ...]:
        descriptors = (
            ("transaction manifest evidence descriptor", self.file_fd),
            ("transaction manifest run-directory descriptor", self.run_dir_fd),
        )
        self.file_fd = -1
        self.run_dir_fd = -1
        return descriptors


@dataclass
class _LiveBackupDirectories:
    backup_parent_fd: int
    backup_root_fd: int
    backup_transaction_fd: int
    backup_root: Path
    transaction_id: str

    def close(self) -> None:
        descriptors = (
            ("backup transaction descriptor", self.backup_transaction_fd),
            ("backup root descriptor", self.backup_root_fd),
            ("backup parent descriptor", self.backup_parent_fd),
        )
        self.backup_transaction_fd = -1
        self.backup_root_fd = -1
        self.backup_parent_fd = -1
        _close_owned_descriptors(descriptors)


def build_generation_run_pair_filenames(
    identity: GenerationRunIdentityKey,
) -> tuple[str, str]:
    """Return collision-resistant basenames for a newly indexed run identity."""
    return f"{identity.digest}_tasks.json", f"{identity.digest}_tasks_info.json"


def _persistence_lock_key(data_dir: str, args: Namespace) -> str:
    return (
        f"{data_dir}|{args.domain}|{args.num_tasks_in_single_sequence}|"
        f"{args.num_sequences}|{args.data_header}"
    )


def get_generation_persistence_lock(data_dir: str, args: Namespace) -> asyncio.Lock:
    key = _persistence_lock_key(data_dir, args)
    lock = _PERSISTENCE_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _PERSISTENCE_LOCKS[key] = lock
    return lock


@dataclass
class GenerationPersistenceManager:
    write_output_bool: bool
    data_dir: str
    parser: ArgumentParser
    args: Namespace
    encoded_arg_keys: Sequence[str]
    hidden_arg_keys: Sequence[str]
    exposed_arg_keys: Sequence[str]
    args_dict: dict[str, Any]
    generation_run_info: dict[str, Any]
    generation_cost_tracker: GenerationCostTracker
    costs_gen_dir: str
    logger: logging.Logger
    directory_handles: GenerationDirectoryHandles | None = None
    tasks_path_str: str | None = None
    tasks_info_path_str: str | None = None
    resumed_cost_summary: Optional[GenerationCostSummary] = None

    @property
    def persistence_lock(self) -> asyncio.Lock:
        return get_generation_persistence_lock(self.data_dir, self.args)

    def persist_generation_state(
        self,
        *,
        task_counter: int,
        requested_task_sequences: int,
        seen_sequence_keys: set[str],
        tasks: dict[str, Any],
        tasks_info: dict[str, Any],
    ) -> None:
        self.tasks_path_str, self.tasks_info_path_str = persist_generation_state(
            data_dir=self.data_dir,
            write_output_bool=self.write_output_bool,
            parser=self.parser,
            args=self.args,
            encoded_arg_keys=self.encoded_arg_keys,
            hidden_arg_keys=self.hidden_arg_keys,
            exposed_arg_keys=self.exposed_arg_keys,
            args_dict=self.args_dict,
            generation_run_info=self.generation_run_info,
            task_counter=task_counter,
            requested_task_sequences=requested_task_sequences,
            seen_sequence_keys=seen_sequence_keys,
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=self.tasks_path_str,
            prev_tasks_info_path_str=self.tasks_info_path_str,
            logger=self.logger,
            directory_handles=self.directory_handles,
        )

    async def persist_generation_state_async(
        self,
        *,
        task_counter: int,
        requested_task_sequences: int,
        seen_sequence_keys: set[str],
        tasks: dict[str, Any],
        tasks_info: dict[str, Any],
    ) -> None:
        async with self.persistence_lock:
            self.persist_generation_state(
                task_counter=task_counter,
                requested_task_sequences=requested_task_sequences,
                seen_sequence_keys=seen_sequence_keys,
                tasks=tasks,
                tasks_info=tasks_info,
            )

    def persist_generation_cost_state(
        self,
        *,
        requested_task_sequences: int,
        task_counter: int,
        status: Optional[str] = None,
        status_reason: Optional[str] = None,
    ) -> GenerationCostSummary | None:
        return persist_generation_cost_state(
            write_output_bool=self.write_output_bool,
            generation_cost_tracker=self.generation_cost_tracker,
            args=self.args,
            requested_task_sequences=requested_task_sequences,
            task_counter=task_counter,
            generation_run_info=self.generation_run_info,
            resumed_cost_summary=self.resumed_cost_summary,
            costs_gen_dir=self.costs_gen_dir,
            status=status,
            status_reason=status_reason,
        )

    async def persist_generation_cost_state_async(
        self,
        *,
        requested_task_sequences: int,
        task_counter: int,
        status: Optional[str] = None,
        status_reason: Optional[str] = None,
    ) -> GenerationCostSummary | None:
        async with self.persistence_lock:
            return self.persist_generation_cost_state(
                requested_task_sequences=requested_task_sequences,
                task_counter=task_counter,
                status=status,
                status_reason=status_reason,
            )


def build_generation_run_info_payloads(
    *,
    generation_run_info: dict[str, Any],
    task_counter: int,
    requested_task_sequences: int,
    seen_sequence_keys: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    tasks_info_info = copy.deepcopy(generation_run_info)
    if task_counter < requested_task_sequences:
        tasks_info_info[SEEN_SEQUENCE_KEYS_STATE_KEY] = sorted(seen_sequence_keys)
    else:
        tasks_info_info.pop(SEEN_SEQUENCE_KEYS_STATE_KEY, None)
    tasks_run_info = copy.deepcopy(tasks_info_info)
    tasks_run_info.pop(SEEN_SEQUENCE_KEYS_STATE_KEY, None)
    return tasks_run_info, tasks_info_info


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(document: dict[str, Any], *, indent: int) -> bytes:
    return json.dumps(
        document, indent=indent, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def canonical_persisted_json_value(value: Any) -> Any:
    """Return the JSON value that strict generation persistence will reload."""
    return json.loads(
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    )


def _loaded_run_from_document(
    path: Path,
    document: dict[str, Any],
    *,
    expected_run_type: str,
) -> LoadedRun:
    args = document.get(GEN_KEYS.ARGS)
    info = document.get(GEN_KEYS.INFO)
    if not isinstance(args, dict) or not isinstance(info, dict):
        raise ValueError("generation pair wrapper is invalid")
    if info.get(GEN_KEYS.RUN_TYPE) != expected_run_type:
        raise ValueError("generation pair wrapper run type is invalid")
    return LoadedRun(
        path=path,
        document=copy.deepcopy(document),
        args=copy.deepcopy(args),
        run_type=expected_run_type,
    )


def _view_from_documents(
    *,
    task_path: Path,
    task_info_path: Path,
    scope_id: str,
    identity: GenerationRunIdentityKey,
    tasks_document: dict[str, Any],
    tasks_info_document: dict[str, Any],
) -> CommittedGenerationPairView:
    return CommittedGenerationPairView(
        task_path=task_path,
        task_info_path=task_info_path,
        scope_id=scope_id,
        identity=identity,
        tasks_run=_loaded_run_from_document(
            task_path,
            tasks_document,
            expected_run_type=GEN_KEYS.RUN_TYPE_TASKS,
        ),
        tasks_info_run=_loaded_run_from_document(
            task_info_path,
            tasks_info_document,
            expected_run_type=GEN_KEYS.RUN_TYPE_TASKS_INFO,
        ),
    )


def build_repaired_generation_pair_view(
    snapshot: Any,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    *,
    repair_outcome: dict[str, Any],
) -> CommittedGenerationPairView:
    """Build the metadata-bearing tentative pair without filesystem lookup."""
    try:
        validated_repair_outcome = copy.deepcopy(repair_outcome)
    except Exception as exc:
        raise InvalidRepairOutcomeMetadata("metadata cannot be copied safely") from exc
    validate_repair_outcome_metadata(
        validated_repair_outcome,
        sequence_ids=set(tasks) | set(tasks_info),
    )
    task_path = Path(snapshot.pair.task_path)
    task_info_path = Path(snapshot.pair.task_info_path)
    if task_path.parent != task_info_path.parent:
        raise ValueError("generation pair snapshot paths have different directories")
    original_tasks_document = copy.deepcopy(snapshot.tasks_run.document)
    original_tasks_info_document = copy.deepcopy(snapshot.tasks_info_run.document)
    if not isinstance(original_tasks_document, dict) or not isinstance(
        original_tasks_info_document, dict
    ):
        raise ValueError("generation pair snapshot documents are invalid")
    identity = build_generation_run_identity_key(snapshot.tasks_run.args)
    if build_generation_run_identity_key(snapshot.tasks_info_run.args) != identity:
        raise ValueError("generation pair snapshot identities disagree")
    updated_tasks_document = copy.deepcopy(original_tasks_document)
    updated_tasks_info_document = copy.deepcopy(original_tasks_info_document)
    updated_tasks_document[GEN_KEYS.TASKS] = canonical_persisted_json_value(tasks)
    updated_tasks_info_document[GEN_KEYS.TASKS_INFO] = (
        canonical_persisted_json_value(tasks_info)
    )
    updated_tasks_run_info = updated_tasks_document.get(GEN_KEYS.INFO)
    updated_tasks_info_run_info = updated_tasks_info_document.get(GEN_KEYS.INFO)
    if not isinstance(updated_tasks_run_info, dict) or not isinstance(
        updated_tasks_info_run_info, dict
    ):
        raise ValueError("generation pair snapshot wrapper info is invalid")
    updated_tasks_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(
        validated_repair_outcome
    )
    updated_tasks_info_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(
        validated_repair_outcome
    )
    return _view_from_documents(
        task_path=task_path,
        task_info_path=task_info_path,
        scope_id=snapshot.pair.scope_id,
        identity=identity,
        tasks_document=updated_tasks_document,
        tasks_info_document=updated_tasks_info_document,
    )


def _validation_decision_signature(
    decision: object,
) -> tuple[bool, tuple[str, ...], tuple[tuple[str, str], ...]]:
    if not isinstance(decision, CompleteValidationDecision):
        raise ValueError("validator returned the wrong decision type")
    if type(decision.accepted) is not bool or decision.artifact is None:
        raise ValueError("validator decision fields are malformed")
    if not decision.accepted and (
        not isinstance(decision.reason, str) or not decision.reason.strip()
    ):
        raise ValueError("validator rejection reason is missing")
    run_issues = getattr(decision.artifact, "run_issues", None)
    sequence_results = getattr(decision.artifact, "sequence_results", None)
    if not isinstance(run_issues, list) or not isinstance(sequence_results, dict):
        raise ValueError("validator artifact is malformed")
    run_issue_codes: list[str] = []
    for issue in run_issues:
        code = getattr(issue, "code", None)
        if not isinstance(code, str):
            raise ValueError("validator run issue is malformed")
        run_issue_codes.append(code)
    if not all(
        isinstance(sequence_id, str) and isinstance(result, str)
        for sequence_id, result in sequence_results.items()
    ):
        raise ValueError("validator sequence results are malformed")
    return (
        decision.accepted,
        tuple(run_issue_codes),
        tuple(sorted(sequence_results.items())),
    )


RunDirectory = Path | GenerationDirectoryHandles


def _run_display_path(run_dir: RunDirectory) -> Path:
    return run_dir.run_path if isinstance(run_dir, GenerationDirectoryHandles) else run_dir


def _run_entry_path(run_dir: RunDirectory, name: str) -> Path:
    return _run_display_path(run_dir) / name


def _run_entry_exists(run_dir: RunDirectory, name: str) -> bool:
    if isinstance(run_dir, GenerationDirectoryHandles):
        return run_dir.run_entry_exists(name)
    path = run_dir / name
    return path.exists() or path.is_symlink()


def _read_run_entry(run_dir: RunDirectory, name: str) -> bytes:
    return (
        run_dir.read_run_bytes(name)
        if isinstance(run_dir, GenerationDirectoryHandles)
        else (run_dir / name).read_bytes()
    )


def _write_run_entry(
    run_dir: RunDirectory, name: str, data: bytes, *, exclusive: bool = False
) -> None:
    if isinstance(run_dir, GenerationDirectoryHandles):
        run_dir.write_run_bytes(name, data, exclusive=exclusive)
    else:
        write_fsynced_bytes(run_dir / name, data, exclusive=exclusive)


def _replace_run_entry(run_dir: RunDirectory, source: str, destination: str) -> None:
    if isinstance(run_dir, GenerationDirectoryHandles):
        run_dir.replace_run_entry(source, destination)
    else:
        replace_and_fsync(run_dir / source, run_dir / destination)


def _unlink_run_entry(run_dir: RunDirectory, name: str) -> None:
    if isinstance(run_dir, GenerationDirectoryHandles):
        run_dir.unlink_run_entry(name)
    else:
        unlink_and_fsync(run_dir / name)


def _pair_transaction_backup_parent(run_dir: RunDirectory) -> Path:
    # Generation output is normally <data>/gen/<header>; keep recovery bytes
    # outside the generated-data tree.
    run_path = _run_display_path(run_dir)
    base = run_path.parent.parent if run_path.parent.name == "gen" else run_path.parent
    return base / ".generation_pair_backups"


def _require_owned_directory(path: Path, *, label: str) -> Path:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} does not exist: {path}") from exc
    if not stat.S_ISDIR(mode):
        raise ValueError(f"{label} must be a directory and not a symlink: {path}")
    return path


def _require_safe_backup_recovery_available() -> None:
    if not _safe_backup_dir_fd_primitives_available():
        raise ValueError(
            "safe generation pair backup recovery is unavailable on this platform"
        )


def _open_live_backup_directories(
    run_dir: RunDirectory, transaction_id: str
) -> _LiveBackupDirectories:
    _require_safe_backup_recovery_available()
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    backup_root = _pair_transaction_backup_parent(run_dir)
    backup_parent_fd = -1
    backup_root_fd = -1
    backup_transaction_fd = -1
    try:
        if isinstance(run_dir, GenerationDirectoryHandles):
            backup_parent_fd = os.dup(run_dir.data_fd)
        else:
            backup_parent_fd = os.open(backup_root.parent, directory_flags)
            _require_open_entry_unchanged(
                backup_parent_fd,
                backup_root.parent.lstat(),
                directory=True,
                label="generation pair backup storage parent",
            )
        try:
            os.mkdir(GENERATION_PAIR_BACKUP_ROOT, mode=0o700, dir_fd=backup_parent_fd)
            os.fsync(backup_parent_fd)
        except FileExistsError:
            pass
        backup_root_fd = os.open(
            GENERATION_PAIR_BACKUP_ROOT,
            directory_flags,
            dir_fd=backup_parent_fd,
        )
        _inject_pair_transaction_fault("after_live_backup_root_open")
        _require_open_entry_unchanged(
            backup_root_fd,
            os.stat(
                GENERATION_PAIR_BACKUP_ROOT,
                dir_fd=backup_parent_fd,
                follow_symlinks=False,
            ),
            directory=True,
            label="generation pair backup root",
        )
        os.mkdir(transaction_id, mode=0o700, dir_fd=backup_root_fd)
        os.fsync(backup_root_fd)
        backup_transaction_fd = os.open(
            transaction_id,
            directory_flags,
            dir_fd=backup_root_fd,
        )
        _require_open_entry_unchanged(
            backup_transaction_fd,
            os.stat(
                transaction_id,
                dir_fd=backup_root_fd,
                follow_symlinks=False,
            ),
            directory=True,
            label="generation pair backup directory",
        )
        return _LiveBackupDirectories(
            backup_parent_fd=backup_parent_fd,
            backup_root_fd=backup_root_fd,
            backup_transaction_fd=backup_transaction_fd,
            backup_root=backup_root,
            transaction_id=transaction_id,
        )
    except BaseException as exc:
        _close_owned_descriptors(
            (
                ("backup transaction descriptor", backup_transaction_fd),
                ("backup root descriptor", backup_root_fd),
                ("backup parent descriptor", backup_parent_fd),
            )
        )
        if isinstance(exc, OSError):
            raise ValueError(
                "generation pair live backup directory ownership validation failed"
            ) from exc
        raise


def _write_live_backup_bytes(
    live_backup: _LiveBackupDirectories, name: str, data: bytes
) -> None:
    try:
        descriptor = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=live_backup.backup_transaction_fd,
        )
    except FileExistsError as exc:
        raise ValueError(
            "generation pair backup artifact must be created exclusively"
        ) from exc
    try:
        entry_stat = os.stat(
            name,
            dir_fd=live_backup.backup_transaction_fd,
            follow_symlinks=False,
        )
        _require_open_entry_unchanged(
            descriptor,
            entry_stat,
            directory=False,
            label="generation pair backup artifact",
        )
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("generation pair backup write made no progress")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_transaction_manifest(run_dir: RunDirectory, manifest: dict[str, Any]) -> None:
    temp_name = (
        f"{PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX}"
        f"{manifest['transaction_id']}"
        f"{PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX}"
    )
    _write_run_entry(
        run_dir, temp_name, _json_bytes(manifest, indent=2), exclusive=True
    )
    _inject_pair_transaction_fault("after_manifest_temp_write")
    _replace_run_entry(
        run_dir, temp_name, PAIR_TRANSACTION_MANIFEST_FILENAME
    )


def _inject_pair_transaction_fault(_phase: str) -> None:
    """Test seam for simulating abrupt process termination at durable phases."""


def _canonical_manifest_temp_transaction_id(path: Path) -> str:
    name = path.name
    transaction_id = name[
        len(PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX) : -len(
            PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX
        )
    ]
    if len(transaction_id) != 32 or any(
        character not in "0123456789abcdef" for character in transaction_id
    ):
        raise ValueError("generation pair transaction manifest temp name is invalid")
    return transaction_id


_MANIFEST_PHASE_SUCCESSORS: dict[int, dict[str, frozenset[str]]] = {
    1: {
        "staged": frozenset({"tasks_replaced"}),
        "tasks_replaced": frozenset({"pair_replaced"}),
        "pair_replaced": frozenset({"index_published"}),
        "index_published": frozenset({"verified"}),
    },
    2: {
        "staged": frozenset({"tasks_replaced"}),
        "tasks_replaced": frozenset({"pair_replaced"}),
        "pair_replaced": frozenset({"index_published"}),
        "index_published": frozenset({"hashes_verified"}),
        "hashes_verified": frozenset({"accepted", "rollback_started"}),
    },
}


def _validate_unpublished_manifest_successor(
    live_manifest: dict[str, Any], temp_manifest: dict[str, Any]
) -> None:
    live_without_phase = copy.deepcopy(live_manifest)
    temp_without_phase = copy.deepcopy(temp_manifest)
    live_phase = live_without_phase.pop("phase")
    temp_phase = temp_without_phase.pop("phase")
    if live_without_phase != temp_without_phase:
        raise ValueError(
            "generation pair transaction manifest temp disagrees with live transaction"
        )
    successors = _MANIFEST_PHASE_SUCCESSORS.get(live_manifest["version"], {}).get(
        live_phase, frozenset()
    )
    if temp_phase not in successors or (
        temp_phase == "rollback_started"
        and live_manifest.get("acceptance_policy") != "complete"
    ):
        raise ValueError(
            "generation pair transaction manifest temp phase is not a legal successor"
        )


def _transaction_record(
    *,
    destination: Path,
    staged: Path,
    backup: Path,
    new_bytes: bytes,
    live_backup: _LiveBackupDirectories,
    run_dir: RunDirectory,
) -> dict[str, Any]:
    old_exists = _run_entry_exists(run_dir, destination.name)
    old_bytes = _read_run_entry(run_dir, destination.name) if old_exists else b""
    if old_exists:
        _write_live_backup_bytes(live_backup, backup.name, old_bytes)
    return {
        "destination": destination.name,
        "staged": staged.name,
        "backup": str(backup),
        "old_exists": old_exists,
        "old_hash": _sha256(old_bytes) if old_exists else None,
        "new_hash": _sha256(new_bytes),
    }


def _path_hash(run_dir: RunDirectory, name: str) -> str | None:
    if not _run_entry_exists(run_dir, name):
        return None
    require_owned_regular_file(
        run_dir, _run_entry_path(run_dir, name), label="transaction path"
    )
    return _sha256(_read_run_entry(run_dir, name))


def _cleanup_pair_transaction(
    run_dir: RunDirectory,
    manifest: dict[str, Any],
    preflight: _RecoveryArtifactPreflight,
) -> None:
    # The manifest is the recovery/commit marker. Final pair+index state has
    # already been fully verified, so remove it durably before best-effort
    # auxiliary cleanup. A crash after this point cannot expose mixed state.
    _unlink_run_entry(run_dir, PAIR_TRANSACTION_MANIFEST_FILENAME)
    _inject_pair_transaction_fault("after_manifest_cleanup")

    def best_effort_auxiliary_cleanup(label: str, operation: Callable[[], None]) -> None:
        try:
            operation()
        except Exception as exc:
            _warn_auxiliary_cleanup_failure(label, exc)

    for record in manifest["records"]:
        best_effort_auxiliary_cleanup(
            "staged transaction file",
            lambda record=record: _unlink_run_entry(run_dir, record["staged"]),
        )
    for position in range(3):
        best_effort_auxiliary_cleanup(
            "restore temporary file",
            lambda position=position: _unlink_run_entry(
                run_dir,
                f".generation-pair-restore-{manifest['transaction_id']}-{position}.tmp",
            ),
        )
    best_effort_auxiliary_cleanup(
        "manifest temporary file",
        lambda: _unlink_run_entry(
            run_dir, f".generation-pair-manifest-{manifest['transaction_id']}.tmp"
        ),
    )
    for position, record in enumerate(manifest["records"]):
        if not record["old_exists"]:
            continue
        best_effort_auxiliary_cleanup(
            "backup file",
            lambda position=position: os.unlink(
                f"{position}.backup",
                dir_fd=preflight.backup_transaction_fd,
            ),
        )
    best_effort_auxiliary_cleanup(
        "backup directory",
        lambda: os.rmdir(
            manifest["transaction_id"], dir_fd=preflight.backup_root_fd
        ),
    )
    best_effort_auxiliary_cleanup(
        "backup parent directory fsync",
        lambda: os.fsync(preflight.backup_root_fd),
    )


def _cleanup_pre_manifest_artifacts(
    run_dir: RunDirectory,
    *,
    staged_paths: Sequence[Path],
    live_backup: _LiveBackupDirectories,
) -> None:
    for path in staged_paths:
        _unlink_run_entry(run_dir, path.name)
    for position in range(3):
        try:
            os.unlink(
                f"{position}.backup",
                dir_fd=live_backup.backup_transaction_fd,
            )
        except FileNotFoundError:
            pass
    os.rmdir(
        live_backup.transaction_id,
        dir_fd=live_backup.backup_root_fd,
    )
    os.fsync(live_backup.backup_root_fd)


def _is_canonical_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_transaction_index_mapping(
    run_dir: RunDirectory,
    data: bytes,
    *,
    identity: GenerationRunIdentityKey,
    tasks_filename: str,
    tasks_info_filename: str,
) -> None:
    matches = [
        entry
        for entry in generation_run_index_entries_from_bytes(
            run_dir, data, require_files=False
        )
        if entry.identity == identity
    ]
    if len(matches) != 1 or (
        matches[0].tasks_filename != tasks_filename
        or matches[0].tasks_info_filename != tasks_info_filename
    ):
        raise ValueError("generation pair transaction index ownership disagrees")


def _verified_transaction_path_bytes(
    run_dir: RunDirectory,
    name: str,
    expected_hash: str,
    *,
    label: str = "artifact",
) -> bytes:
    data = _read_run_entry(run_dir, name)
    if _sha256(data) != expected_hash:
        raise ValueError(f"generation pair transaction {label} hash disagreement")
    return data


def _available_new_record_artifact(
    run_dir: RunDirectory, record: dict[str, Any]
) -> tuple[Path, bytes] | None:
    for name in (record["destination"], record["staged"]):
        path = _run_entry_path(run_dir, name)
        if _run_entry_exists(run_dir, name):
            require_owned_regular_file(
                run_dir, path, label="generation pair new-state artifact"
            )
            data = _read_run_entry(run_dir, name)
            if _sha256(data) == record["new_hash"]:
                return path, data
    return None


def _validate_transaction_manifest(run_dir: RunDirectory, manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("version") not in {1, 2}:
        raise ValueError("generation pair transaction manifest has invalid version")
    version = manifest["version"]
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != 3:
        raise ValueError("generation pair transaction manifest has invalid records")
    valid_phases = (
        {
            "staged",
            "tasks_replaced",
            "pair_replaced",
            "index_published",
            "verified",
        }
        if version == 1
        else {
            "staged",
            "tasks_replaced",
            "pair_replaced",
            "index_published",
            "hashes_verified",
            "rollback_started",
            "accepted",
        }
    )
    if manifest.get("phase") not in valid_phases:
        raise ValueError("generation pair transaction manifest has invalid phase")
    if version == 2 and manifest.get("acceptance_policy") not in {
        "structural",
        "complete",
    }:
        raise ValueError("generation pair transaction acceptance policy is invalid")
    if version == 1 and "acceptance_policy" in manifest:
        raise ValueError("version-one generation pair transaction policy is invalid")
    identity_payload = manifest.get("identity")
    if not isinstance(identity_payload, dict):
        raise ValueError("generation pair transaction identity is invalid")
    identity = build_generation_run_identity_key(identity_payload)
    if manifest.get("identity_digest") != identity.digest:
        raise ValueError("generation pair transaction identity digest disagreement")
    transaction_id = manifest.get("transaction_id")
    if (
        not isinstance(transaction_id, str)
        or len(transaction_id) != 32
        or any(character not in "0123456789abcdef" for character in transaction_id)
    ):
        raise ValueError("generation pair transaction id is invalid")
    for field in ("tasks", "tasks_info"):
        value = manifest.get(field)
        if not isinstance(value, str) or Path(value).name != value:
            raise ValueError("generation pair transaction destination is not directory-local")
    if manifest["tasks"] == manifest["tasks_info"]:
        raise ValueError("generation pair transaction destinations must be distinct")
    expected_destinations = [
        manifest.get("tasks"),
        manifest.get("tasks_info"),
        GENERATION_RUN_INDEX_FILENAME,
    ]
    if [
        record.get("destination") if isinstance(record, dict) else None
        for record in records
    ] != expected_destinations:
        raise ValueError("generation pair transaction manifest destinations disagree")
    backup_dir = Path(str(manifest.get("backup_dir", "")))
    expected_backup_dir = _pair_transaction_backup_parent(run_dir) / transaction_id
    if Path(os.path.abspath(backup_dir)) != Path(os.path.abspath(expected_backup_dir)):
        raise ValueError("generation pair transaction backup path is outside recovery storage")
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError("generation pair transaction record is invalid")
        for field in ("destination", "staged"):
            value = record.get(field)
            if not isinstance(value, str) or Path(value).name != value:
                raise ValueError("generation pair transaction path is not directory-local")
        backup = Path(str(record.get("backup", "")))
        if backup.parent != backup_dir or backup.name != f"{position}.backup":
            raise ValueError("generation pair transaction backup disagreement")
        if record["staged"] != f".generation-pair-{transaction_id}-{position}.tmp":
            raise ValueError("generation pair transaction staged path disagreement")
        if type(record.get("old_exists")) is not bool:
            raise ValueError("generation pair transaction old-state marker is invalid")
        if not _is_canonical_sha256(record.get("new_hash")):
            raise ValueError("generation pair transaction new-state hash is invalid")
        if record["old_exists"]:
            if not _is_canonical_sha256(record.get("old_hash")):
                raise ValueError("generation pair transaction old-state hash is invalid")
        else:
            if record.get("old_hash") is not None:
                raise ValueError(
                    "generation pair transaction absent old-state hash is invalid"
                )
        staged_path = _run_entry_path(run_dir, record["staged"])
        if _run_entry_exists(run_dir, record["staged"]):
            require_owned_regular_file(
                run_dir, staged_path, label="generation pair staged artifact"
            )
    if len(set(expected_destinations)) != 3:
        raise ValueError("generation pair transaction destinations must be distinct")
    pair_old_exists = (records[0]["old_exists"], records[1]["old_exists"])
    if pair_old_exists[0] != pair_old_exists[1]:
        raise ValueError("generation pair transaction pair old-state markers disagree")
    manifest_temp_name = f".generation-pair-manifest-{transaction_id}.tmp"
    manifest_temp = _run_entry_path(run_dir, manifest_temp_name)
    if _run_entry_exists(run_dir, manifest_temp_name):
        require_owned_regular_file(
            run_dir, manifest_temp, label="generation pair manifest staged artifact"
        )
    return manifest


def _validate_transaction_destination_binding(
    run_dir: RunDirectory,
    manifest: dict[str, Any],
    preflight: _RecoveryArtifactPreflight,
) -> None:
    identity = build_generation_run_identity_key(manifest["identity"])
    records = manifest["records"]
    if records[0]["old_exists"]:
        if not records[2]["old_exists"]:
            raise ValueError("generation pair transaction old index evidence is missing")
        old_index_bytes = preflight.backup_bytes[2]
        if old_index_bytes is None:
            raise ValueError("generation pair transaction old index evidence is missing")
        _require_transaction_index_mapping(
            run_dir,
            old_index_bytes,
            identity=identity,
            tasks_filename=manifest["tasks"],
            tasks_info_filename=manifest["tasks_info"],
        )
    else:
        expected_tasks, expected_info = build_generation_run_pair_filenames(identity)
        if (manifest["tasks"], manifest["tasks_info"]) != (
            expected_tasks,
            expected_info,
        ):
            raise ValueError("generation pair transaction identity ownership disagrees")
        if records[2]["old_exists"]:
            old_index_bytes = preflight.backup_bytes[2]
            if old_index_bytes is None:
                raise ValueError(
                    "generation pair transaction old index evidence is missing"
                )
            if any(
                entry.identity == identity
                for entry in generation_run_index_entries_from_bytes(
                    run_dir, old_index_bytes, require_files=False
                )
            ):
                raise ValueError(
                    "generation pair transaction old index already owns identity"
                )


_SAFE_BACKUP_DIR_FD_PRIMITIVES_AVAILABLE = (
    hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
    and os.open in os.supports_dir_fd
    and os.listdir in os.supports_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
    and os.mkdir in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rmdir in os.supports_dir_fd
)


def _safe_backup_dir_fd_primitives_available() -> bool:
    return _SAFE_BACKUP_DIR_FD_PRIMITIVES_AVAILABLE


def _read_all_from_descriptor(descriptor: int) -> bytes:
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    while True:
        chunk = os.read(descriptor, 1024 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _require_open_entry_unchanged(
    descriptor: int,
    current_stat: os.stat_result,
    *,
    directory: bool,
    label: str,
) -> os.stat_result:
    descriptor_stat = os.fstat(descriptor)
    expected_type = (
        stat.S_ISDIR(descriptor_stat.st_mode)
        if directory
        else stat.S_ISREG(descriptor_stat.st_mode)
    )
    if not expected_type or not os.path.samestat(descriptor_stat, current_stat):
        raise ValueError(f"{label} ownership changed during recovery preflight")
    if hasattr(os, "geteuid") and descriptor_stat.st_uid != os.geteuid():
        raise ValueError(f"{label} must be owned by the current user")
    return descriptor_stat


def _read_pinned_transaction_manifest(
    run_dir: RunDirectory,
    path: Path,
    *,
    fault_phase: str,
) -> _PinnedManifestEvidence:
    _require_safe_backup_recovery_available()
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    run_dir_fd = -1
    file_fd = -1
    try:
        if isinstance(run_dir, GenerationDirectoryHandles):
            run_dir_fd = os.dup(run_dir.run_fd)
        else:
            run_dir_fd = os.open(run_dir, directory_flags)
            _require_open_entry_unchanged(
                run_dir_fd,
                run_dir.lstat(),
                directory=True,
                label="generation pair transaction run directory",
            )
        entry_stat = os.stat(
            path.name,
            dir_fd=run_dir_fd,
            follow_symlinks=False,
        )
        if not stat.S_ISREG(entry_stat.st_mode):
            raise ValueError(
                "generation pair transaction manifest evidence must be an owned regular file"
            )
        file_fd = os.open(
            path.name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=run_dir_fd,
        )
        descriptor_stat = _require_open_entry_unchanged(
            file_fd,
            entry_stat,
            directory=False,
            label="generation pair transaction manifest evidence",
        )
        _inject_pair_transaction_fault(fault_phase)
        _require_open_entry_unchanged(
            file_fd,
            os.stat(
                path.name,
                dir_fd=run_dir_fd,
                follow_symlinks=False,
            ),
            directory=False,
            label="generation pair transaction manifest evidence",
        )
        data = _read_all_from_descriptor(file_fd)
        final_stat = os.fstat(file_fd)
        if (
            not os.path.samestat(descriptor_stat, final_stat)
            or descriptor_stat.st_size != final_stat.st_size
            or descriptor_stat.st_mtime_ns != final_stat.st_mtime_ns
        ):
            raise ValueError(
                "generation pair transaction manifest evidence changed while reading"
            )
        _require_open_entry_unchanged(
            file_fd,
            os.stat(
                path.name,
                dir_fd=run_dir_fd,
                follow_symlinks=False,
            ),
            directory=False,
            label="generation pair transaction manifest evidence",
        )
        document = _validate_transaction_manifest(
            run_dir, json.loads(data.decode("utf-8"))
        )
        evidence = _PinnedManifestEvidence(
            path=path,
            document=document,
            authenticated_bytes=data,
            run_dir_fd=run_dir_fd,
            file_fd=file_fd,
            path_binding_required=not isinstance(
                run_dir, GenerationDirectoryHandles
            ),
        )
        run_dir_fd = -1
        file_fd = -1
        return evidence
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("generation pair transaction manifest is corrupt") from exc
    finally:
        _close_owned_descriptors(
            (
                ("transaction manifest evidence descriptor", file_fd),
                ("transaction manifest run-directory descriptor", run_dir_fd),
            )
        )


def _relinquish_pinned_manifest_evidence(
    evidence: Sequence[_PinnedManifestEvidence],
) -> tuple[tuple[str, int], ...]:
    descriptors: list[tuple[str, int]] = []
    for item in reversed(evidence):
        descriptors.extend(item.relinquish_descriptors())
    return tuple(descriptors)


def _reserved_manifest_temp_names_from_descriptor(
    run_dir_fd: int,
) -> tuple[str, ...]:
    return tuple(
        sorted(
            name
            for name in os.listdir(run_dir_fd)
            if name.startswith(PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX)
            and name.endswith(PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX)
        )
    )


def _entry_exists_from_descriptor(run_dir_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=run_dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


def _require_manifest_evidence_snapshot_unchanged(
    evidence: Sequence[_PinnedManifestEvidence],
    *,
    manifest_temp_names: tuple[str, ...],
    live_manifest_present: bool,
) -> None:
    if not evidence:
        raise ValueError("generation pair transaction manifest evidence is missing")
    run_dir_fd = evidence[0].run_dir_fd
    try:
        current_temp_names = _reserved_manifest_temp_names_from_descriptor(
            run_dir_fd
        )
        current_live_present = _entry_exists_from_descriptor(
            run_dir_fd, PAIR_TRANSACTION_MANIFEST_FILENAME
        )
    except OSError as exc:
        raise ValueError(
            "generation pair transaction manifest evidence changed"
        ) from exc
    if (
        current_temp_names != manifest_temp_names
        or current_live_present != live_manifest_present
    ):
        raise ValueError("generation pair transaction manifest evidence changed")
    for item in evidence:
        item.require_authenticated_unchanged()


def _verified_backup_record_bytes(
    backup_transaction_fd: int,
    position: int,
    record: dict[str, Any],
) -> bytes | None:
    backup_name = f"{position}.backup"
    try:
        backup_stat = os.stat(
            backup_name,
            dir_fd=backup_transaction_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        backup_stat = None
    if not record["old_exists"]:
        if backup_stat is not None:
            raise ValueError(
                "generation pair transaction absent old-state backup is invalid"
            )
        return None
    if backup_stat is None or not stat.S_ISREG(backup_stat.st_mode):
        raise ValueError(
            "generation pair transaction backup must be an owned regular file"
        )
    backup_fd = os.open(
        backup_name,
        os.O_RDONLY | os.O_NOFOLLOW,
        dir_fd=backup_transaction_fd,
    )
    try:
        _inject_pair_transaction_fault(
            f"after_backup_file_preflight_open_{position}"
        )
        descriptor_stat = _require_open_entry_unchanged(
            backup_fd,
            os.stat(
                backup_name,
                dir_fd=backup_transaction_fd,
                follow_symlinks=False,
            ),
            directory=False,
            label="generation pair backup artifact",
        )
        data = _read_all_from_descriptor(backup_fd)
        final_stat = os.fstat(backup_fd)
        if (
            not os.path.samestat(descriptor_stat, final_stat)
            or descriptor_stat.st_size != final_stat.st_size
            or descriptor_stat.st_mtime_ns != final_stat.st_mtime_ns
            or _sha256(data) != record["old_hash"]
        ):
            raise ValueError(
                "generation pair transaction backup hash disagreement"
            )
        return data
    finally:
        os.close(backup_fd)


def _preflight_live_transaction_artifacts(
    manifest: dict[str, Any], live_backup: _LiveBackupDirectories
) -> _RecoveryArtifactPreflight:
    _require_open_entry_unchanged(
        live_backup.backup_root_fd,
        os.stat(
            live_backup.backup_root.name,
            dir_fd=live_backup.backup_parent_fd,
            follow_symlinks=False,
        ),
        directory=True,
        label="generation pair backup root",
    )
    _require_open_entry_unchanged(
        live_backup.backup_transaction_fd,
        os.stat(
            live_backup.transaction_id,
            dir_fd=live_backup.backup_root_fd,
            follow_symlinks=False,
        ),
        directory=True,
        label="generation pair backup directory",
    )
    backups = tuple(
        _verified_backup_record_bytes(
            live_backup.backup_transaction_fd, position, record
        )
        for position, record in enumerate(manifest["records"])
    )
    return _RecoveryArtifactPreflight(
        backup_bytes=(backups[0], backups[1], backups[2]),
        restore_stage_bytes=(None, None, None),
        backup_root_fd=live_backup.backup_root_fd,
        backup_transaction_fd=live_backup.backup_transaction_fd,
    )


def _preflight_recovery_artifacts(
    run_dir: RunDirectory, manifest: dict[str, Any]
) -> _RecoveryArtifactPreflight:
    _require_safe_backup_recovery_available()
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    backup_root = _pair_transaction_backup_parent(run_dir)
    transaction_id = manifest["transaction_id"]
    backup_root_fd = -1
    backup_transaction_fd = -1
    backups: list[bytes | None] = []
    restore_stages: list[bytes | None] = []
    try:
        if isinstance(run_dir, GenerationDirectoryHandles):
            backup_root_fd = os.open(
                GENERATION_PAIR_BACKUP_ROOT,
                directory_flags,
                dir_fd=run_dir.data_fd,
            )
        else:
            backup_root_fd = os.open(backup_root, directory_flags)
        _inject_pair_transaction_fault("after_backup_root_preflight_open")
        backup_root_stat = (
            os.stat(
                GENERATION_PAIR_BACKUP_ROOT,
                dir_fd=run_dir.data_fd,
                follow_symlinks=False,
            )
            if isinstance(run_dir, GenerationDirectoryHandles)
            else backup_root.lstat()
        )
        _require_open_entry_unchanged(
            backup_root_fd,
            backup_root_stat,
            directory=True,
            label="generation pair backup root",
        )
        backup_transaction_fd = os.open(
            transaction_id,
            directory_flags,
            dir_fd=backup_root_fd,
        )
        _inject_pair_transaction_fault("after_backup_transaction_preflight_open")
        _require_open_entry_unchanged(
            backup_transaction_fd,
            os.stat(
                transaction_id,
                dir_fd=backup_root_fd,
                follow_symlinks=False,
            ),
            directory=True,
            label="generation pair backup directory",
        )
        for position, record in enumerate(manifest["records"]):
            backups.append(
                _verified_backup_record_bytes(
                    backup_transaction_fd, position, record
                )
            )
        for position, record in enumerate(manifest["records"]):
            restore_stage_name = (
                f".generation-pair-restore-{transaction_id}-{position}.tmp"
            )
            restore_stage = _run_entry_path(run_dir, restore_stage_name)
            if _run_entry_exists(run_dir, restore_stage_name):
                if not record["old_exists"]:
                    raise ValueError(
                        "generation pair transaction absent restore stage is invalid"
                    )
                require_owned_regular_file(
                    run_dir,
                    restore_stage,
                    label="generation pair restore staged artifact",
                )
                restore_stages.append(
                    _verified_transaction_path_bytes(
                        run_dir,
                        restore_stage_name,
                        record["old_hash"],
                        label="restore stage",
                    )
                )
            else:
                restore_stages.append(None)
        return _RecoveryArtifactPreflight(
            backup_bytes=(backups[0], backups[1], backups[2]),
            restore_stage_bytes=(
                restore_stages[0],
                restore_stages[1],
                restore_stages[2],
            ),
            backup_root_fd=backup_root_fd,
            backup_transaction_fd=backup_transaction_fd,
        )
    except BaseException as exc:
        _close_owned_descriptors(
            (
                ("backup transaction descriptor", backup_transaction_fd),
                ("backup root descriptor", backup_root_fd),
            )
        )
        if isinstance(exc, OSError):
            raise ValueError(
                "generation pair backup recovery ownership validation failed"
            ) from exc
        raise


def _restore_old_transaction_state(
    run_dir: RunDirectory,
    manifest: dict[str, Any],
    preflight: _RecoveryArtifactPreflight,
) -> None:
    for position, record in enumerate(manifest["records"]):
        destination_name = record["destination"]
        if record["old_exists"]:
            backup_bytes = preflight.backup_bytes[position]
            if backup_bytes is None:
                raise ValueError("generation pair transaction backup evidence is missing")
            restore_stage_name = (
                f".generation-pair-restore-{manifest['transaction_id']}-{position}.tmp"
            )
            _write_run_entry(
                run_dir,
                restore_stage_name,
                backup_bytes,
                exclusive=preflight.restore_stage_bytes[position] is None,
            )
            _inject_pair_transaction_fault(
                f"after_old_restore_stage_write_{position}"
            )
            _replace_run_entry(run_dir, restore_stage_name, destination_name)
        else:
            _unlink_run_entry(run_dir, destination_name)
        _inject_pair_transaction_fault(f"after_old_restore_{position}")
    for record in manifest["records"]:
        expected = record["old_hash"] if record["old_exists"] else None
        if _path_hash(run_dir, record["destination"]) != expected:
            raise RuntimeError("generation pair transaction old-state recovery failed")


def _finish_new_transaction_state(run_dir: RunDirectory, manifest: dict[str, Any]) -> bool:
    artifacts: list[tuple[Path, bytes]] = []
    for record in manifest["records"]:
        artifact = _available_new_record_artifact(run_dir, record)
        if artifact is None:
            return False
        artifacts.append(artifact)
    identity = build_generation_run_identity_key(manifest["identity"])
    _require_transaction_index_mapping(
        run_dir,
        artifacts[2][1],
        identity=identity,
        tasks_filename=manifest["tasks"],
        tasks_info_filename=manifest["tasks_info"],
    )
    for record, (source, _data) in zip(manifest["records"], artifacts):
        destination = _run_entry_path(run_dir, record["destination"])
        if source != destination:
            _replace_run_entry(run_dir, source.name, record["destination"])
    return all(
        _path_hash(run_dir, record["destination"]) == record["new_hash"]
        for record in manifest["records"]
    )


def _validate_committed_pair_and_index(
    run_dir: RunDirectory,
    *,
    identity: GenerationRunIdentityKey,
    tasks_filename: str,
    tasks_info_filename: str,
) -> CommittedGenerationPairView | None:
    try:
        tasks_path = require_owned_regular_file(
            run_dir,
            _run_entry_path(run_dir, tasks_filename),
            label="committed generation tasks file",
        )
        tasks_info_path = require_owned_regular_file(
            run_dir,
            _run_entry_path(run_dir, tasks_info_filename),
            label="committed generation task-info file",
        )
        tasks_document = json.loads(_read_run_entry(run_dir, tasks_filename))
        info_document = json.loads(_read_run_entry(run_dir, tasks_info_filename))
        if not is_generation_tasks_document(tasks_document):
            return None
        if not is_generation_tasks_info_document(info_document):
            return None
        tasks_info = tasks_document.get(GEN_KEYS.INFO)
        sibling_info = info_document.get(GEN_KEYS.INFO)
        if not isinstance(tasks_info, dict) or not isinstance(sibling_info, dict):
            return None
        if tasks_info.get(GEN_KEYS.RUN_TYPE) != GEN_KEYS.RUN_TYPE_TASKS:
            return None
        if sibling_info.get(GEN_KEYS.RUN_TYPE) != GEN_KEYS.RUN_TYPE_TASKS_INFO:
            return None
        if build_generation_run_identity_key(tasks_document[GEN_KEYS.ARGS]) != identity:
            return None
        if build_generation_run_identity_key(info_document[GEN_KEYS.ARGS]) != identity:
            return None
        matching = [
            entry
            for entry in read_generation_run_index(run_dir, require_files=False)
            if entry.identity == identity
        ]
    except (FileNotFoundError, KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError):
        return None
    if len(matching) != 1 or (
        matching[0].tasks_filename != tasks_filename
        or matching[0].tasks_info_filename != tasks_info_filename
    ):
        return None
    return _view_from_documents(
        task_path=tasks_path,
        task_info_path=tasks_info_path,
        scope_id=f"{_run_display_path(run_dir).absolute()}|{identity.digest}",
        identity=identity,
        tasks_document=tasks_document,
        tasks_info_document=info_document,
    )


def _recover_generation_pair_transaction_locked(
    run_dir: str | Path | GenerationDirectoryHandles,
) -> bool:
    run_path: RunDirectory = (
        run_dir if isinstance(run_dir, GenerationDirectoryHandles) else Path(run_dir)
    )
    manifest_path = _run_entry_path(run_path, PAIR_TRANSACTION_MANIFEST_FILENAME)
    _require_safe_backup_recovery_available()
    manifest_temp_entries = generation_pair_transaction_manifest_temp_entries(
        run_path
    )
    manifest_source = manifest_path
    orphan_temp = False
    evidence: list[_PinnedManifestEvidence] = []
    preflight: _RecoveryArtifactPreflight | None = None
    if not _run_entry_exists(run_path, PAIR_TRANSACTION_MANIFEST_FILENAME):
        if not manifest_temp_entries:
            return False
        if len(manifest_temp_entries) != 1:
            raise ValueError(
                "generation pair transaction has ambiguous orphan manifest temps"
            )
        manifest_source = manifest_temp_entries[0]
        _canonical_manifest_temp_transaction_id(manifest_source)
        orphan_temp = True
    try:
        manifest_evidence = _read_pinned_transaction_manifest(
            run_path,
            manifest_source if orphan_temp else manifest_path,
            fault_phase=(
                "after_manifest_temp_evidence_open"
                if orphan_temp
                else "after_live_manifest_evidence_open"
            ),
        )
        evidence.append(manifest_evidence)
        manifest = manifest_evidence.document
        expected_source = _run_entry_path(run_path, (
            f"{PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX}"
            f"{manifest['transaction_id']}"
            f"{PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX}"
        ))
        unexpected_temps = [
            candidate
            for candidate in manifest_temp_entries
            if candidate != expected_source
        ]
        if unexpected_temps:
            raise ValueError(
                "generation pair transaction has ambiguous orphan manifest temps"
            )
        if orphan_temp:
            if manifest_source != expected_source:
                raise ValueError(
                    "generation pair orphan manifest temp identity disagrees"
                )
        elif expected_source in manifest_temp_entries:
            temp_evidence = _read_pinned_transaction_manifest(
                run_path,
                expected_source,
                fault_phase="after_manifest_temp_evidence_open",
            )
            evidence.append(temp_evidence)
            _validate_unpublished_manifest_successor(
                manifest, temp_evidence.document
            )
        manifest_temp_names = tuple(
            candidate.name for candidate in manifest_temp_entries
        )
        _require_manifest_evidence_snapshot_unchanged(
            evidence,
            manifest_temp_names=manifest_temp_names,
            live_manifest_present=not orphan_temp,
        )
        preflight = _preflight_recovery_artifacts(run_path, manifest)
        _validate_transaction_destination_binding(run_path, manifest, preflight)
        _require_manifest_evidence_snapshot_unchanged(
            evidence,
            manifest_temp_names=manifest_temp_names,
            live_manifest_present=not orphan_temp,
        )
        finished_new = False
        if (
            not orphan_temp
            and manifest["version"] == 2
            and manifest["phase"] == "accepted"
        ):
            finished_new = _finish_new_transaction_state(run_path, manifest)
        if finished_new:
            identity = build_generation_run_identity_key(manifest["identity"])
            finished_new = _validate_committed_pair_and_index(
                run_path,
                identity=identity,
                tasks_filename=manifest["tasks"],
                tasks_info_filename=manifest["tasks_info"],
            ) is not None
        if not finished_new:
            _restore_old_transaction_state(run_path, manifest, preflight)
        _cleanup_pair_transaction(run_path, manifest, preflight)
        return True
    finally:
        evidence_descriptors = _relinquish_pinned_manifest_evidence(evidence)
        if preflight is not None:
            preflight.adopt_descriptors(evidence_descriptors)
            preflight.close()
        else:
            _close_owned_descriptors(evidence_descriptors)


def recover_generation_pair_transaction(
    run_dir: str | Path | GenerationDirectoryHandles,
) -> bool:
    """Recover an interrupted pair/index transaction under the directory lock."""
    run_path = run_dir if isinstance(run_dir, GenerationDirectoryHandles) else Path(run_dir)
    if not generation_pair_transaction_has_pending_evidence(run_path):
        return False
    with dir_lock(run_dir):
        return _recover_generation_pair_transaction_locked(run_dir)


def _restore_and_cleanup_pair_transaction(
    run_dir: RunDirectory, manifest: dict[str, Any]
) -> None:
    preflight = _preflight_recovery_artifacts(run_dir, manifest)
    try:
        _restore_and_cleanup_pair_transaction_with_preflight(
            run_dir, manifest, preflight
        )
    finally:
        preflight.close()


def _restore_and_cleanup_pair_transaction_with_preflight(
    run_dir: RunDirectory,
    manifest: dict[str, Any],
    preflight: _RecoveryArtifactPreflight,
) -> None:
    _restore_old_transaction_state(run_dir, manifest, preflight)
    _cleanup_pair_transaction(run_dir, manifest, preflight)


def persist_repaired_generation_pair_snapshot(
    snapshot: Any,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    *,
    repair_outcome: dict[str, Any],
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[TValidationArtifact]
    ],
    precommit_decision: CompleteValidationDecision[TValidationArtifact],
    indent: int = 2,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> TValidationArtifact:
    """Replace only the sequence maps in one validated indexed pair snapshot."""
    result = _persist_repaired_generation_pair_snapshot(
        snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
        complete_validator=complete_validator,
        precommit_decision=precommit_decision,
        indent=indent,
        directory_handles=directory_handles,
        include_transaction_id=False,
    )
    if isinstance(result, CommittedGenerationPairPersistenceResult):
        raise RuntimeError("artifact-only persistence returned transaction metadata")
    return result


def persist_repaired_generation_pair_snapshot_with_result(
    snapshot: Any,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    *,
    repair_outcome: dict[str, Any],
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[TValidationArtifact]
    ],
    precommit_decision: CompleteValidationDecision[TValidationArtifact],
    indent: int = 2,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> CommittedGenerationPairPersistenceResult[TValidationArtifact]:
    """Commit one validated pair and expose its actual transaction UUID."""
    result = _persist_repaired_generation_pair_snapshot(
        snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
        complete_validator=complete_validator,
        precommit_decision=precommit_decision,
        indent=indent,
        directory_handles=directory_handles,
        include_transaction_id=True,
    )
    if not isinstance(result, CommittedGenerationPairPersistenceResult):
        raise RuntimeError("transactional persistence returned no transaction metadata")
    return result


def _persist_repaired_generation_pair_snapshot(
    snapshot: Any,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    *,
    repair_outcome: dict[str, Any],
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[TValidationArtifact]
    ],
    precommit_decision: CompleteValidationDecision[TValidationArtifact],
    indent: int,
    directory_handles: GenerationDirectoryHandles | None,
    include_transaction_id: bool,
) -> (
    TValidationArtifact
    | CommittedGenerationPairPersistenceResult[TValidationArtifact]
):
    if directory_handles is None:
        candidate = getattr(snapshot, "directory_handles", None)
        if isinstance(candidate, GenerationDirectoryHandles):
            directory_handles = candidate
    candidate_view = build_repaired_generation_pair_view(
        snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
    )
    try:
        precommit_signature = _validation_decision_signature(precommit_decision)
    except ValueError as exc:
        raise CompletePairValidationRejected(
            "precommit validator returned a malformed decision"
        ) from exc
    if not precommit_decision.accepted:
        raise CompletePairValidationRejected(
            "precommit validator rejected the tentative pair",
            artifact=precommit_decision.artifact,
        )
    task_path = candidate_view.task_path
    task_info_path = candidate_view.task_info_path
    run_dir: RunDirectory = directory_handles or task_path.parent
    original_tasks_document = copy.deepcopy(snapshot.tasks_run.document)
    original_tasks_info_document = copy.deepcopy(snapshot.tasks_info_run.document)
    identity = candidate_view.identity

    with dir_lock(run_dir):
        _recover_generation_pair_transaction_locked(run_dir)
        require_owned_regular_file(run_dir, task_path, label="generation tasks snapshot")
        require_owned_regular_file(
            run_dir, task_info_path, label="generation task-info snapshot"
        )
        try:
            current_tasks_document = json.loads(
                _read_run_entry(run_dir, task_path.name)
            )
            current_tasks_info_document = json.loads(
                _read_run_entry(run_dir, task_info_path.name)
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("generation pair changed or became unreadable") from exc
        if current_tasks_document != original_tasks_document or (
            current_tasks_info_document != original_tasks_info_document
        ):
            raise RuntimeError("generation pair changed after inspection")

        entries = read_generation_run_index(run_dir, require_files=False)
        matching_entries = [entry for entry in entries if entry.identity == identity]
        if len(matching_entries) != 1:
            raise ValueError("generation run index no longer has one exact mapping")
        entry = matching_entries[0]
        if (
            entry.tasks_filename != task_path.name
            or entry.tasks_info_filename != task_info_path.name
        ):
            raise ValueError("generation pair snapshot disagrees with index ownership")

        transaction_kwargs = {
            "run_dir": run_dir,
            "tasks_filename": task_path.name,
            "tasks_info_filename": task_info_path.name,
            "tasks_bytes": _json_bytes(
                candidate_view.tasks_run.document, indent=indent
            ),
            "tasks_info_bytes": _json_bytes(
                candidate_view.tasks_info_run.document, indent=indent
            ),
            "index_bytes": generation_run_index_bytes(
                run_dir, entries, require_files=False
            ),
            "identity": identity,
            "acceptance_policy": "complete",
            "complete_validator": complete_validator,
            "precommit_signature": precommit_signature,
        }
        if include_transaction_id:
            transaction_result = _persist_pair_transaction_locked_with_result(
                **transaction_kwargs
            )
            if transaction_result.artifact is None:
                raise RuntimeError(
                    "complete generation pair transaction returned no artifact"
                )
            return CommittedGenerationPairPersistenceResult(
                artifact=transaction_result.artifact,
                transaction_id=transaction_result.transaction_id,
            )
        accepted_artifact = _persist_pair_transaction_locked(**transaction_kwargs)
    if accepted_artifact is None:
        raise RuntimeError("complete generation pair transaction returned no artifact")
    return accepted_artifact


def _persist_pair_transaction_locked(
    *,
    run_dir: RunDirectory,
    tasks_filename: str,
    tasks_info_filename: str,
    tasks_bytes: bytes,
    tasks_info_bytes: bytes,
    index_bytes: bytes,
    identity: GenerationRunIdentityKey,
    acceptance_policy: str = "structural",
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[Any]
    ]
    | None = None,
    precommit_signature: tuple[
        bool, tuple[str, ...], tuple[tuple[str, str], ...]
    ]
    | None = None,
) -> Any | None:
    return _persist_pair_transaction_locked_with_result(
        run_dir=run_dir,
        tasks_filename=tasks_filename,
        tasks_info_filename=tasks_info_filename,
        tasks_bytes=tasks_bytes,
        tasks_info_bytes=tasks_info_bytes,
        index_bytes=index_bytes,
        identity=identity,
        acceptance_policy=acceptance_policy,
        complete_validator=complete_validator,
        precommit_signature=precommit_signature,
    ).artifact


def _persist_pair_transaction_locked_with_result(
    *,
    run_dir: RunDirectory,
    tasks_filename: str,
    tasks_info_filename: str,
    tasks_bytes: bytes,
    tasks_info_bytes: bytes,
    index_bytes: bytes,
    identity: GenerationRunIdentityKey,
    acceptance_policy: str = "structural",
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[Any]
    ]
    | None = None,
    precommit_signature: tuple[
        bool, tuple[str, ...], tuple[tuple[str, str], ...]
    ]
    | None = None,
) -> CommittedGenerationPairPersistenceResult[Any | None]:
    if acceptance_policy not in {"structural", "complete"}:
        raise ValueError("generation pair transaction acceptance policy is invalid")
    if acceptance_policy == "complete" and (
        complete_validator is None or precommit_signature is None
    ):
        raise ValueError("complete generation pair transaction validator is required")
    _require_safe_backup_recovery_available()
    _recover_generation_pair_transaction_locked(run_dir)
    transaction_id = uuid.uuid4().hex
    live_backup = _open_live_backup_directories(run_dir, transaction_id)
    try:
        artifact = _persist_pair_transaction_with_live_backup_locked(
            run_dir=run_dir,
            tasks_filename=tasks_filename,
            tasks_info_filename=tasks_info_filename,
            tasks_bytes=tasks_bytes,
            tasks_info_bytes=tasks_info_bytes,
            index_bytes=index_bytes,
            identity=identity,
            acceptance_policy=acceptance_policy,
            complete_validator=complete_validator,
            precommit_signature=precommit_signature,
            transaction_id=transaction_id,
            live_backup=live_backup,
        )
        return CommittedGenerationPairPersistenceResult(
            artifact=artifact,
            transaction_id=transaction_id,
        )
    finally:
        live_backup.close()


def _persist_pair_transaction_with_live_backup_locked(
    *,
    run_dir: RunDirectory,
    tasks_filename: str,
    tasks_info_filename: str,
    tasks_bytes: bytes,
    tasks_info_bytes: bytes,
    index_bytes: bytes,
    identity: GenerationRunIdentityKey,
    acceptance_policy: str,
    complete_validator: Callable[
        [CommittedGenerationPairView], CompleteValidationDecision[Any]
    ]
    | None,
    precommit_signature: tuple[
        bool, tuple[str, ...], tuple[tuple[str, str], ...]
    ]
    | None,
    transaction_id: str,
    live_backup: _LiveBackupDirectories,
) -> Any | None:
    manifest_path = _run_entry_path(run_dir, PAIR_TRANSACTION_MANIFEST_FILENAME)
    backup_root = live_backup.backup_root
    backup_dir = backup_root / transaction_id
    destinations = [
        (_run_entry_path(run_dir, tasks_filename), tasks_bytes),
        (_run_entry_path(run_dir, tasks_info_filename), tasks_info_bytes),
        (_run_entry_path(run_dir, GENERATION_RUN_INDEX_FILENAME), index_bytes),
    ]
    records: list[dict[str, Any]] = []
    staged_paths: list[Path] = []
    manifest_temp = _run_entry_path(
        run_dir, f".generation-pair-manifest-{transaction_id}.tmp"
    )
    manifest_published = False
    try:
        _inject_pair_transaction_fault("after_backup_dir_create")
        for position, (destination, content) in enumerate(destinations):
            staged = _run_entry_path(
                run_dir, f".generation-pair-{transaction_id}-{position}.tmp"
            )
            backup = backup_dir / f"{position}.backup"
            staged_paths.append(staged)
            _write_run_entry(run_dir, staged.name, content, exclusive=True)
            _inject_pair_transaction_fault(f"after_stage_write_{position}")
            record = _transaction_record(
                destination=destination,
                staged=staged,
                backup=backup,
                new_bytes=content,
                live_backup=live_backup,
                run_dir=run_dir,
            )
            records.append(record)
            _inject_pair_transaction_fault(f"after_backup_write_{position}")
        os.fsync(live_backup.backup_transaction_fd)
        manifest: dict[str, Any] = {
            "version": PAIR_TRANSACTION_VERSION,
            "transaction_id": transaction_id,
            "identity_digest": identity.digest,
            "identity": identity.payload,
            "tasks": tasks_filename,
            "tasks_info": tasks_info_filename,
            "backup_dir": str(backup_dir),
            "acceptance_policy": acceptance_policy,
            "phase": "staged",
            "records": records,
        }
        live_preflight = _preflight_live_transaction_artifacts(
            manifest, live_backup
        )
        _write_transaction_manifest(run_dir, manifest)
        manifest_published = True
    except BaseException:
        if not manifest_published and not (
            _run_entry_exists(run_dir, PAIR_TRANSACTION_MANIFEST_FILENAME)
        ):
            staged_paths.append(manifest_temp)
            _cleanup_pre_manifest_artifacts(
                run_dir,
                staged_paths=staged_paths,
                live_backup=live_backup,
            )
        raise
    _inject_pair_transaction_fault("after_staging")

    _replace_run_entry(run_dir, records[0]["staged"], tasks_filename)
    manifest["phase"] = "tasks_replaced"
    _write_transaction_manifest(run_dir, manifest)
    _inject_pair_transaction_fault("after_first_pair_replace")

    _replace_run_entry(run_dir, records[1]["staged"], tasks_info_filename)
    manifest["phase"] = "pair_replaced"
    _write_transaction_manifest(run_dir, manifest)
    _inject_pair_transaction_fault("before_index_publication")

    _replace_run_entry(
        run_dir, records[2]["staged"], GENERATION_RUN_INDEX_FILENAME
    )
    manifest["phase"] = "index_published"
    _write_transaction_manifest(run_dir, manifest)
    _inject_pair_transaction_fault("after_index_publication")

    if any(
        _path_hash(run_dir, record["destination"]) != record["new_hash"]
        for record in records
    ):
        raise RuntimeError("generation pair transaction committed hash disagreement")
    committed_view = _validate_committed_pair_and_index(
        run_dir,
        identity=identity,
        tasks_filename=tasks_filename,
        tasks_info_filename=tasks_info_filename,
    )
    if committed_view is None:
        raise RuntimeError("generation pair transaction validator stack failed")
    manifest["phase"] = "hashes_verified"
    _write_transaction_manifest(run_dir, manifest)

    accepted_artifact: Any | None = None
    if acceptance_policy == "complete":
        assert complete_validator is not None
        assert precommit_signature is not None
        _inject_pair_transaction_fault("before_complete_validator")
        try:
            committed_decision = complete_validator(committed_view)
            committed_signature = _validation_decision_signature(
                committed_decision
            )
        except Exception as exc:
            manifest["phase"] = "rollback_started"
            _write_transaction_manifest(run_dir, manifest)
            _restore_and_cleanup_pair_transaction_with_preflight(
                run_dir, manifest, live_preflight
            )
            raise CompletePairValidationRejected(
                "committed validator raised an exception"
            ) from exc
        if not committed_decision.accepted:
            manifest["phase"] = "rollback_started"
            _write_transaction_manifest(run_dir, manifest)
            _restore_and_cleanup_pair_transaction_with_preflight(
                run_dir, manifest, live_preflight
            )
            raise CompletePairValidationRejected(
                "committed validator rejected the pair",
                artifact=committed_decision.artifact,
            )
        if committed_signature != precommit_signature:
            manifest["phase"] = "rollback_started"
            _write_transaction_manifest(run_dir, manifest)
            _restore_and_cleanup_pair_transaction_with_preflight(
                run_dir, manifest, live_preflight
            )
            raise CompletePairValidationRejected(
                "precommit and committed validator decisions disagree",
                artifact=committed_decision.artifact,
            )
        accepted_artifact = committed_decision.artifact
        _inject_pair_transaction_fault("after_complete_validator")

    _inject_pair_transaction_fault("before_durable_acceptance")
    manifest["phase"] = "accepted"
    _write_transaction_manifest(run_dir, manifest)
    _inject_pair_transaction_fault("after_durable_acceptance")
    _inject_pair_transaction_fault("before_manifest_cleanup")
    _cleanup_pair_transaction(run_dir, manifest, live_preflight)
    return accepted_artifact


def _persist_generation_state_locked(
    *,
    write_output_bool: bool,
    data_dir: str,
    parser: ArgumentParser,
    args: Namespace,
    encoded_arg_keys: Sequence[str],
    hidden_arg_keys: Sequence[str],
    exposed_arg_keys: Sequence[str],
    args_dict: dict[str, Any],
    generation_run_info: dict[str, Any],
    task_counter: int,
    requested_task_sequences: int,
    seen_sequence_keys: set[str],
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    prev_tasks_path_str: str | None,
    prev_tasks_info_path_str: str | None,
    logger: logging.Logger,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> tuple[str | None, str | None]:
    if not write_output_bool:
        return prev_tasks_path_str, prev_tasks_info_path_str
    tasks_run_info, tasks_info_info = build_generation_run_info_payloads(
        generation_run_info=generation_run_info,
        task_counter=task_counter,
        requested_task_sequences=requested_task_sequences,
        seen_sequence_keys=seen_sequence_keys,
    )
    run_dir: RunDirectory = directory_handles or Path(data_dir)
    _recover_generation_pair_transaction_locked(run_dir)
    existing_entries = (
        read_generation_run_index(run_dir, require_files=False)
        if _run_entry_exists(run_dir, GENERATION_RUN_INDEX_FILENAME)
        else []
    )
    identity = build_generation_run_identity_key(args)
    matching_entries = [
        entry
        for entry in existing_entries
        if entry.identity.digest == identity.digest
        and entry.identity.canonical_json == identity.canonical_json
    ]
    if any(
        entry.identity.digest == identity.digest
        and entry.identity.canonical_json != identity.canonical_json
        for entry in existing_entries
    ):
        raise ValueError("generation run identity digest collision")
    if len(matching_entries) > 1:
        raise ValueError("generation run index contains duplicate identity mapping")
    if matching_entries:
        target_tasks_filename = matching_entries[0].tasks_filename
        target_info_filename = matching_entries[0].tasks_info_filename
        require_owned_regular_file(
            run_dir,
            _run_entry_path(run_dir, target_tasks_filename),
            label="selected generation tasks destination",
        )
        require_owned_regular_file(
            run_dir,
            _run_entry_path(run_dir, target_info_filename),
            label="selected generation task-info destination",
        )
    else:
        target_tasks_filename, target_info_filename = build_generation_run_pair_filenames(
            identity
        )

    updated_entries = [
        entry for entry in existing_entries if entry.identity.digest != identity.digest
    ]
    updated_entries.append(
        GenerationRunIndexEntry(
            identity,
            target_tasks_filename,
            target_info_filename,
        )
    )
    # Validate the complete ownership publication before either pair member is touched.
    generation_run_index_bytes(run_dir, updated_entries, require_files=False)
    owned_targets = {
        filename
        for entry in matching_entries
        for filename in (entry.tasks_filename, entry.tasks_info_filename)
    }
    for filename in (target_tasks_filename, target_info_filename):
        if _run_entry_exists(run_dir, filename) and filename not in owned_targets:
            raise ValueError(
                f"generation persistence target {filename!r} already exists without index ownership"
            )

    target_tasks_path = _run_entry_path(run_dir, target_tasks_filename)
    target_info_path = _run_entry_path(run_dir, target_info_filename)
    if (
        prev_tasks_path_str is not None
        and Path(prev_tasks_path_str).name != target_tasks_filename
    ):
        raise ValueError("previous generation tasks path disagrees with index ownership")
    if (
        prev_tasks_info_path_str is not None
        and Path(prev_tasks_info_path_str).name != target_info_filename
    ):
        raise ValueError("previous generation tasks-info path disagrees with index ownership")
    tasks_document, tasks_info_document = build_generation_split_documents(
        args_dict=args_dict,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys={"gpt_model": "generation_model"},
        info=tasks_run_info,
        tasks_info_info=tasks_info_info,
        tasks=tasks,
        tasks_info=tasks_info,
    )
    tasks_document[GEN_KEYS.INFO][GEN_KEYS.RUN_TYPE] = GEN_KEYS.RUN_TYPE_TASKS
    tasks_info_document[GEN_KEYS.INFO][GEN_KEYS.RUN_TYPE] = GEN_KEYS.RUN_TYPE_TASKS_INFO
    tasks_bytes = _json_bytes(tasks_document, indent=args.indent_amount)
    tasks_info_bytes = _json_bytes(tasks_info_document, indent=args.indent_amount)
    index_bytes = generation_run_index_bytes(
        run_dir, updated_entries, require_files=False
    )
    _persist_pair_transaction_locked(
        run_dir=run_dir,
        tasks_filename=target_tasks_filename,
        tasks_info_filename=target_info_filename,
        tasks_bytes=tasks_bytes,
        tasks_info_bytes=tasks_info_bytes,
        index_bytes=index_bytes,
        identity=identity,
    )
    return str(target_tasks_path), str(target_info_path)


def persist_generation_state(
    *,
    write_output_bool: bool,
    data_dir: str,
    parser: ArgumentParser,
    args: Namespace,
    encoded_arg_keys: Sequence[str],
    hidden_arg_keys: Sequence[str],
    exposed_arg_keys: Sequence[str],
    args_dict: dict[str, Any],
    generation_run_info: dict[str, Any],
    task_counter: int,
    requested_task_sequences: int,
    seen_sequence_keys: set[str],
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    prev_tasks_path_str: str | None,
    prev_tasks_info_path_str: str | None,
    logger: logging.Logger,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> tuple[str | None, str | None]:
    """Persist one pair and its complete index update under one directory lock."""
    if not write_output_bool:
        return prev_tasks_path_str, prev_tasks_info_path_str
    lock_target: str | GenerationDirectoryHandles = directory_handles or data_dir
    with dir_lock(lock_target, logger=logger):
        return _persist_generation_state_locked(
            write_output_bool=write_output_bool,
            data_dir=data_dir,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded_arg_keys,
            hidden_arg_keys=hidden_arg_keys,
            exposed_arg_keys=exposed_arg_keys,
            args_dict=args_dict,
            generation_run_info=generation_run_info,
            task_counter=task_counter,
            requested_task_sequences=requested_task_sequences,
            seen_sequence_keys=seen_sequence_keys,
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=prev_tasks_path_str,
            prev_tasks_info_path_str=prev_tasks_info_path_str,
            logger=logger,
            directory_handles=directory_handles,
        )


def persist_generation_cost_state(
    *,
    write_output_bool: bool,
    generation_cost_tracker: GenerationCostTracker,
    args: Namespace,
    requested_task_sequences: int,
    task_counter: int,
    generation_run_info: dict[str, Any],
    resumed_cost_summary: Optional[GenerationCostSummary],
    costs_gen_dir: str,
    status: Optional[str] = None,
    status_reason: Optional[str] = None,
) -> GenerationCostSummary | None:
    if not write_output_bool:
        return None
    if status is not None:
        generation_cost_tracker.status = status
    generation_cost_tracker.status_reason = status_reason
    generation_cost_tracker.num_tasks_in_single_sequence = args.num_tasks_in_single_sequence
    generation_cost_tracker.requested_sequences = requested_task_sequences
    generation_cost_tracker.completed_sequences = task_counter
    generation_cost_tracker.start_time = generation_run_info.get("start_time")
    generation_cost_tracker.end_time = generation_run_info.get("end_time")
    current_summary = generation_cost_tracker.summarize()
    summary_to_write = (
        _merge_generation_cost_summaries(resumed_cost_summary, current_summary)
        if resumed_cost_summary is not None
        else current_summary
    )
    write_cost_run_json(costs_gen_dir, summary_to_write)
    refresh_cost_markdown(costs_gen_dir)
    return summary_to_write
