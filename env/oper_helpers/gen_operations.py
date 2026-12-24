"""Generation operations."""

from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.misc_helpers.data_read_and_write import (
    is_generation_tasks_document,
    is_generation_tasks_info_document,
    load_single_run_json,
    load_single_run_json_bytes,
)
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
from env.gen_helpers.generation_run_index import (
    GENERATION_RUN_INDEX_FILENAME,
    GenerationRunIndexEntry,
    _publish_generation_run_index_locked,
    build_generation_run_identity_key,
    generation_run_index_bytes,
    require_owned_regular_file,
)
from env.gen_helpers.generation_repair import repair_expanded_dependency
from env.misc_helpers.lock_manager import dir_lock
from env.variables import (
    GEN_KEYS,
    domain_keys,
    domain_assistant_keys,
)
from env.helpers import (
    get_action_parameters,
    convert_dep_jlist_to_ptuple,
)

import copy
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

MIGRATION_SKIP_DIR_NAMES = {
    "backups",
    "backup",
    "docs",
    "eval",
    "sim",
    "temp",
    "tmp",
}


@dataclass(frozen=True)
class GenerationRunIndexBackfillPreview:
    output_dir: Path
    pair_count: int
    index_payload: dict[str, Any]


def preview_generation_run_index_backfill(
    output_dir: str | Path,
    *,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> GenerationRunIndexBackfillPreview:
    """Validate one legacy generation directory without publishing its index."""
    run_dir = Path(output_dir).absolute()
    if directory_handles is None:
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"generation output directory does not exist: {run_dir}"
            )
        with GenerationDirectoryHandles.open(
            run_dir.parent.parent, run_dir.parent.name, run_dir.name
        ) as opened_directories:
            return preview_generation_run_index_backfill(
                run_dir, directory_handles=opened_directories
            )
    with dir_lock(directory_handles or run_dir):
        entries, index_payload = _build_generation_run_index_backfill_candidate_locked(
            directory_handles or run_dir
        )
    return GenerationRunIndexBackfillPreview(
        output_dir=run_dir,
        pair_count=len(entries),
        index_payload=index_payload,
    )


def backfill_generation_run_index(
    output_dir: str | Path,
    *,
    directory_handles: GenerationDirectoryHandles | None = None,
) -> Path:
    """Explicitly validate one legacy generation directory and publish its full index."""
    run_dir = Path(output_dir).absolute()
    if directory_handles is None:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"generation output directory does not exist: {run_dir}")
        with GenerationDirectoryHandles.open(
            run_dir.parent.parent, run_dir.parent.name, run_dir.name
        ) as opened_directories:
            return backfill_generation_run_index(
                run_dir, directory_handles=opened_directories
            )
    with dir_lock(directory_handles or run_dir):
        return _backfill_generation_run_index_locked(
            directory_handles or run_dir
        )


def _backfill_generation_run_index_locked(
    run_dir: Path | GenerationDirectoryHandles,
) -> Path:
    entries, _index_payload = _build_generation_run_index_backfill_candidate_locked(
        run_dir
    )
    return _publish_generation_run_index_locked(run_dir, entries)


def _build_generation_run_index_backfill_candidate_locked(
    run_dir: Path | GenerationDirectoryHandles,
) -> tuple[list[GenerationRunIndexEntry], dict[str, Any]]:
    display_path = run_dir.run_path if isinstance(run_dir, GenerationDirectoryHandles) else run_dir
    candidates = (
        (display_path / name for name in os.listdir(run_dir.run_fd))
        if isinstance(run_dir, GenerationDirectoryHandles)
        else display_path.glob("*_tasks.json")
    )
    task_paths = sorted(
        path
        for path in candidates
        if path.name.endswith("_tasks.json")
        if path.name != GENERATION_RUN_INDEX_FILENAME
        and not path.name.endswith("_tasks_info.json")
    )
    info_paths = sorted(
        display_path / name
        for name in (
            os.listdir(run_dir.run_fd)
            if isinstance(run_dir, GenerationDirectoryHandles)
            else (path.name for path in display_path.glob("*_tasks_info.json"))
        )
        if name.endswith("_tasks_info.json")
    )
    expected_info_paths = {
        path.with_name(f"{path.name[:-len('_tasks.json')]}_tasks_info.json")
        for path in task_paths
    }
    orphan_info_paths = set(info_paths) - expected_info_paths
    if orphan_info_paths:
        raise ValueError(
            "legacy generation index backfill found orphan task-info files: "
            + ", ".join(path.name for path in sorted(orphan_info_paths))
        )

    entries: list[GenerationRunIndexEntry] = []
    for tasks_path in task_paths:
        require_owned_regular_file(run_dir, tasks_path, label="legacy generation tasks file")
        tasks_info_path = tasks_path.with_name(
            f"{tasks_path.name[:-len('_tasks.json')]}_tasks_info.json"
        )
        require_owned_regular_file(
            run_dir, tasks_info_path, label="legacy generation task-info sibling"
        )
        if isinstance(run_dir, GenerationDirectoryHandles):
            tasks_run = load_single_run_json_bytes(
                tasks_path, run_dir.read_run_bytes(tasks_path.name)
            )
            info_run = load_single_run_json_bytes(
                tasks_info_path, run_dir.read_run_bytes(tasks_info_path.name)
            )
        else:
            tasks_run = load_single_run_json(tasks_path)
            info_run = load_single_run_json(tasks_info_path)
        if not is_generation_tasks_document(tasks_run.document):
            raise ValueError(f"invalid generation tasks document: {tasks_path}")
        if not is_generation_tasks_info_document(info_run.document):
            raise ValueError(f"invalid generation task-info document: {tasks_info_path}")
        tasks_info = tasks_run.document.get(GEN_KEYS.INFO)
        info_info = info_run.document.get(GEN_KEYS.INFO)
        if not isinstance(tasks_info, dict) or tasks_info.get(GEN_KEYS.RUN_TYPE) != GEN_KEYS.RUN_TYPE_TASKS:
            raise ValueError(f"invalid embedded generation tasks run type: {tasks_path}")
        if not isinstance(info_info, dict) or info_info.get(GEN_KEYS.RUN_TYPE) != GEN_KEYS.RUN_TYPE_TASKS_INFO:
            raise ValueError(f"invalid embedded generation task-info run type: {tasks_info_path}")
        tasks_identity = build_generation_run_identity_key(tasks_run.args)
        info_identity = build_generation_run_identity_key(info_run.args)
        if tasks_identity != info_identity:
            raise ValueError(
                f"legacy generation pair has mismatched embedded args: {tasks_path}, {tasks_info_path}"
            )
        entries.append(
            GenerationRunIndexEntry(
                tasks_identity,
                tasks_path.name,
                tasks_info_path.name,
            )
        )
    index_payload = json.loads(generation_run_index_bytes(run_dir, entries))
    if not isinstance(index_payload, dict):
        raise ValueError("generation run index payload must be an object")
    return entries, index_payload


def _resolve_generation_migration_scan_root(data_dir: str | Path) -> Path:
    data_path = Path(data_dir)
    scan_root = data_path if data_path.name == "gen" else data_path / "gen"
    if scan_root.name != "gen" or scan_root.parent.name != "data":
        raise ValueError(
            f"Migration scan root must be data/gen or a gen directory under data; got {scan_root}."
        )
    return scan_root


def _is_relative_to_path(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _is_generated_tasks_migration_candidate(path: Path, scan_root: Path) -> bool:
    resolved_path = path.resolve()
    resolved_root = scan_root.resolve()
    if not _is_relative_to_path(resolved_path, resolved_root):
        return False
    if path.suffix != ".json":
        return False
    if not path.name.endswith("_tasks.json"):
        return False
    if path.name.endswith("_tasks_info.json") or path.name.endswith("_intermediate_tasks.json"):
        return False
    parts = path.relative_to(scan_root).parts
    if any(part.startswith(".") for part in parts):
        return False
    if any(part.lower() in MIGRATION_SKIP_DIR_NAMES for part in parts[:-1]):
        return False
    return True


def _get_wrapped_generation_domain(document: dict[str, Any]) -> str | None:
    args = document.get(GEN_KEYS.ARGS)
    if not isinstance(args, dict):
        return None
    domain = args.get("domain")
    return domain if isinstance(domain, str) else None


def _normalize_action_dependencies(action_dependencies: Any) -> dict[str, Any] | None:
    if not isinstance(action_dependencies, dict):
        return None
    normalized: dict[str, Any] = {}
    for action, dep in action_dependencies.items():
        normalized[action] = convert_dep_jlist_to_ptuple(copy.deepcopy(dep))
    return normalized


def _get_generation_dependency_metadata(domain: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, set[str]]]:
    if domain not in domain_assistant_keys or f"{domain}_strict" not in domain_keys:
        raise ValueError(f"Unsupported generation domain {domain!r}.")
    domain_system = domain_keys[f"{domain}_strict"]().evaluation_get_domain_system()
    domain_assistant = domain_assistant_keys[domain]
    return (
        domain_assistant.constraint_links,
        domain_assistant.constraint_dependencies,
        get_action_parameters(domain_system, domain_assistant),
    )


def _backup_migration_source(
    source_path: Path,
    source_bytes: bytes,
    *,
    scan_root: Path,
    backup_root: Path,
) -> None:
    relative_path = source_path.relative_to(scan_root)
    backup_path = backup_root / relative_path
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_bytes(source_bytes)


def migrate_generated_action_dependencies(
    data_dir: str,
    indent_amount: int,
    *,
    apply: bool = False,
    backup_dir: str | None = None,
) -> dict[str, int]:
    """
    Recompute persisted generation action dependencies in data/gen task files.

    Dry-run is the default. Apply mode writes backups outside data/gen before
    replacing changed files.
    """
    scan_root = _resolve_generation_migration_scan_root(data_dir)
    summary = {
        "scanned": 0,
        "eligible": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "errors": 0,
    }
    if not scan_root.exists():
        print(f"migrate_generated_action_dependencies summary: {summary} mode={'apply' if apply else 'dry-run'}")
        return summary

    backup_root: Path | None = None
    if apply:
        backup_root = Path(backup_dir) if backup_dir is not None else Path("diagnostics") / "migrations" / datetime.now().strftime("%Y%m%d_%H%M%S")
        if _is_relative_to_path(backup_root.resolve(), scan_root.resolve()):
            raise ValueError(f"Migration backup directory must be outside data/gen; got {backup_root}.")

    metadata_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, set[str]]]] = {}
    error_messages: list[str] = []
    candidates = sorted(scan_root.rglob("*_tasks.json"))
    for tasks_path in candidates:
        if not _is_generated_tasks_migration_candidate(tasks_path, scan_root):
            summary["skipped"] += 1
            continue
        summary["scanned"] += 1
        try:
            source_bytes = tasks_path.read_bytes()
            document = read_data_file(tasks_path)
            if not isinstance(document, dict):
                summary["skipped"] += 1
                continue

            if not is_generation_tasks_document(document):
                summary["skipped"] += 1
                continue

            tasks = document[GEN_KEYS.TASKS]
            if not isinstance(tasks, dict):
                summary["skipped"] += 1
                continue

            domain = _get_wrapped_generation_domain(document)
            if domain is None:
                summary["skipped"] += 1
                continue
            if domain not in metadata_cache:
                metadata_cache[domain] = _get_generation_dependency_metadata(domain)
            constraint_links, constraint_dependencies, action_parameters = metadata_cache[domain]

            summary["eligible"] += 1
            document_changed = False
            document_to_write: dict[str, Any] | None = None
            tasks_to_write: dict[str, Any] | None = None
            for task_id, task_sequence in tasks.items():
                if not isinstance(task_sequence, dict):
                    continue
                original_deps = _normalize_action_dependencies(
                    task_sequence.get(GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL)
                )
                current_deps = _normalize_action_dependencies(
                    task_sequence.get(GEN_KEYS.ACTION_DEPENDENCIES)
                )
                if original_deps is None or current_deps is None:
                    continue
                repaired_expanded = repair_expanded_dependency(
                    original_deps,
                    current_deps,
                    constraint_links,
                    constraint_dependencies,
                    action_parameters,
                )
                if repaired_expanded.changed_actions:
                    document_changed = True
                    if apply:
                        if document_to_write is None:
                            document_to_write = copy.deepcopy(document)
                            tasks_to_write = document_to_write[GEN_KEYS.TASKS]
                        if tasks_to_write is None:
                            raise RuntimeError("migration write document was not initialized")
                        write_task_sequence = tasks_to_write[task_id]
                        if not isinstance(write_task_sequence, dict):
                            raise RuntimeError(f"task sequence {task_id!r} changed type while preparing migration write")
                        write_task_sequence[GEN_KEYS.ACTION_DEPENDENCIES] = (
                            repaired_expanded.dependencies
                        )

            if document_changed:
                summary["updated"] += 1
                if apply:
                    if backup_root is None:
                        raise RuntimeError("backup root was not initialized for apply mode")
                    if document_to_write is None:
                        raise RuntimeError("migration write document was not initialized")
                    _backup_migration_source(
                        tasks_path,
                        source_bytes,
                        scan_root=scan_root,
                        backup_root=backup_root,
                    )
                    write_data_file(document_to_write, tasks_path, indent=indent_amount)
            else:
                summary["unchanged"] += 1
        except Exception as exc:
            summary["errors"] += 1
            error_message = f"error migrating {tasks_path}: {exc}"
            error_messages.append(error_message)
            print(error_message)

    mode = "apply" if apply else "dry-run"
    print(f"migrate_generated_action_dependencies summary: {summary} mode={mode}")
    if apply and backup_root is not None and summary["updated"] > 0:
        print(f"migration backups written to {backup_root}")
    if apply and summary["errors"] > 0:
        raise RuntimeError(
            f"migrate_generated_action_dependencies failed with {summary['errors']} error(s): "
            + "; ".join(error_messages)
        )
    return summary
