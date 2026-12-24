"""File that handles the advanced read and write of data, such as run information and cost logging."""

from env.variables import KEYS, GEN_KEYS
from env.misc_helpers.util import EMPTY, DirectFilename
from env.misc_helpers.basic_read_and_write import atomic_write_json, read_data_file, write_data_file
from env.misc_helpers.lock_manager import (
    ProcessSession,
    async_dir_lock,
    dir_lock,
    get_optional_os_flag,
)
from env.misc_helpers.logs_and_metrics import get_logger
from env.misc_helpers.arg_encoding import (
    LoadedRun,
    MigrationPlan,
    build_schema_from_current_args,
    filter_args_dict_by_schema,
    filter_schema,
    default_filename_builder,
    encode_args_from_mapping,
    infer_known_run_type_from_path,
    namespace_to_ordered_args_dict,
    unwrap_stored_arg_value,
    plan_migrate_and_encode_run_jsons,
    rename_arg_keys,
    select_file_with_args
)
from env.helpers import (
    get_dict_str,
    get_iterable_str,
    convert_dep_jlist_to_ptuple
)

import inspect
import json
import logging
import os
import uuid
import copy
import stat
import sys
from argparse import ArgumentParser, Namespace
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tqdm import tqdm
from typing import Any, Callable, Mapping, Optional, Sequence, TypeGuard
from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles

class FileSearchError(Exception): pass

PAIR_TRANSACTION_MANIFEST_FILENAME = ".generation_pair_transaction.json"
PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX = ".generation-pair-manifest-"
PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX = ".tmp"


"""generation file writing retries"""

def generation_pair_transaction_manifest_temp_entries(
    run_dir: str | Path | GenerationDirectoryHandles,
) -> tuple[Path, ...]:
    """Return every entry in the writer-reserved manifest-temp namespace."""
    if isinstance(run_dir, GenerationDirectoryHandles):
        return tuple(
            run_dir.run_path / name
            for name in sorted(os.listdir(run_dir.run_fd))
            if name.startswith(PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX)
            and name.endswith(PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX)
        )
    run_path = Path(run_dir)
    try:
        children = run_path.iterdir()
        return tuple(
            sorted(
                (
                    child
                    for child in children
                    if child.name.startswith(PAIR_TRANSACTION_MANIFEST_TEMP_PREFIX)
                    and child.name.endswith(PAIR_TRANSACTION_MANIFEST_TEMP_SUFFIX)
                ),
                key=lambda path: path.name,
            )
        )
    except FileNotFoundError:
        return ()

def generation_pair_transaction_has_pending_evidence(
    run_dir: str | Path | GenerationDirectoryHandles,
) -> bool:
    """Pure name/type-agnostic check for live or staged transaction evidence."""
    if isinstance(run_dir, GenerationDirectoryHandles):
        return run_dir.run_entry_exists(
            PAIR_TRANSACTION_MANIFEST_FILENAME
        ) or bool(generation_pair_transaction_manifest_temp_entries(run_dir))
    manifest_path = Path(run_dir) / PAIR_TRANSACTION_MANIFEST_FILENAME
    try:
        manifest_path.lstat()
    except FileNotFoundError:
        return bool(generation_pair_transaction_manifest_temp_entries(run_dir))
    return True


"""fsync helpers for os durability"""

def write_fsynced_bytes(
    path: str | Path, data: bytes, *, exclusive: bool = False
) -> Path:
    """Safely write bytes without following a symlink at the artifact path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | get_optional_os_flag("O_NOFOLLOW")
    if exclusive:
        flags |= os.O_CREAT | os.O_EXCL
    else:
        try:
            path_stat = target.lstat()
        except FileNotFoundError:
            flags |= os.O_CREAT | os.O_EXCL
            path_stat = None
        else:
            if not stat.S_ISREG(path_stat.st_mode):
                raise ValueError(f"transaction artifact must be a regular file: {target}")
    try:
        descriptor = os.open(target, flags, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"transaction artifact must be created exclusively: {target}") from exc
    descriptor_stat = os.fstat(descriptor)
    try:
        current_stat = target.lstat()
        if not stat.S_ISREG(descriptor_stat.st_mode) or not os.path.samestat(
            descriptor_stat, current_stat
        ):
            raise ValueError(f"transaction artifact ownership changed: {target}")
        os.ftruncate(descriptor, 0)
    except BaseException:
        os.close(descriptor)
        raise
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return target

def fsync_directory(path: str | Path) -> None:
    """Flush directory-entry changes on platforms that support directory fsync."""
    if sys.platform.startswith("win"):
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

def replace_and_fsync(source: str | Path, destination: str | Path) -> None:
    destination_path = Path(destination)
    os.replace(source, destination_path)
    fsync_directory(destination_path.parent)

def unlink_and_fsync(path: str | Path) -> None:
    target = Path(path)
    target.unlink(missing_ok=True)
    if target.parent.exists():
        fsync_directory(target.parent)


"""argument encoding - read and write to files"""

def apply_migration_plans(
    plans: Sequence[MigrationPlan],
    *,
    indent_amount: int = 2,
    display_progress: bool = False,
):
    """
    Two-phase write:
    1) write all updated JSON documents to temp files
    2) delete all original source files
    3) replace temps into final paths

    This avoids rename-order problems like A->B while B->C.
    """
    pbar = tqdm(
        total=len(plans) * 3,
        desc="applying arg encoding migration",
        unit="file",
        disable=not display_progress,
    )
    # saving to a temporary location
    temp_records: list[tuple[Path, Path]] = []
    try:
        for plan in plans:
            plan.dest_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = plan.dest_path.with_name(f".__migrate__.{uuid.uuid4().hex}.{plan.dest_path.name}.tmp")
            write_data_file(plan.updated_document, temp_path, indent=indent_amount)
            temp_records.append((temp_path, plan.dest_path))
            pbar.update(1)
        # delete the original files
        for plan in plans:
            plan.source_path.unlink(missing_ok=True)
            pbar.update(1)
        # replace the temporary files into the final path
        for temp_path, dest_path in temp_records:
            temp_path.replace(dest_path)
            pbar.update(1)
    finally:
        pbar.close()

def is_committed_run_json_path(path: str | Path) -> bool:
    """
    Return whether `path` should be treated as a committed run JSON.

    Excludes:
    - non-files
    - hidden/dot files
    - temp files such as `.__tmp__.*`
    - lock files
    - files whose final suffix is not `.json`
    """
    if isinstance(path, str): path = Path(path)
    name = path.name
    if not path.is_file(): return False
    if path.suffix != ".json": return False
    if name.startswith("."): return False
    if name.endswith(".tmp"): return False
    if name == ".runs.lock": return False
    return True

def get_run_json_files_paths(
    run_dir: str | Path,
    *,
    recursive: bool = True,
    exclude_paths: Optional[Sequence[str | Path]] = None,
) -> list[Path]:
    """
    Gets the file paths of committed run JSON files from `run_dir`.

    Args:
        run_dir (str | Path): Directory to scan.
        recursive (bool): Whether to recurse into subdirectories.
        exclude_paths (Sequence[str | Path] | None): Specific paths to skip, e.g. the file currently being replaced.

    Returns:
        list[Path]: Loaded committed run JSONs in sorted path order.
    """
    run_dir = Path(run_dir)
    exclude_set = {
        Path(p).resolve() if isinstance(p, str) else p.resolve()
        for p in (exclude_paths or [])
    }
    candidate_paths = sorted(run_dir.rglob("*.json") if recursive else run_dir.glob("*.json"))
    committed_paths = [
        path
        for path in candidate_paths
        if is_committed_run_json_path(path) and path.resolve() not in exclude_set
    ]
    return committed_paths

def load_single_run_json(path: str | Path) -> LoadedRun:
    if isinstance(path, str): path = Path(path)
    if not is_committed_run_json_path(path):
        raise ValueError(f"{path} is not a committed run JSON file.")
    document = read_data_file(path)
    return _loaded_run_from_document(path, document)


def load_single_run_json_bytes(path: str | Path, data: bytes) -> LoadedRun:
    """Load one run from bytes already read through an authenticated handle."""
    path = Path(path)
    if (
        path.suffix != ".json"
        or path.name.startswith(".")
        or path.name.endswith(".tmp")
        or path.name == ".runs.lock"
    ):
        raise ValueError(f"{path} is not a committed run JSON file.")
    try:
        document = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path} is not valid JSON.") from exc
    return _loaded_run_from_document(path, document)


def _loaded_run_from_document(path: Path, document: Any) -> LoadedRun:
    # sanity checks
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a JSON object at the top level.")
    if KEYS.ARGS not in document:
        raise ValueError(f"{path} is missing the top-level 'args' key.")
    if not isinstance(document[KEYS.ARGS], dict):
        raise ValueError(f"{path} has a non-dict 'args' value.")
    # load the run with arguments
    args_dict = {
        key: unwrap_stored_arg_value(document[KEYS.ARGS][key])
        for key in document[KEYS.ARGS]
    }
    run_type = None
    info = document.get(KEYS.INFO)
    if isinstance(info, dict):
        read_run_type = info.get(KEYS.RUN_TYPE)
        if isinstance(read_run_type, str):
            run_type = read_run_type
    if run_type is None:
        run_type = infer_known_run_type_from_path(path)
    return LoadedRun(path=path, document=document, args=args_dict, run_type=run_type)

def load_run_json_files(
    run_dir: str | Path,
    *,
    recursive: bool = True,
    exclude_paths: Optional[Sequence[str | Path]] = None,
    ignore_invalid: bool = False,
) -> list[LoadedRun]:
    """
    Load only committed run JSON files from `run_dir`.

    Args:
        run_dir (str | Path): Directory to scan.
        recursive (bool): Whether to recurse into subdirectories.
        exclude_paths (Sequence[str | Path] | None): Specific paths to skip, e.g. the file currently being replaced.

    Returns:
        list[LoadedRun]: Loaded committed run JSONs in sorted path order.
    """
    committed_paths = get_run_json_files_paths(run_dir, recursive=recursive, exclude_paths=exclude_paths)
    loaded_runs: list[LoadedRun] = []
    for path in committed_paths:
        try:
            loaded_runs.append(load_single_run_json(path))
        except Exception:
            if not ignore_invalid:
                raise
    return loaded_runs

def migrate_and_encode_run_jsons(
    run_dir: str | Path,
    parser: ArgumentParser,
    current_args: Namespace,
    *, # everything afterwards are keyword only
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    recursive: bool = True,
    dry_run: bool = False,
    force_write: bool = False,
    indent_amount: int = 2,
    display_progress: bool = False,
    filename_builder: Callable[[str, Path], Path] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Essentially `plan_migrate_and_encode_run_jsons`, but with the reading and writing automated."""
    if logger is None: logger = get_logger()
    run_dir = Path(run_dir)
    try: loaded_runs = load_run_json_files(run_dir, recursive=recursive, ignore_invalid=True)
    except Exception as e:
        if force_write: loaded_runs = []
        else: raise
    current_encoding, plans = plan_migrate_and_encode_run_jsons(
        parser,
        current_args,
        loaded_runs,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        filename_builder=filename_builder,
        logger=logger,
    )
    if not dry_run:
        apply_migration_plans(
            plans,
            indent_amount=indent_amount,
            display_progress=display_progress,
        )
    return {
        "current_encoding": current_encoding,
        "plans": [
            {
                "from": str(plan.source_path),
                "to": str(plan.dest_path),
                "new_encoding": plan.new_encoding,
                "backfilled_keys": plan.backfilled_keys,
            }
            for plan in plans
        ],
    }

def resolve_current_run_encoding(
    run_dir: str | Path,
    parser: ArgumentParser,
    current_args: Namespace,
    *,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    recursive: bool = True,
    force_write: bool = False,
    filename_builder: Callable[[str, Path], Path] | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """Resolve the encoding identity for the current run without mutating files."""
    encoding_dict = migrate_and_encode_run_jsons(
        run_dir,
        parser,
        current_args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        recursive=recursive,
        dry_run=True,
        force_write=force_write,
        filename_builder=filename_builder,
        logger=logger,
    )
    return str(encoding_dict["current_encoding"])

def resolve_current_run_filename(
    parser: ArgumentParser,
    current_args: Namespace,
    *,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    run_type: str | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """
    Resolve the filename for the current run without scanning or migrating files.

    This is intentionally brittle for fast paths: inferred non-choice arguments use
    only the current parser defaults and current values, so callers should use this
    only when their filenames were produced by the same schema/defaults.
    """
    if logger is None: logger = get_logger()
    schema = build_schema_from_current_args(parser, current_args)
    persisted_schema = filter_schema(schema, hidden_arg_keys)
    current_args_dict = namespace_to_ordered_args_dict(current_args, persisted_schema)
    encoding_schema = filter_schema(persisted_schema, encoded_arg_keys, False)
    current_encoding = encode_args_from_mapping(
        args_dict=filter_args_dict_by_schema(current_args_dict, encoding_schema),
        schema=encoding_schema,
        observed_values_by_key={},
        exposed_arg_keys=exposed_arg_keys,
        logger=logger,
    )
    return f"{current_encoding}_{run_type}.json" if run_type else f"{current_encoding}.json"


"""generic read and write runs"""

def find_file_paths_by_content(
    run_dir: str | Path,
    criteria_fn: Callable[..., bool],
    *,
    recursive: bool = True,
    pattern: str = "*",
    encoding: str = "utf-8",
    load_fn: Callable[[Any], Any] = json.load,
    ignore_read_errors: bool = False,
) -> list[Path]:
    """
    Recursively finds files that satisfy the `criteria_fn` function within the `run_dir` directory.
    Will attempt to pass the `content` of the file and the `path` of the file.
    """
    # go through each found path
    run_dir = Path(run_dir)
    paths = sorted(run_dir.rglob(pattern) if recursive else run_dir.glob(pattern))
    matching_paths: list[Path] = []
    for path in paths:
        if not path.is_file(): continue
        try:
            with path.open("r", encoding=encoding) as f: content = load_fn(f)
        except Exception:
            if ignore_read_errors: continue
            raise
        # call the criteria function
        if call_criteria_fn(criteria_fn, content=content, path=str(path)):
            matching_paths.append(path)
    return matching_paths

def call_criteria_fn(
    criteria_fn: Callable[..., bool],
    *,
    content: Any,
    path: str | Path | None = None,
) -> bool:
    """
    Call a run-search criteria function using the shared convention.

    Criteria functions always receive `content`; they receive `path` only when
    their signature declares a `path` parameter.
    """
    sig = inspect.signature(criteria_fn)
    kwargs = {"content": content}
    if path is not None and "path" in sig.parameters:
        kwargs["path"] = str(path)
    return criteria_fn(**kwargs)

def read_run(
    run_dir: str | Path,
    criteria_fn: Callable[..., bool],
    *,
    logger: logging.Logger | None = None,
) -> tuple[Any | None, str | None]:
    """
    Reads and loads the run file based on some criteria function `criteria_fn`, looking into the directory `dir`.
    `criteria_fn` is inputted with the content and file path, returning a boolean if the file is found.
    """
    if logger is None: logger = get_logger()
    # find the file with these specifications
    paths = find_file_paths_by_content(run_dir, criteria_fn, pattern="*.json") # load each JSON file individually
    criteria_fn_str = _criteria_fn_str(criteria_fn)
    paths_str = f"Paths\n{get_iterable_str([str(p) for p in paths])}"
    if len(paths) > 1:
        raise FileSearchError(f"more than one matches found with the details below"
            f"\n{criteria_fn_str}\n{paths_str}")
    # read and load the experiment
    data, path = None, None
    if paths:
        path = str(paths[0])
        data = read_data_file(path)
        logger.info(f"(found) match is found with the arguments"
            f"\n{criteria_fn_str}\nPath: {path}")
    else: 
        logger.info(f"(not found) no match is found with the arguments"
            f"\n{criteria_fn_str}")
    return data, path

def write_run(
    data: Any,
    run_dir: str | Path,
    *,
    prev_path_str: str | None = None,
    parser = None,
    args = None,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    filename: str | None = None,
    filename_builder: Callable = default_filename_builder,
    run_type: str | None = None,
    output_path_key: str | None = None,
    indent_amount: int = 2,
    force_write: bool = False,
    logger: logging.Logger | None = None,
    migration_path_updates: dict[str, str] | None = None,
    lock_session: ProcessSession | None = None,
    lock_held: bool = False,
) -> str:
    """
    Writes `data` into a file in `dir`.
    
    Analogously in the read function, the encoded arg keys are essentially the "search criteria",
    defining filenames, and therefore file uniqueness, by the encoding string.
    
    Will always move the old file path to the new file path.
    """
    def save_info_key_value(data: Any, key: str | None, value: Any):
        if isinstance(data, dict) and key and value:
            if KEYS.INFO not in data: data[key] = {}
            if isinstance(data[KEYS.INFO], dict):
                data[KEYS.INFO][key] = value
    if isinstance(run_dir, str): run_dir = Path(run_dir)
    if logger is None: logger = get_logger()
    current_encoding: str | None = None
    lock_context = (
        nullcontext()
        if lock_held
        else dir_lock(run_dir, session=lock_session, logger=logger)
    )
    with lock_context:
        # 0) Write the run type into the data, skip if it cannot be written
        save_info_key_value(data, KEYS.RUN_TYPE, run_type)
        # 1) Migrate under the same lock.
        if parser is not None and args is not None and not filename:
            encoding_dict = migrate_and_encode_run_jsons(
                run_dir,
                parser,
                args,
                encoded_arg_keys=encoded_arg_keys,
                hidden_arg_keys=hidden_arg_keys,
                renamed_arg_keys=renamed_arg_keys,
                exposed_arg_keys=exposed_arg_keys,
                dry_run=False, # important: commit migration while holding the lock
                force_write=force_write,
                indent_amount=indent_amount,
                filename_builder=filename_builder,
                logger=logger
            )
            current_encoding = encoding_dict["current_encoding"]
            if migration_path_updates is not None:
                for plan_dict in encoding_dict["plans"]:
                    source = plan_dict["from"]
                    destination = plan_dict["to"]
                    for original, current in list(migration_path_updates.items()):
                        if current == source:
                            migration_path_updates[original] = destination
                    migration_path_updates[source] = destination
            filename = f"{current_encoding}_{run_type}.json" if run_type else f"{current_encoding}.json"
            # If the previous file was renamed by migration, follow it.
            if prev_path_str:
                for plan_dict in encoding_dict["plans"]:
                    if plan_dict["from"] == prev_path_str:
                        prev_path_str = plan_dict["to"]
                        break
        elif not filename:
            raise RuntimeError("No valid output filename resolutions to write.")
        # 2) Resolve final destination path.
        curr_path = run_dir / filename
        prev_path = Path(prev_path_str) if prev_path_str else None
        # 3) Save the destination path.
        save_info_key_value(data, output_path_key, str(curr_path))
        # 4) Write new file atomically first.
        atomic_write_json(data, curr_path, indent=indent_amount)
        # 5) Delete old file only after the new one exists.
        if prev_path is not None:
            try:
                # Normalize paths to avoid false mismatches
                prev_resolved = prev_path.resolve()
                curr_resolved = curr_path.resolve()
                # Only delete if paths are different and previous file exists
                if prev_resolved != curr_resolved and prev_path.exists():
                    logger.debug(f"Deleting old file: {prev_path}")
                    prev_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete old file {prev_path}: {e}")
    return str(curr_path)

async def write_run_async(
    data: Any,
    run_dir: str | Path,
    *,
    prev_path_str: str | None = None,
    parser = None,
    args = None,
    encoded_arg_keys: Sequence[str] | None = None,
    hidden_arg_keys: Sequence[str] | None = None,
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str] | None = None,
    filename: str | None = None,
    filename_builder: Callable = default_filename_builder,
    run_type: str | None = None,
    output_path_key: str | None = None,
    indent_amount: int = 2,
    force_write: bool = False,
    logger: logging.Logger | None = None,
    migration_path_updates: dict[str, str] | None = None,
    lock_session: ProcessSession | None = None,
) -> str:
    """Cooperatively wait for the directory lock before writing one run."""
    async with async_dir_lock(run_dir, session=lock_session, logger=logger):
        return write_run(
            data,
            run_dir,
            prev_path_str=prev_path_str,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded_arg_keys,
            hidden_arg_keys=hidden_arg_keys,
            renamed_arg_keys=renamed_arg_keys,
            exposed_arg_keys=exposed_arg_keys,
            filename=filename,
            filename_builder=filename_builder,
            run_type=run_type,
            output_path_key=output_path_key,
            indent_amount=indent_amount,
            force_write=force_write,
            logger=logger,
            migration_path_updates=migration_path_updates,
            lock_session=lock_session,
            lock_held=True,
        )


"""direct read and write runs"""

def has_direct_filename(filename: str | Path | None) -> bool:
    """Return whether a direct filename was supplied."""
    return filename is not None and str(filename).strip() != ""

def is_direct_filename(filename: DirectFilename) -> TypeGuard[str]:
    """Narrow a direct-filename argument from str | EMPTY to a non-empty str."""
    return filename is not EMPTY and isinstance(filename, str) and has_direct_filename(filename)

def _criteria_fn_str(criteria_fn: Callable[..., bool]) -> str:
    if isinstance(criteria_fn, partial):
        return (
            f"Criteria Function\n{criteria_fn.func=}"
            f"\ncriteria_fn.args\n{get_iterable_str(criteria_fn.args)}"
            f"\ncriteria_fn.keywords\n{get_dict_str(criteria_fn.keywords)}"
        )
    return f"Criteria Function\n{criteria_fn=}"

def read_direct_run(
    run_path: str | Path,
    criteria_fn: Callable[..., bool] | None = None,
    *,
    verify_file: bool = False,
    allow_missing: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[Optional[Any], Optional[str]]:
    """
    Read one exact run file path without directory search.

    When `verify_file` is true, `criteria_fn` is run against the loaded file
    content just like `read_run` would run it against search candidates.
    """
    if logger is None: logger = get_logger()
    run_path = Path(run_path)
    run_path_str = str(run_path)
    logger.info(f"(direct) run path requested: {run_path_str}")
    if not run_path.is_file():
        message = f"(direct) run path does not exist: {run_path_str}"
        if allow_missing:
            logger.info(message)
            return None, run_path_str
        raise FileNotFoundError(message)
    data = read_data_file(run_path)
    logger.info(f"(direct) run path used: {run_path_str}")
    if verify_file:
        if criteria_fn is None:
            raise ValueError("verify_file=True requires a criteria_fn for direct run reads.")
        criteria_str = _criteria_fn_str(criteria_fn)
        if not call_criteria_fn(criteria_fn, content=data, path=run_path_str):
            raise FileSearchError(
                "direct run file does not match the requested criteria"
                f"\n{criteria_str}\nPath: {run_path_str}"
            )
        logger.info(f"(direct) run path verified with the arguments\n{criteria_str}\nPath: {run_path_str}")
    return data, run_path_str

def write_direct_run(
    data: Any,
    run_path: str | Path,
    criteria_fn: Callable[..., bool] | None = None,
    *,
    verify_file: bool = False,
    prev_path_str: str | None = None,
    run_type: str | None = None,
    output_path_key: str | None = None,
    indent_amount: int = 2,
    force_write: bool = False,
    logger: logging.Logger | None = None,
    lock_session: ProcessSession | None = None,
    lock_held: bool = False,
) -> str:
    """
    Write one exact run file path without filename search or encoding.

    This preserves the useful `write_run` behavior without calling it:
    directory locking, atomic writes, optional run-type/path metadata, and
    previous-file cleanup.
    """
    def save_info_key_value(data: Any, key: str | None, value: Any):
        if isinstance(data, dict) and key and value:
            if KEYS.INFO not in data:
                data[KEYS.INFO] = {}
            if isinstance(data[KEYS.INFO], dict):
                data[KEYS.INFO][key] = value
    if logger is None: logger = get_logger()
    run_path = Path(run_path)
    logger.info(f"(direct) run write path requested: {run_path}")
    lock_context = (
        nullcontext()
        if lock_held
        else dir_lock(run_path.parent, session=lock_session, logger=logger)
    )
    with lock_context:
        if verify_file and run_path.exists():
            read_direct_run(
                run_path,
                criteria_fn,
                verify_file=True,
                allow_missing=force_write,
                logger=logger,
            )
        save_info_key_value(data, KEYS.RUN_TYPE, run_type)
        save_info_key_value(data, output_path_key, str(run_path))
        atomic_write_json(data, run_path, indent=indent_amount)
        if prev_path_str is not None:
            prev_path = Path(prev_path_str)
            try:
                if prev_path.resolve() != run_path.resolve() and prev_path.exists():
                    logger.debug(f"Deleting old file: {prev_path}")
                    prev_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete old file {prev_path}: {e}")
    logger.info(f"(direct) run write path used: {run_path}")
    return str(run_path)

async def write_direct_run_async(
    data: Any,
    run_path: str | Path,
    criteria_fn: Callable[..., bool] | None = None,
    *,
    verify_file: bool = False,
    prev_path_str: str | None = None,
    run_type: str | None = None,
    output_path_key: str | None = None,
    indent_amount: int = 2,
    force_write: bool = False,
    logger: logging.Logger | None = None,
    lock_session: ProcessSession | None = None,
) -> str:
    """Cooperatively wait for the directory lock before writing one direct run."""
    run_path = Path(run_path)
    async with async_dir_lock(
        run_path.parent,
        session=lock_session,
        logger=logger,
    ):
        return write_direct_run(
            data,
            run_path,
            criteria_fn,
            verify_file=verify_file,
            prev_path_str=prev_path_str,
            run_type=run_type,
            output_path_key=output_path_key,
            indent_amount=indent_amount,
            force_write=force_write,
            logger=logger,
            lock_session=lock_session,
            lock_held=True,
        )


"""generation read and write"""

GENERATION_TASKS_RUN_TYPE = GEN_KEYS.RUN_TYPE_TASKS
GENERATION_TASKS_INFO_RUN_TYPE = GEN_KEYS.RUN_TYPE_TASKS_INFO

def normalize_generation_tasks(tasks: dict[str, Any]) -> dict[str, Any]:
    """Cast generation task dependency payloads back into tuple form for runtime use."""
    tasks_normalized = copy.deepcopy(tasks)
    for task_key, task_value in tasks_normalized.items():
        if not isinstance(task_value, dict):
            continue
        for dep_key in (GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL, GEN_KEYS.ACTION_DEPENDENCIES):
            dep_payload = task_value.get(dep_key)
            if not isinstance(dep_payload, dict):
                continue
            task_value[dep_key] = {
                action: convert_dep_jlist_to_ptuple(dep_payload[action])
                for action in dep_payload
            }
    return tasks_normalized

def is_generation_tasks_document(content: Any) -> bool:
    info = content.get(GEN_KEYS.INFO) if isinstance(content, dict) else None
    return (
        isinstance(content, dict)
        and isinstance(content.get(GEN_KEYS.ARGS), dict)
        and isinstance(info, dict)
        and info.get(KEYS.RUN_TYPE) == GEN_KEYS.RUN_TYPE_TASKS
        and isinstance(content.get(GEN_KEYS.TASKS), dict)
    )

def is_generation_tasks_info_document(content: Any) -> bool:
    info = content.get(GEN_KEYS.INFO) if isinstance(content, dict) else None
    return (
        isinstance(content, dict)
        and isinstance(content.get(GEN_KEYS.ARGS), dict)
        and isinstance(info, dict)
        and info.get(KEYS.RUN_TYPE) == GEN_KEYS.RUN_TYPE_TASKS_INFO
        and isinstance(content.get(GEN_KEYS.TASKS_INFO), dict)
    )

def read_tasks(domain_system_dir: str | Path, tasks_filename: str | Path | None = None) -> dict:
    """Read generation task data from a wrapped generation tasks document."""
    tasks_document = read_data_file(domain_system_dir, tasks_filename)
    if not is_generation_tasks_document(tasks_document):
        raise ValueError("generation tasks file must be a wrapped generation tasks document")
    return normalize_generation_tasks(tasks_document[GEN_KEYS.TASKS])

def write_tasks(tasks:dict, domain_system_dir:str | Path, tasks_filename:str, indent_amount:int):
    """writes the data to the data directory, writes the dictionary without the first indent"""
    if not tasks:
        write_data_file({}, domain_system_dir, tasks_filename, indent=indent_amount)
        return
    first_bool = True
    keys_sorted = sorted(list(tasks.keys()))
    for key in keys_sorted:
        dict_key_str = f",\n\"{key}\": " if not first_bool else f"{{\n\"{key}\": "
        write_data_file(dict_key_str+json.dumps(tasks[key], indent=indent_amount),
            domain_system_dir, tasks_filename, option="a" if not first_bool else 'w')
        first_bool = False
    write_data_file("\n}", domain_system_dir, tasks_filename, option="a")

@dataclass
class GenerationSplitState:
    tasks: dict[str, Any]
    tasks_info: dict[str, Any]
    info: dict[str, Any]
    args: dict[str, Any]
    tasks_path: str
    tasks_info_path: str

def build_generation_tasks_document(
    *,
    args_dict: dict[str, Any],
    info: dict[str, Any],
    tasks: dict[str, Any],
) -> dict[str, Any]:
    return {
        GEN_KEYS.ARGS: copy.deepcopy(args_dict),
        GEN_KEYS.INFO: copy.deepcopy(info),
        GEN_KEYS.TASKS: copy.deepcopy(tasks),
    }

def build_generation_tasks_info_document(
    *,
    args_dict: dict[str, Any],
    info: dict[str, Any],
    tasks_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        GEN_KEYS.ARGS: copy.deepcopy(args_dict),
        GEN_KEYS.INFO: copy.deepcopy(info),
        GEN_KEYS.TASKS_INFO: copy.deepcopy(tasks_info),
    }


def build_generation_split_documents(
    *,
    args_dict: dict[str, Any],
    hidden_arg_keys: Sequence[str],
    renamed_arg_keys: Mapping[str, str] | None,
    info: dict[str, Any],
    tasks_info_info: dict[str, Any] | None,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the canonical wrapped documents used by split generation persistence."""
    persisted_args_dict = rename_arg_keys(args_dict, renamed_arg_keys)
    hidden_key_set = set(hidden_arg_keys)
    persisted_args_dict = {
        key: value
        for key, value in persisted_args_dict.items()
        if key not in hidden_key_set
    }
    return (
        build_generation_tasks_document(
            args_dict=persisted_args_dict, info=info, tasks=tasks
        ),
        build_generation_tasks_info_document(
            args_dict=persisted_args_dict,
            info=(tasks_info_info if tasks_info_info is not None else info),
            tasks_info=tasks_info,
        ),
    )

def write_generation_split_state(
    data_dir: str | Path,
    *,
    parser: ArgumentParser,
    args: Namespace,
    encoded_arg_keys: Sequence[str],
    hidden_arg_keys: Sequence[str],
    renamed_arg_keys: Mapping[str, str] | None = None,
    exposed_arg_keys: Sequence[str],
    args_dict: dict[str, Any],
    info: dict[str, Any],
    tasks_info_info: dict[str, Any] | None = None,
    tasks: dict[str, Any],
    tasks_info: dict[str, Any],
    prev_tasks_path_str: str | None = None,
    prev_tasks_info_path_str: str | None = None,
    tasks_filename: str | None = None,
    tasks_info_filename: str | None = None,
    indent_amount: int,
    force_write: bool = False,
    logger: logging.Logger | None = None,
    migration_path_updates: dict[str, str] | None = None,
    lock_held: bool = False,
) -> tuple[str, str]:
    tasks_document, tasks_info_document = build_generation_split_documents(
        args_dict=args_dict,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        info=info,
        tasks_info_info=tasks_info_info,
        tasks=tasks,
        tasks_info=tasks_info,
    )
    if (prev_tasks_path_str is None) != (prev_tasks_info_path_str is None):
        raise ValueError("generation split persistence requires both previous pair paths")
    if (tasks_filename is None) != (tasks_info_filename is None):
        raise ValueError("generation split persistence requires both target filenames")
    existing_tasks_filename = tasks_filename or (
        Path(prev_tasks_path_str).name if prev_tasks_path_str is not None else None
    )
    tasks_path = write_run(
        tasks_document,
        data_dir,
        prev_path_str=prev_tasks_path_str,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        renamed_arg_keys=renamed_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        filename=existing_tasks_filename,
        run_type=GENERATION_TASKS_RUN_TYPE,
        indent_amount=indent_amount,
        force_write=force_write,
        logger=logger,
        migration_path_updates=migration_path_updates,
        lock_held=lock_held,
    )
    tasks_info_resolution_kwargs: dict[str, Any]
    if tasks_info_filename is not None:
        tasks_info_resolution_kwargs = {"filename": tasks_info_filename}
    elif prev_tasks_info_path_str is None:
        tasks_info_resolution_kwargs = {
            "parser": parser,
            "args": args,
            "encoded_arg_keys": encoded_arg_keys,
            "hidden_arg_keys": hidden_arg_keys,
            "renamed_arg_keys": renamed_arg_keys,
            "exposed_arg_keys": exposed_arg_keys,
        }
    else:
        tasks_info_resolution_kwargs = {"filename": Path(prev_tasks_info_path_str).name}
    tasks_info_path = write_run(
        tasks_info_document,
        data_dir,
        prev_path_str=prev_tasks_info_path_str,
        **tasks_info_resolution_kwargs,
        run_type=GENERATION_TASKS_INFO_RUN_TYPE,
        indent_amount=indent_amount,
        force_write=force_write,
        logger=logger,
        migration_path_updates=migration_path_updates,
        lock_held=lock_held,
    )
    return tasks_path, tasks_info_path

def _extract_generation_tasks_state(content: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not is_generation_tasks_document(content):
        raise ValueError("generation tasks file must be a wrapped generation tasks document")
    return copy.deepcopy(content[GEN_KEYS.ARGS]), normalize_generation_tasks(content[GEN_KEYS.TASKS])

def _extract_generation_tasks_info_state(content: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not is_generation_tasks_info_document(content):
        raise ValueError("generation tasks-info file must be a wrapped generation tasks-info document")
    return (
        copy.deepcopy(content[GEN_KEYS.ARGS]),
        copy.deepcopy(content[GEN_KEYS.INFO]),
        copy.deepcopy(content[GEN_KEYS.TASKS_INFO]),
    )

def _select_wrapped_generation_document(
    content: Any,
    *,
    run_type: str,
    expected_shape_matches: bool,
    target_kwargs: dict[str, Any],
) -> bool:
    if not expected_shape_matches:
        return False
    info = content.get(KEYS.INFO) if isinstance(content, dict) else None
    if not isinstance(info, dict) or info.get(KEYS.RUN_TYPE) != run_type:
        return False
    return select_file_with_args(content, run_type=run_type, **target_kwargs)

def select_gendata_file(
    content: Any,
    path: str,
    *,
    run_type: str,
    **important_args,
) -> bool:
    """
    Returns `True` when a generation data file matches the requested run type and args.

    Supports encoded split files written with `write_run(...)`.
    """
    if run_type == GENERATION_TASKS_RUN_TYPE:
        return _select_wrapped_generation_document(
            content,
            run_type=run_type,
            expected_shape_matches=is_generation_tasks_document(content),
            target_kwargs=important_args,
        )
    if run_type == GENERATION_TASKS_INFO_RUN_TYPE:
        return _select_wrapped_generation_document(
            content,
            run_type=run_type,
            expected_shape_matches=is_generation_tasks_info_document(content),
            target_kwargs=important_args,
        )
    return select_file_with_args(content, run_type=run_type, **important_args)

def read_gendata(
    input_dirname: str | Path,
    important_args: dict[str, Any],
    *,
    run_type: str,
    logger: logging.Logger | None = None,
) -> tuple[Optional[dict], Optional[str]]:
    """Reads and loads generation data using the shared encoded-run selector path."""
    selector_kwargs = dict(important_args)
    return read_run(
        input_dirname,
        partial(select_gendata_file, run_type=run_type, **selector_kwargs),
        logger=logger,
    )

def read_generation_state(
    data_dir: str | Path,
    domain_str: str,
    num_tasks_in_single_sequence: int,
    num_sequences: int,
    *,
    important_args: Optional[dict[str, Any]] = None,
    logger: logging.Logger | None = None,
) -> GenerationSplitState:
    selector_kwargs = dict(important_args or {})
    selector_kwargs.setdefault("domain", domain_str)
    selector_kwargs.setdefault("num_tasks_in_single_sequence", num_tasks_in_single_sequence)
    selector_kwargs.setdefault("num_sequences", num_sequences)
    tasks_content, tasks_path = read_gendata(
        data_dir,
        selector_kwargs,
        run_type=GENERATION_TASKS_RUN_TYPE,
        logger=logger,
    )
    tasks_info_content, tasks_info_path = read_gendata(
        data_dir,
        selector_kwargs,
        run_type=GENERATION_TASKS_INFO_RUN_TYPE,
        logger=logger,
    )
    if tasks_content is None or tasks_path is None or tasks_info_content is None or tasks_info_path is None:
        raise FileNotFoundError(
            "Could not find wrapped generation split files matching the requested args.\n"
            f"Args: {get_dict_str(selector_kwargs)}"
        )
    tasks_args, tasks = _extract_generation_tasks_state(tasks_content)
    info_args, info, tasks_info = _extract_generation_tasks_info_state(tasks_info_content)
    if tasks_args != info_args:
        raise ValueError(
            f"Generation split files at {tasks_path} and {tasks_info_path} have mismatched embedded args."
        )
    return GenerationSplitState(
        tasks=tasks,
        tasks_info=tasks_info,
        info=info,
        args=tasks_args,
        tasks_path=tasks_path,
        tasks_info_path=tasks_info_path,
    )

def find_generation_tasks_path(
    data_dir: str | Path,
    domain: str,
    *,
    important_args: Optional[dict[str, Any]] = None,
    logger: logging.Logger | None = None,
) -> Path:
    selector_kwargs = dict(important_args or {})
    selector_kwargs.setdefault("domain", domain)
    _content, path = read_gendata(
        data_dir,
        selector_kwargs,
        run_type=GENERATION_TASKS_RUN_TYPE,
        logger=logger,
    )
    if path is None:
        raise FileNotFoundError(
            f"Could not find generation tasks file matching args {get_dict_str(selector_kwargs)} in {Path(data_dir)}."
        )
    return Path(path)


"""simulation read and write"""

def select_simdata_file(content: Any, *, run_type: str = "", **important_args) -> bool:
    """
    Returns `True` when a task file's contents matches the specifications of the conversation file we aim to find.
    Basing our search on important_args.
    """
    return select_file_with_args(content, run_type=run_type, **important_args)


"""evaluation read and write"""

def select_evaldata_file(content: Any, *, run_type: str = "", **important_args) -> bool:
    """
    Returns `True` when a task file's contents matches the specifications of the conversation file we aim to find.
    Basing our search on important_args.
    """
    return select_file_with_args(content, run_type=run_type, **important_args)
