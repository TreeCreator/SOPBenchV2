"""File that contains functions that does basic read and write of external files."""

from env.helpers.basic_operation import call_safely

import errno
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, TypeVar


"""Basic read and write"""

def read_data_file(
    data_dir: str | Path,
    document_name: str | Path | None = None,
    encoding: str = 'utf-8',
    parse_json: bool = True
) -> Any:
    """returns the data in a file"""
    file_path = Path(data_dir) / document_name if document_name is not None else Path(data_dir)
    if not file_path.exists(): return None
    fd = os.open(file_path, os.O_RDONLY)
    with os.fdopen(fd, "r", encoding=encoding) as f:
        return json.load(f) if parse_json else f.read()

def normalize_json_data(
    data: Any,
    *,
    normalize_null_literals: bool = True,
) -> Any:
    """Normalize JSON-loaded data after reading while preserving plain file reads."""
    if normalize_null_literals and data == "null": return None
    if isinstance(data, list):
        return [normalize_json_data(item, normalize_null_literals=normalize_null_literals) for item in data]
    if isinstance(data, dict):
        return {
            normalize_json_data(key, normalize_null_literals=normalize_null_literals): normalize_json_data(
                value,
                normalize_null_literals=normalize_null_literals,
            )
            for key, value in data.items()
        }
    return data

def atomic_write_json(
    data: object,
    path: str | Path,
    *,
    indent: int = 2,
    encoding: str = "utf-8",
    option: str = 'w'
):
    "write to a file atomically by using temp extensions"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".__tmp__.{path.name}.",
        suffix=".tmp",
        text=True,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, option, encoding=encoding) as f:
            if option == "a" and path.exists():
                existing_text = read_data_file(path, encoding=encoding, parse_json=False)
                f.write(existing_text)
            if isinstance(data, str): f.write(data)
            else: json.dump(data, f, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

def write_data_file(
    data: Any,
    data_dir: str | Path,
    document_name: str | Path | None = None,
    indent : int = 2,
    encoding: str = 'utf-8',
    option: str = 'w'
):
    "writes to a file"
    file_path = os.path.join(data_dir, document_name) if document_name else data_dir
    # atomic_write_json(data, file_path, indent=indent, encoding=encoding, option=option)
    
    try: atomic_write_json(data, file_path, indent=indent, encoding=encoding, option=option)
    except:
        from env.helpers import get_dict_str
        print(get_dict_str(data))
        raise

def read_operation_write_data_file(
    operation: Callable,
    dir_name: str | Path,
    file_name: str | Path | None = None,
    *,
    encoding: str = 'utf-8',
    parse_json: bool = True,
    indent : int = 2,
):
    """
    Reads the file, performs an operation, and writes back to the file.
    `operation` should have the data as the first parameter. It should be partially defined with other parameters already defined.
    """
    data = read_data_file(dir_name, file_name, encoding=encoding, parse_json=parse_json)
    data = call_safely(operation, data)
    write_data_file(data, dir_name, file_name, encoding=encoding, indent=indent)

def obtain_data_filenames(search_dir: str = "data") -> list[str]:
    "obtains a list of filenames within a directory"
    res = []
    for item in os.listdir(search_dir):
        if os.path.isfile(os.path.join(search_dir, item)):
            res.append(item)
    return res

def read_filenames_in_dir(search_dir: str, ignore_filetypes: list[str] = ["statistics_"]) -> list[str]:
    "reads and returns the filenames in a directory"
    filenames = []
    for item in os.listdir(search_dir):
        if not any(item.find(word)==0 for word in ignore_filetypes)\
            and os.path.isfile(os.path.join(search_dir, item)): filenames.append(item)
    return filenames

def clean_files(
    directory: str | Path,
    prefix: str | tuple[str, ...] | list[str],
    max_num_files: int,
    *,
    write_grace_seconds: int = 10,
    logger: logging.Logger | None = None,
):
    """Delete oldest matching files, skipping files that are currently in use or being written to."""
    if max_num_files < 0: raise ValueError("max_num_files must be non-negative")
    directory = Path(directory)
    prefixes = tuple(prefix) if isinstance(prefix, list) else prefix
    if not directory.exists(): return
    files_with_mtime: list[tuple[float, Path]] = []
    for path in directory.iterdir():
        try:
            if path.is_file() and path.name.startswith(prefixes): files_with_mtime.append((path.stat().st_mtime, path))
        except OSError: continue
    files = [path for _, path in sorted(files_with_mtime)]
    num_files = len(files)
    if num_files <= max_num_files: return
    # Errors that commonly mean "locked", "busy", or "permission denied".
    in_use_errnos = {
        errno.EACCES,   # Permission denied
        errno.EPERM,    # Operation not permitted
        errno.EBUSY,    # Device or resource busy
    }
    # ETXTBSY is not available on every platform.
    if hasattr(errno, "ETXTBSY"): in_use_errnos.add(errno.ETXTBSY)
    for path in files:
        if num_files <= max_num_files: break
        # check if the file was recently modified
        try:
            if time.time() - path.stat().st_mtime < write_grace_seconds:
                if logger: logger.info(f"⏭️ Skipping recently modified file: {path}")
                continue
        except FileNotFoundError:
            num_files -= 1
            continue
        # remove the file
        try:
            path.unlink()
            num_files -= 1
            if logger: logger.info(f"🧹 Deleted old log file: {path}")
        except FileNotFoundError:
            # Another process already removed it. Count it as gone.
            num_files -= 1
        except PermissionError as e:
            # Most common Windows case for an open/in-use file.
            if logger: logger.info(f"⏭️ Skipping file in use or not removable yet: {path}: {e}")
        except OSError as e:
            if e.errno in in_use_errnos:
                if logger: logger.info(f"⏭️ Skipping file in use or being written to: {path}: {e}")
            else:
                if logger: logger.info(f"⚠️ Could not delete {path}: {e}")


"""Metadata reading generic"""

MetadataT = TypeVar("MetadataT")

def _resolve_existing_file(path: str | Path) -> Path | None:
    path = Path(path)
    if path.is_file(): return path
    if path.suffix or not path.parent.exists(): return None
    for candidate in sorted(path.parent.iterdir()):
        if candidate.is_file() and candidate.stem == path.name: return candidate
    return None

def read_metadata_file(
    path_file: str | Path,
    file_reader: Callable[[Path], MetadataT | None]
) -> MetadataT | None:
    """reading the metadata from a file"""
    # checking file existence
    resolved_path_file = _resolve_existing_file(path_file)
    if resolved_path_file is None: return None
    # open the file and read
    return file_reader(resolved_path_file)

def read_metadata_directory(
    path_directory: str | Path,
    file_reader: Callable[[Path], MetadataT | None],
    *,
    pattern: str = '*',
    recursive: bool = True,
) -> dict[str, MetadataT]:
    """reading all metadata from a directory"""
    # revealing all key files
    path_directory = Path(path_directory)
    globber = path_directory.rglob if recursive else path_directory.glob
    path_files = sorted(path for path in globber(pattern) if path.is_file())
    # reading all the keys
    data_directory = {}
    for path_file in path_files:
        data_file = read_metadata_file(path_file, file_reader)
        if data_file is None: continue
        path_file_stem = path_file.relative_to(path_directory).stem
        data_directory[path_file_stem] = data_file
    return data_directory


"""Metadata reading specifics"""

def read_key_file(path_file: str | Path) -> str | None:
    """reading the key from a file"""
    with open(path_file, 'r', encoding='utf-8', errors='ignore') as key_file:
        return key_file.readline().rstrip('\n')

def read_key(path_key: str | Path) -> str | None:
    """reading one key from a file"""
    return read_metadata_file(
        path_key,
        read_key_file
    )

def read_keys(
    path_directory: str | Path = "keys",
    *,
    pattern: str = '*',
    recursive: bool = True,
) -> dict[str, str]:
    """reading all keys from a directory"""
    return read_metadata_directory(
        path_directory,
        read_key_file,
        pattern=pattern,
        recursive=recursive
    )

def read_login_file(
    path_file: str | Path,
    *,
    encoding: str = 'utf-8',
    parse_json: bool = True
) -> dict | None:
    """reading the login from a file"""
    return read_data_file(path_file, encoding=encoding, parse_json=parse_json)

def read_login(
    path_login: str | Path,
    *,
    encoding: str = 'utf-8',
    parse_json: bool = True
) -> dict | None:
    """reading one login from a file"""
    return read_metadata_file(
        path_login,
        partial(read_login_file, encoding=encoding, parse_json=parse_json)
    )

def read_logins(
    path_directory: str | Path,
    *,
    pattern: str = '*',
    recursive: bool = True,
    encoding: str = 'utf-8',
    parse_json: bool = True
) -> dict[str, dict]:
    """reading all logins from a directory"""
    return read_metadata_directory(
        path_directory,
        partial(read_login_file, encoding=encoding, parse_json=parse_json),
        pattern=pattern,
        recursive=recursive
    )