"""Project-scoped directory-lock layout and ownership records."""

import asyncio
import importlib
import json
import logging
import math
import os
import stat
import sys
import time
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Self
from uuid import UUID, uuid4

"""Configuration and backend selection"""

LOCK_RECORD_VERSION = 1
RUNTIME_DIRECTORY_NAME = ".runtime"
LOCKS_DIRECTORY_NAME = "run-locks"
RESOURCE_LOCK_FILENAME = "lock.json"
RUNTIME_RECORD_TEMP_SUFFIX = ".tmp"
MAX_RUNTIME_RECORD_BYTES = 1024 * 1024
SESSION_LEASE_BYTE_OFFSET = MAX_RUNTIME_RECORD_BYTES + 1

def _select_mutex_backend(platform: str) -> str:
    return "windows" if platform.startswith("win") else "posix"

_MUTEX_BACKEND = _select_mutex_backend(sys.platform)
_fcntl = importlib.import_module("fcntl") if _MUTEX_BACKEND == "posix" else None
_msvcrt = importlib.import_module("msvcrt") if _MUTEX_BACKEND == "windows" else None
_ACTIVE_SESSION_LEASE_DESCRIPTORS: set[int] = set()


"""Operating-system capabilities"""

def get_optional_os_flag(name: str) -> int:
    value: object = getattr(os, name, 0)
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"os.{name} must be an integer")
    return value

def _get_effective_uid() -> int | None:
    get_effective_uid: object = getattr(os, "geteuid", None)
    if get_effective_uid is None:
        return None
    if not callable(get_effective_uid):
        raise TypeError("os.geteuid must be callable")
    effective_uid: object = get_effective_uid()
    if not isinstance(effective_uid, int) or isinstance(effective_uid, bool):
        raise TypeError("os.geteuid must return an integer")
    return effective_uid

def _register_after_fork_in_child(callback: Callable[[], None]) -> None:
    register_at_fork: object = getattr(os, "register_at_fork", None)
    if register_at_fork is None:
        return
    if not callable(register_at_fork):
        raise TypeError("os.register_at_fork must be callable")
    register_at_fork(after_in_child=callback)

_OS_BINARY_FLAG = get_optional_os_flag("O_BINARY")
_OS_DIRECTORY_FLAG = get_optional_os_flag("O_DIRECTORY")
_OS_NOFOLLOW_FLAG = get_optional_os_flag("O_NOFOLLOW")


"""Record schema validation"""

def _validate_uuid_hex(value: object, *, label: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{label} must be a UUID hex string") from exc
    if parsed.hex != value:
        raise ValueError(f"{label} must be a lowercase UUID hex string")

def _validate_resource_path(value: object) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError("resource_path must be a nonempty string")
    resource_path = PurePosixPath(value)
    if (
        resource_path.is_absolute()
        or not resource_path.parts
        or resource_path.as_posix() != value
        or "\\" in value
        or ".." in resource_path.parts
        or ":" in resource_path.parts[0]
        or resource_path.parts[0].casefold() == RUNTIME_DIRECTORY_NAME
    ):
        raise ValueError("resource_path must be a canonical project-relative path")

def _validate_nonempty_text(value: object, *, label: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty trimmed string")

def _validate_positive_pid(value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("pid must be a positive integer")

def _validate_timestamp(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite nonnegative number")
    timestamp = float(value)
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return timestamp

def _validate_payload_keys(
    payload: Mapping[str, object], expected_keys: set[str], *, label: str
) -> None:
    actual_keys = set(payload)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(str(key) for key in actual_keys - expected_keys)
        raise ValueError(
            f"{label} has invalid fields: missing={missing}, unexpected={unexpected}"
        )

def _get_payload_str(payload: Mapping[str, object], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value

def _get_payload_int(payload: Mapping[str, object], key: str) -> int:
    value = payload[key]
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value

def _get_payload_float(payload: Mapping[str, object], key: str) -> float:
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    return float(value)


"""Secure filesystem and serialization primitives"""

def _validate_owned_directory(
    path: Path, *, require_private: bool = True
) -> os.stat_result:
    try:
        path_stat = path.lstat()
    except OSError as exc:
        raise ValueError(f"runtime path must be an owned directory: {path}") from exc
    if not stat.S_ISDIR(path_stat.st_mode):
        raise ValueError(f"runtime path must be a real directory, not a symlink: {path}")
    effective_uid = _get_effective_uid()
    if effective_uid is not None:
        if path_stat.st_uid != effective_uid:
            raise ValueError(f"runtime directory must be owned by the current user: {path}")
        if require_private and path_stat.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise ValueError(f"runtime directory must be private to the current user: {path}")
    return path_stat

def _fsync_directory(path: Path) -> None:
    """Flush directory-entry changes where directory fsync is supported."""
    if sys.platform.startswith("win"):
        return
    _validate_owned_directory(path, require_private=False)
    flags = os.O_RDONLY | _OS_DIRECTORY_FLAG | _OS_NOFOLLOW_FLAG
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

def _ensure_owned_directory(path: Path) -> None:
    created = False
    try:
        path.mkdir(mode=0o700)
        created = True
    except FileExistsError:
        pass
    _validate_owned_directory(path)
    if created:
        _fsync_directory(path.parent)

def _validate_owned_regular_file(
    path: Path, descriptor_stat: os.stat_result, path_stat: os.stat_result
) -> None:
    if not stat.S_ISREG(descriptor_stat.st_mode) or not os.path.samestat(
        descriptor_stat, path_stat
    ):
        raise ValueError(f"runtime path must be an unchanged regular file: {path}")
    effective_uid = _get_effective_uid()
    if effective_uid is not None:
        if descriptor_stat.st_uid != effective_uid:
            raise ValueError(f"runtime file must be owned by the current user: {path}")
        if descriptor_stat.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise ValueError(f"runtime file must be private to the current user: {path}")

def _open_owned_regular_file(path: Path, flags: int, *, mode: int = 0o600) -> int:
    try:
        existing_stat = path.lstat()
    except FileNotFoundError:
        existing_stat = None
    if existing_stat is not None and not stat.S_ISREG(existing_stat.st_mode):
        raise ValueError(f"runtime path must be a regular file, not a symlink: {path}")
    flags |= _OS_BINARY_FLAG | _OS_NOFOLLOW_FLAG
    descriptor = os.open(path, flags, mode)
    try:
        descriptor_stat = os.fstat(descriptor)
        path_stat = path.lstat()
        _validate_owned_regular_file(path, descriptor_stat, path_stat)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor

def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("runtime record write made no progress")
        view = view[written:]

def _encode_runtime_payload(payload: Mapping[str, object]) -> bytes:
    if any(not isinstance(key, str) for key in payload):
        raise ValueError("runtime record payload keys must be strings")
    try:
        encoded = json.dumps(
            dict(payload),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("runtime record payload must be JSON serializable") from exc
    if len(encoded) > MAX_RUNTIME_RECORD_BYTES:
        raise ValueError("runtime record payload is too large")
    return encoded


"""Cross-platform advisory mutex primitives"""

def _try_acquire_mutex(descriptor: int, *, byte_offset: int = 0) -> bool:
    os.lseek(descriptor, byte_offset, os.SEEK_SET)
    if _MUTEX_BACKEND == "windows":
        windows_backend = _msvcrt
        if windows_backend is None:
            raise RuntimeError("Windows mutex backend is unavailable")
        try:
            windows_backend.locking(descriptor, windows_backend.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (13, 11):
                return False
            raise
    posix_backend = _fcntl
    if posix_backend is None:
        raise RuntimeError("POSIX mutex backend is unavailable")
    try:
        posix_backend.flock(
            descriptor, posix_backend.LOCK_EX | posix_backend.LOCK_NB
        )
        return True
    except BlockingIOError:
        return False

def _release_mutex(descriptor: int, *, byte_offset: int = 0) -> None:
    os.lseek(descriptor, byte_offset, os.SEEK_SET)
    if _MUTEX_BACKEND == "windows":
        windows_backend = _msvcrt
        if windows_backend is None:
            raise RuntimeError("Windows mutex backend is unavailable")
        windows_backend.locking(descriptor, windows_backend.LK_UNLCK, 1)
    else:
        posix_backend = _fcntl
        if posix_backend is None:
            raise RuntimeError("POSIX mutex backend is unavailable")
        posix_backend.flock(descriptor, posix_backend.LOCK_UN)


"""Process-session lease primitives"""

def _close_inherited_session_leases() -> None:
    for descriptor in tuple(_ACTIVE_SESSION_LEASE_DESCRIPTORS):
        try:
            os.close(descriptor)
        except OSError:
            pass
    _ACTIVE_SESSION_LEASE_DESCRIPTORS.clear()

_register_after_fork_in_child(_close_inherited_session_leases)

def _acquire_session_lease(path: Path) -> int:
    descriptor = _open_owned_regular_file(path, os.O_RDWR)
    try:
        if os.fstat(descriptor).st_size < 1:
            raise ValueError(f"process session record must not be empty: {path}")
        if not _try_acquire_mutex(
            descriptor, byte_offset=SESSION_LEASE_BYTE_OFFSET
        ):
            raise RuntimeError(f"new process session lease is unexpectedly busy: {path}")
        os.set_inheritable(descriptor, False)
    except BaseException:
        os.close(descriptor)
        raise
    _ACTIVE_SESSION_LEASE_DESCRIPTORS.add(descriptor)
    return descriptor

def _release_session_lease(descriptor: int, *, owner_pid: int) -> None:
    _ACTIVE_SESSION_LEASE_DESCRIPTORS.discard(descriptor)
    if os.getpid() == owner_pid:
        try:
            _release_mutex(descriptor, byte_offset=SESSION_LEASE_BYTE_OFFSET)
        finally:
            os.close(descriptor)
    else:
        os.close(descriptor)

def _session_lease_is_live(path: Path) -> bool | None:
    try:
        descriptor = _open_owned_regular_file(path, os.O_RDWR)
    except FileNotFoundError:
        return None
    acquired = False
    try:
        if os.fstat(descriptor).st_size < 1:
            raise ValueError(f"process session record must not be empty: {path}")
        acquired = _try_acquire_mutex(
            descriptor, byte_offset=SESSION_LEASE_BYTE_OFFSET
        )
        return not acquired
    finally:
        if acquired:
            try:
                _release_mutex(
                    descriptor, byte_offset=SESSION_LEASE_BYTE_OFFSET
                )
            finally:
                os.close(descriptor)
        else:
            os.close(descriptor)


"""Runtime registry filesystem primitives"""

def _ensure_registry_mutex_file(path: Path) -> None:
    created = False
    try:
        descriptor = _open_owned_regular_file(
            path, os.O_RDWR | os.O_CREAT | os.O_EXCL
        )
        created = True
    except FileExistsError:
        descriptor = _open_owned_regular_file(path, os.O_RDWR)
    try:
        if os.fstat(descriptor).st_size < 1:
            os.lseek(descriptor, 0, os.SEEK_SET)
            _write_all(descriptor, b"\0")
            os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if created:
        _fsync_directory(path.parent)

def _get_runtime_record_path(
    layout: "RuntimeLayout", path: str | Path
) -> tuple[Path, Path]:
    target = Path(path)
    if not target.is_absolute():
        target = layout.project_root / target
    target = Path(os.path.abspath(target))
    roots = (layout.invocations_dir, layout.sessions_dir, layout.resources_dir)
    record_root = next((root for root in roots if target.is_relative_to(root)), None)
    if record_root is None or target == record_root or target.suffix != ".json":
        raise ValueError(f"runtime record path is outside the record registry: {target}")
    relative_path = target.relative_to(record_root)
    if record_root in (layout.invocations_dir, layout.sessions_dir):
        if len(relative_path.parts) != 1:
            raise ValueError(f"runtime record path has unexpected nesting: {target}")
        _validate_uuid_hex(target.stem, label="runtime record identifier")
    else:
        if target.name != RESOURCE_LOCK_FILENAME or len(relative_path.parts) < 2:
            raise ValueError(f"resource lock path must end in {RESOURCE_LOCK_FILENAME}: {target}")
        resource_path = PurePosixPath(*relative_path.parts[:-1]).as_posix()
        _validate_resource_path(resource_path)
    return target, record_root

def _get_runtime_record_temp_target(
    layout: "RuntimeLayout", path: Path
) -> Path:
    name = path.name
    if not name.startswith(".") or not name.endswith(RUNTIME_RECORD_TEMP_SUFFIX):
        raise ValueError(f"runtime temporary record has an invalid name: {path}")
    body = name[1 : -len(RUNTIME_RECORD_TEMP_SUFFIX)]
    target_name, separator, temp_id = body.rpartition(".")
    if not separator or not target_name:
        raise ValueError(f"runtime temporary record has an invalid name: {path}")
    _validate_uuid_hex(temp_id, label="runtime temporary record identifier")
    target_path = path.with_name(target_name)
    _get_runtime_record_path(layout, target_path)
    return target_path

def _ensure_record_parent(record_root: Path, parent: Path) -> None:
    _validate_owned_directory(record_root)
    try:
        relative_parent = parent.relative_to(record_root)
    except ValueError as exc:
        raise ValueError(f"record parent escapes its registry root: {parent}") from exc
    current = record_root
    for part in relative_parent.parts:
        current /= part
        _ensure_owned_directory(current)

def _validate_record_parent(record_root: Path, parent: Path) -> None:
    _validate_owned_directory(record_root)
    try:
        relative_parent = parent.relative_to(record_root)
    except ValueError as exc:
        raise ValueError(f"record parent escapes its registry root: {parent}") from exc
    current = record_root
    for part in relative_parent.parts:
        current /= part
        _validate_owned_directory(current)

def _write_runtime_record_temp(path: Path, payload: Mapping[str, object]) -> Path:
    temp_path = path.parent / (
        f".{path.name}.{uuid4().hex}{RUNTIME_RECORD_TEMP_SUFFIX}"
    )
    descriptor = _open_owned_regular_file(
        temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
    )
    try:
        _write_all(descriptor, _encode_runtime_payload(payload))
        os.fsync(descriptor)
    except BaseException:
        os.close(descriptor)
        temp_path.unlink(missing_ok=True)
        raise
    os.close(descriptor)
    return temp_path

def _remove_temp_record(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass

def _remove_runtime_record_temp(layout: "RuntimeLayout", path: Path) -> None:
    target_path = _get_runtime_record_temp_target(layout, path)
    _, record_root = _get_runtime_record_path(layout, target_path)
    _validate_record_parent(record_root, path.parent)
    descriptor = _open_owned_regular_file(path, os.O_RDONLY)
    descriptor_stat = os.fstat(descriptor)
    os.close(descriptor)
    current_stat = path.lstat()
    _validate_owned_regular_file(path, descriptor_stat, current_stat)
    path.unlink()
    _fsync_directory(path.parent)

def _try_prune_empty_resource_directory(
    resource_root: Path, directory: Path
) -> bool:
    if directory == resource_root or not directory.is_relative_to(resource_root):
        return False
    try:
        _validate_owned_directory(directory)
        directory.rmdir()
    except (OSError, ValueError):
        return False
    _fsync_directory(directory.parent)
    return True

def _prune_empty_resource_parents(resource_root: Path, directory: Path) -> None:
    current = directory
    while _try_prune_empty_resource_directory(resource_root, current):
        current = current.parent


"""Registry mutex, layout, and record storage"""

@dataclass(frozen=True, slots=True)
class AdvisoryFileMutex:
    """Cross-platform advisory mutex backed by one permanent file inode."""

    path: Path

    def __post_init__(self) -> None:
        path = Path(os.path.abspath(Path(self.path)))
        object.__setattr__(self, "path", path)

    @contextmanager
    def hold(
        self,
        *,
        timeout: float | None = 120.0,
        retry_delay: float = 0.05,
    ) -> Generator[None, None, None]:
        """Hold the mutex for one metadata transaction."""
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("mutex timeout must be finite and nonnegative")
        if not math.isfinite(retry_delay) or retry_delay <= 0:
            raise ValueError("mutex retry delay must be finite and positive")
        _validate_owned_directory(self.path.parent)
        descriptor = _open_owned_regular_file(self.path, os.O_RDWR)
        if os.fstat(descriptor).st_size < 1:
            os.close(descriptor)
            raise ValueError(f"registry mutex file must not be empty: {self.path}")
        deadline = None if timeout is None else time.monotonic() + timeout
        acquired = False
        opened_pid = os.getpid()
        try:
            while not acquired:
                acquired = _try_acquire_mutex(descriptor)
                if acquired:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for registry mutex: {self.path}")
                time.sleep(retry_delay)
            yield
        finally:
            if acquired and os.getpid() == opened_pid:
                try:
                    _release_mutex(descriptor)
                finally:
                    os.close(descriptor)
            else:
                os.close(descriptor)

@dataclass(frozen=True, slots=True)
class RuntimeLayout:
    """Deterministic paths for one project's private lock registry."""

    project_root: Path

    def __post_init__(self) -> None:
        project_root = Path(self.project_root).expanduser().resolve()
        if not project_root.is_dir():
            raise ValueError(f"project root must be an existing directory: {project_root}")
        object.__setattr__(self, "project_root", project_root)

    @classmethod
    def for_project(cls, project_root: str | Path | None = None) -> Self:
        """Build the layout without creating any runtime directories."""
        root = Path(__file__).resolve().parents[2] if project_root is None else Path(project_root)
        return cls(root)

    @property
    def runtime_root(self) -> Path:
        return self.project_root / RUNTIME_DIRECTORY_NAME

    @property
    def locks_root(self) -> Path:
        return self.runtime_root / LOCKS_DIRECTORY_NAME

    @property
    def registry_mutex_path(self) -> Path:
        return self.locks_root / "registry.mutex"

    @property
    def invocations_dir(self) -> Path:
        return self.locks_root / "invocations"

    @property
    def sessions_dir(self) -> Path:
        return self.locks_root / "sessions"

    @property
    def resources_dir(self) -> Path:
        return self.locks_root / "resources"

    def get_invocation_record_path(self, invocation_id: str) -> Path:
        """Return the validated metadata path for one invocation."""
        _validate_uuid_hex(invocation_id, label="invocation_id")
        return self.invocations_dir / f"{invocation_id}.json"

    def get_session_record_path(self, session_id: str) -> Path:
        """Return the validated metadata path for one process session."""
        _validate_uuid_hex(session_id, label="session_id")
        return self.sessions_dir / f"{session_id}.json"

    def get_resource_relative_path(self, resource: str | Path) -> Path:
        """Return a canonical project-relative resource path."""
        resource_path = Path(resource)
        if not resource_path.is_absolute():
            resource_path = self.project_root / resource_path
        resource_path = resource_path.resolve(strict=False)
        try:
            relative_path = resource_path.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(
                f"lock resource must be inside the project root: {resource_path}"
            ) from exc
        if not relative_path.parts:
            raise ValueError("the project root cannot itself be a lock resource")
        if relative_path.parts[0].casefold() == RUNTIME_DIRECTORY_NAME:
            raise ValueError("the runtime directory cannot itself be a lock resource")
        if resource_path.exists() and not resource_path.is_dir():
            raise ValueError(f"lock resource must be a directory: {resource_path}")
        return relative_path

    def get_resource_lock_path(self, resource: str | Path) -> Path:
        """Mirror a project resource beneath `.runtime/run-locks/resources`."""
        relative_path = self.get_resource_relative_path(resource)
        return self.resources_dir / relative_path / RESOURCE_LOCK_FILENAME

@dataclass(frozen=True, slots=True)
class RuntimeRecordStore:
    """Secure and durable JSON storage beneath one runtime layout."""

    layout: RuntimeLayout

    def __post_init__(self) -> None:
        if not isinstance(self.layout, RuntimeLayout):
            raise TypeError("layout must be a RuntimeLayout")

    @property
    def registry_mutex(self) -> AdvisoryFileMutex:
        return AdvisoryFileMutex(self.layout.registry_mutex_path)

    @contextmanager
    def locked(
        self,
        *,
        timeout: float | None = 120.0,
        retry_delay: float = 0.05,
    ) -> Generator[Self, None, None]:
        """Hold the registry mutex across one or more metadata operations."""
        with self.registry_mutex.hold(timeout=timeout, retry_delay=retry_delay):
            yield self

    def initialize(self) -> None:
        """Create and validate the private runtime tree and stable mutex inode."""
        for path in (
            self.layout.runtime_root,
            self.layout.locks_root,
            self.layout.invocations_dir,
            self.layout.sessions_dir,
            self.layout.resources_dir,
        ):
            _ensure_owned_directory(path)
        _ensure_registry_mutex_file(self.layout.registry_mutex_path)

    def _validate_initialized(self) -> None:
        for path in (
            self.layout.runtime_root,
            self.layout.locks_root,
            self.layout.invocations_dir,
            self.layout.sessions_dir,
            self.layout.resources_dir,
        ):
            _validate_owned_directory(path)
        descriptor = _open_owned_regular_file(
            self.layout.registry_mutex_path, os.O_RDWR
        )
        try:
            if os.fstat(descriptor).st_size < 1:
                raise ValueError(
                    f"registry mutex file must not be empty: {self.layout.registry_mutex_path}"
                )
        finally:
            os.close(descriptor)

    def read(self, path: str | Path) -> dict[str, object]:
        """Read one validated JSON object without following filesystem links."""
        self._validate_initialized()
        target, record_root = _get_runtime_record_path(self.layout, path)
        _validate_record_parent(record_root, target.parent)
        descriptor = _open_owned_regular_file(target, os.O_RDONLY)
        data = bytearray()
        try:
            while True:
                chunk = os.read(descriptor, 64 * 1024)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > MAX_RUNTIME_RECORD_BYTES:
                    raise ValueError(f"runtime record is too large: {target}")
            descriptor_stat = os.fstat(descriptor)
            current_stat = target.lstat()
            _validate_owned_regular_file(target, descriptor_stat, current_stat)
        finally:
            os.close(descriptor)
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"runtime record is not valid JSON: {target}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"runtime record must contain a JSON object: {target}")
        return payload

    def publish_exclusive(
        self, path: str | Path, payload: Mapping[str, object]
    ) -> None:
        """Atomically publish a new record, refusing to replace any entry."""
        self._validate_initialized()
        target, record_root = _get_runtime_record_path(self.layout, path)
        _ensure_record_parent(record_root, target.parent)
        try:
            existing_stat = target.lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(existing_stat.st_mode):
                raise ValueError(
                    f"runtime record path must be a regular file, not a symlink: {target}"
                )
            raise FileExistsError(target)
        temp_path = _write_runtime_record_temp(target, payload)
        try:
            os.link(temp_path, target, follow_symlinks=False)
            temp_path.unlink()
            _fsync_directory(target.parent)
        except BaseException:
            _remove_temp_record(temp_path)
            raise

    def remove(self, path: str | Path, *, missing_ok: bool = False) -> None:
        """Remove one validated regular record and persist its directory entry."""
        self._validate_initialized()
        target, record_root = _get_runtime_record_path(self.layout, path)
        _validate_record_parent(record_root, target.parent)
        try:
            descriptor = _open_owned_regular_file(target, os.O_RDONLY)
        except FileNotFoundError:
            if missing_ok:
                return
            raise
        descriptor_stat = os.fstat(descriptor)
        os.close(descriptor)
        try:
            current_stat = target.lstat()
        except FileNotFoundError:
            if missing_ok:
                return
            raise
        if not os.path.samestat(descriptor_stat, current_stat):
            raise ValueError(f"runtime record changed before removal: {target}")
        target.unlink()
        _fsync_directory(target.parent)
        if record_root == self.layout.resources_dir:
            _prune_empty_resource_parents(record_root, target.parent)

    def remove_if_matches(
        self,
        path: str | Path,
        expected_payload: Mapping[str, object],
    ) -> bool:
        """Remove a record only when its complete payload still matches."""
        try:
            current_payload = self.read(path)
        except FileNotFoundError:
            return False
        if current_payload != dict(expected_payload):
            return False
        self.remove(path)
        return True


"""Invocation, session, and resource ownership records"""

@dataclass(frozen=True, slots=True)
class RunInvocationRef:
    """Pickle-safe identity shared by every process in one command invocation."""

    invocation_id: str

    def __post_init__(self) -> None:
        _validate_uuid_hex(self.invocation_id, label="invocation_id")

    def to_payload(self) -> dict[str, str]:
        return {"invocation_id": self.invocation_id}

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        _validate_payload_keys(payload, {"invocation_id"}, label=cls.__name__)
        return cls(invocation_id=_get_payload_str(payload, "invocation_id"))

@dataclass(frozen=True, slots=True)
class RunProcessSessionRef:
    """Pickle-safe identity for one OS process participating in an invocation."""

    invocation_id: str
    session_id: str

    def __post_init__(self) -> None:
        _validate_uuid_hex(self.invocation_id, label="invocation_id")
        _validate_uuid_hex(self.session_id, label="session_id")

    def to_payload(self) -> dict[str, str]:
        return {
            "invocation_id": self.invocation_id,
            "session_id": self.session_id,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        _validate_payload_keys(
            payload,
            {"invocation_id", "session_id"},
            label=cls.__name__,
        )
        return cls(
            invocation_id=_get_payload_str(payload, "invocation_id"),
            session_id=_get_payload_str(payload, "session_id"),
        )

class ProcessSessionState(Enum):
    """Observable state of one exact process-session lease."""

    MISSING = "missing"
    LIVE = "live"
    DEAD = "dead"

@dataclass(frozen=True, slots=True)
class InvocationRecord:
    """Parent-owned metadata for one standalone or pipeline invocation."""

    invocation_id: str
    owner_session_id: str
    kind: str
    created_at: float
    version: int = LOCK_RECORD_VERSION

    def __post_init__(self) -> None:
        _validate_uuid_hex(self.invocation_id, label="invocation_id")
        _validate_uuid_hex(self.owner_session_id, label="owner_session_id")
        _validate_nonempty_text(self.kind, label="kind")
        object.__setattr__(
            self,
            "created_at",
            _validate_timestamp(self.created_at, label="created_at"),
        )
        if type(self.version) is not int or self.version != LOCK_RECORD_VERSION:
            raise ValueError(f"unsupported invocation record version: {self.version}")

    @property
    def ref(self) -> RunInvocationRef:
        return RunInvocationRef(self.invocation_id)

    def to_payload(self) -> dict[str, str | int | float]:
        return {
            "version": self.version,
            "invocation_id": self.invocation_id,
            "owner_session_id": self.owner_session_id,
            "kind": self.kind,
            "created_at": self.created_at,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        _validate_payload_keys(
            payload,
            {"version", "invocation_id", "owner_session_id", "kind", "created_at"},
            label=cls.__name__,
        )
        return cls(
            version=_get_payload_int(payload, "version"),
            invocation_id=_get_payload_str(payload, "invocation_id"),
            owner_session_id=_get_payload_str(payload, "owner_session_id"),
            kind=_get_payload_str(payload, "kind"),
            created_at=_get_payload_float(payload, "created_at"),
        )

@dataclass(frozen=True, slots=True)
class ProcessSessionRecord:
    """Metadata paired with one process-held advisory lease."""

    invocation_id: str
    session_id: str
    parent_session_id: str | None
    role: str
    pid: int
    created_at: float
    version: int = LOCK_RECORD_VERSION

    def __post_init__(self) -> None:
        self.ref
        if self.parent_session_id is not None:
            _validate_uuid_hex(self.parent_session_id, label="parent_session_id")
            if self.parent_session_id == self.session_id:
                raise ValueError("a process session cannot be its own parent")
        _validate_nonempty_text(self.role, label="role")
        _validate_positive_pid(self.pid)
        object.__setattr__(
            self,
            "created_at",
            _validate_timestamp(self.created_at, label="created_at"),
        )
        if type(self.version) is not int or self.version != LOCK_RECORD_VERSION:
            raise ValueError(
                f"unsupported process-session record version: {self.version}"
            )

    @property
    def ref(self) -> RunProcessSessionRef:
        return RunProcessSessionRef(
            invocation_id=self.invocation_id,
            session_id=self.session_id,
        )

    def to_payload(self) -> dict[str, str | int | float | None]:
        return {
            "version": self.version,
            "invocation_id": self.invocation_id,
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "role": self.role,
            "pid": self.pid,
            "created_at": self.created_at,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        _validate_payload_keys(
            payload,
            {
                "version",
                "invocation_id",
                "session_id",
                "parent_session_id",
                "role",
                "pid",
                "created_at",
            },
            label=cls.__name__,
        )
        parent_session_id = payload["parent_session_id"]
        if parent_session_id is not None and not isinstance(parent_session_id, str):
            raise ValueError("parent_session_id must be a string or null")
        return cls(
            version=_get_payload_int(payload, "version"),
            invocation_id=_get_payload_str(payload, "invocation_id"),
            session_id=_get_payload_str(payload, "session_id"),
            parent_session_id=parent_session_id,
            role=_get_payload_str(payload, "role"),
            pid=_get_payload_int(payload, "pid"),
            created_at=_get_payload_float(payload, "created_at"),
        )

@dataclass(frozen=True, slots=True)
class RunLockRecord:
    """Exact owner of one logical directory-lock acquisition."""

    resource_path: str
    invocation_id: str
    session_id: str
    acquisition_id: str
    pid: int
    acquired_at: float
    version: int = LOCK_RECORD_VERSION

    def __post_init__(self) -> None:
        _validate_resource_path(self.resource_path)
        _validate_uuid_hex(self.invocation_id, label="invocation_id")
        _validate_uuid_hex(self.session_id, label="session_id")
        _validate_uuid_hex(self.acquisition_id, label="acquisition_id")
        if type(self.pid) is not int or self.pid <= 0:
            raise ValueError("pid must be a positive integer")
        if (
            type(self.acquired_at) not in (int, float)
            or not math.isfinite(self.acquired_at)
            or self.acquired_at < 0
        ):
            raise ValueError("acquired_at must be a finite nonnegative number")
        if type(self.version) is not int or self.version != LOCK_RECORD_VERSION:
            raise ValueError(f"unsupported directory-lock record version: {self.version}")
        object.__setattr__(self, "acquired_at", float(self.acquired_at))

    @property
    def session_ref(self) -> RunProcessSessionRef:
        return RunProcessSessionRef(
            invocation_id=self.invocation_id,
            session_id=self.session_id,
        )

    def to_payload(self) -> dict[str, str | int | float]:
        return {
            "version": self.version,
            "resource_path": self.resource_path,
            "invocation_id": self.invocation_id,
            "session_id": self.session_id,
            "acquisition_id": self.acquisition_id,
            "pid": self.pid,
            "acquired_at": self.acquired_at,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> Self:
        _validate_payload_keys(
            payload,
            {
                "version",
                "resource_path",
                "invocation_id",
                "session_id",
                "acquisition_id",
                "pid",
                "acquired_at",
            },
            label=cls.__name__,
        )
        return cls(
            version=_get_payload_int(payload, "version"),
            resource_path=_get_payload_str(payload, "resource_path"),
            invocation_id=_get_payload_str(payload, "invocation_id"),
            session_id=_get_payload_str(payload, "session_id"),
            acquisition_id=_get_payload_str(payload, "acquisition_id"),
            pid=_get_payload_int(payload, "pid"),
            acquired_at=_get_payload_float(payload, "acquired_at"),
        )

"""Invocation and process-session lifecycle"""

class LockOwnershipError(RuntimeError):
    """Raised when cleanup encounters metadata owned by another capability."""

@dataclass(frozen=True, slots=True)
class AbandonedInvocationSweepReport:
    """Counts from one registry-wide abandoned-invocation sweep."""

    invocations_examined: int
    live_invocations: int
    invocations_removed: int
    sessions_removed: int
    resources_removed: int
    temporary_records_removed: int = 0

def _resolve_record_store(
    store: RuntimeRecordStore | None,
    project_root: str | Path | None,
) -> RuntimeRecordStore:
    if store is not None and project_root is not None:
        raise ValueError("pass either store or project_root, not both")
    if store is not None:
        if not isinstance(store, RuntimeRecordStore):
            raise TypeError("store must be a RuntimeRecordStore")
        return store
    return RuntimeRecordStore(RuntimeLayout.for_project(project_root))

def _get_process_session_state_locked(
    store: RuntimeRecordStore,
    session: RunProcessSessionRef,
) -> ProcessSessionState:
    session_path = store.layout.get_session_record_path(session.session_id)
    is_live = _session_lease_is_live(session_path)
    if is_live is None:
        return ProcessSessionState.MISSING
    record = ProcessSessionRecord.from_payload(store.read(session_path))
    if record.ref != session:
        raise LockOwnershipError(
            f"process session record no longer matches its reference: {session_path}"
        )
    return ProcessSessionState.LIVE if is_live else ProcessSessionState.DEAD

def _close_context_capability(
    close: Callable[[], None], primary_error: BaseException | None
) -> None:
    try:
        close()
    except BaseException as cleanup_error:
        if primary_error is None:
            raise
        primary_error.add_note(f"lock cleanup also failed: {cleanup_error!r}")

def _get_invocation_record_paths_locked(store: RuntimeRecordStore) -> tuple[Path, ...]:
    """Enumerate validated invocation record paths while holding the registry mutex."""
    store._validate_initialized()
    directory = store.layout.invocations_dir
    _validate_owned_directory(directory)
    with os.scandir(directory) as entries:
        selected_entries = sorted(entries, key=lambda entry: entry.name)
    record_paths: list[Path] = []
    for entry in selected_entries:
        path = directory / entry.name
        if entry.is_symlink():
            raise ValueError(f"invocation registry entry cannot be a symlink: {path}")
        if not entry.is_file(follow_symlinks=False):
            raise ValueError(f"invocation registry entry must be a regular file: {path}")
        if entry.name.endswith(RUNTIME_RECORD_TEMP_SUFFIX):
            continue
        _get_runtime_record_path(store.layout, path)
        record_paths.append(path)
    return tuple(record_paths)

def _get_session_record_paths_locked(store: RuntimeRecordStore) -> tuple[Path, ...]:
    """Enumerate validated session record paths while the registry mutex is held."""
    store._validate_initialized()
    directory = store.layout.sessions_dir
    _validate_owned_directory(directory)
    with os.scandir(directory) as entries:
        selected_entries = sorted(entries, key=lambda entry: entry.name)
    record_paths: list[Path] = []
    for entry in selected_entries:
        path = directory / entry.name
        if entry.is_symlink():
            raise ValueError(f"session registry entry cannot be a symlink: {path}")
        if not entry.is_file(follow_symlinks=False):
            raise ValueError(f"session registry entry must be a regular file: {path}")
        if entry.name.endswith(RUNTIME_RECORD_TEMP_SUFFIX):
            continue
        _get_runtime_record_path(store.layout, path)
        record_paths.append(path)
    return tuple(record_paths)

def _get_resource_record_paths_locked(store: RuntimeRecordStore) -> tuple[Path, ...]:
    """Enumerate validated resource records without following registry links."""
    store._validate_initialized()
    root = store.layout.resources_dir
    record_paths: list[Path] = []

    def visit_directory(directory: Path) -> None:
        _validate_owned_directory(directory)
        with os.scandir(directory) as entries:
            selected_entries = sorted(entries, key=lambda entry: entry.name)
        for entry in selected_entries:
            path = directory / entry.name
            if entry.is_symlink():
                raise ValueError(f"resource registry entry cannot be a symlink: {path}")
            if entry.is_dir(follow_symlinks=False):
                visit_directory(path)
                continue
            if not entry.is_file(follow_symlinks=False):
                raise ValueError(f"resource registry entry must be a regular file: {path}")
            if entry.name.endswith(RUNTIME_RECORD_TEMP_SUFFIX):
                continue
            _get_runtime_record_path(store.layout, path)
            record_paths.append(path)

    visit_directory(root)
    return tuple(record_paths)

def _get_runtime_record_temp_paths_locked(
    store: RuntimeRecordStore,
) -> tuple[Path, ...]:
    """Validate and collect crash-left temporary records under the mutex."""
    store._validate_initialized()
    temp_paths: list[Path] = []

    def visit_directory(directory: Path, *, recursive: bool) -> None:
        _validate_owned_directory(directory)
        with os.scandir(directory) as entries:
            selected_entries = sorted(entries, key=lambda entry: entry.name)
        for entry in selected_entries:
            path = directory / entry.name
            if entry.is_symlink():
                raise ValueError(f"runtime registry entry cannot be a symlink: {path}")
            if entry.is_dir(follow_symlinks=False):
                if not recursive:
                    raise ValueError(
                        f"runtime record registry cannot contain a directory: {path}"
                    )
                visit_directory(path, recursive=True)
                continue
            if not entry.is_file(follow_symlinks=False):
                raise ValueError(f"runtime registry entry must be a regular file: {path}")
            if not entry.name.endswith(RUNTIME_RECORD_TEMP_SUFFIX):
                continue
            _get_runtime_record_temp_target(store.layout, path)
            descriptor = _open_owned_regular_file(path, os.O_RDONLY)
            os.close(descriptor)
            temp_paths.append(path)

    visit_directory(store.layout.invocations_dir, recursive=False)
    visit_directory(store.layout.sessions_dir, recursive=False)
    visit_directory(store.layout.resources_dir, recursive=True)
    return tuple(temp_paths)

def _remove_runtime_record_temps_locked(
    store: RuntimeRecordStore, paths: tuple[Path, ...]
) -> int:
    removed = 0
    for path in paths:
        _remove_runtime_record_temp(store.layout, path)
        removed += 1
    return removed

def _prune_empty_resource_tree_locked(store: RuntimeRecordStore) -> None:
    """Prune historical empty mirror directories while preserving the root."""
    root = store.layout.resources_dir

    def visit_directory(directory: Path) -> None:
        _validate_owned_directory(directory)
        with os.scandir(directory) as entries:
            selected_entries = sorted(entries, key=lambda entry: entry.name)
        for entry in selected_entries:
            path = directory / entry.name
            if entry.is_symlink():
                raise ValueError(f"resource registry entry cannot be a symlink: {path}")
            if entry.is_dir(follow_symlinks=False):
                visit_directory(path)
            elif not entry.is_file(follow_symlinks=False):
                raise ValueError(f"resource registry entry must be a regular file: {path}")
        _try_prune_empty_resource_directory(root, directory)

    visit_directory(root)

def _validate_invocation_session_tree(
    session_records: Mapping[str, ProcessSessionRecord],
    root_session_id: str,
) -> None:
    """Require every invocation session to have an ancestry ending at its root."""
    for session_id, record in session_records.items():
        if session_id == root_session_id:
            continue
        visited: set[str] = set()
        current = record
        while current.session_id != root_session_id:
            if current.session_id in visited:
                raise LockOwnershipError(
                    f"process-session ancestry contains a cycle: {session_id}"
                )
            visited.add(current.session_id)
            parent_session_id = current.parent_session_id
            if parent_session_id is None or parent_session_id not in session_records:
                raise LockOwnershipError(
                    f"process session is not descended from the invocation owner: {session_id}"
                )
            current = session_records[parent_session_id]

def _validate_abandoned_invocation_session_tree(
    invocation: InvocationRecord,
    session_records: Mapping[str, ProcessSessionRecord],
) -> None:
    """Validate ancestry while allowing an already-missing root session record."""
    root_session_id = invocation.owner_session_id
    root_record = session_records.get(root_session_id)
    if root_record is not None and root_record.parent_session_id is not None:
        raise LockOwnershipError(
            f"invocation owner session unexpectedly has a parent: {root_session_id}"
        )
    for session_id, record in session_records.items():
        if record.invocation_id != invocation.invocation_id:
            raise LockOwnershipError(
                f"process session belongs to another invocation: {session_id}"
            )
        if session_id == root_session_id:
            continue
        visited: set[str] = set()
        current = record
        while current.session_id != root_session_id:
            if current.session_id in visited:
                raise LockOwnershipError(
                    f"process-session ancestry contains a cycle: {session_id}"
                )
            visited.add(current.session_id)
            parent_session_id = current.parent_session_id
            if parent_session_id is None:
                raise LockOwnershipError(
                    f"process session is not descended from the invocation owner: {session_id}"
                )
            if parent_session_id == root_session_id and root_record is None:
                break
            parent_record = session_records.get(parent_session_id)
            if parent_record is None:
                raise LockOwnershipError(
                    f"process-session ancestry is incomplete: {session_id}"
                )
            current = parent_record

def _sweep_abandoned_invocations_locked(
    store: RuntimeRecordStore,
) -> AbandonedInvocationSweepReport:
    """Remove complete invocation trees only when every recorded lease is dead."""
    temporary_record_paths = _get_runtime_record_temp_paths_locked(store)
    invocation_entries: dict[str, tuple[Path, InvocationRecord]] = {}
    invocation_owner_ids: set[str] = set()
    for invocation_path in _get_invocation_record_paths_locked(store):
        invocation = InvocationRecord.from_payload(store.read(invocation_path))
        expected_path = store.layout.get_invocation_record_path(
            invocation.invocation_id
        )
        if invocation_path != expected_path:
            raise LockOwnershipError(
                f"invocation record is stored under another identity: {invocation_path}"
            )
        if invocation.invocation_id in invocation_entries:
            raise LockOwnershipError(
                f"duplicate invocation identity: {invocation.invocation_id}"
            )
        if invocation.owner_session_id in invocation_owner_ids:
            raise LockOwnershipError(
                f"duplicate invocation owner session: {invocation.owner_session_id}"
            )
        invocation_entries[invocation.invocation_id] = (
            invocation_path,
            invocation,
        )
        invocation_owner_ids.add(invocation.owner_session_id)

    session_entries: dict[str, tuple[Path, ProcessSessionRecord]] = {}
    for session_path in _get_session_record_paths_locked(store):
        session = ProcessSessionRecord.from_payload(store.read(session_path))
        expected_path = store.layout.get_session_record_path(session.session_id)
        if session_path != expected_path:
            raise LockOwnershipError(
                f"process-session record is stored under another identity: {session_path}"
            )
        if session.session_id in session_entries:
            raise LockOwnershipError(
                f"duplicate process-session identity: {session.session_id}"
            )
        if session.invocation_id not in invocation_entries:
            raise LockOwnershipError(
                f"process session has no invocation record: {session_path}"
            )
        session_entries[session.session_id] = (session_path, session)

    resource_entries: list[tuple[Path, RunLockRecord]] = []
    for resource_path in _get_resource_record_paths_locked(store):
        resource = RunLockRecord.from_payload(store.read(resource_path))
        expected_path = (
            store.layout.resources_dir
            / Path(*PurePosixPath(resource.resource_path).parts)
            / RESOURCE_LOCK_FILENAME
        )
        if resource_path != expected_path:
            raise LockOwnershipError(
                f"directory-lock record is stored under another resource: {resource_path}"
            )
        if resource.invocation_id not in invocation_entries:
            raise LockOwnershipError(
                f"directory lock has no invocation record: {resource_path}"
            )
        session_entry = session_entries.get(resource.session_id)
        if session_entry is not None:
            session = session_entry[1]
            if session.invocation_id != resource.invocation_id:
                raise LockOwnershipError(
                    f"directory-lock session belongs to another invocation: {resource_path}"
                )
            if session.pid != resource.pid:
                raise LockOwnershipError(
                    f"directory-lock owner does not match its session: {resource_path}"
                )
        resource_entries.append((resource_path, resource))

    invocation_sessions_by_id: dict[
        str, dict[str, tuple[Path, ProcessSessionRecord]]
    ] = {}
    live_invocation_ids: set[str] = set()
    for invocation_id, (invocation_path, invocation) in invocation_entries.items():
        owner_session_entry = session_entries.get(invocation.owner_session_id)
        if (
            owner_session_entry is not None
            and owner_session_entry[1].invocation_id != invocation_id
        ):
            raise LockOwnershipError(
                f"invocation owner session belongs to another invocation: {invocation_path}"
            )
        invocation_sessions = {
            session_id: entry
            for session_id, entry in session_entries.items()
            if entry[1].invocation_id == invocation_id
        }
        _validate_abandoned_invocation_session_tree(
            invocation,
            {session_id: entry[1] for session_id, entry in invocation_sessions.items()},
        )
        invocation_sessions_by_id[invocation_id] = invocation_sessions
        for session_path, _session in invocation_sessions.values():
            is_live = _session_lease_is_live(session_path)
            if is_live is None:
                raise LockOwnershipError(
                    f"process-session record disappeared during sweep: {session_path}"
                )
            if is_live:
                live_invocation_ids.add(invocation_id)

    invocations_removed = 0
    sessions_removed = 0
    resources_removed = 0
    for invocation_id, (invocation_path, invocation) in invocation_entries.items():
        if invocation_id in live_invocation_ids:
            continue

        invocation_sessions = invocation_sessions_by_id[invocation_id]
        invocation_resources = [
            entry
            for entry in resource_entries
            if entry[1].invocation_id == invocation_id
        ]
        for resource_path, resource in invocation_resources:
            if not store.remove_if_matches(resource_path, resource.to_payload()):
                raise LockOwnershipError(
                    f"directory-lock record changed during abandoned cleanup: {resource_path}"
                )
            resources_removed += 1
        for session_path, session in invocation_sessions.values():
            if not store.remove_if_matches(session_path, session.to_payload()):
                raise LockOwnershipError(
                    f"process-session record changed during abandoned cleanup: {session_path}"
                )
            sessions_removed += 1
        if not store.remove_if_matches(invocation_path, invocation.to_payload()):
            raise LockOwnershipError(
                f"invocation record changed during abandoned cleanup: {invocation_path}"
            )
        invocations_removed += 1

    temporary_records_removed = _remove_runtime_record_temps_locked(
        store, temporary_record_paths
    )
    _prune_empty_resource_tree_locked(store)

    return AbandonedInvocationSweepReport(
        invocations_examined=len(invocation_entries),
        live_invocations=len(live_invocation_ids),
        invocations_removed=invocations_removed,
        sessions_removed=sessions_removed,
        resources_removed=resources_removed,
        temporary_records_removed=temporary_records_removed,
    )

def sweep_abandoned_invocations(
    *,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
) -> AbandonedInvocationSweepReport:
    """Remove dead ownership records and abandoned runtime publication debris."""
    resolved_store = _resolve_record_store(store, project_root)
    resolved_store.initialize()
    with resolved_store.locked():
        return _sweep_abandoned_invocations_locked(resolved_store)

class ProcessSession:
    """Process-local capability holding one session record's OS lease."""

    __slots__ = (
        "store",
        "record",
        "_lease_descriptor",
        "_owner_pid",
        "_record_removed",
        "_active_acquisition_ids",
    )

    def __init__(
        self,
        store: RuntimeRecordStore,
        record: ProcessSessionRecord,
        lease_descriptor: int,
    ) -> None:
        self.store = store
        self.record = record
        self._lease_descriptor: int | None = lease_descriptor
        self._owner_pid = os.getpid()
        self._record_removed = False
        self._active_acquisition_ids: set[str] = set()

    @classmethod
    def _create_locked(
        cls,
        store: RuntimeRecordStore,
        record: ProcessSessionRecord,
    ) -> Self:
        session_path = store.layout.get_session_record_path(record.session_id)
        store.publish_exclusive(session_path, record.to_payload())
        try:
            descriptor = _acquire_session_lease(session_path)
        except BaseException as exc:
            if not store.remove_if_matches(session_path, record.to_payload()):
                exc.add_note(
                    f"new process session record could not be rolled back: {session_path}"
                )
            raise
        return cls(store, record, descriptor)

    @classmethod
    def join(
        cls,
        store: RuntimeRecordStore,
        invocation: RunInvocationRef,
        parent_session: RunProcessSessionRef,
        *,
        role: str,
    ) -> Self:
        """Join a live invocation with a new process-specific session lease."""
        if not isinstance(store, RuntimeRecordStore):
            raise TypeError("store must be a RuntimeRecordStore")
        if not isinstance(invocation, RunInvocationRef):
            raise TypeError("invocation must be a RunInvocationRef")
        if not isinstance(parent_session, RunProcessSessionRef):
            raise TypeError("parent_session must be a RunProcessSessionRef")
        if parent_session.invocation_id != invocation.invocation_id:
            raise ValueError("parent session belongs to a different invocation")
        store.initialize()
        with store.locked():
            invocation_path = store.layout.get_invocation_record_path(
                invocation.invocation_id
            )
            invocation_record = InvocationRecord.from_payload(
                store.read(invocation_path)
            )
            if invocation_record.ref != invocation:
                raise LockOwnershipError(
                    f"invocation record no longer matches its reference: {invocation_path}"
                )
            parent_state = _get_process_session_state_locked(store, parent_session)
            if parent_state is not ProcessSessionState.LIVE:
                raise RuntimeError(
                    f"parent process session is not live: {parent_session.session_id}"
                )
            record = ProcessSessionRecord(
                invocation_id=invocation.invocation_id,
                session_id=uuid4().hex,
                parent_session_id=parent_session.session_id,
                role=role,
                pid=os.getpid(),
                created_at=time.time(),
            )
            return cls._create_locked(store, record)

    @property
    def ref(self) -> RunProcessSessionRef:
        return self.record.ref

    @property
    def is_closed(self) -> bool:
        return self._lease_descriptor is None

    def _assert_owner_process(self) -> None:
        if os.getpid() != self._owner_pid:
            raise RuntimeError("a process session may only be closed by its owning process")

    def _assert_active_locked(self) -> None:
        self._assert_owner_process()
        if self.is_closed or self._record_removed:
            raise RuntimeError("process session is already closed")
        session_path = self.store.layout.get_session_record_path(
            self.record.session_id
        )
        current_record = ProcessSessionRecord.from_payload(
            self.store.read(session_path)
        )
        if current_record != self.record:
            raise LockOwnershipError(
                f"process session record no longer matches its owner: {session_path}"
            )

    def _register_acquisition_locked(self, record: RunLockRecord) -> None:
        self._assert_active_locked()
        if record.session_ref != self.ref or record.pid != self.record.pid:
            raise LockOwnershipError("directory-lock record belongs to another session")
        if record.acquisition_id in self._active_acquisition_ids:
            raise RuntimeError("directory-lock acquisition is already registered")
        self._active_acquisition_ids.add(record.acquisition_id)

    def _forget_acquisition_locked(self, record: RunLockRecord) -> None:
        self._active_acquisition_ids.discard(record.acquisition_id)

    def _close_locked(self) -> None:
        if self._active_acquisition_ids:
            raise RuntimeError(
                "cannot close a process session while it owns directory locks"
            )
        if self._record_removed:
            return
        if self._lease_descriptor is not None:
            descriptor = self._lease_descriptor
            self._lease_descriptor = None
            _release_session_lease(descriptor, owner_pid=self._owner_pid)
        session_path = self.store.layout.get_session_record_path(
            self.record.session_id
        )
        try:
            current_payload = self.store.read(session_path)
        except FileNotFoundError:
            self._record_removed = True
            return
        if current_payload != self.record.to_payload():
            raise LockOwnershipError(
                f"refusing to remove a foreign process session record: {session_path}"
            )
        if not self.store.remove_if_matches(session_path, self.record.to_payload()):
            raise LockOwnershipError(
                f"process session record changed before cleanup: {session_path}"
            )
        self._record_removed = True

    def close(self) -> None:
        """Release the OS lease and remove only this exact session record."""
        self._assert_owner_process()
        if self._record_removed:
            return
        with self.store.locked():
            self._close_locked()

    def __enter__(self) -> Self:
        self._assert_owner_process()
        if self.is_closed:
            raise RuntimeError("process session is already closed")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        _close_context_capability(self.close, exc_value)
        return False

    def __reduce__(self) -> object:
        raise TypeError("ProcessSession is process-local and cannot be pickled")

class InvocationOwner:
    """Parent-only capability authorized to finalize one invocation."""

    __slots__ = ("store", "record", "session", "_owner_pid", "_record_removed")

    def __init__(
        self,
        store: RuntimeRecordStore,
        record: InvocationRecord,
        session: ProcessSession,
    ) -> None:
        self.store = store
        self.record = record
        self.session = session
        self._owner_pid = os.getpid()
        self._record_removed = False

    @classmethod
    def create(
        cls,
        store: RuntimeRecordStore,
        kind: str,
        *,
        role: str = "owner",
    ) -> Self:
        """Create an invocation and acquire its root process-session lease."""
        if not isinstance(store, RuntimeRecordStore):
            raise TypeError("store must be a RuntimeRecordStore")
        store.initialize()
        invocation_id = uuid4().hex
        session_id = uuid4().hex
        created_at = time.time()
        invocation_record = InvocationRecord(
            invocation_id=invocation_id,
            owner_session_id=session_id,
            kind=kind,
            created_at=created_at,
        )
        session_record = ProcessSessionRecord(
            invocation_id=invocation_id,
            session_id=session_id,
            parent_session_id=None,
            role=role,
            pid=os.getpid(),
            created_at=created_at,
        )
        invocation_path = store.layout.get_invocation_record_path(invocation_id)
        with store.locked():
            _sweep_abandoned_invocations_locked(store)
            store.publish_exclusive(invocation_path, invocation_record.to_payload())
            try:
                session = ProcessSession._create_locked(store, session_record)
            except BaseException as exc:
                if not store.remove_if_matches(
                    invocation_path, invocation_record.to_payload()
                ):
                    exc.add_note(
                        f"new invocation record could not be rolled back: {invocation_path}"
                    )
                raise
        return cls(store, invocation_record, session)

    @property
    def ref(self) -> RunInvocationRef:
        return self.record.ref

    @property
    def session_ref(self) -> RunProcessSessionRef:
        return self.session.ref

    @property
    def is_closed(self) -> bool:
        return self._record_removed

    def _assert_owner_process(self) -> None:
        if os.getpid() != self._owner_pid:
            raise RuntimeError("an invocation may only be finalized by its owner process")

    def _cleanup_dead_children_locked(self) -> None:
        """Remove exact resource and session records left by dead child processes."""
        if not self.session._record_removed:
            self.session._assert_active_locked()
        invocation_id = self.record.invocation_id
        root_session_id = self.session_ref.session_id
        session_entries: dict[str, tuple[Path, ProcessSessionRecord]] = {}
        invocation_sessions: dict[str, ProcessSessionRecord] = {
            root_session_id: self.session.record
        }
        for session_path in _get_session_record_paths_locked(self.store):
            session_record = ProcessSessionRecord.from_payload(
                self.store.read(session_path)
            )
            expected_path = self.store.layout.get_session_record_path(
                session_record.session_id
            )
            if session_path != expected_path:
                raise LockOwnershipError(
                    f"process-session record is stored under another identity: {session_path}"
                )
            if session_record.session_id in session_entries:
                raise LockOwnershipError(
                    f"duplicate process-session identity: {session_record.session_id}"
                )
            session_entries[session_record.session_id] = (
                session_path,
                session_record,
            )
            if session_record.invocation_id == invocation_id:
                invocation_sessions[session_record.session_id] = session_record
        if invocation_sessions[root_session_id] != self.session.record:
            raise LockOwnershipError(
                "invocation root session no longer matches its owner"
            )
        _validate_invocation_session_tree(invocation_sessions, root_session_id)

        dead_sessions: dict[str, tuple[Path, ProcessSessionRecord]] = {}
        live_session_ids: list[str] = []
        for session_id, session_record in invocation_sessions.items():
            if session_id == root_session_id:
                continue
            session_path, _ = session_entries[session_id]
            is_live = _session_lease_is_live(session_path)
            if is_live is None:
                raise LockOwnershipError(
                    f"process-session record disappeared during cleanup: {session_path}"
                )
            if is_live:
                live_session_ids.append(session_id)
            else:
                dead_sessions[session_id] = (session_path, session_record)
        if live_session_ids:
            raise RuntimeError(
                "cannot finalize an invocation while child sessions are live: "
                + ", ".join(live_session_ids)
            )

        resource_records: list[tuple[Path, RunLockRecord]] = []
        for resource_path in _get_resource_record_paths_locked(self.store):
            resource_record = RunLockRecord.from_payload(
                self.store.read(resource_path)
            )
            expected_path = (
                self.store.layout.resources_dir
                / Path(*PurePosixPath(resource_record.resource_path).parts)
                / RESOURCE_LOCK_FILENAME
            )
            if resource_path != expected_path:
                raise LockOwnershipError(
                    f"directory-lock record is stored under another resource: {resource_path}"
                )
            if resource_record.invocation_id != invocation_id:
                continue
            if resource_record.session_id == root_session_id:
                raise RuntimeError(
                    "cannot finalize an invocation while its root session owns directory locks"
                )
            session_entry = session_entries.get(resource_record.session_id)
            if session_entry is not None:
                session_record = session_entry[1]
                if session_record.invocation_id != invocation_id:
                    raise LockOwnershipError(
                        "directory-lock session belongs to another invocation: "
                        f"{resource_path}"
                    )
                if resource_record.pid != session_record.pid:
                    raise LockOwnershipError(
                        f"directory-lock owner does not match its session: {resource_path}"
                    )
                if resource_record.session_id not in dead_sessions:
                    raise RuntimeError(
                        f"directory lock belongs to a live child session: {resource_path}"
                    )
            resource_records.append((resource_path, resource_record))

        for resource_path, resource_record in resource_records:
            if not self.store.remove_if_matches(
                resource_path, resource_record.to_payload()
            ):
                raise LockOwnershipError(
                    f"directory-lock record changed during invocation cleanup: {resource_path}"
                )
        for session_path, session_record in dead_sessions.values():
            if not self.store.remove_if_matches(
                session_path, session_record.to_payload()
            ):
                raise LockOwnershipError(
                    f"process-session record changed during invocation cleanup: {session_path}"
                )

    def close(self) -> None:
        """Reap dead children, then close this invocation's exact root records."""
        self._assert_owner_process()
        if self._record_removed:
            return
        invocation_path = self.store.layout.get_invocation_record_path(
            self.record.invocation_id
        )
        with self.store.locked():
            temporary_record_paths = _get_runtime_record_temp_paths_locked(
                self.store
            )
            invocation_error: BaseException | None = None
            try:
                current_record = InvocationRecord.from_payload(
                    self.store.read(invocation_path)
                )
                if current_record != self.record:
                    raise LockOwnershipError(
                        f"refusing to remove a foreign invocation record: {invocation_path}"
                    )
            except FileNotFoundError:
                invocation_error = LockOwnershipError(
                    f"owned invocation record is missing: {invocation_path}"
                )
            except BaseException as exc:
                invocation_error = exc
            if invocation_error is not None:
                try:
                    self.session._close_locked()
                except BaseException as session_error:
                    invocation_error.add_note(
                        f"root process session cleanup also failed: {session_error!r}"
                    )
                raise invocation_error
            cleanup_error: BaseException | None = None
            try:
                self._cleanup_dead_children_locked()
            except BaseException as exc:
                cleanup_error = exc
            try:
                self.session._close_locked()
            except BaseException as session_error:
                if cleanup_error is not None:
                    cleanup_error.add_note(
                        f"root process session cleanup also failed: {session_error!r}"
                    )
                else:
                    raise
            if cleanup_error is not None:
                raise cleanup_error
            if not self.store.remove_if_matches(
                invocation_path, self.record.to_payload()
            ):
                raise LockOwnershipError(
                    f"invocation record changed before cleanup: {invocation_path}"
                )
            self._record_removed = True
            _remove_runtime_record_temps_locked(
                self.store, temporary_record_paths
            )
            _prune_empty_resource_tree_locked(self.store)

    def __enter__(self) -> Self:
        self._assert_owner_process()
        if self.is_closed:
            raise RuntimeError("invocation owner is already closed")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        _close_context_capability(self.close, exc_value)
        return False

    def __reduce__(self) -> object:
        raise TypeError("InvocationOwner is parent-only and cannot be pickled")


"""Directory-lock acquisition lifecycle"""

def _get_directory_resource_path(
    resource: str | Path,
) -> Path:
    if not isinstance(resource, (str, Path)):
        raise TypeError("directory-lock resource must be a path")
    return Path(resource)

def _read_directory_lock_record_locked(
    store: RuntimeRecordStore,
    record_path: Path,
    resource_path: str,
) -> RunLockRecord:
    record_path.lstat()
    record = RunLockRecord.from_payload(store.read(record_path))
    if record.resource_path != resource_path:
        raise LockOwnershipError(
            f"directory-lock record names another resource: {record_path}"
        )
    return record

def _get_directory_lock_owner_state_locked(
    store: RuntimeRecordStore,
    record: RunLockRecord,
) -> tuple[ProcessSessionState, ProcessSessionRecord | None]:
    session_path = store.layout.get_session_record_path(record.session_id)
    is_live = _session_lease_is_live(session_path)
    if is_live is None:
        return ProcessSessionState.MISSING, None
    session_record = ProcessSessionRecord.from_payload(store.read(session_path))
    if session_record.ref != record.session_ref or session_record.pid != record.pid:
        raise LockOwnershipError(
            f"directory-lock owner does not match its process session: {session_path}"
        )
    state = ProcessSessionState.LIVE if is_live else ProcessSessionState.DEAD
    return state, session_record

class DirectoryLockAcquisition:
    """Process-local capability for one exact directory-lock record."""

    __slots__ = ("session", "record", "record_path", "_owner_pid", "_closed")

    def __init__(
        self,
        session: ProcessSession,
        record: RunLockRecord,
        record_path: Path,
    ) -> None:
        self.session = session
        self.record = record
        self.record_path = record_path
        self._owner_pid = os.getpid()
        self._closed = False

    @classmethod
    def _publish_locked(
        cls,
        session: ProcessSession,
        record: RunLockRecord,
        record_path: Path,
    ) -> Self:
        store = session.store
        store.publish_exclusive(record_path, record.to_payload())
        try:
            session._register_acquisition_locked(record)
        except BaseException as exc:
            if not store.remove_if_matches(record_path, record.to_payload()):
                exc.add_note(
                    f"new directory-lock record could not be rolled back: {record_path}"
                )
            raise
        return cls(session, record, record_path)

    @classmethod
    def try_acquire(
        cls,
        session: ProcessSession,
        resource: str | Path,
    ) -> Self | None:
        """Attempt one nonblocking registry transaction for a resource."""
        if not isinstance(session, ProcessSession):
            raise TypeError("session must be a ProcessSession")
        session._assert_owner_process()
        if session.is_closed:
            raise RuntimeError("process session is already closed")
        store = session.store
        directory_path = _get_directory_resource_path(resource)
        relative_path = store.layout.get_resource_relative_path(directory_path)
        resource_path = relative_path.as_posix()
        record_path = store.layout.get_resource_lock_path(directory_path)
        record = RunLockRecord(
            resource_path=resource_path,
            invocation_id=session.record.invocation_id,
            session_id=session.record.session_id,
            acquisition_id=uuid4().hex,
            pid=session.record.pid,
            acquired_at=time.time(),
        )
        try:
            with store.locked(timeout=0.0):
                session._assert_active_locked()
                try:
                    current_record = _read_directory_lock_record_locked(
                        store,
                        record_path,
                        resource_path,
                    )
                except FileNotFoundError:
                    return cls._publish_locked(session, record, record_path)
                owner_state, owner_record = _get_directory_lock_owner_state_locked(
                    store, current_record
                )
                if owner_state is ProcessSessionState.LIVE:
                    return None
                if not store.remove_if_matches(
                    record_path, current_record.to_payload()
                ):
                    raise LockOwnershipError(
                        f"directory-lock record changed during reclamation: {record_path}"
                    )
                if owner_record is not None:
                    owner_session_path = store.layout.get_session_record_path(
                        owner_record.session_id
                    )
                    if not store.remove_if_matches(
                        owner_session_path, owner_record.to_payload()
                    ):
                        raise LockOwnershipError(
                            "dead process-session record changed during reclamation: "
                            f"{owner_session_path}"
                        )
                return cls._publish_locked(session, record, record_path)
        except TimeoutError:
            return None

    @staticmethod
    def _validate_wait_parameters(
        timeout: float | None,
        retry_delay: float,
    ) -> None:
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("directory-lock timeout must be finite and nonnegative")
        if not math.isfinite(retry_delay) or retry_delay <= 0:
            raise ValueError("directory-lock retry delay must be finite and positive")

    @classmethod
    def acquire(
        cls,
        session: ProcessSession,
        resource: str | Path,
        *,
        timeout: float | None = 120.0,
        retry_delay: float = 0.05,
    ) -> Self:
        """Synchronously wait to acquire one directory resource."""
        cls._validate_wait_parameters(timeout, retry_delay)
        directory_path = _get_directory_resource_path(resource)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            acquisition = cls.try_acquire(session, resource)
            if acquisition is not None:
                return acquisition
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"timed out waiting for directory lock: {directory_path}"
                    )
                time.sleep(min(retry_delay, remaining))
            else:
                time.sleep(retry_delay)

    @classmethod
    async def acquire_async(
        cls,
        session: ProcessSession,
        resource: str | Path,
        *,
        timeout: float | None = 120.0,
        retry_delay: float = 0.05,
    ) -> Self:
        """Cooperatively wait to acquire one directory resource."""
        cls._validate_wait_parameters(timeout, retry_delay)
        directory_path = _get_directory_resource_path(resource)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            acquisition = cls.try_acquire(session, resource)
            if acquisition is not None:
                return acquisition
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"timed out waiting for directory lock: {directory_path}"
                    )
                await asyncio.sleep(min(retry_delay, remaining))
            else:
                await asyncio.sleep(retry_delay)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _forget_locked(self) -> None:
        self.session._forget_acquisition_locked(self.record)
        self._closed = True

    def close(self) -> None:
        """Remove only this acquisition's exact resource record."""
        if os.getpid() != self._owner_pid:
            raise RuntimeError(
                "a directory-lock acquisition may only be closed by its owning process"
            )
        if self._closed:
            return
        store = self.session.store
        with store.locked():
            self.session._assert_active_locked()
            try:
                current_record = _read_directory_lock_record_locked(
                    store,
                    self.record_path,
                    self.record.resource_path,
                )
            except FileNotFoundError as exc:
                self._forget_locked()
                raise LockOwnershipError(
                    f"owned directory-lock record is missing: {self.record_path}"
                ) from exc
            if current_record != self.record:
                self._forget_locked()
                raise LockOwnershipError(
                    f"refusing to remove a foreign directory-lock record: {self.record_path}"
                )
            if not store.remove_if_matches(
                self.record_path, self.record.to_payload()
            ):
                raise LockOwnershipError(
                    f"directory-lock record changed before cleanup: {self.record_path}"
                )
            self._forget_locked()

    def __enter__(self) -> Self:
        if os.getpid() != self._owner_pid:
            raise RuntimeError(
                "a directory-lock acquisition belongs to another process"
            )
        if self._closed:
            raise RuntimeError("directory-lock acquisition is already closed")
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> bool:
        _close_context_capability(self.close, exc_value)
        return False

    def __reduce__(self) -> object:
        raise TypeError(
            "DirectoryLockAcquisition is process-local and cannot be pickled"
        )

def probe_process_session(
    session: RunProcessSessionRef,
    *,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
) -> ProcessSessionState:
    """Probe liveness from the OS lease on one exact session record."""
    if not isinstance(session, RunProcessSessionRef):
        raise TypeError("session must be a RunProcessSessionRef")
    resolved_store = _resolve_record_store(store, project_root)
    resolved_store.initialize()
    with resolved_store.locked():
        return _get_process_session_state_locked(resolved_store, session)

def reap_process_session(
    session: RunProcessSessionRef,
    *,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
) -> bool:
    """Remove an unlocked session only when its complete record still matches."""
    if not isinstance(session, RunProcessSessionRef):
        raise TypeError("session must be a RunProcessSessionRef")
    resolved_store = _resolve_record_store(store, project_root)
    resolved_store.initialize()
    session_path = resolved_store.layout.get_session_record_path(session.session_id)
    with resolved_store.locked():
        state = _get_process_session_state_locked(resolved_store, session)
        if state is ProcessSessionState.MISSING:
            return False
        if state is ProcessSessionState.LIVE:
            return False
        record = ProcessSessionRecord.from_payload(resolved_store.read(session_path))
        if record.ref != session:
            raise LockOwnershipError(
                f"refusing to reap a foreign process session: {session_path}"
            )
        return resolved_store.remove_if_matches(session_path, record.to_payload())

@contextmanager
def own_lock_invocation(
    kind: str,
    *,
    role: str = "owner",
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
) -> Generator[InvocationOwner, None, None]:
    """Own one command invocation and finalize it in all normal exit paths."""
    owner = InvocationOwner.create(
        _resolve_record_store(store, project_root),
        kind,
        role=role,
    )
    with owner:
        yield owner

@contextmanager
def join_lock_invocation(
    invocation: RunInvocationRef,
    parent_session: RunProcessSessionRef,
    *,
    role: str,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
) -> Generator[ProcessSession, None, None]:
    """Join a live invocation and close the process session in all exit paths."""
    session = ProcessSession.join(
        _resolve_record_store(store, project_root),
        invocation,
        parent_session,
        role=role,
    )
    with session:
        yield session


"""Directory-lock facade"""

def _validate_selected_lock_store(
    session: ProcessSession,
    store: RuntimeRecordStore | None,
    project_root: str | Path | None,
) -> None:
    if store is not None and project_root is not None:
        raise ValueError("pass either store or project_root, not both")
    if store is not None:
        if not isinstance(store, RuntimeRecordStore):
            raise TypeError("store must be a RuntimeRecordStore")
        selected_root = store.layout.project_root
    elif project_root is not None:
        selected_root = RuntimeLayout.for_project(project_root).project_root
    else:
        return
    if selected_root != session.store.layout.project_root:
        raise ValueError(
            "selected lock session belongs to a different project root"
        )

@contextmanager
def _select_lock_session(
    session: ProcessSession | None,
    store: RuntimeRecordStore | None,
    project_root: str | Path | None,
) -> Generator[ProcessSession, None, None]:
    if session is not None:
        if not isinstance(session, ProcessSession):
            raise TypeError("session must be a ProcessSession")
        session._assert_owner_process()
        if session.is_closed:
            raise RuntimeError("cannot use a closed process session")
        _validate_selected_lock_store(session, store, project_root)
        yield session
        return
    with own_lock_invocation(
        "directory-lock",
        role="implicit",
        store=store,
        project_root=project_root,
    ) as owner:
        yield owner.session

def _get_canonical_lock_directory(
    session: ProcessSession,
    directory: str | Path,
) -> Path:
    resource_path = _get_directory_resource_path(directory)
    relative_path = session.store.layout.get_resource_relative_path(resource_path)
    return session.store.layout.project_root / relative_path

def _prepare_lock_directory(
    canonical_path: Path,
    *,
    read_only: bool,
) -> None:
    if read_only:
        if not canonical_path.is_dir():
            raise FileNotFoundError(
                f"read-only lock directory does not exist: {canonical_path}"
            )
    else:
        canonical_path.mkdir(parents=True, exist_ok=True)

@contextmanager
def dir_lock(
    directory: str | Path,
    *,
    session: ProcessSession | None = None,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
    read_only: bool = False,
    retry_delay: float = 0.05,
    timeout: float | None = 120.0,
    stale_after: float | None = 60.0,
    logger: logging.Logger | None = None,
) -> Generator[None, None, None]:
    """Exclusively lock one project directory through the runtime registry."""
    del stale_after, logger
    with _select_lock_session(session, store, project_root) as selected_session:
        canonical_path = _get_canonical_lock_directory(
            selected_session, directory
        )
        with DirectoryLockAcquisition.acquire(
            selected_session,
            canonical_path,
            retry_delay=retry_delay,
            timeout=timeout,
        ):
            _prepare_lock_directory(
                canonical_path,
                read_only=read_only,
            )
            yield

@asynccontextmanager
async def async_dir_lock(
    directory: str | Path,
    *,
    session: ProcessSession | None = None,
    store: RuntimeRecordStore | None = None,
    project_root: str | Path | None = None,
    read_only: bool = False,
    retry_delay: float = 0.05,
    timeout: float | None = 120.0,
    stale_after: float | None = 60.0,
    logger: logging.Logger | None = None,
) -> AsyncGenerator[None, None]:
    """Cooperatively wait to exclusively lock one project directory."""
    del stale_after, logger
    with _select_lock_session(session, store, project_root) as selected_session:
        canonical_path = _get_canonical_lock_directory(
            selected_session, directory
        )
        acquisition = await DirectoryLockAcquisition.acquire_async(
            selected_session,
            canonical_path,
            retry_delay=retry_delay,
            timeout=timeout,
        )
        with acquisition:
            _prepare_lock_directory(
                canonical_path,
                read_only=read_only,
            )
            yield
