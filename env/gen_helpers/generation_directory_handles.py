"""Descriptor-relative access to one selected generation run.

Display paths remain available for compatibility, but filesystem operations use
the validated directory descriptors owned by this object.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Self


GENERATION_PAIR_BACKUP_ROOT = ".generation_pair_backups"
_AT_FDCWD = -100
_LINUX_AT_SYMLINK_FOLLOW = 0x400


def _publish_file_descriptor_exclusive(
    source_fd: int, destination_dir_fd: int, destination_name: str
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        publish = libc.fclonefileat
        publish.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        arguments = (source_fd, destination_dir_fd, os.fsencode(destination_name), 0)
    elif sys.platform.startswith("linux"):
        publish = libc.linkat
        publish.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        arguments = (
            _AT_FDCWD,
            os.fsencode(f"/proc/self/fd/{source_fd}"),
            destination_dir_fd,
            os.fsencode(destination_name),
            _LINUX_AT_SYMLINK_FOLLOW,
        )
    else:
        raise OSError(
            errno.ENOTSUP,
            "descriptor-sourced atomic publication is not supported",
            destination_name,
        )
    publish.restype = ctypes.c_int
    if publish(*arguments) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number), destination_name)


def _open_unnamed_temp_file(directory_fd: int, temp_name: str) -> int:
    if sys.platform.startswith("linux"):
        o_tmpfile = getattr(os, "O_TMPFILE", 0)
        if not o_tmpfile:
            raise OSError(
                errno.ENOTSUP,
                "unnamed temporary files are not supported",
                temp_name,
            )
        return os.open(
            ".",
            os.O_RDWR | o_tmpfile,
            0o600,
            dir_fd=directory_fd,
        )
    if sys.platform != "darwin":
        raise OSError(
            errno.ENOTSUP,
            "descriptor-sourced atomic publication is not supported",
            temp_name,
        )
    descriptor = os.open(
        temp_name,
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0),
        0o600,
        dir_fd=directory_fd,
    )
    try:
        os.unlink(temp_name, dir_fd=directory_fd)
        os.fsync(directory_fd)
    except BaseException as exc:
        _close_descriptors_after_error((descriptor,), original_error=exc)
        try:
            os.unlink(temp_name, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        except BaseException as cleanup_error:
            exc.add_note(f"temporary entry cleanup failed: {cleanup_error!r}")
        raise
    return descriptor


def _directory_flags() -> int:
    return os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _validate_basename(name: str, *, label: str) -> str:
    if not name or Path(name).name != name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"{label} must be a directory-local basename")
    return name


def _require_owned_directory(descriptor: int, entry_stat: os.stat_result, *, label: str) -> None:
    descriptor_stat = os.fstat(descriptor)
    if not stat.S_ISDIR(descriptor_stat.st_mode) or not os.path.samestat(
        descriptor_stat, entry_stat
    ):
        raise ValueError(f"{label} must be a real directory and not a symlink")
    if hasattr(os, "geteuid") and descriptor_stat.st_uid != os.geteuid():
        raise ValueError(f"{label} must be owned by the current user")


def _close_descriptors_after_error(
    descriptors: tuple[int, ...], *, original_error: BaseException
) -> None:
    cleanup_errors: list[BaseException] = []
    for descriptor in descriptors:
        if descriptor < 0:
            continue
        try:
            os.close(descriptor)
        except BaseException as exc:
            cleanup_errors.append(exc)
    for cleanup_error in cleanup_errors:
        original_error.add_note(f"descriptor cleanup failed: {cleanup_error!r}")


def _open_owned_directory_path(path: Path, *, label: str) -> int:
    try:
        entry_stat = path.lstat()
        descriptor = os.open(path, _directory_flags())
    except OSError as exc:
        raise ValueError(f"{label} must be a real owned directory and not a symlink") from exc
    try:
        _require_owned_directory(descriptor, entry_stat, label=label)
    except BaseException as exc:
        _close_descriptors_after_error((descriptor,), original_error=exc)
        raise
    return descriptor


def _open_owned_directory_at(parent_fd: int, name: str, *, label: str) -> int:
    try:
        entry_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        descriptor = os.open(name, _directory_flags(), dir_fd=parent_fd)
    except OSError as exc:
        raise ValueError(f"{label} must be a real owned directory and not a symlink") from exc
    try:
        _require_owned_directory(descriptor, entry_stat, label=label)
    except BaseException as exc:
        _close_descriptors_after_error((descriptor,), original_error=exc)
        raise
    return descriptor


@dataclass
class GenerationDirectoryHandles:
    """Owned, stable handles for ``data``, ``data/gen``, and one run directory."""

    data_path: Path
    gen_path: Path
    run_path: Path
    data_fd: int
    gen_fd: int
    run_fd: int

    @classmethod
    def open(
        cls,
        data_dir: str | Path,
        data_stage: str,
        data_header: str,
    ) -> Self:
        stage = _validate_basename(data_stage, label="generation stage")
        header = _validate_basename(data_header, label="generation run")
        data_path = Path(data_dir).absolute()
        data_fd = gen_fd = run_fd = -1
        try:
            data_fd = _open_owned_directory_path(data_path, label="data directory")
            gen_fd = _open_owned_directory_at(
                data_fd, stage, label="generation stage directory"
            )
            run_fd = _open_owned_directory_at(
                gen_fd, header, label="generation run directory"
            )
            return cls(
                data_path=data_path,
                gen_path=data_path / stage,
                run_path=data_path / stage / header,
                data_fd=data_fd,
                gen_fd=gen_fd,
                run_fd=run_fd,
            )
        except BaseException as exc:
            descriptors = (run_fd, gen_fd, data_fd)
            run_fd = gen_fd = data_fd = -1
            _close_descriptors_after_error(descriptors, original_error=exc)
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()

    def close(self) -> None:
        descriptors = (self.run_fd, self.gen_fd, self.data_fd)
        self.run_fd = self.gen_fd = self.data_fd = -1
        first_error: BaseException | None = None
        for descriptor in descriptors:
            if descriptor < 0:
                continue
            try:
                os.close(descriptor)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _require_open(self, descriptor: int) -> int:
        if descriptor < 0:
            raise ValueError("generation directory handles are closed")
        return descriptor

    def read_run_bytes(self, name: str) -> bytes:
        name = _validate_basename(name, label="generation run entry")
        descriptor = os.open(
            name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=self._require_open(self.run_fd),
        )
        try:
            descriptor_stat = os.fstat(descriptor)
            entry_stat = os.stat(
                name,
                dir_fd=self.run_fd,
                follow_symlinks=False,
            )
            if not stat.S_ISREG(descriptor_stat.st_mode) or not os.path.samestat(
                descriptor_stat, entry_stat
            ):
                raise ValueError("generation run entry must be an owned regular file")
            if hasattr(os, "geteuid") and descriptor_stat.st_uid != os.geteuid():
                raise ValueError("generation run entry must be owned by the current user")
            chunks: list[bytes] = []
            while chunk := os.read(descriptor, 1024 * 1024):
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    def run_entry_exists(self, name: str) -> bool:
        name = _validate_basename(name, label="generation run entry")
        try:
            os.stat(name, dir_fd=self._require_open(self.run_fd), follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    def require_run_regular_file(self, name: str, *, label: str) -> Path:
        name = _validate_basename(name, label=label)
        try:
            entry_stat = os.stat(
                name, dir_fd=self._require_open(self.run_fd), follow_symlinks=False
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{label} does not exist: {self.run_path / name}"
            ) from exc
        if not stat.S_ISREG(entry_stat.st_mode):
            raise ValueError(f"{label} must be a regular file and not a symlink")
        if hasattr(os, "geteuid") and entry_stat.st_uid != os.geteuid():
            raise ValueError(f"{label} must be owned by the current user")
        return self.run_path / name

    def write_run_bytes(self, name: str, data: bytes, *, exclusive: bool = False) -> None:
        name = _validate_basename(name, label="generation run entry")
        run_fd = self._require_open(self.run_fd)
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        entry_stat: os.stat_result | None = None
        if exclusive:
            flags |= os.O_CREAT | os.O_EXCL
        else:
            try:
                entry_stat = os.stat(name, dir_fd=run_fd, follow_symlinks=False)
            except FileNotFoundError:
                flags |= os.O_CREAT | os.O_EXCL
            else:
                if not stat.S_ISREG(entry_stat.st_mode):
                    raise ValueError(
                        "generation run entry must be an owned regular file"
                    )
                if hasattr(os, "geteuid") and entry_stat.st_uid != os.geteuid():
                    raise ValueError(
                        "generation run entry must be owned by the current user"
                    )
        descriptor = os.open(name, flags, 0o600, dir_fd=run_fd)
        try:
            descriptor_stat = os.fstat(descriptor)
            if not stat.S_ISREG(descriptor_stat.st_mode) or (
                entry_stat is not None
                and not os.path.samestat(descriptor_stat, entry_stat)
            ):
                raise ValueError(
                    "generation run entry ownership changed while opening"
                )
            if hasattr(os, "geteuid") and descriptor_stat.st_uid != os.geteuid():
                raise ValueError(
                    "generation run entry must be owned by the current user"
                )
            os.ftruncate(descriptor, 0)
            view = memoryview(data)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("generation run entry write made no progress")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def replace_run_entry(self, source_name: str, destination_name: str) -> None:
        source_name = _validate_basename(source_name, label="generation run source")
        destination_name = _validate_basename(
            destination_name, label="generation run destination"
        )
        run_fd = self._require_open(self.run_fd)
        os.replace(
            source_name,
            destination_name,
            src_dir_fd=run_fd,
            dst_dir_fd=run_fd,
        )
        os.fsync(run_fd)

    def unlink_run_entry(self, name: str, *, missing_ok: bool = True) -> None:
        name = _validate_basename(name, label="generation run entry")
        try:
            os.unlink(name, dir_fd=self._require_open(self.run_fd))
            os.fsync(self.run_fd)
        except FileNotFoundError:
            if not missing_ok:
                raise

    def atomic_write_run_bytes(self, name: str, data: bytes) -> None:
        name = _validate_basename(name, label="generation run entry")
        run_fd = self._require_open(self.run_fd)
        try:
            existing_data = self.read_run_bytes(name)
        except FileNotFoundError:
            pass
        else:
            if existing_data == data:
                return
            raise FileExistsError(
                errno.EEXIST,
                "refusing to replace a differing generation run entry",
                name,
            )
        temp_name = f".{name}.{uuid.uuid4().hex}.tmp"
        temp_fd = _open_unnamed_temp_file(run_fd, temp_name)
        try:
            temp_stat = os.fstat(temp_fd)
            if not stat.S_ISREG(temp_stat.st_mode):
                raise ValueError("generation run temp must be an owned regular file")
            if temp_stat.st_nlink != 0:
                raise ValueError("generation run temp must be unnamed")
            if hasattr(os, "geteuid") and temp_stat.st_uid != os.geteuid():
                raise ValueError("generation run temp must be owned by the current user")
            view = memoryview(data)
            while view:
                written = os.write(temp_fd, view)
                if written <= 0:
                    raise OSError("generation run temp write made no progress")
                view = view[written:]
            os.fsync(temp_fd)

            temp_stat = os.fstat(temp_fd)
            if temp_stat.st_size != len(data):
                raise OSError("generation run temp size changed before publication")
            _publish_file_descriptor_exclusive(temp_fd, run_fd, name)
            os.fsync(run_fd)
        finally:
            os.close(temp_fd)

    def mkdir_backup_root(self) -> None:
        data_fd = self._require_open(self.data_fd)
        try:
            os.mkdir(GENERATION_PAIR_BACKUP_ROOT, mode=0o700, dir_fd=data_fd)
            os.fsync(data_fd)
        except FileExistsError:
            descriptor = _open_owned_directory_at(
                data_fd,
                GENERATION_PAIR_BACKUP_ROOT,
                label="generation pair backup root",
            )
            os.close(descriptor)
