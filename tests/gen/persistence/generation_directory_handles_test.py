import os
from pathlib import Path

import pytest

import env.gen_helpers.generation_directory_handles as handles_module


def test_linux_descriptor_publication_uses_unprivileged_proc_fd_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, ...]] = []

    class FakeLinkat:
        argtypes: object = None
        restype: object = None

        def __call__(self, *args: object) -> int:
            calls.append(args)
            return 0

    class FakeLibc:
        linkat = FakeLinkat()

    monkeypatch.setattr(handles_module.sys, "platform", "linux")
    monkeypatch.setattr(
        handles_module.ctypes,
        "CDLL",
        lambda *_args, **_kwargs: FakeLibc(),
    )

    handles_module._publish_file_descriptor_exclusive(12, 34, "index.json")

    assert calls == [
        (
            handles_module._AT_FDCWD,
            b"/proc/self/fd/12",
            34,
            b"index.json",
            handles_module._LINUX_AT_SYMLINK_FOLLOW,
        )
    ]


def test_atomic_write_source_is_unnamed_before_publication_and_leaves_no_residue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    expected_bytes = b'{"expected":true}'
    real_publish = handles_module._publish_file_descriptor_exclusive
    inspected_source = False

    def inspect_unnamed_source(
        source_fd: int, destination_dir_fd: int, destination_name: str
    ) -> None:
        nonlocal inspected_source
        inspected_source = True
        assert os.fstat(source_fd).st_nlink == 0
        assert list(run_dir.glob(".index.json.*.tmp*")) == []
        real_publish(source_fd, destination_dir_fd, destination_name)

    monkeypatch.setattr(
        handles_module,
        "_publish_file_descriptor_exclusive",
        inspect_unnamed_source,
    )

    with handles_module.GenerationDirectoryHandles.open(
        data_dir, "gen", "header"
    ) as directories:
        directories.atomic_write_run_bytes("index.json", expected_bytes)

    assert inspected_source is True
    assert (run_dir / "index.json").read_bytes() == expected_bytes
    assert list(run_dir.glob(".index.json.*.tmp*")) == []


def test_atomic_write_leaves_no_displaced_source_alias_that_can_mutate_destination(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    expected_bytes = b'{"expected":true}'
    attacker_bytes = b'{"attacker":true}'
    real_publish = handles_module._publish_file_descriptor_exclusive

    def displace_named_source_before_publication(
        source_fd: int, destination_dir_fd: int, destination_name: str
    ) -> None:
        for source in run_dir.glob(".index.json.*.tmp"):
            source.rename(source.with_name(f"{source.name}.displaced"))
        real_publish(source_fd, destination_dir_fd, destination_name)

    monkeypatch.setattr(
        handles_module,
        "_publish_file_descriptor_exclusive",
        displace_named_source_before_publication,
    )

    with handles_module.GenerationDirectoryHandles.open(
        data_dir, "gen", "header"
    ) as directories:
        directories.atomic_write_run_bytes("index.json", expected_bytes)

    source_aliases = list(run_dir.glob(".index.json.*.tmp*"))
    for source_alias in source_aliases:
        source_alias.write_bytes(attacker_bytes)
    assert (run_dir / "index.json").read_bytes() == expected_bytes
    assert source_aliases == []


@pytest.mark.skipif(
    __import__("sys").platform != "linux", reason="real Linux O_TMPFILE smoke test"
)
def test_real_linux_atomic_write_uses_unlinked_source(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)

    with handles_module.GenerationDirectoryHandles.open(
        data_dir, "gen", "header"
    ) as directories:
        directories.atomic_write_run_bytes("index.json", b"expected")

    assert (run_dir / "index.json").read_bytes() == b"expected"
    assert list(run_dir.glob(".index.json.*.tmp*")) == []


def test_opened_generation_directories_follow_originals_after_pathnames_are_replaced(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    (run_dir / "original.json").write_bytes(b"original")

    with handles_module.GenerationDirectoryHandles.open(
        data_dir, "gen", "header"
    ) as directories:
        original_data = tmp_path / "original-data"
        data_dir.rename(original_data)
        replacement_run = data_dir / "gen" / "header"
        replacement_run.mkdir(parents=True)
        (replacement_run / "original.json").write_bytes(b"replacement")

        assert directories.read_run_bytes("original.json") == b"original"
        directories.write_run_bytes("created.json", b"created", exclusive=True)
        directories.mkdir_backup_root()

    assert (original_data / "gen" / "header" / "created.json").read_bytes() == b"created"
    assert not (replacement_run / "created.json").exists()
    assert (original_data / ".generation_pair_backups").is_dir()
    assert not (data_dir / ".generation_pair_backups").exists()


def test_generation_directory_handles_reject_symlinked_components(tmp_path: Path) -> None:
    real_data = tmp_path / "real-data"
    (real_data / "gen" / "header").mkdir(parents=True)
    data_dir = tmp_path / "data"
    data_dir.symlink_to(real_data, target_is_directory=True)

    with pytest.raises(ValueError, match="data directory"):
        handles_module.GenerationDirectoryHandles.open(data_dir, "gen", "header")


@pytest.mark.parametrize("component", ["gen", "run"])
def test_generation_directory_handles_reject_symlinked_descendants(
    tmp_path: Path, component: str
) -> None:
    data_dir = tmp_path / "data"
    real = tmp_path / "real"
    real.mkdir()
    if component == "gen":
        data_dir.mkdir()
        (data_dir / "gen").symlink_to(real, target_is_directory=True)
    else:
        (data_dir / "gen").mkdir(parents=True)
        (data_dir / "gen" / "header").symlink_to(
            real, target_is_directory=True
        )

    with pytest.raises(ValueError, match="generation .* directory"):
        handles_module.GenerationDirectoryHandles.open(data_dir, "gen", "header")


def test_generation_directory_handles_reject_symlinked_backup_root(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "gen" / "header").mkdir(parents=True)
    real_backup = tmp_path / "real-backup"
    real_backup.mkdir()
    (data_dir / ".generation_pair_backups").symlink_to(
        real_backup, target_is_directory=True
    )

    with handles_module.GenerationDirectoryHandles.open(
        data_dir, "gen", "header"
    ) as directories:
        with pytest.raises(ValueError, match="backup root"):
            directories.mkdir_backup_root()


def test_generation_directory_handles_close_is_idempotent(tmp_path: Path) -> None:
    run_dir = tmp_path / "data" / "gen" / "header"
    run_dir.mkdir(parents=True)
    directories = handles_module.GenerationDirectoryHandles.open(
        tmp_path / "data", "gen", "header"
    )
    descriptors = (directories.data_fd, directories.gen_fd, directories.run_fd)

    directories.close()
    directories.close()

    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_partial_open_cleanup_attempts_each_descriptor_once_and_preserves_open_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "gen" / "header").mkdir(parents=True)
    real_open = handles_module.os.open
    real_close = handles_module.os.close
    close_attempts: list[int] = []

    def fail_run_open(path, flags, mode=0o777, *, dir_fd=None):
        if path == "header":
            raise OSError("injected run open failure")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def close_then_fail_once(descriptor: int) -> None:
        close_attempts.append(descriptor)
        real_close(descriptor)
        if len(close_attempts) == 1:
            raise OSError("injected close failure")

    monkeypatch.setattr(handles_module.os, "open", fail_run_open)
    monkeypatch.setattr(handles_module.os, "close", close_then_fail_once)

    with pytest.raises(ValueError, match="generation run directory") as exc_info:
        handles_module.GenerationDirectoryHandles.open(data_dir, "gen", "header")

    assert isinstance(exc_info.value.__cause__, OSError)
    assert str(exc_info.value.__cause__) == "injected run open failure"
    assert len(close_attempts) == 2
    assert len(set(close_attempts)) == 2
