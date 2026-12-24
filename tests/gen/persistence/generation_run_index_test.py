import json
from argparse import Namespace
from pathlib import Path

import pytest

from env.variables import GEN_KEYS


SEMANTIC_IDENTITY_ALTERNATES = [
    ("domain", "dmv"),
    ("dependency_option", "full"),
    ("num_tasks_in_single_sequence", 7),
    ("num_sequences", 9),
    ("prop_succ_goals", 0.25),
    ("goal_selection_exponent", -1.0),
    ("goal_selection_dep_weight", 0.8),
    ("repla_goal_selection", True),
    ("seed", 91),
    ("temperature", 0.9),
    ("top_p", 0.7),
    ("max_completion_tokens", 1234),
    ("generation_model", "model-beta"),
    ("planner_model", "planner-beta"),
    ("critic_model", "critic-beta"),
    ("planner_max_retries", 8),
    ("generation_limit_task", 11),
    ("generation_limit_taskseq", 12),
    ("failure_mode", 2),
    ("min_taskseq_gensuccprop", 0.2),
    ("manual_task_input", True),
    ("manual_task_dir", "alternate-manual"),
    ("manual_task_file", "alternate.json"),
    ("generation_type", "interactive"),
    ("enforce_semantic_constraint_groups", False),
]

@pytest.fixture(autouse=True)
def _use_test_runtime_registry(monkeypatch, tmp_path: Path):
    """Keep temporary generation directories in one temporary project registry."""
    import env.gen_helpers.generation_persistence as persistence_module
    import env.gen_helpers.generation_run_index as index_module
    from env.misc_helpers.lock_manager import dir_lock

    def scoped_dir_lock(directory, *args, **kwargs):
        kwargs.setdefault("project_root", tmp_path.parent)
        return dir_lock(directory, *args, **kwargs)

    monkeypatch.setattr(index_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(persistence_module, "dir_lock", scoped_dir_lock)


def _identity(model: str = "model-alpha"):
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.generation_jobs import build_generation_stage_args_from_row

    args, _parser, arg_groups, _sensitive = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "generation_model": model,
            "generation_type": "future_aware",
            "planner_model": f"{model}-planner",
            "critic_model": f"{model}-critic",
            "openai_api_key": "test-key",
        }
    )
    return build_generation_run_identity_key(args)


def test_descriptor_relative_index_publication_stays_on_opened_run_after_gen_and_run_swap(
    tmp_path: Path,
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        _publish_generation_run_index_locked,
        read_generation_run_index,
    )

    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    identity = _identity()
    entries = [GenerationRunIndexEntry(identity, "tasks.json", "tasks_info.json")]

    with GenerationDirectoryHandles.open(data_dir, "gen", "header") as directories:
        original_gen = data_dir / "gen-original"
        (data_dir / "gen").rename(original_gen)
        replacement_run = data_dir / "gen" / "header"
        replacement_run.mkdir(parents=True)

        _publish_generation_run_index_locked(
            directories, entries, require_files=False
        )
        assert read_generation_run_index(
            directories, require_files=False
        ) == entries

    assert (original_gen / "header" / GENERATION_RUN_INDEX_FILENAME).is_file()
    assert not (replacement_run / GENERATION_RUN_INDEX_FILENAME).exists()


@pytest.mark.parametrize(
    ("field", "alternate"),
    SEMANTIC_IDENTITY_ALTERNATES,
)
def test_complete_identity_distinguishes_every_semantic_family(field, alternate):
    from env.gen_helpers.generation_jobs import build_generation_stage_args_from_row
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    args, _parser, _arg_groups, _sensitive = build_generation_stage_args_from_row(
        {
            "domain": "bank",
            "generation_model": "model-alpha",
            "generation_type": "future_aware",
            "planner_model": "planner-alpha",
            "critic_model": "critic-alpha",
            "openai_api_key": "test-key",
        }
    )
    changed = Namespace(**vars(args))
    setattr(changed, field, alternate)

    assert build_generation_run_identity_key(args) != build_generation_run_identity_key(changed)


def test_identity_rejects_missing_authoritative_fields_without_parser_defaults():
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    with pytest.raises(ValueError, match="missing persisted semantic keys.*seed"):
        build_generation_run_identity_key({"domain": "bank"})


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_identity_normalizes_infinite_selection_exponent_json_safely(value):
    from env.gen_helpers.generation_jobs import build_generation_stage_args_from_row
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    args, _parser, _arg_groups, _sensitive = build_generation_stage_args_from_row(
        {"domain": "bank", "generation_model": "model-alpha", "openai_api_key": "test-key"}
    )
    args.goal_selection_exponent = value

    identity = build_generation_run_identity_key(args)

    assert "Infinity" in identity.canonical_json
    assert json.dumps(identity.payload, allow_nan=False)


def _pair(run_dir: Path, stem: str, *, identity=None) -> tuple[Path, Path]:
    identity = identity or _identity()
    args = json.loads(identity.canonical_json)
    tasks_path = run_dir / f"{stem}_tasks.json"
    info_path = run_dir / f"{stem}_tasks_info.json"
    tasks_path.write_text(
        json.dumps(
            {
                GEN_KEYS.ARGS: args,
                GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS},
                GEN_KEYS.TASKS: {},
            }
        ),
        encoding="utf-8",
    )
    info_path.write_text(
        json.dumps(
            {
                GEN_KEYS.ARGS: args,
                GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO},
                GEN_KEYS.TASKS_INFO: {},
            }
        ),
        encoding="utf-8",
    )
    return tasks_path, info_path


def test_index_round_trip_resolves_exact_identity(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        publish_generation_run_index,
        resolve_generation_run_index_entry,
    )

    identity = _identity()
    tasks_path, info_path = _pair(tmp_path, "alpha", identity=identity)
    publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, tasks_path.name, info_path.name)],
    )

    entry = resolve_generation_run_index_entry(tmp_path, identity)

    assert entry.tasks_filename == tasks_path.name
    assert entry.tasks_info_filename == info_path.name


def test_index_resolver_retries_when_reserved_manifest_temp_wins_read_race(
    monkeypatch, tmp_path: Path
):
    from env.gen_helpers import generation_persistence
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        publish_generation_run_index,
        resolve_generation_run_index_entry,
    )

    identity = _identity()
    tasks_path, info_path = _pair(tmp_path, "alpha", identity=identity)
    publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, tasks_path.name, info_path.name)],
    )
    temp = tmp_path / ".generation-pair-manifest-invalid.tmp"
    recovery_calls = 0

    def recover(_run_dir):
        nonlocal recovery_calls
        recovery_calls += 1
        if recovery_calls == 1:
            temp.write_bytes(b"writer crash evidence")
        else:
            temp.unlink()
        return recovery_calls == 2

    monkeypatch.setattr(
        generation_persistence, "recover_generation_pair_transaction", recover
    )

    entry = resolve_generation_run_index_entry(tmp_path, identity)

    assert recovery_calls == 2
    assert entry.tasks_filename == tasks_path.name
    assert entry.tasks_info_filename == info_path.name


@pytest.mark.parametrize(
    "bad_name", ["../escape_tasks.json", "/tmp/escape_tasks.json", "nested/tasks.json"]
)
def test_index_rejects_non_local_basenames(tmp_path: Path, bad_name: str):
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        publish_generation_run_index,
    )

    with pytest.raises(ValueError, match="directory-local basename"):
        publish_generation_run_index(
            tmp_path,
            [GenerationRunIndexEntry(_identity(), bad_name, "alpha_tasks_info.json")],
        )


def test_index_rejects_digest_disagreement(tmp_path: Path):
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME

    identity = _identity()
    (tmp_path / GENERATION_RUN_INDEX_FILENAME).write_text(
        json.dumps(
            {
                "version": 2,
                "entries": [
                    {
                        "identity_digest": "0" * 64,
                        "identity": json.loads(identity.canonical_json),
                        "tasks_filename": "alpha_tasks.json",
                        "tasks_info_filename": "alpha_tasks_info.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    from env.gen_helpers.generation_run_index import read_generation_run_index

    with pytest.raises(ValueError, match="digest"):
        read_generation_run_index(tmp_path, require_files=False)


def test_index_rejects_incomplete_version_one_identity_schema(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        read_generation_run_index,
    )

    (tmp_path / GENERATION_RUN_INDEX_FILENAME).write_text(
        json.dumps({"version": 1, "entries": []}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unsupported version"):
        read_generation_run_index(tmp_path, require_files=False)


def test_index_rejects_duplicate_identity_and_filename_reuse(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        publish_generation_run_index,
    )

    alpha = _identity("model-alpha")
    beta = _identity("model-beta")
    with pytest.raises(ValueError, match="duplicate identity"):
        publish_generation_run_index(
            tmp_path,
            [
                GenerationRunIndexEntry(alpha, "a_tasks.json", "a_tasks_info.json"),
                GenerationRunIndexEntry(alpha, "b_tasks.json", "b_tasks_info.json"),
            ],
            require_files=False,
        )
    with pytest.raises(ValueError, match="filename.*claimed"):
        publish_generation_run_index(
            tmp_path,
            [
                GenerationRunIndexEntry(alpha, "same_tasks.json", "a_tasks_info.json"),
                GenerationRunIndexEntry(beta, "same_tasks.json", "b_tasks_info.json"),
            ],
            require_files=False,
        )


def test_failed_publication_preserves_previous_index_bytes(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        publish_generation_run_index,
    )

    alpha = _identity("model-alpha")
    publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(alpha, "a_tasks.json", "a_tasks_info.json")],
        require_files=False,
    )
    index_path = tmp_path / GENERATION_RUN_INDEX_FILENAME
    before = index_path.read_bytes()

    with pytest.raises(ValueError, match="duplicate identity"):
        publish_generation_run_index(
            tmp_path,
            [
                GenerationRunIndexEntry(alpha, "a_tasks.json", "a_tasks_info.json"),
                GenerationRunIndexEntry(alpha, "b_tasks.json", "b_tasks_info.json"),
            ],
            require_files=False,
        )

    assert index_path.read_bytes() == before


@pytest.mark.parametrize("version", [True, 1.0])
def test_index_rejects_non_integer_version(tmp_path: Path, version):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        read_generation_run_index,
    )

    (tmp_path / GENERATION_RUN_INDEX_FILENAME).write_text(
        json.dumps({"version": version, "entries": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="version"):
        read_generation_run_index(tmp_path)


@pytest.mark.parametrize("mutation", ["missing", "extra", "bad_type"])
def test_index_rejects_noncanonical_identity_schema(tmp_path: Path, mutation: str):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        build_generation_run_identity_key,
        publish_generation_run_index,
        read_generation_run_index,
    )
    identity = _identity()
    publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, "a_tasks.json", "a_tasks_info.json")],
        require_files=False,
    )
    index_path = tmp_path / GENERATION_RUN_INDEX_FILENAME
    document = json.loads(index_path.read_text(encoding="utf-8"))
    payload = document["entries"][0]["identity"]
    if mutation == "missing":
        payload.pop("domain")
    elif mutation == "extra":
        payload["unexpected"] = 1
    else:
        payload["num_sequences"] = "3"
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    import hashlib

    document["entries"][0]["identity_digest"] = hashlib.sha256(canonical.encode()).hexdigest()
    index_path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="identity.*schema|identity.*type"):
        read_generation_run_index(tmp_path, require_files=False)


def test_index_and_pair_symlinks_are_rejected(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        publish_generation_run_index,
        read_generation_run_index,
    )

    identity = _identity()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside.write_text("{}", encoding="utf-8")
    (tmp_path / "a_tasks.json").symlink_to(outside)
    (tmp_path / "a_tasks_info.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="regular file|symlink"):
        publish_generation_run_index(
            tmp_path,
            [GenerationRunIndexEntry(identity, "a_tasks.json", "a_tasks_info.json")],
        )

    index_path = tmp_path / GENERATION_RUN_INDEX_FILENAME
    target_index = tmp_path.parent / f"{tmp_path.name}-index.json"
    target_index.write_text(json.dumps({"version": 1, "entries": []}), encoding="utf-8")
    index_path.unlink(missing_ok=True)
    index_path.symlink_to(target_index)
    with pytest.raises(ValueError, match="regular file|symlink"):
        read_generation_run_index(tmp_path)


def test_dir_lock_is_nonreentrant_times_out_and_cleans_records(tmp_path: Path):
    from env.misc_helpers.lock_manager import dir_lock

    with pytest.raises(RuntimeError):
        with dir_lock(tmp_path, project_root=tmp_path.parent):
            with pytest.raises(TimeoutError):
                with dir_lock(
                    tmp_path,
                    project_root=tmp_path.parent,
                    timeout=0.05,
                    retry_delay=0.01,
                ):
                    pass
            raise RuntimeError("release")
    with dir_lock(tmp_path, project_root=tmp_path.parent, timeout=0.05):
        pass
    locks_root = tmp_path.parent / ".runtime" / "run-locks"
    assert locks_root.joinpath("registry.mutex").is_file()
    assert not tuple(locks_root.joinpath("invocations").glob("*.json"))
    assert not tuple(locks_root.joinpath("sessions").glob("*.json"))
    assert not tuple(locks_root.joinpath("resources").rglob("lock.json"))
    assert not (tmp_path / ".runs.lock").exists()


def test_read_only_dir_lock_does_not_mutate_the_run_directory(tmp_path: Path):
    from env.misc_helpers.lock_manager import dir_lock

    before_entries = tuple(tmp_path.iterdir())

    with dir_lock(
        tmp_path,
        project_root=tmp_path.parent,
        read_only=True,
    ):
        pass

    assert tuple(tmp_path.iterdir()) == before_entries
    assert not (tmp_path / ".runs.lock").exists()
    assert not tuple(
        (tmp_path.parent / ".runtime" / "run-locks" / "resources").rglob(
            "lock.json"
        )
    )


def test_read_only_dir_lock_requires_existing_directory_without_creating_it(
    tmp_path: Path,
):
    from env.misc_helpers.lock_manager import dir_lock

    missing_run_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="read-only lock directory"):
        with dir_lock(
            missing_run_dir,
            project_root=tmp_path,
            read_only=True,
        ):
            pass

    assert not missing_run_dir.exists()


def test_public_registration_waits_for_directory_writer_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        register_generation_run_pair,
        read_generation_run_index,
    )
    from env.misc_helpers.lock_manager import dir_lock

    identity = _identity()
    locked = threading.Event()
    release = threading.Event()
    registered = threading.Event()
    monkeypatch.setattr(
        persistence_module,
        "_recover_generation_pair_transaction_locked",
        lambda _run_dir: False,
    )

    def writer():
        with dir_lock(tmp_path, project_root=tmp_path.parent):
            _pair(tmp_path, "alpha", identity=identity)
            locked.set()
            release.wait(timeout=2)

    def register():
        register_generation_run_pair(
            tmp_path, identity, "alpha_tasks.json", "alpha_tasks_info.json"
        )
        registered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        writer_future = executor.submit(writer)
        assert locked.wait(timeout=1)
        register_future = executor.submit(register)
        assert not registered.wait(timeout=0.05)
        release.set()
        writer_future.result(timeout=2)
        register_future.result(timeout=2)

    assert len(read_generation_run_index(tmp_path)) == 1


def test_windows_index_publication_skips_directory_fsync(monkeypatch, tmp_path: Path):
    import env.gen_helpers.generation_run_index as index_module
    from env.gen_helpers.generation_run_index import GenerationRunIndexEntry

    identity = _identity()
    tasks_path, info_path = _pair(tmp_path, "windows", identity=identity)
    monkeypatch.setattr(index_module, "_PUBLICATION_PLATFORM", "win32")
    monkeypatch.setattr(
        index_module,
        "_open_directory_for_sync",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("Windows publication must not open a directory for fsync")
        ),
    )

    index_module.publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, tasks_path.name, info_path.name)],
    )

    assert index_module.resolve_generation_run_index_entry(tmp_path, identity).tasks_filename == tasks_path.name


def test_posix_index_publication_fsyncs_directory(monkeypatch, tmp_path: Path):
    import env.gen_helpers.generation_run_index as index_module
    from env.gen_helpers.generation_run_index import GenerationRunIndexEntry

    identity = _identity()
    tasks_path, info_path = _pair(tmp_path, "posix", identity=identity)
    opened = []
    real_open = index_module._open_directory_for_sync

    def recording_open(path):
        opened.append(Path(path))
        return real_open(path)

    monkeypatch.setattr(index_module, "_PUBLICATION_PLATFORM", "linux")
    monkeypatch.setattr(index_module, "_open_directory_for_sync", recording_open)

    index_module.publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, tasks_path.name, info_path.name)],
    )

    assert opened == [tmp_path]


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="real Windows smoke test")
def test_real_windows_index_publish_read_lookup_smoke(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        publish_generation_run_index,
        read_generation_run_index,
        resolve_generation_run_index_entry,
    )

    identity = _identity()
    tasks_path, info_path = _pair(tmp_path, "windows-real", identity=identity)
    publish_generation_run_index(
        tmp_path,
        [GenerationRunIndexEntry(identity, tasks_path.name, info_path.name)],
    )
    assert len(read_generation_run_index(tmp_path)) == 1
    assert resolve_generation_run_index_entry(tmp_path, identity).tasks_filename == tasks_path.name
