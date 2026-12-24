import json
import os
from pathlib import Path

import pytest

from env.misc_helpers.data_read_and_write import read_generation_state
from env.variables import GEN_KEYS, KEYS
from run_generation import get_generation_arg_groups

@pytest.fixture(autouse=True)
def _use_test_runtime_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import env.gen_helpers.generation_run_index as index_module
    import env.oper_helpers.gen_operations as operations_module
    from env.misc_helpers.lock_manager import dir_lock

    def test_dir_lock(resource, *args, **kwargs):
        kwargs.setdefault("project_root", tmp_path)
        return dir_lock(resource, *args, **kwargs)

    monkeypatch.setattr(index_module, "dir_lock", test_dir_lock)
    monkeypatch.setattr(operations_module, "dir_lock", test_dir_lock)

def _make_generation_args(tmp_path: Path, *, new_run: bool = False):
    from argparse import Namespace

    return Namespace(
        write_output_disable=True,
        print_pipeline_disable=False,
        data_dir=str(tmp_path),
        data_stage="gen",
        data_header="header",
        testing_options_chosen=0,
        openai_api_key="test-key",
        temperature=1.0,
        generation_model="gpt-4.1-mini",
        gpt_model="gpt-4.1-mini",
        top_p=1.0,
        max_completion_tokens=128,
        seed=1,
        domain="bank",
        dependency_option="required",
        manual_task_input=False,
        manual_task_dir="manual",
        manual_task_file="manual.json",
        new_run=new_run,
        num_sequences=1,
        min_taskseq_gensuccprop=0.5,
        repla_goal_selection=False,
        goal_selection_exponent=1.0,
        goal_selection_dep_weight=0.5,
        enforce_semantic_constraint_groups=True,
        num_tasks_in_single_sequence=1,
        prop_succ_goals=1.0,
        indent_amount=2,
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        diagnostics_dir=str(tmp_path / "diagnostics"),
        logs_dir="logs",
        metrics_dir="metrics",
        metadata_dir=str(tmp_path / "metadata"),
        cost_file="cost.json",
        generation_type="legacy",
        planner_model=None,
        critic_model=None,
        planner_max_retries=3,
        key_file="unused",
        domains_dir="env/domains",
    )


def test_read_generation_state_rejects_wrapped_split_files_without_run_type(tmp_path):
    output_dir = tmp_path / "gen" / "header"
    output_dir.mkdir(parents=True, exist_ok=True)
    args = _make_generation_args(tmp_path)
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    wrapped_tasks = {
        GEN_KEYS.ARGS: args_dict,
        GEN_KEYS.INFO: {"status": "running"},
        GEN_KEYS.TASKS: {
            "0": {
                "user_goal_list": ["lookup_balance"],
                "user_goal_succ_or_fail_list": [1],
                "user_goal_is_constr_res_list": [-1],
                "action_dependencies_original": {"lookup_balance": []},
                "action_dependencies": {"lookup_balance": []},
                "initial_database": {},
                "dependency_parameters": {},
                "simulated_user_prompt_list": ["Check my balance."],
                GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["I need my balance."],
            }
        },
    }
    wrapped_tasks_info = {
        GEN_KEYS.ARGS: args_dict,
        GEN_KEYS.INFO: {"status": "running"},
        GEN_KEYS.TASKS_INFO: {
            "0": {
                "user_known_list": [{"username": "alice"}],
                "verification_results_list": ["no issue"],
            }
        },
    }
    (output_dir / "bank_tasks.json").write_text(json.dumps(wrapped_tasks, indent=2), encoding="utf-8")
    (output_dir / "bank_tasks_info.json").write_text(json.dumps(wrapped_tasks_info, indent=2), encoding="utf-8")

    encoded_arg_keys, _, _ = get_generation_arg_groups()
    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    assert KEYS.RUN_TYPE not in wrapped_tasks[GEN_KEYS.INFO]
    assert KEYS.RUN_TYPE not in wrapped_tasks_info[GEN_KEYS.INFO]
    with pytest.raises(FileNotFoundError):
        read_generation_state(
            output_dir,
            args.domain,
            args.num_tasks_in_single_sequence,
            args.num_sequences,
            important_args=important_args,
        )


def _write_legacy_pair(output_dir: Path, stem: str, args: dict, *, info_args: dict | None = None):
    tasks_path = output_dir / f"{stem}_tasks.json"
    info_path = output_dir / f"{stem}_tasks_info.json"
    tasks_path.write_text(
        json.dumps(
            {
                GEN_KEYS.ARGS: args if info_args is None else info_args,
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


def test_preview_generation_run_index_backfill_is_pure_and_matches_apply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import env.gen_helpers.task_generation as task_generation_module
    import llm.providers.provider_base as provider_base_module
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
    from env.oper_helpers.gen_operations import (
        backfill_generation_run_index,
        preview_generation_run_index_backfill,
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("generation-index backfill constructed a provider or model")

    monkeypatch.setattr(task_generation_module, "LLMHandler", fail_if_called)
    for provider_name in tuple(provider_base_module.LLM_PROVIDER_CLIENT_REGISTRY):
        monkeypatch.setitem(
            provider_base_module.LLM_PROVIDER_CLIENT_REGISTRY,
            provider_name,
            fail_if_called,
        )

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "alpha", args)
    index_path = output_dir / GENERATION_RUN_INDEX_FILENAME

    preview = preview_generation_run_index_backfill(
        output_dir,
        directory_handles=output_dir,
    )

    assert preview.output_dir == output_dir.absolute()
    assert preview.pair_count == 1
    assert preview.index_payload["version"] == 2
    assert len(preview.index_payload["entries"]) == 1
    assert not index_path.exists()

    prior_index_bytes = b'{"existing":"index"}\n'
    index_path.write_bytes(prior_index_bytes)
    repeated_preview = preview_generation_run_index_backfill(
        output_dir,
        directory_handles=output_dir,
    )

    assert repeated_preview == preview
    assert index_path.read_bytes() == prior_index_bytes

    index_path.unlink()
    published = backfill_generation_run_index(
        output_dir,
        directory_handles=output_dir,
    )

    assert json.loads(published.read_text(encoding="utf-8")) == preview.index_payload


def test_legacy_backfill_is_idempotent_and_non_recursive(tmp_path: Path):
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "alpha", args)
    nested = output_dir / "nested"
    nested.mkdir()
    (nested / "bad_tasks.json").write_text("{", encoding="utf-8")

    backfill_generation_run_index(output_dir)
    index_path = output_dir / GENERATION_RUN_INDEX_FILENAME
    before = index_path.read_bytes()
    backfill_generation_run_index(output_dir)

    assert index_path.read_bytes() == before


def test_legacy_backfill_accepts_relative_single_component_run_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "header"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "alpha", args)
    monkeypatch.chdir(tmp_path)

    published = backfill_generation_run_index("header")

    assert published == output_dir / GENERATION_RUN_INDEX_FILENAME
    assert published.is_file()


def test_legacy_backfill_preserves_index_that_appears_before_exclusive_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import env.gen_helpers.generation_directory_handles as handles_module
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "alpha", args)
    prior_index_bytes = b'{"prior":"index"}'
    real_publish = handles_module._publish_file_descriptor_exclusive
    raced = False

    def race_prior_index_before_publish(
        source_fd: int, destination_dir_fd: int, destination_name: str
    ) -> None:
        nonlocal raced
        raced = True
        (output_dir / GENERATION_RUN_INDEX_FILENAME).write_bytes(prior_index_bytes)
        real_publish(source_fd, destination_dir_fd, destination_name)

    monkeypatch.setattr(
        handles_module,
        "_publish_file_descriptor_exclusive",
        race_prior_index_before_publish,
    )

    with pytest.raises(OSError):
        backfill_generation_run_index(output_dir)

    assert raced is True
    assert (output_dir / GENERATION_RUN_INDEX_FILENAME).read_bytes() == prior_index_bytes
    assert list(output_dir.glob(f".{GENERATION_RUN_INDEX_FILENAME}.*.tmp*")) == []


def test_legacy_backfill_normalizes_retired_gpt_model_identity(tmp_path: Path):
    from env.gen_helpers.generation_run_index import read_generation_run_index
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    args.pop("generation_model")
    _write_legacy_pair(output_dir, "legacy", args)

    backfill_generation_run_index(output_dir)

    [entry] = read_generation_run_index(output_dir)
    assert entry.identity.payload["generation_model"] == args["gpt_model"]


def test_legacy_backfill_compares_pair_args_after_canonical_alias_normalization(tmp_path: Path):
    from env.gen_helpers.generation_run_index import read_generation_run_index
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    canonical_args = vars(_make_generation_args(tmp_path)).copy()
    canonical_args.pop("openai_api_key")
    canonical_args.pop("key_file")
    legacy_args = canonical_args.copy()
    legacy_args["gpt_model"] = legacy_args.pop("generation_model")
    _write_legacy_pair(output_dir, "legacy", legacy_args, info_args=canonical_args)

    backfill_generation_run_index(output_dir)

    assert len(read_generation_run_index(output_dir)) == 1


def test_legacy_backfill_rejects_duplicate_identity_and_preserves_prior_index(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        build_generation_run_identity_key,
        publish_generation_run_index,
    )
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "alpha", args)
    _write_legacy_pair(output_dir, "duplicate", args)
    identity = build_generation_run_identity_key(args)
    publish_generation_run_index(
        output_dir,
        [GenerationRunIndexEntry(identity, "old_tasks.json", "old_tasks_info.json")],
        require_files=False,
    )
    index_path = output_dir / GENERATION_RUN_INDEX_FILENAME
    before = index_path.read_bytes()

    with pytest.raises(ValueError, match="duplicate identity"):
        backfill_generation_run_index(output_dir)

    assert index_path.read_bytes() == before


def test_legacy_backfill_rejects_missing_authoritative_metadata_and_preserves_index(tmp_path: Path):
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        build_generation_run_identity_key,
        publish_generation_run_index,
    )
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    identity = build_generation_run_identity_key(args)
    publish_generation_run_index(
        output_dir,
        [GenerationRunIndexEntry(identity, "old_tasks.json", "old_tasks_info.json")],
        require_files=False,
    )
    index_path = output_dir / GENERATION_RUN_INDEX_FILENAME
    before = index_path.read_bytes()
    args.pop("seed")
    _write_legacy_pair(output_dir, "incomplete", args)

    with pytest.raises(ValueError, match="missing persisted semantic keys.*seed"):
        backfill_generation_run_index(output_dir)

    assert index_path.read_bytes() == before


def test_legacy_backfill_rejects_symlink_pair_candidate(tmp_path: Path):
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    outside = tmp_path / "outside_tasks.json"
    outside.write_text("{}", encoding="utf-8")
    (output_dir / "linked_tasks.json").symlink_to(outside)
    with pytest.raises(ValueError, match="regular file|symlink"):
        backfill_generation_run_index(output_dir)


def test_legacy_backfill_waits_for_directory_writer_lock(tmp_path: Path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from env.gen_helpers.generation_run_index import read_generation_run_index
    from env.misc_helpers.lock_manager import dir_lock
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    locked = threading.Event()
    release = threading.Event()
    backfilled = threading.Event()

    def writer():
        with dir_lock(output_dir, project_root=tmp_path):
            _write_legacy_pair(output_dir, "alpha", args)
            locked.set()
            release.wait(timeout=2)

    def backfill():
        backfill_generation_run_index(
            output_dir,
            directory_handles=output_dir,
        )
        backfilled.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        writer_future = executor.submit(writer)
        assert locked.wait(timeout=1)
        backfill_future = executor.submit(backfill)
        assert not backfilled.wait(timeout=0.05)
        release.set()
        writer_future.result(timeout=2)
        backfill_future.result(timeout=2)

    assert len(read_generation_run_index(output_dir)) == 1


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="real Windows smoke test")
def test_real_windows_explicit_backfill_fails_closed(tmp_path: Path):
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
    from env.oper_helpers.gen_operations import backfill_generation_run_index

    output_dir = tmp_path / "run"
    output_dir.mkdir()
    args = vars(_make_generation_args(tmp_path)).copy()
    args.pop("openai_api_key")
    args.pop("key_file")
    _write_legacy_pair(output_dir, "windows", args)

    with pytest.raises(OSError):
        backfill_generation_run_index(output_dir)

    assert not (output_dir / GENERATION_RUN_INDEX_FILENAME).exists()
