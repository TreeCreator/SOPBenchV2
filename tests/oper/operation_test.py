"""Test file for the developer tool operations."""

from env.variables import GEN_KEYS, KEYS
from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.misc_helpers.util import EMPTY as MISC_EMPTY, EmptyType as MiscEmptyType
import env.oper_helpers.gen_operations as gen_operations_module
from env.oper_helpers.gen_operations import migrate_generated_action_dependencies
from env.oper_helpers.operation_helpers import (
    EMPTY as OPERATION_EMPTY,
    EmptyType as OperationEmptyType,
    read_operation_write,
)
from env.oper_helpers.manual_menu import ManualMenu, LeafKey, ManualMenuOption, build_menu_option_tree_for_data
import env.operation as operation_module
import env.oper_helpers.pipe_operations as pipe_operations_module
import env.oper_helpers.sim_operations as sim_operations_module
import run_operation as run_operation_module

import copy
import pytest
import subprocess
import sys
from argparse import Namespace
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]


"""Generation operation tests"""

STALE_DMV_ACTION_DEPENDENCIES = {
    "login_user": None,
    "authenticate_admin_password": ["single", "logged_in_user", {"username": "username"}],
    "set_admin_password": ["single", "authenticated_admin_password", {"username": "username"}],
}

EXPANDED_DMV_SET_ADMIN_PASSWORD_DEPENDENCY = [
    "chain",
    [
        ["single", "logged_in_user", {"username": "username"}],
        ["single", "authenticated_admin_password", {"username": "username"}],
    ],
]


def make_dmv_task_sequence() -> dict[str, Any]:
    return {
        GEN_KEYS.USER_GOAL_LIST: ["set_admin_password"],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: copy.deepcopy(STALE_DMV_ACTION_DEPENDENCIES),
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(STALE_DMV_ACTION_DEPENDENCIES),
    }


def write_wrapped_dmv_tasks_file(path: Path) -> dict[str, Any]:
    document = {
        GEN_KEYS.ARGS: {"domain": "dmv"},
        GEN_KEYS.INFO: {"run_type": GEN_KEYS.RUN_TYPE_TASKS, "sentinel": {"preserve": True}},
        GEN_KEYS.TASKS: {"seq0": make_dmv_task_sequence()},
    }
    write_data_file(document, path)
    return document


def run_operation_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "run_operation.py", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


@pytest.fixture
def forbid_provider_model_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    import env.gen_helpers.task_generation as task_generation_module
    import llm.providers.provider_base as provider_base_module

    def fail_if_called(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("generation-index backfill constructed a provider or model")

    monkeypatch.setattr(task_generation_module, "LLMHandler", fail_if_called)
    for provider_name in tuple(provider_base_module.LLM_PROVIDER_CLIENT_REGISTRY):
        monkeypatch.setitem(
            provider_base_module.LLM_PROVIDER_CLIENT_REGISTRY,
            provider_name,
            fail_if_called,
        )


@pytest.mark.parametrize("apply_backfill", [False, True])
def test_backfill_generation_run_index_operation_parses_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    forbid_provider_model_construction: None,
    apply_backfill: bool,
) -> None:
    cli_args = [
        "run_operation.py",
        "gen",
        "--operation",
        "backfill_generation_run_index",
        "--generation_output_dir",
        "data/gen/l1-n10",
    ]
    if apply_backfill:
        cli_args.append("--apply_backfill")
    monkeypatch.setattr(sys, "argv", cli_args)
    monkeypatch.setattr(run_operation_module, "read_keys", lambda _path: {})

    args, _api_keys = run_operation_module.parse_args()

    assert args.generation_output_dir == "data/gen/l1-n10"
    assert args.apply_backfill is apply_backfill


@pytest.mark.parametrize("apply_backfill", [False, True])
def test_backfill_generation_run_index_operation_dispatches_preview_or_apply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    forbid_provider_model_construction: None,
    apply_backfill: bool,
) -> None:
    output_dir = tmp_path / "unrelated" / "gen" / "header"
    calls: list[tuple[str, Path]] = []

    def preview(path: str | Path):
        calls.append(("preview", Path(path)))
        return Namespace(
            output_dir=Path(path).absolute(),
            pair_count=2,
            index_payload={"version": 2, "entries": []},
        )

    def apply(path: str | Path) -> Path:
        calls.append(("apply", Path(path)))
        return Path(path).absolute() / "generation_run_index.json"

    monkeypatch.setattr(
        operation_module, "preview_generation_run_index_backfill", preview
    )
    monkeypatch.setattr(operation_module, "backfill_generation_run_index", apply)
    args = Namespace(
        operation="backfill_generation_run_index",
        generation_output_dir=str(output_dir),
        apply_backfill=apply_backfill,
        data_dir=str(tmp_path / "must-not-be-scanned"),
        metadata_dir="metadata",
        cost_file="cost.txt",
        llm_model="gpt-4o-mini",
    )

    operation_module.operation_handler(args, {})

    mode = "apply" if apply_backfill else "preview"
    assert calls == [(mode, output_dir)]
    output = capsys.readouterr().out
    assert f"mode={mode}" in output
    assert str(output_dir.absolute()) in output
    assert "generation_run_index.json" in output
    if not apply_backfill:
        assert "validated_pair_count=2" in output


def test_backfill_generation_run_index_operation_requires_output_directory(
    forbid_provider_model_construction: None,
) -> None:
    args = Namespace(
        operation="backfill_generation_run_index",
        generation_output_dir=None,
        apply_backfill=False,
        metadata_dir="metadata",
        cost_file="cost.txt",
        llm_model="gpt-4o-mini",
    )

    with pytest.raises(ValueError, match="--generation_output_dir"):
        operation_module.operation_handler(args, {})


def test_migrate_generated_action_dependencies_preserves_wrapped_info_and_expands_dmv_dependency(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    original_document = write_wrapped_dmv_tasks_file(tasks_path)

    summary = migrate_generated_action_dependencies(
        str(tmp_path / "data"),
        2,
        apply=True,
        backup_dir=str(tmp_path / "migration_backups"),
    )

    migrated = read_data_file(tasks_path)
    assert summary["scanned"] == 1
    assert summary["eligible"] == 1
    assert summary["updated"] == 1
    assert migrated[GEN_KEYS.INFO] == original_document[GEN_KEYS.INFO]
    assert migrated[GEN_KEYS.ARGS] == original_document[GEN_KEYS.ARGS]
    assert migrated[GEN_KEYS.TASKS]["seq0"][GEN_KEYS.ACTION_DEPENDENCIES]["set_admin_password"] == (
        EXPANDED_DMV_SET_ADMIN_PASSWORD_DEPENDENCY
    )


def test_migrate_generated_action_dependencies_dry_run_writes_nothing(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    write_wrapped_dmv_tasks_file(tasks_path)
    before = tasks_path.read_text(encoding="utf-8")

    summary = migrate_generated_action_dependencies(str(tmp_path / "data"), 2)

    assert summary["updated"] == 1
    assert tasks_path.read_text(encoding="utf-8") == before


def test_migrate_generated_action_dependencies_delegates_to_pure_expansion_repair(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    write_wrapped_dmv_tasks_file(tasks_path)
    calls = []
    real_repair = gen_operations_module.repair_expanded_dependency

    def recording_repair(*args, **kwargs):
        calls.append((args, kwargs))
        return real_repair(*args, **kwargs)

    monkeypatch.setattr(
        gen_operations_module, "repair_expanded_dependency", recording_repair
    )

    summary = migrate_generated_action_dependencies(str(tmp_path / "data"), 2)

    assert summary["updated"] == 1
    assert len(calls) == 1


def test_migrate_generated_action_dependencies_incomplete_linkage_uses_error_path_without_write(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    document = write_wrapped_dmv_tasks_file(tasks_path)
    sequence = document[GEN_KEYS.TASKS]["seq0"]
    incomplete_original = {
        "submit_request": [
            "single", "authenticated", {"account_id": "account_id"}
        ]
    }
    sequence[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = incomplete_original
    sequence[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(incomplete_original)
    write_data_file(document, tasks_path)
    before = tasks_path.read_bytes()
    monkeypatch.setattr(
        gen_operations_module,
        "_get_generation_dependency_metadata",
        lambda _domain: (
            {"authenticated": ("authenticate", {"account_id": "account_id"})},
            {},
            {"submit_request": {"account_id"}},
        ),
    )

    with pytest.raises(RuntimeError, match="failed with 1 error"):
        migrate_generated_action_dependencies(
            str(tmp_path / "data"),
            2,
            apply=True,
            backup_dir=str(tmp_path / "migration_backups"),
        )

    assert tasks_path.read_bytes() == before


def test_migrate_generated_action_dependencies_mapping_changing_cycle_writes_nothing(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    document = write_wrapped_dmv_tasks_file(tasks_path)
    sequence = document[GEN_KEYS.TASKS]["seq0"]
    cyclic_original = {
        "cycle_action": ["single", "loop", {"left": "x", "right": "y"}]
    }
    sequence[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = cyclic_original
    sequence[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(cyclic_original)
    write_data_file(document, tasks_path)
    before = tasks_path.read_bytes()
    monkeypatch.setattr(
        gen_operations_module,
        "_get_generation_dependency_metadata",
        lambda _domain: (
            {"loop": ("cycle_action", {"x": "right"})},
            {},
            {"cycle_action": {"x", "y"}},
        ),
    )

    with pytest.raises(RuntimeError, match="failed with 1 error"):
        migrate_generated_action_dependencies(
            str(tmp_path / "data"),
            2,
            apply=True,
            backup_dir=str(tmp_path / "migration_backups"),
        )

    assert tasks_path.read_bytes() == before


def test_migrate_generated_action_dependencies_dry_run_never_writes(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    write_wrapped_dmv_tasks_file(tasks_path)
    before = tasks_path.read_text(encoding="utf-8")

    def fail_on_write(*_args, **_kwargs) -> None:
        raise AssertionError("dry-run attempted to write")

    monkeypatch.setattr(gen_operations_module, "write_data_file", fail_on_write)

    summary = migrate_generated_action_dependencies(str(tmp_path / "data"), 2)

    assert summary["updated"] == 1
    assert summary["errors"] == 0
    assert tasks_path.read_text(encoding="utf-8") == before


def test_migrate_generated_action_dependencies_backup_preserves_exact_source_text(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    tasks_path.parent.mkdir(parents=True)
    original_text = """{
  "args" : { "domain" : "dmv" },
  "info" : { "run_type" : "tasks", "sentinel" : true },
  "tasks" : {
    "seq0" : {
      "user_goal_list" : [ "set_admin_password" ],
      "action_dependencies_original" : {
        "login_user" : null,
        "authenticate_admin_password" : [ "single", "logged_in_user", { "username" : "username" } ],
        "set_admin_password" : [ "single", "authenticated_admin_password", { "username" : "username" } ]
      },
      "action_dependencies" : {
        "login_user" : null,
        "authenticate_admin_password" : [ "single", "logged_in_user", { "username" : "username" } ],
        "set_admin_password" : [ "single", "authenticated_admin_password", { "username" : "username" } ]
      }
    }
  }
}
"""
    tasks_path.write_text(original_text, encoding="utf-8")
    backup_dir = tmp_path / "migration_backups"

    migrate_generated_action_dependencies(
        str(tmp_path / "data"),
        2,
        apply=True,
        backup_dir=str(backup_dir),
    )

    backup_path = backup_dir / "header" / "dmv_tasks.json"
    assert backup_path.read_text(encoding="utf-8") == original_text


def test_migrate_generated_action_dependencies_apply_is_idempotent(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    write_wrapped_dmv_tasks_file(tasks_path)

    first_summary = migrate_generated_action_dependencies(
        str(tmp_path / "data"),
        2,
        apply=True,
        backup_dir=str(tmp_path / "migration_backups"),
    )
    second_summary = migrate_generated_action_dependencies(
        str(tmp_path / "data"),
        2,
        apply=True,
        backup_dir=str(tmp_path / "migration_backups"),
    )

    assert first_summary["updated"] == 1
    assert second_summary["updated"] == 0
    assert second_summary["unchanged"] == 1


def test_migrate_generated_action_dependencies_skips_tasks_info_sibling(tmp_path):
    data_gen_dir = tmp_path / "data" / "gen" / "header"
    tasks_path = data_gen_dir / "dmv_tasks.json"
    tasks_info_path = data_gen_dir / "dmv_tasks_info.json"
    write_wrapped_dmv_tasks_file(tasks_path)
    tasks_info_document = {
        GEN_KEYS.ARGS: {"domain": "dmv"},
        GEN_KEYS.INFO: {"run_type": GEN_KEYS.RUN_TYPE_TASKS_INFO},
        GEN_KEYS.TASKS_INFO: {"seq0": {"sentinel": True}},
    }
    write_data_file(tasks_info_document, tasks_info_path)

    migrate_generated_action_dependencies(
        str(tmp_path / "data"),
        2,
        apply=True,
        backup_dir=str(tmp_path / "migration_backups"),
    )

    assert read_data_file(tasks_info_path) == tasks_info_document


def test_migrate_generated_action_dependencies_rejects_paths_outside_data_gen(tmp_path):
    with pytest.raises(ValueError, match="data/gen"):
        migrate_generated_action_dependencies(str(tmp_path / "other"), 2)


def test_migrate_generated_action_dependencies_skips_raw_legacy_shape(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "legacy" / "dmv_tasks.json"
    raw_tasks = {"seq0": make_dmv_task_sequence()}
    write_data_file(raw_tasks, tasks_path)

    summary = migrate_generated_action_dependencies(
        str(tmp_path / "data" / "gen"),
        2,
        apply=True,
        backup_dir=str(tmp_path / "migration_backups"),
    )

    assert summary["scanned"] == 1
    assert summary["skipped"] == 1
    assert summary["eligible"] == 0
    assert summary["updated"] == 0
    assert read_data_file(tasks_path) == raw_tasks


def test_migrate_generated_action_dependencies_apply_raises_on_migration_error(tmp_path):
    tasks_path = tmp_path / "data" / "gen" / "header" / "dmv_tasks.json"
    document = {
        GEN_KEYS.ARGS: {"domain": "unsupported_domain"},
        GEN_KEYS.INFO: {"run_type": GEN_KEYS.RUN_TYPE_TASKS},
        GEN_KEYS.TASKS: {"seq0": make_dmv_task_sequence()},
    }
    write_data_file(document, tasks_path)

    with pytest.raises(RuntimeError, match="failed with 1 error"):
        migrate_generated_action_dependencies(
            str(tmp_path / "data"),
            2,
            apply=True,
            backup_dir=str(tmp_path / "migration_backups"),
        )


def test_operation_preview_sequence_filter_smoke():
    result = run_operation_cli(
        "gen",
        "--operation",
        "preview_sequence_filter",
        "--domain",
        "bank",
        "--num_tasks_in_single_sequence",
        "3",
        "--num_sequences",
        "2",
        "--seed",
        "1",
    )
    assert "decision:" in result.stdout
    assert "log written to" in result.stdout

def test_operation_test_action_selection_distribution_smoke():
    result = run_operation_cli(
        "gen",
        "--operation",
        "test_action_selection_distribution",
        "--domain",
        "bank",
        "--action_select_samples",
        "50",
        "--seed",
        "1",
    )
    assert "Action" in result.stdout
    assert "Expected" in result.stdout
    assert "Observed" in result.stdout
    assert "Count" in result.stdout

def test_operation_visualize_dependency_progression_tree_smoke():
    result = run_operation_cli(
        "gen",
        "--operation",
        "visualize_dependency_progression_tree",
        "--domain",
        "bank",
        "--action_str",
        "pay_loan",
    )
    assert "Permutation Tree (current generation)" in result.stdout
    assert "Permutation Tree (top-level aid inserted)" in result.stdout
    assert "Permutation Counts" in result.stdout
    assert "+---amount_positive_restr {'amount': 'pay_owed_amount_request'}" in result.stdout

def test_operation_visualize_dependency_progression_tree_supports_prune_dep():
    result = run_operation_cli(
        "gen",
        "--operation",
        "visualize_dependency_progression_tree",
        "--domain",
        "bank",
        "--action_str",
        "pay_loan",
        "--prune_dep",
    )
    assert "prune_dep=True" in result.stdout

def test_operation_visualize_dependency_progression_tree_prune_dep_prunes_top_level_aid_inserted_tree():
    result = run_operation_cli(
        "gen",
        "--operation",
        "visualize_dependency_progression_tree",
        "--domain",
        "dmv",
        "--action_str",
        "internal_has_vehicle",
        "--prune_dep",
    )
    assert "=== Permutation Tree (top-level aid inserted) ===" in result.stdout
    assert "+---chain\n    +---internal_check_username_exist" not in result.stdout

def test_operation_visualize_dependency_permutation_results_prune_dep_prunes_shared_permutation_key_tree():
    result = run_operation_cli(
        "gen",
        "--operation",
        "visualize_dependency_permutation_results",
        "--domain",
        "dmv",
        "--action_str",
        "internal_has_vehicle",
        "--prune_dep",
    )
    assert "=== Permutation Key ===" in result.stdout
    assert "+---chain\n    +---internal_check_username_exist" not in result.stdout

def test_operation_visualize_dependency_permutation_results_smoke():
    result = run_operation_cli(
        "gen",
        "--operation",
        "visualize_dependency_permutation_results",
        "--domain",
        "bank",
        "--action_str",
        "pay_loan",
    )
    assert "=== Permutation Key ===" in result.stdout
    assert "=== Raw Dependency Permutation Results (aid inserted) ===" in result.stdout
    assert "=== Processed Dependency Permutation Results (failed aid removed) ===" in result.stdout
    assert "chain" in result.stdout
    assert "'amount_positive_restr'" in result.stdout
    assert "case 0" in result.stdout

def test_operation_run_interactive_log_visualizer_no_log_smoke(tmp_path):
    result = run_operation_cli(
        "gen",
        "--operation",
        "run_interactive_log_visualizer",
        "--diagnostics_dir",
        str(tmp_path / "diagnostics"),
        "--domain",
        "bank",
        "--timestamp",
        "20260305_121500",
        "--no_html",
    )
    assert "Ignoring --domain/--timestamp for interactive log lookup; showing the latest interactive log." in result.stdout
    assert "No interactive log files found under diagnostics/interactive_logs." in result.stdout

@pytest.mark.parametrize(
    ("operation_name", "attr_name"),
    [
        ("preview_sequence_filter", "preview_sequence_filter"),
        ("run_interactive_log_visualizer", "run_interactive_log_visualizer"),
        ("test_action_selection_distribution", "test_action_selection_distribution"),
        ("visualize_dependency_progression_tree", "visualize_dependency_progression_tree"),
        ("visualize_dependency_permutation_results", "visualize_dependency_permutation_results"),
    ],
)
def test_operation_handler_dispatches_generation_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    operation_name: str,
    attr_name: str,
):
    called: list[str] = []

    def dummy_handler(args: Namespace) -> None:
        assert args.operation == operation_name
        called.append(attr_name)

    monkeypatch.setattr(operation_module, attr_name, dummy_handler)
    monkeypatch.setattr(operation_module, "calc_and_record_usage_cost", lambda *args, **kwargs: 0)

    args = Namespace(
        operation=operation_name,
        metadata_dir="metadata",
        cost_file="cost.txt",
        llm_model="gpt-4o-mini",
    )
    operation_module.operation_handler(args, {})
    assert called == [attr_name]


def test_operation_empty_is_distinct_and_shared_marker_compatible():
    assert OPERATION_EMPTY is not MISC_EMPTY
    assert isinstance(OPERATION_EMPTY, OperationEmptyType)
    assert isinstance(OPERATION_EMPTY, MiscEmptyType)
    assert not OPERATION_EMPTY


def test_operation_helpers_use_operation_empty_for_direct_filename_defaults():
    assert pipe_operations_module.EMPTY is OPERATION_EMPTY
    assert sim_operations_module.EMPTY is OPERATION_EMPTY
    assert sim_operations_module.direct_run_file_path("runs", OPERATION_EMPTY) is None


"""Test setup"""

record = {
    "num_writes": 0
}

def dummy_read_fn(data_path: str | Path):
    return str(data_path)


def dummy_write_fn(data: str, data_path: str | Path, multi: int = 1):
    record["num_writes"] += multi


@read_operation_write
def dummy_adapted_operation_noedit(list_data: list[Any], list_path: list[str] | list[Path]):
    assert len(list_data) == len(list_path)
    for i in range(len(list_data)):
        assert list_data[i] == str(list_path[i])
    return list_data


@read_operation_write
def dummy_adapted_operation_edit(list_data: list[Any]):
    return [str(d) + "z" for d in list_data]

def dummy_oper_read_fn(data_path: str | Path): return {KEYS.ARGS: {"foo": str(data_path) + 'z'}}

def dummy_oper_write_fn(data: dict, data_path: str | Path):
    record["num_writes"] += 1
    assert isinstance(data, dict) and KEYS.ARGS in data
    assert data[KEYS.ARGS]["foo"] == data_path


@read_operation_write
def dummy_oper_operation_read(list_data: list[dict]):
    for data in list_data: assert KEYS.ARGS in data

@read_operation_write
def dummy_oper_operation_edit(list_args: list[dict], list_path: list[str]) -> list[dict]:
    list_res = []
    for i in range(len(list_args)):
        list_res.append(copy.deepcopy(list_args[i]))
        list_res[-1][KEYS.ARGS]["foo"] = list_path[i]
    return list_res


def make_dummy_input_fn(responses: list[str], prompts_seen: list[str]) -> Callable[[str], str]:
    """Returns an input function that feeds predefined responses."""

    response_iter = iter(responses)

    def dummy_input_fn(prompt: str) -> str:
        prompts_seen.append(prompt)
        try:
            return next(response_iter)
        except StopIteration as exc:
            raise AssertionError("The menu requested more input than the test provided.") from exc

    return dummy_input_fn


def make_dummy_print_fn(outputs: list[str]) -> Callable[..., None]:
    """Returns a print function that records printed lines."""

    def dummy_print_fn(*args, **kwargs) -> None:
        sep = kwargs.get("sep", " ")
        text = sep.join(map(str, args))
        outputs.append(text)

    return dummy_print_fn


"""Initialization"""


@pytest.fixture(autouse=True)
def setup_record():
    """Sets the record before each test."""

    record["num_writes"] = 0


"""Operation helper function tests"""


@pytest.mark.parametrize(
    ("list_path", "multi", "operation", "ans_num_edits"),
    [
        (["a", "b", "c"], 2, dummy_adapted_operation_noedit, 0),
        (["foo", "bar", "baz"], 3, dummy_adapted_operation_noedit, 0),
        (["a", "b", "c"], 2, dummy_adapted_operation_edit, 3 * 2),
        (["foo", "bar", "baz"], 3, dummy_adapted_operation_edit, 3 * 3),
    ],
)
def test_read_operation_write(
    list_path: list[str],
    multi: int,
    operation: Callable,
    ans_num_edits: int,
):
    read_fn = dummy_read_fn
    write_fn = partial(dummy_write_fn, multi=multi)
    operation(list_path, write_fn=write_fn, read_fn=read_fn)
    assert record["num_writes"] == ans_num_edits


@pytest.mark.parametrize(
    ("list_path", "operation", "ans_num_edits"),
    [
        (["a", "b", "c"], dummy_oper_operation_read, 0),
        (["foo", "bar", "baz"], dummy_oper_operation_read, 0),
        (["a", "b", "c"], dummy_oper_operation_edit, 3),
        (["foo", "bar", "baz"], dummy_oper_operation_edit, 3),
    ],
)
def test_oper_read_operation_write(
    list_path: list[str],
    operation: Callable,
    ans_num_edits: int,
):
    """Cannot directly test `oper_read_operation_write` because path discovery is implicit."""

    read_fn = dummy_oper_read_fn
    write_fn = dummy_oper_write_fn
    operation(list_path, write_fn=write_fn, read_fn=read_fn)
    assert record["num_writes"] == ans_num_edits


"""Manual menu functionality tests"""


def test_nested_dict_navigation_by_key():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "animals": {
            "mammals": {
                "dog": "A domesticated canine."
            }
        }
    }
    responses = ["animals", "mammals", "dog", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("A domesticated canine." in line for line in outputs)
    assert any("Choose an option" in prompt for prompt in prompts)


def test_nested_dict_navigation_by_numeric_choice():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "animals": {
            "mammals": "Warm-blooded vertebrates.",
            "birds": "Feathered vertebrates."
        },
        "colors": {
            "red": "A warm color.",
            "blue": "A cool color."
        },
    }
    responses = ["0", "1", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("Feathered vertebrates." in line for line in outputs)


def test_callable_leaf_is_executed():
    outputs: list[str] = []
    prompts: list[str] = []
    called: list[str] = []

    def action():
        called.append("ran")
        outputs.append("callable leaf executed")

    menu_data = {
        "run": action
    }
    responses = ["run", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert called == ["ran"]
    assert any("callable leaf executed" in line for line in outputs)


def test_ambiguous_q_key_can_select_actual_child_key():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "q": "This is the child key q.",
        "other": "Other leaf."
    }
    responses = ["q", "key", "q", "reserved"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("This is the child key q." in line for line in outputs)
    assert any("both a reserved option and a menu key" in prompt for prompt in prompts)


def test_ambiguous_b_key_can_select_actual_child_key_and_back():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "section": {
            "b": "This is the child key b.",
            "x": "Another child."
        }
    }
    responses = ["section", "b", "key", "b", "reserved", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("This is the child key b." in line for line in outputs)
    assert any("both a reserved option and a menu key" in prompt for prompt in prompts)


def test_integer_like_child_keys_do_not_break_navigation():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "0": "Literal key one.",
        "1": "Literal key two.",
        "abc": "Alphabetic key."
    }
    responses = ["0", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("Literal key one." in line for line in outputs)


def test_integer_like_child_keys_additional_prompt():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "1": "Literal key one.",
        "2": "Literal key two.",
        "abc": "Alphabetic key."
    }
    responses = ["1", "reserved", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("Literal key two." in line for line in outputs)


def test_invalid_choice_prints_error():
    outputs: list[str] = []
    prompts: list[str] = []
    menu_data = {
        "animals": {
            "dog": "A domesticated canine."
        }
    }
    responses = ["not-a-real-option", "q"]
    menu = ManualMenu(
        menu_data,
        input_fn=make_dummy_input_fn(responses, prompts),
        print_fn=make_dummy_print_fn(outputs),
    )
    menu.run()
    assert any("Invalid choice" in line for line in outputs)


"""Manual menu option construction tests"""


def dummy_display_fn(data: Any):
    del data


def count_menu_option_tree_nodes(root: ManualMenuOption) -> int:
    if root.is_leaf:
        return 1
    node_count = 0
    for key in root.children:
        node_count += count_menu_option_tree_nodes(root.children[key])
    return node_count + 1


@pytest.mark.parametrize(
    ("data", "key", "ans_num_nodes"),
    [
        ({"foo": 1, "bar": 2}, [{"foo": dummy_display_fn, "bar": dummy_display_fn}], 3),
        ([1, 2], [[dummy_display_fn, dummy_display_fn]], 3),
        ({"foo": 1, "bar": 2, "baz": 3}, [{"foo": dummy_display_fn, "bar": dummy_display_fn}], 4),
        ([1, 2, 3], [[dummy_display_fn, dummy_display_fn]], 4),
        (
            {"outer": {"foo": 1, "bar": 2, "baz": 3}, "other": 0},
            [{"foo": dummy_display_fn, "bar": dummy_display_fn}],
            6,
        ),
        (
            {
                "items": [
                    {"foo": 1, "bar": 2, "extra": 3},
                    {"x": 9},
                ],
                "other": 0,
            },
            [{"items": [{"foo": dummy_display_fn, "bar": dummy_display_fn}]}],
            9,
        ),
        (
            {"foo": 1, "bar": 2},
            [{"baz": dummy_display_fn}, {"foo": dummy_display_fn, "bar": dummy_display_fn}],
            3,
        ),
        ([{"id": 1}, {"foo": 2, "bar": 3}, 99], [[{"foo": dummy_display_fn, "bar": dummy_display_fn}]], 7),
        ({"foo": 1}, [{"bar": dummy_display_fn}], 2),
        ([1], [[dummy_display_fn, dummy_display_fn]], 2),
        ({}, [{}], 1),
        ([], [[]], 1),
        ({"foo": 1, "bar": 2}, [], 3),
    ],
)
def test_build_menu_option_tree_for_data(
    data: Any,
    key: list[LeafKey] | None,
    ans_num_nodes: int,
):
    root = build_menu_option_tree_for_data(data, key)
    assert ans_num_nodes == count_menu_option_tree_nodes(root)
