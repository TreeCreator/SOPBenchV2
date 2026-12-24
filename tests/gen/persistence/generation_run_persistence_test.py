import logging
import json
import copy
import hashlib
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    RepairClassification,
    build_repair_outcome_metadata,
)
from env.misc_helpers.data_read_and_write import (
    FileSearchError,
    read_gendata,
    read_generation_state,
    read_tasks,
    write_data_file,
    write_generation_split_state,
)
from env.misc_helpers.gen_cost_tracking import GenerationCostSummary, read_cost_run_jsons, write_cost_run_json
from env.variables import GEN_KEYS, KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION
from env.oper_helpers.gen_operations import backfill_generation_run_index
from run_generation import build_generation_parser, get_generation_arg_groups

@pytest.fixture(autouse=True)
def _use_test_runtime_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import env.gen_helpers.generation_dry_run as dry_run_module
    import env.gen_helpers.generation_persistence as persistence_module
    import env.gen_helpers.generation_run_index as index_module
    import env.misc_helpers.data_read_and_write as data_module
    import env.misc_helpers.lock_manager as lock_module
    import env.oper_helpers.gen_operations as operations_module

    actual_dir_lock = lock_module.dir_lock

    def scoped_dir_lock(directory, *args, **kwargs):
        kwargs.setdefault("project_root", tmp_path.parent)
        return actual_dir_lock(directory, *args, **kwargs)

    monkeypatch.setattr(data_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(dry_run_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(index_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(lock_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(operations_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(persistence_module, "dir_lock", scoped_dir_lock)

class _DummyProvider:
    def force_flush(self):
        return None


_SEEN_SEQUENCE_KEYS_STATE_KEY = GEN_KEYS.SEEN_SEQUENCE_KEYS


def _canonical_generation_usage(prompt_tokens: int, completion_tokens: int):
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    total_tokens = prompt_tokens + completion_tokens
    return _normalize_generation_usage_semantics(
        SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        model="gpt-5-mini",
        provider="test-provider",
    )

def _build_generation_args(tmp_path: Path, *, num_sequences: int = 1):
    parser = build_generation_parser()
    args = parser.parse_args(
        [
            "--allow_model_execution",
            "--domain", "bank",
            "--num_tasks_in_single_sequence", "1",
            "--num_sequences", str(num_sequences),
            "--data_dir", str(tmp_path),
            "--data_stage", "gen",
            "--data_header", "header",
            "--diagnostics_dir", str(tmp_path / "diagnostics"),
            "--metadata_dir", str(tmp_path / "metadata"),
        ]
    )
    args.generation_model = args.gpt_model
    return parser, args


def _sample_tasks() -> tuple[dict[str, Any], dict[str, Any]]:
    dep = ("single", "logged_in_user", {"username": "username"})
    tasks = {
        "0": {
            "user_goal_list": ["lookup_balance"],
            "user_goal_succ_or_fail_list": [1],
            "user_goal_is_constr_res_list": [-1],
            "action_dependencies_original": {"lookup_balance": dep},
            "action_dependencies": {"lookup_balance": dep},
            "initial_database": {"accounts": {"alice": {"balance": 10}}},
            "dependency_parameters": {"branch": "downtown"},
            "simulated_user_prompt_list": ["Check my balance."],
            GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["I need my balance."],
        }
    }
    tasks_info = {
        "0": {
            "user_known_list": [{"username": "alice"}],
            "verification_results_list": ["no issue"],
        }
    }
    return tasks, tasks_info


def _sample_canonical_resume_tasks() -> tuple[dict[str, Any], dict[str, Any]]:
    from env.gen_helpers.generation_outputs import build_generation_output_payloads
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "sample_constraint", {"username": "username"})
    constraint_results = [
        {("single", "sample_constraint", ("username", "username")): 1}
    ]
    sequence_identity = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": dependency},
        action_task_perms=constraint_results,
        action_task_results=[1],
    )
    task, task_info = build_generation_output_payloads(
        actions=["sample_action"],
        seq_seed="resume-seed",
        list_user_known=[{"username": "alice"}],
        action_task_results=[1],
        constr_action_results=[-1],
        action_dependencies_original_full={"sample_action": dependency},
        action_dependencies_full={"sample_action": dependency},
        initial_database={"accounts": {"alice": {"balance": 10}}},
        dep_param={"branch": "downtown"},
        list_post_generation_info=[
            {
                "prompt_simulated_user": "Check my balance.",
                "prompt_simulated_user_oneround": "I need my balance.",
            }
        ],
        list_veri_res_best=[{}],
        sequence_identity=sequence_identity,
        list_user_known_redaction_plan_info=[],
    )
    return {"0": task}, {"0": task_info}


def _repair_outcome(*, issue_code: str | None = None) -> dict[str, Any]:
    return {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "mixed" if issue_code is not None else "complete",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["0"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: (
            {"0": issue_code} if issue_code is not None else {}
        ),
    }


@pytest.mark.parametrize(
    "issue_code",
    [
        "INITIAL_DATABASE_FORMAT_INVALID",
        "INITIAL_DATABASE_FILTER_REJECTED",
        "DEPENDENCY_PARAMETERS_FORMAT_INVALID",
        "DEPENDENCY_PARAMETERS_FILTER_REJECTED",
        "USER_KNOWN_FORMAT_INVALID",
        "USER_KNOWN_FILTER_REJECTED",
        "SEMANTIC_REPLAY_MISMATCH",
        "DERIVED_OUTPUT_INVALID",
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "SEQUENCE_STATE_FILTER_REJECTED",
        "SEQUENCE_FILTER_REJECTED",
        "SEQUENCE_SUFFIX_FILTER_REJECTED",
    ],
)
def test_post_migration_repair_metadata_accepts_each_legitimate_issue_code_policy(
    issue_code: str,
):
    metadata = build_repair_outcome_metadata(
        GenerationRunRepairResult(
            tasks={"0": {}},
            tasks_info={"0": {}},
            classifications={"0": RepairClassification.REPAIRED},
            post_repair_issues={"0": issue_code},
        )
    )

    assert metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] == {"0": issue_code}


@pytest.mark.parametrize(
    "rejected_code",
    [
        "INITIAL_DATABASE_INVALID",
        "DEPENDENCY_PARAMETERS_INVALID",
        "USER_KNOWN_INVALID",
        "TASK_INFO_DRIFT",
        "MISSING_SEQUENCE_FIELD",
        "INVALID_SEQUENCE_FIELD",
        "SEMANTIC_REPLAY_ERROR",
        "VALIDATION_CONTEXT_ERROR",
        "VALIDATION_LAYER_ERROR",
    ],
)
def test_post_migration_repair_metadata_rejects_falsified_or_integrity_code_policy(
    rejected_code: str,
):
    with pytest.raises(ValueError, match="post-repair issue"):
        build_repair_outcome_metadata(
            GenerationRunRepairResult(
                tasks={"0": {}},
                tasks_info={"0": {}},
                classifications={"0": RepairClassification.REPAIRED},
                post_repair_issues={"0": rejected_code},
            )
        )


def _persist_repaired_with_complete_acceptance(
    snapshot,
    tasks,
    tasks_info,
    *,
    repair_outcome,
):
    from env.gen_helpers import generation_persistence as persistence_module

    candidate_view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
    )

    def validator(_view):
        plan = _complete_validation_plan()
        plan.sequence_results = {
            sequence_id: "PASS" for sequence_id in sorted(set(tasks) | set(tasks_info))
        }
        return persistence_module.CompleteValidationDecision(True, plan)

    return persistence_module.persist_repaired_generation_pair_snapshot(
        snapshot,
        tasks,
        tasks_info,
        repair_outcome=repair_outcome,
        complete_validator=validator,
        precommit_decision=validator(candidate_view),
    )


def _directory_snapshot(root: Path) -> dict[str, tuple[str, bytes | str | None]]:
    snapshot: dict[str, tuple[str, bytes | str | None]] = {}
    for path in sorted(root.rglob("*"), key=lambda item: str(item.relative_to(root))):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            snapshot[relative] = ("symlink", str(path.readlink()))
        elif path.is_dir():
            snapshot[relative] = ("directory", None)
        else:
            snapshot[relative] = ("file", path.read_bytes())
    return snapshot


def _persist_indexed_marker(
    tmp_path: Path,
    args,
    marker: str,
    *,
    previous: tuple[str | None, str | None] | None = None,
) -> tuple[str, str]:
    import env.gen_helpers.generation_persistence as persistence_module

    parser = build_generation_parser()
    encoded, hidden, exposed = get_generation_arg_groups()
    tasks, tasks_info = _sample_tasks()
    tasks["0"]["initial_database"]["marker"] = marker
    tasks_info["0"]["marker"] = marker
    args_dict = {
        key: value for key, value in vars(args).items() if key not in set(hidden)
    }
    result = persistence_module.persist_generation_state(
        data_dir=str(tmp_path / "gen" / "header"),
        write_output_bool=True,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded,
        hidden_arg_keys=hidden,
        exposed_arg_keys=exposed,
        args_dict=args_dict,
        generation_run_info={"status": "running"},
        task_counter=1,
        requested_task_sequences=1,
        seen_sequence_keys=set(),
        tasks=tasks,
        tasks_info=tasks_info,
        prev_tasks_path_str=(previous[0] if previous else None),
        prev_tasks_info_path_str=(previous[1] if previous else None),
        logger=logging.getLogger("test.transaction_quality_regressions"),
    )
    assert result[0] is not None and result[1] is not None
    return result[0], result[1]


def test_descriptor_relative_pair_persistence_stays_on_opened_data_gen_and_run(
    tmp_path: Path,
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers import generation_persistence as persistence_module

    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    parser, args = _build_generation_args(data_dir)
    encoded, hidden, exposed = get_generation_arg_groups()
    args_dict = {
        key: value for key, value in vars(args).items() if key not in set(hidden)
    }
    tasks, tasks_info = _sample_tasks()

    with GenerationDirectoryHandles.open(data_dir, "gen", "header") as directories:
        original_gen = data_dir / "gen-original"
        (data_dir / "gen").rename(original_gen)
        replacement_run = data_dir / "gen" / "header"
        replacement_run.mkdir(parents=True)

        paths = persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            directory_handles=directories,
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.descriptor_relative_pair"),
        )

    assert paths[0] is not None and paths[1] is not None
    assert (original_gen / "header" / Path(paths[0]).name).is_file()
    assert (original_gen / "header" / Path(paths[1]).name).is_file()
    assert not (replacement_run / Path(paths[0]).name).exists()
    assert (data_dir / "gen-original" / "header" / "generation_run_index.json").is_file()
    assert (data_dir / ".generation_pair_backups").is_dir()


@pytest.mark.parametrize("swap_kind", ["gen", "run"])
def test_persistence_manager_initial_and_later_publication_stay_on_caller_owned_directories(
    tmp_path: Path, swap_kind: str
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers.generation_persistence import GenerationPersistenceManager
    from env.misc_helpers.gen_cost_tracking import GenerationCostTracker

    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    parser, args = _build_generation_args(data_dir)
    encoded, hidden, exposed = get_generation_arg_groups()
    args_dict = {
        key: value for key, value in vars(args).items() if key not in set(hidden)
    }

    with GenerationDirectoryHandles.open(data_dir, "gen", "header") as directories:
        manager = GenerationPersistenceManager(
            write_output_bool=True,
            data_dir=str(run_dir),
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            generation_cost_tracker=GenerationCostTracker(),
            costs_gen_dir=str(tmp_path / "costs"),
            logger=logging.getLogger("test.manager_descriptor_scope"),
            directory_handles=directories,
        )
        if swap_kind == "gen":
            original_run = data_dir / "gen-original" / "header"
            (data_dir / "gen").rename(data_dir / "gen-original")
            replacement_run = data_dir / "gen" / "header"
        else:
            original_run = data_dir / "gen" / "header-original"
            run_dir.rename(original_run)
            replacement_run = run_dir
        replacement_run.mkdir(parents=True)

        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = "initial"
        manager.persist_generation_state(
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
        )
        tasks["0"]["initial_database"]["marker"] = "later"
        manager.persist_generation_state(
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
        )

    assert manager.tasks_path_str is not None
    published = json.loads(
        (original_run / Path(manager.tasks_path_str).name).read_text(encoding="utf-8")
    )
    assert published[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"] == "later"
    assert (original_run / "generation_run_index.json").is_file()
    assert not any(replacement_run.iterdir())


def test_descriptor_relative_backfill_stays_on_opened_run_after_path_swap(
    tmp_path: Path,
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles

    parser, args = _build_generation_args(tmp_path)
    paths = _persist_indexed_marker(tmp_path, args, "original")
    run_dir = tmp_path / "gen" / "header"
    with GenerationDirectoryHandles.open(tmp_path, "gen", "header") as directories:
        directories.unlink_run_entry("generation_run_index.json")
        original_gen = tmp_path / "gen-original"
        (tmp_path / "gen").rename(original_gen)
        replacement_run = tmp_path / "gen" / "header"
        replacement_run.mkdir(parents=True)

        backfill_generation_run_index(
            run_dir, directory_handles=directories
        )

    assert (original_gen / "header" / "generation_run_index.json").is_file()
    assert not (replacement_run / "generation_run_index.json").exists()
    assert all((original_gen / "header" / Path(path).name).is_file() for path in paths)


def test_descriptor_relative_crash_recovery_is_bound_and_idempotent_after_path_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import read_generation_run_index

    data_dir = tmp_path / "data"
    run_dir = data_dir / "gen" / "header"
    run_dir.mkdir(parents=True)
    parser, args = _build_generation_args(data_dir)
    encoded, hidden, exposed = get_generation_arg_groups()
    args_dict = {
        key: value for key, value in vars(args).items() if key not in set(hidden)
    }

    def persist(marker: str, directories, previous=None):
        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = marker
        tasks_info["0"]["marker"] = marker
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            directory_handles=directories,
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=previous[0] if previous else None,
            prev_tasks_info_path_str=previous[1] if previous else None,
            logger=logging.getLogger("test.descriptor_recovery"),
        )

    with GenerationDirectoryHandles.open(data_dir, "gen", "header") as directories:
        old_paths = persist("old", directories)
        original_gen = data_dir / "gen-original"
        (data_dir / "gen").rename(original_gen)
        replacement_run = data_dir / "gen" / "header"
        replacement_run.mkdir(parents=True)

        monkeypatch.setattr(
            persistence_module,
            "_inject_pair_transaction_fault",
            lambda phase: (_ for _ in ()).throw(SystemExit(phase))
            if phase == "after_first_pair_replace"
            else None,
        )
        with pytest.raises(SystemExit, match="after_first_pair_replace"):
            persist("new", directories, old_paths)
        monkeypatch.setattr(
            persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
        )

        assert persistence_module.recover_generation_pair_transaction(directories) is True
        assert persistence_module.recover_generation_pair_transaction(directories) is False
        [entry] = read_generation_run_index(directories)
        tasks_document = json.loads(directories.read_run_bytes(entry.tasks_filename))
        info_document = json.loads(directories.read_run_bytes(entry.tasks_info_filename))

    assert tasks_document[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"] == "old"
    assert info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "old"
    assert not any(replacement_run.iterdir())
    assert (data_dir / ".generation_pair_backups").is_dir()


def _costs_gen_dir(tmp_path: Path) -> Path:
    return tmp_path / "diagnostics" / "costs" / "gen"


def _cost_records_dir(tmp_path: Path) -> Path:
    return _costs_gen_dir(tmp_path) / "records"


def _load_cost_run_summaries(tmp_path: Path):
    return read_cost_run_jsons(_costs_gen_dir(tmp_path))


def _read_cost_markdown(tmp_path: Path) -> str:
    return (_costs_gen_dir(tmp_path) / "cost.md").read_text(encoding="utf-8")


def test_generation_persistence_lock_registry_is_scoped_to_output_identity(tmp_path):
    from env.gen_helpers.generation_persistence import get_generation_persistence_lock

    _parser, args = _build_generation_args(tmp_path, num_sequences=2)
    same_identity_lock = get_generation_persistence_lock(str(tmp_path / "gen" / "header"), args)

    _parser, same_args = _build_generation_args(tmp_path, num_sequences=2)
    assert get_generation_persistence_lock(str(tmp_path / "gen" / "header"), same_args) is same_identity_lock

    _parser, different_args = _build_generation_args(tmp_path, num_sequences=3)
    assert get_generation_persistence_lock(str(tmp_path / "gen" / "header"), different_args) is not same_identity_lock

def test_generation_persistence_dir_lock_cleans_temporary_records(tmp_path: Path):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.misc_helpers.lock_manager import RuntimeLayout

    run_dir = tmp_path / "gen" / "header"
    run_dir.mkdir(parents=True)
    layout = RuntimeLayout.for_project(tmp_path.parent)
    lock_path = layout.get_resource_lock_path(run_dir)

    with persistence_module.dir_lock(run_dir):
        assert lock_path.is_file()
        assert not (run_dir / ".runs.lock").exists()

    assert not lock_path.exists()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))

def _configure_generation_handler_stubs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    sequence_generator,
    selector_observer: dict[str, Any] | None = None,
):
    import env.generation as generation_module
    sample_dep = ("single", "sample_constraint", {"username": "username"})

    class _StubDomainSystem:
        def evaluation_get_database(self):
            return {}

        def evaluation_get_database_descriptions(self):
            return {}

        def evaluation_get_dependency_parameters(self):
            return {}

        def evaluation_get_state_tracker(self):
            class _Tracker:
                pass

            return _Tracker()

    class _StubSelector:
        def __init__(self, *_args, **_kwargs):
            if selector_observer is not None:
                selector_observer.setdefault("instances", []).append(self)

        def get_task_sequence(self, k=1):
            return ["sample_action"], {"sample_action": sample_dep}, {}

    monkeypatch.setattr(
        generation_module,
        "build_generation_llm_handler",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(generation_module, "init", lambda **_kwargs: None)
    monkeypatch.setattr(
        generation_module,
        "setup_logger",
        lambda *_args, **_kwargs: (
            logging.getLogger("testing.generation_run_persistence_test.setup"),
            str(tmp_path / "log.log"),
        ),
    )
    monkeypatch.setattr(generation_module, "set_logger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generation_module, "set_transform_logger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        generation_module,
        "setup_provider_meter_metrics",
        lambda *_args, **_kwargs: (_DummyProvider(), None, None, str(tmp_path / "metrics.json")),
    )
    monkeypatch.setattr(generation_module, "set_provider_meter_metrics", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generation_module, "gather_domain_assistant_info", lambda _domain: ({}, {}, {}, {}, {}, {}))
    monkeypatch.setattr(generation_module, "domain_keys", {"bank": _StubDomainSystem, "bank_strict": _StubDomainSystem})
    monkeypatch.setattr(generation_module, "domain_assistant_keys", {"bank": object()})
    monkeypatch.setattr(generation_module, "get_action_parameters", lambda *_args, **_kwargs: {"sample_action": ["username"]})
    monkeypatch.setattr(generation_module, "dfsgather_domain_constr_singles", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(generation_module, "gather_dependency_original_permutations", lambda *_args, **_kwargs: {"sample_action": [sample_dep]})
    monkeypatch.setattr(
        generation_module,
        "gather_action_default_dependencies",
        lambda *_args, **_kwargs: {"sample_action": sample_dep},
    )
    monkeypatch.setattr(generation_module, "gather_assistant_description_info", lambda _domain: ("assistant", "instructions"))
    monkeypatch.setattr(
        generation_module,
        "gather_generation_description_info",
        lambda _domain: (
            {},
            {},
            {"sample_constraint": "sample constraint must hold"},
            {"sample_constraint": "sample constraint must not hold"},
            {},
            set(),
            {},
        ),
    )
    monkeypatch.setattr(generation_module, "gather_action_parameter_types", lambda _domain: {})
    monkeypatch.setattr(generation_module, "gather_action_default_process_graphs", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(generation_module, "ActionSequenceSelector", _StubSelector)
    monkeypatch.setattr(generation_module, "domain_sequence_filter_keys", {})
    monkeypatch.setattr(generation_module, "domain_database_filter_keys", {})

    task_detail_state = {"count": 0}

    def _get_action_task_sequence_details(*_args, **_kwargs):
        result = task_detail_state["count"] % 2
        task_detail_state["count"] += 1
        return ([{("single", "sample_constraint", ("username", "username")): result}], [1])

    monkeypatch.setattr(
        generation_module,
        "get_action_task_sequence_details",
        _get_action_task_sequence_details,
    )
    monkeypatch.setattr(
        generation_module,
        "reconstruct_enriched_action_dependencies",
        lambda *_args, **_kwargs: {"sample_action": sample_dep},
    )
    async def _async_sequence_generator_stub(*args, **kwargs):
        return sequence_generator(*args, **kwargs)

    async def _async_planned_sequence_generator_stub(*args, **kwargs):
        return sequence_generator(*args, **kwargs)

    async def _async_plan_sequence_admission_stub(**kwargs):
        from env.gen_helpers.planner.service import async_plan_sequence_admission

        return await async_plan_sequence_admission(**kwargs)

    monkeypatch.setattr(generation_module, "async_generate_task_sequence", _async_sequence_generator_stub)
    monkeypatch.setattr(generation_module, "async_generate_task_sequence_planned", _async_planned_sequence_generator_stub)
    monkeypatch.setattr(generation_module, "async_plan_sequence_admission", _async_plan_sequence_admission_stub)

    return generation_module


def _make_sequence_generator_stub(outcomes: list[Any]):
    call_state = {"count": 0}

    def _sequence_generator(*_args, **_kwargs):
        outcome = outcomes[call_state["count"]]
        call_state["count"] += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return (
            [{}],
            {},
            [{"username": f"user-{call_state['count']}"}],
            [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
            [{}],
            [],
            [],
        )

    return _sequence_generator


def test_generation_split_state_round_trip_and_simulation_read(tmp_path):
    parser, args = _build_generation_args(tmp_path)
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    tasks, tasks_info = _sample_tasks()
    output_dir = tmp_path / "gen" / "header"
    tasks_path, tasks_info_path = write_generation_split_state(
        output_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"log_path": "log.txt", "start_time": 123.0, "status": "running"},
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )

    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    loaded_state = read_generation_state(
        output_dir,
        args.domain,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
        important_args=important_args,
    )
    assert loaded_state.tasks_path == tasks_path
    assert loaded_state.tasks_info_path == tasks_info_path
    assert loaded_state.tasks_info == tasks_info
    assert loaded_state.tasks["0"]["action_dependencies"]["lookup_balance"] == (
        "single",
        "logged_in_user",
        {"username": "username"},
    )
    assert loaded_state.tasks["0"][GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] == ["I need my balance."]

    exported_tasks = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    exported_tasks_info = json.loads(Path(tasks_info_path).read_text(encoding="utf-8"))
    expected_persisted_args = {
        key: value
        for key, value in args_dict.items()
        if key not in set(hidden_arg_keys)
    }
    assert exported_tasks[GEN_KEYS.ARGS] == expected_persisted_args
    assert "key_file" not in exported_tasks[GEN_KEYS.ARGS]
    assert exported_tasks[GEN_KEYS.INFO][KEYS.RUN_TYPE] == GEN_KEYS.RUN_TYPE_TASKS
    assert exported_tasks[GEN_KEYS.TASKS]["0"][GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] == ["I need my balance."]
    assert exported_tasks[GEN_KEYS.TASKS]["0"]["action_dependencies"]["lookup_balance"] == [
        "single",
        "logged_in_user",
        {"username": "username"},
    ]
    assert exported_tasks_info[GEN_KEYS.ARGS] == expected_persisted_args
    assert "key_file" not in exported_tasks_info[GEN_KEYS.ARGS]
    assert exported_tasks_info[GEN_KEYS.INFO] == {
        "log_path": "log.txt",
        "start_time": 123.0,
        "status": "running",
        KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO,
    }
    assert exported_tasks_info[GEN_KEYS.TASKS_INFO] == tasks_info
    expected_exposed_prefix = f"{args.domain}_{args.num_tasks_in_single_sequence}_{args.num_sequences}_"
    assert Path(tasks_path).name.startswith(expected_exposed_prefix)
    assert Path(tasks_path).name.endswith("_tasks.json")
    assert Path(tasks_info_path).name.startswith(expected_exposed_prefix)
    assert Path(tasks_info_path).name.endswith("_tasks_info.json")
    assert len(list(output_dir.glob("*.json"))) == 2

    sim_data, sim_path = read_gendata(
        output_dir,
        {
            "domain": args.domain,
            "num_tasks_in_single_sequence": args.num_tasks_in_single_sequence,
            "num_sequences": args.num_sequences,
        },
        run_type="tasks",
        logger=logging.getLogger("testing.generation_run_persistence_test"),
    )
    assert sim_path == tasks_path
    assert sim_data is not None
    assert sim_data[GEN_KEYS.INFO][KEYS.RUN_TYPE] == GEN_KEYS.RUN_TYPE_TASKS
    assert sim_data[GEN_KEYS.TASKS]["0"][GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] == ["I need my balance."]


def test_generation_split_state_persists_seen_sequence_keys_only_in_tasks_info_metadata(tmp_path):
    parser, args = _build_generation_args(tmp_path)
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    tasks, tasks_info = _sample_tasks()
    output_dir = tmp_path / "gen" / "header"
    seen_sequence_keys = ["sequence-key"]
    tasks_path, tasks_info_path = write_generation_split_state(
        output_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"log_path": "log.txt", "start_time": 123.0, "status": "running"},
        tasks_info_info={
            "log_path": "log.txt",
            "start_time": 123.0,
            "status": "running",
            _SEEN_SEQUENCE_KEYS_STATE_KEY: seen_sequence_keys,
        },
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )

    exported_tasks = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    exported_tasks_info = json.loads(Path(tasks_info_path).read_text(encoding="utf-8"))
    assert _SEEN_SEQUENCE_KEYS_STATE_KEY not in exported_tasks[GEN_KEYS.INFO]
    assert exported_tasks_info[GEN_KEYS.INFO][_SEEN_SEQUENCE_KEYS_STATE_KEY] == seen_sequence_keys

    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    loaded_state = read_generation_state(
        output_dir,
        args.domain,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
        important_args=important_args,
    )
    assert loaded_state.info[_SEEN_SEQUENCE_KEYS_STATE_KEY] == seen_sequence_keys


def test_generation_output_helper_builds_task_and_task_info_payloads():
    from env.gen_helpers.generation_outputs import build_generation_output_payloads
    from env.variables import GEN_KEYS

    dep = ("single", "sample_constraint", {"username": "username"})
    sequence_identity = {
        "key": "sequence-key",
        "actions": ["sample_action"],
        "constraint_results": [1],
    }

    task_sequence_data, task_info_data = build_generation_output_payloads(
        actions=["sample_action"],
        seq_seed="seed",
        list_user_known=[{"username": "alice"}],
        action_task_results=[1],
        constr_action_results=[-1],
        action_dependencies_original_full={"sample_action": dep},
        action_dependencies_full={"sample_action": dep},
        initial_database={"accounts": {}},
        dep_param={"branch": "downtown"},
        list_post_generation_info=[
            {
                "prompt_simulated_user": "Check my balance.",
                "prompt_simulated_user_oneround": "I need my balance.",
            }
        ],
        list_veri_res_best=[{}],
        sequence_identity=sequence_identity,
        list_user_known_redaction_plan_info=[{"action_index": 0, "redacted_fields": []}],
    )

    assert task_sequence_data[GEN_KEYS.USER_GOAL_LIST] == ["sample_action"]
    assert task_sequence_data[GEN_KEYS.SEQ_SEED] == "seed"
    assert task_sequence_data[GEN_KEYS.USER_KNOWN_LIST] == [{"username": "alice"}]
    assert task_sequence_data[GEN_KEYS.SIMULATED_USER_PROMPT_LIST] == ["Check my balance."]
    assert task_sequence_data[GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] == ["I need my balance."]
    assert task_info_data[GEN_KEYS.VERIFICATION_RESULTS_LIST] == ["no issue"]
    assert task_info_data[GEN_KEYS.SEQUENCE_IDENTITY] == sequence_identity
    assert task_info_data[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST] == [
        {"action_index": 0, "redacted_fields": []}
    ]


def test_read_tasks_rejects_raw_task_mapping(tmp_path):
    tasks_path = tmp_path / "tasks.json"
    write_data_file({"0": {GEN_KEYS.USER_GOAL_LIST: ["check balance"]}}, tasks_path)

    with pytest.raises(ValueError, match="wrapped generation tasks document"):
        read_tasks(tasks_path)


def test_read_tasks_rejects_task_document_without_run_type(tmp_path):
    tasks_path = tmp_path / "tasks.json"
    write_data_file(
        {
            GEN_KEYS.ARGS: {},
            GEN_KEYS.TASKS: {"0": {GEN_KEYS.USER_GOAL_LIST: ["check balance"]}},
        },
        tasks_path,
    )

    with pytest.raises(ValueError, match="wrapped generation tasks document"):
        read_tasks(tasks_path)


def test_read_tasks_rejects_task_document_with_info_missing_run_type(tmp_path):
    tasks_path = tmp_path / "tasks.json"
    write_data_file(
        {
            GEN_KEYS.ARGS: {},
            GEN_KEYS.INFO: {"status": "running"},
            GEN_KEYS.TASKS: {"0": {GEN_KEYS.USER_GOAL_LIST: ["check balance"]}},
        },
        tasks_path,
    )

    with pytest.raises(ValueError, match="wrapped generation tasks document"):
        read_tasks(tasks_path)


def test_read_tasks_loads_wrapped_task_document(tmp_path):
    tasks_path = tmp_path / "tasks.json"
    dep = ["single", "logged_in_user", {"username": "username"}]
    write_data_file(
        {
            GEN_KEYS.ARGS: {},
            GEN_KEYS.INFO: {KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS},
            GEN_KEYS.TASKS: {
                "0": {
                    GEN_KEYS.USER_GOAL_LIST: ["check balance"],
                    GEN_KEYS.ACTION_DEPENDENCIES: {"check_balance": dep},
                }
            },
        },
        tasks_path,
    )

    tasks = read_tasks(tasks_path)

    assert tasks["0"][GEN_KEYS.USER_GOAL_LIST] == ["check balance"]
    assert tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES]["check_balance"] == (
        "single",
        "logged_in_user",
        {"username": "username"},
    )


def test_read_generation_state_ignores_nonsjson_sidecar_files(tmp_path):
    parser, args = _build_generation_args(tmp_path)
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    tasks, tasks_info = _sample_tasks()
    output_dir = tmp_path / "gen" / "header"
    write_generation_split_state(
        output_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"log_path": "log.txt", "start_time": 123.0, "status": "running"},
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )
    # macOS often drops this file in directories; it must not break JSON scanning.
    (output_dir / ".DS_Store").write_bytes(b"\x00\x80not-utf8-json")

    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    loaded_state = read_generation_state(
        output_dir,
        args.domain,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
        important_args=important_args,
    )
    assert loaded_state.tasks["0"]["user_goal_list"] == ["lookup_balance"]


@pytest.mark.asyncio
async def test_generation_handler_writes_wrapped_split_files_and_cost_sidecar(monkeypatch, tmp_path):
    parser, args = _build_generation_args(tmp_path)
    args.write_output_disable = True
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_make_sequence_generator_stub([{}, {}]),
    )

    await generation_module.async_generation_handler(
        args,
        parser,
        get_generation_arg_groups(),
        ["openai_api_key"],
    )

    output_dir = tmp_path / "gen" / "header"
    encoded_arg_keys, _, _ = get_generation_arg_groups()
    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    generation_state = read_generation_state(
        output_dir,
        args.domain,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
        important_args=important_args,
    )
    assert Path(generation_state.tasks_path).name.endswith("_tasks.json")
    assert Path(generation_state.tasks_info_path).name.endswith("_tasks_info.json")
    assert generation_state.info["status"] == "completed"
    assert generation_state.info[KEYS.RUN_TYPE] == GEN_KEYS.RUN_TYPE_TASKS_INFO
    assert _SEEN_SEQUENCE_KEYS_STATE_KEY not in generation_state.info
    assert Path(generation_state.tasks_path).exists()
    assert Path(generation_state.tasks_info_path).exists()
    assert {path.name for path in output_dir.glob("*.json")} == {
        Path(generation_state.tasks_path).name,
        Path(generation_state.tasks_info_path).name,
        "generation_run_index.json",
    }
    assert generation_state.tasks["0"][GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] == ["oneround"]
    assert isinstance(generation_state.tasks_info["0"]["sequence_identity"]["key"], str)
    assert generation_state.tasks_info["0"]["sequence_identity"]["constraint_results"]
    exported_tasks = json.loads(Path(generation_state.tasks_path).read_text(encoding="utf-8"))
    exported_tasks_info = json.loads(Path(generation_state.tasks_info_path).read_text(encoding="utf-8"))
    assert _SEEN_SEQUENCE_KEYS_STATE_KEY not in exported_tasks[GEN_KEYS.INFO]
    assert _SEEN_SEQUENCE_KEYS_STATE_KEY not in exported_tasks_info[GEN_KEYS.INFO]
    assert isinstance(exported_tasks_info[GEN_KEYS.TASKS_INFO]["0"]["sequence_identity"]["key"], str)
    cost_run_summaries = _load_cost_run_summaries(tmp_path)
    assert len(cost_run_summaries) == 1
    assert cost_run_summaries[0].status == "completed"
    assert cost_run_summaries[0].num_tasks_in_single_sequence == 1
    assert cost_run_summaries[0].requested_sequences == 1
    assert cost_run_summaries[0].completed_sequences == 1
    assert cost_run_summaries[0].run_id
    assert len(list(_cost_records_dir(tmp_path).glob("*.json"))) == 1
    assert not list(_costs_gen_dir(tmp_path).glob("*.json"))
    cost_markdown = _read_cost_markdown(tmp_path)
    assert "## Overall cost summary" in cost_markdown
    assert "## Bank" in cost_markdown
    assert "| 1 | 1 / 1 |" in cost_markdown


@pytest.mark.asyncio
async def test_generation_handler_legacy_resume_ignores_unused_planner_models(monkeypatch, tmp_path):
    def _unexpected_sequence_generator(*_args, **_kwargs):
        raise AssertionError("legacy resume should not generate a new task sequence")

    parser, args = _build_generation_args(tmp_path)
    args.write_output_disable = True
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    assert args_dict["planner_model"] is None
    assert args_dict["critic_model"] is None
    tasks, tasks_info = _sample_canonical_resume_tasks()
    write_generation_split_state(
        tmp_path / "gen" / "header",
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"status": "running"},
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )
    backfill_generation_run_index(tmp_path / "gen" / "header")

    args.planner_model = ""
    args.critic_model = ""
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_unexpected_sequence_generator,
    )

    await generation_module.async_generation_handler(
        args,
        parser,
        get_generation_arg_groups(),
        ["openai_api_key"],
    )


@pytest.mark.asyncio
async def test_generation_handler_future_aware_resume_requires_planner_models(monkeypatch, tmp_path):
    def _unexpected_sequence_generator(*_args, **_kwargs):
        raise AssertionError("future-aware mismatch should reach planning before formal generation")

    parser, args = _build_generation_args(tmp_path)
    args.write_output_disable = True
    args.generation_type = "future_aware"
    args.planner_model = "planner-a"
    args.critic_model = "critic-a"
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    tasks, tasks_info = _sample_tasks()
    write_generation_split_state(
        tmp_path / "gen" / "header",
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"status": "running"},
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )
    backfill_generation_run_index(tmp_path / "gen" / "header")

    args.planner_model = "planner-b"
    args.critic_model = "critic-b"
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_unexpected_sequence_generator,
    )

    async def _fail_async_plan_sequence_admission(**_kwargs):
        raise AssertionError("future-aware planner/critic mismatch must not resume")

    monkeypatch.setattr(generation_module, "async_plan_sequence_admission", _fail_async_plan_sequence_admission)

    with pytest.raises(FileNotFoundError, match="no exact identity mapping"):
        await generation_module.async_generation_handler(
            args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )


@pytest.mark.asyncio
async def test_generation_handler_persists_partial_cost_sidecar_on_generation_failure(monkeypatch, tmp_path):
    import env.generation as generation_module

    parser, args = _build_generation_args(tmp_path, num_sequences=2)
    args.write_output_disable = True
    args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_make_sequence_generator_stub(
                [{}, generation_module.GenerationFailureException(
                    "planned failure",
                    partial_usage=[_canonical_generation_usage(7, 3)],
                )]
        ),
    )

    with pytest.raises(generation_module.GenerationFailureException, match="planned failure"):
        await generation_module.async_generation_handler(
            args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    cost_run_summaries = _load_cost_run_summaries(tmp_path)
    assert len(cost_run_summaries) == 1
    assert cost_run_summaries[0].status == "failed"
    assert cost_run_summaries[0].status_reason == "GenerationFailureException: planned failure"
    assert cost_run_summaries[0].num_tasks_in_single_sequence == 1
    assert cost_run_summaries[0].requested_sequences == 2
    assert cost_run_summaries[0].completed_sequences == 1
    assert cost_run_summaries[0].prompt_tokens == 7
    assert cost_run_summaries[0].completion_tokens == 3
    assert "| 1 | 1 / 2 |" in _read_cost_markdown(tmp_path)


@pytest.mark.asyncio
async def test_generation_handler_persists_interrupted_cost_sidecar(monkeypatch, tmp_path):
    call_state = {"count": 0}

    def _interrupting_sequence_generator(*_args, **kwargs):
        call_state["count"] += 1
        if call_state["count"] == 1:
            return (
                [{}],
                {},
                [{}],
                [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
                [{}],
                [],
                [],
            )
        usage_collector = kwargs.get("usage_collector")
        if usage_collector is not None:
            usage_collector.append(_canonical_generation_usage(5, 4))
        raise KeyboardInterrupt()

    parser, args = _build_generation_args(tmp_path, num_sequences=2)
    args.write_output_disable = True
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_interrupting_sequence_generator,
    )

    with pytest.raises(KeyboardInterrupt):
        await generation_module.async_generation_handler(
            args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    output_dir = tmp_path / "gen" / "header"
    encoded_arg_keys, _, _ = get_generation_arg_groups()
    important_args = {key: getattr(args, key) for key in encoded_arg_keys}
    generation_state = read_generation_state(
        output_dir,
        args.domain,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
        important_args=important_args,
    )
    assert generation_state.info["status"] == "interrupted"
    assert isinstance(generation_state.info.get(_SEEN_SEQUENCE_KEYS_STATE_KEY), list)
    exported_tasks = json.loads(Path(generation_state.tasks_path).read_text(encoding="utf-8"))
    exported_tasks_info = json.loads(Path(generation_state.tasks_info_path).read_text(encoding="utf-8"))
    assert _SEEN_SEQUENCE_KEYS_STATE_KEY not in exported_tasks[GEN_KEYS.INFO]
    assert isinstance(exported_tasks_info[GEN_KEYS.INFO].get(_SEEN_SEQUENCE_KEYS_STATE_KEY), list)

    cost_run_summaries = _load_cost_run_summaries(tmp_path)
    assert len(cost_run_summaries) == 1
    assert cost_run_summaries[0].status == "interrupted"
    assert cost_run_summaries[0].status_reason == "KeyboardInterrupt"
    assert cost_run_summaries[0].requested_sequences == 2
    assert cost_run_summaries[0].completed_sequences == 1
    assert cost_run_summaries[0].prompt_tokens == 5
    assert cost_run_summaries[0].completion_tokens == 4


@pytest.mark.asyncio
async def test_generation_handler_marks_non_exception_incomplete_run_as_failed(monkeypatch, tmp_path):
    call_state = {"count": 0}

    def _sequence_generator(*_args, **_kwargs):
        call_state["count"] += 1
        if call_state["count"] == 1:
            return (
                [{}],
                {},
                [],
                [],
                [],
                [],
                [],
            )
        return (
            [{}],
            {},
            [{}],
            [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
            [{}],
            [],
            [],
        )

    parser, args = _build_generation_args(tmp_path, num_sequences=2)
    args.write_output_disable = True
    args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_sequence_generator,
    )

    await generation_module.async_generation_handler(
        args,
        parser,
        get_generation_arg_groups(),
        ["openai_api_key"],
    )

    cost_run_summaries = _load_cost_run_summaries(tmp_path)
    assert len(cost_run_summaries) == 1
    assert cost_run_summaries[0].status == "failed"
    assert cost_run_summaries[0].status_reason == "Generation ended after producing 1 of 2 requested sequence(s)."
    assert cost_run_summaries[0].requested_sequences == 2
    assert cost_run_summaries[0].completed_sequences == 1


@pytest.mark.asyncio
async def test_generation_handler_reuses_cost_sidecar_run_id_on_default_resume(monkeypatch, tmp_path):
    import env.generation as generation_module
    import env.misc_helpers.data_read_and_write as data_read_module

    parser, first_args = _build_generation_args(tmp_path, num_sequences=2)
    first_args.write_output_disable = True
    first_args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_make_sequence_generator_stub(
            [{}, generation_module.GenerationFailureException("resume later")]
        ),
    )

    with pytest.raises(generation_module.GenerationFailureException, match="resume later"):
        await generation_module.async_generation_handler(
            first_args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    first_summary = _load_cost_run_summaries(tmp_path)[0]
    first_run_id = first_summary.run_id

    parser, resume_args = _build_generation_args(tmp_path, num_sequences=2)
    resume_args.write_output_disable = True
    resume_args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_make_sequence_generator_stub([{}, {}]),
    )
    monkeypatch.setattr(
        data_read_module,
        "read_generation_state",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("legacy generation discovery must not be used for resume")
        ),
    )

    await generation_module.async_generation_handler(
        resume_args,
        parser,
        get_generation_arg_groups(),
        ["openai_api_key"],
    )

    resumed_summaries = _load_cost_run_summaries(tmp_path)
    assert len(resumed_summaries) == 1
    assert resumed_summaries[0].run_id == first_run_id
    assert resumed_summaries[0].status == "completed"
    assert resumed_summaries[0].requested_sequences == 2
    assert resumed_summaries[0].completed_sequences == 2
    assert len(list(_cost_records_dir(tmp_path).glob("*.json"))) == 1
    assert not list(_costs_gen_dir(tmp_path).glob("*.json"))


@pytest.mark.asyncio
async def test_generation_handler_missing_resume_index_fails_before_model_setup(monkeypatch, tmp_path):
    import env.generation as generation_module

    parser, args = _build_generation_args(tmp_path)
    args.write_output_disable = True
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {
        key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}
    }
    write_generation_split_state(
        tmp_path / "gen" / "header",
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"status": "running"},
        tasks={},
        tasks_info={},
        indent_amount=2,
    )
    monkeypatch.setattr(
        generation_module,
        "build_generation_llm_handler",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("model setup must not run before resume resolution")
        ),
    )

    with pytest.raises(FileNotFoundError, match="generation run index"):
        await generation_module.async_generation_handler(
            args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )


def test_concurrent_generation_writers_preserve_both_index_mappings(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import read_generation_run_index

    barrier = threading.Barrier(2)

    def fake_write_generation_split_state(
        data_dir,
        *,
        args,
        args_dict,
        tasks_filename,
        tasks_info_filename,
        **_kwargs,
    ):
        try:
            barrier.wait(timeout=0.2)
        except threading.BrokenBarrierError:
            pass
        run_dir = Path(data_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = run_dir / tasks_filename
        info_path = run_dir / tasks_info_filename
        tasks_path.write_text(
            json.dumps(
                {
                    GEN_KEYS.ARGS: args_dict,
                    GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS},
                    GEN_KEYS.TASKS: {},
                }
            ),
            encoding="utf-8",
        )
        info_path.write_text(
            json.dumps(
                {
                    GEN_KEYS.ARGS: args_dict,
                    GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO},
                    GEN_KEYS.TASKS_INFO: {},
                }
            ),
            encoding="utf-8",
        )
        return str(tasks_path), str(info_path)

    monkeypatch.setattr(
        persistence_module,
        "write_generation_split_state",
        fake_write_generation_split_state,
    )
    run_dir = tmp_path / "gen" / "header"

    def write_model(model):
        parser, args = _build_generation_args(tmp_path)
        args.generation_model = model
        args.gpt_model = model
        encoded, hidden, exposed = get_generation_arg_groups()
        args_dict = {key: value for key, value in vars(args).items() if key not in set(hidden)}
        persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=0,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks={},
            tasks_info={},
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.concurrent_generation_index"),
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(write_model, ["model-alpha", "model-beta"]))

    entries = read_generation_run_index(run_dir)
    assert {entry.identity.payload["generation_model"] for entry in entries} == {
        "model-alpha",
        "model-beta",
    }


def test_real_writer_keeps_distinct_semantic_identities_with_same_legacy_filename_keys(
    tmp_path,
):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair
    from env.gen_helpers.generation_persistence import persist_generation_state
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
        read_generation_run_index,
    )

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()

    def persist_seed(seed: int, marker: str):
        parser, args = _build_generation_args(tmp_path)
        args.seed = seed
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = marker
        paths = persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.semantic_identity_filename_collision"),
        )
        return parser, args, paths

    parser_a, args_a, (tasks_a, info_a) = persist_seed(3, "A")
    assert tasks_a is not None and info_a is not None
    first_bytes = (Path(tasks_a).read_bytes(), Path(info_a).read_bytes())

    parser_b, args_b, (tasks_b, info_b) = persist_seed(4, "B")
    assert tasks_b is not None and info_b is not None

    assert (Path(tasks_a).name, Path(info_a).name) != (
        Path(tasks_b).name,
        Path(info_b).name,
    )
    assert (Path(tasks_a).read_bytes(), Path(info_a).read_bytes()) == first_bytes
    assert json.loads(Path(tasks_a).read_text(encoding="utf-8"))[GEN_KEYS.ARGS]["seed"] == 3
    assert json.loads(Path(tasks_b).read_text(encoding="utf-8"))[GEN_KEYS.ARGS]["seed"] == 4
    assert len(read_generation_run_index(run_dir)) == 2

    pair_a = resolve_generation_run_pair(args_a, parser_a, get_generation_arg_groups())
    pair_b = resolve_generation_run_pair(args_b, parser_b, get_generation_arg_groups())
    assert pair_a.task_path == Path(tasks_a)
    assert pair_b.task_path == Path(tasks_b)
    assert build_generation_run_identity_key(args_a) != build_generation_run_identity_key(args_b)


def test_prospective_duplicate_index_ownership_fails_before_any_pair_write(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()

    def persist(args):
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=0,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks={},
            tasks_info={},
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.prospective_index_validation"),
        )

    parser, args_a = _build_generation_args(tmp_path)
    args_a.seed = 3
    tasks_a, info_a = persist(args_a)
    assert tasks_a is not None and info_a is not None
    index_path = run_dir / "generation_run_index.json"
    original_bytes = {
        Path(tasks_a): Path(tasks_a).read_bytes(),
        Path(info_a): Path(info_a).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    original_entry = read_generation_run_index(run_dir)[0]

    monkeypatch.setattr(
        persistence_module,
        "build_generation_run_pair_filenames",
        lambda _identity: (
            original_entry.tasks_filename,
            original_entry.tasks_info_filename,
        ),
    )
    _parser_b, args_b = _build_generation_args(tmp_path)
    args_b.seed = 4

    with pytest.raises(ValueError, match="claimed by multiple identities"):
        persist(args_b)

    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_existing_unowned_digest_target_is_rejected_before_any_pair_write(tmp_path):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()

    def persist(args):
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=0,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks={},
            tasks_info={},
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.unowned_digest_target"),
        )

    parser, args_a = _build_generation_args(tmp_path)
    args_a.seed = 3
    tasks_a, info_a = persist(args_a)
    assert tasks_a is not None and info_a is not None
    index_path = run_dir / "generation_run_index.json"
    original_bytes = {
        Path(tasks_a): Path(tasks_a).read_bytes(),
        Path(info_a): Path(info_a).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    _parser_b, args_b = _build_generation_args(tmp_path)
    args_b.seed = 4
    target_tasks, _target_info = persistence_module.build_generation_run_pair_filenames(
        build_generation_run_identity_key(args_b)
    )
    unowned_target = run_dir / target_tasks
    unowned_target.write_bytes(b"unowned sentinel")

    with pytest.raises(ValueError, match="already exists without index ownership"):
        persist(args_b)

    assert {path: path.read_bytes() for path in original_bytes} == original_bytes
    assert unowned_target.read_bytes() == b"unowned sentinel"


@pytest.mark.parametrize(
    "fault_phase",
    [
        "after_staging",
        "after_first_pair_replace",
        "before_index_publication",
        "after_index_publication",
        "before_manifest_cleanup",
    ],
)
def test_pair_transaction_recovers_pair_and_index_after_process_crash(
    monkeypatch, tmp_path, fault_phase
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        read_generation_run_index,
        resolve_generation_run_index_entry,
    )

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()
    parser, args = _build_generation_args(tmp_path)

    def persist(marker: str, *, previous=None):
        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = marker
        tasks_info["0"]["marker"] = marker
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=(previous[0] if previous else None),
            prev_tasks_info_path_str=(previous[1] if previous else None),
            logger=logging.getLogger("test.pair_transaction_recovery"),
        )

    old_paths = persist("old")
    old_entry = read_generation_run_index(run_dir)[0]

    def crash(phase: str):
        if phase == fault_phase:
            raise SystemExit(f"simulated process crash at {phase}")

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", crash, raising=False
    )
    with pytest.raises(SystemExit, match=fault_phase):
        persist("new", previous=old_paths)

    # A normal public pair access must recover the interrupted filesystem state.
    if fault_phase == "before_index_publication":
        from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

        persistence_module.recover_generation_pair_transaction(run_dir)
        snapshot = load_generation_run_pair_snapshot(
            args, parser, get_generation_arg_groups()
        )
        recovered_entry = read_generation_run_index(run_dir)[0]
        assert snapshot.pair.task_path.name == recovered_entry.tasks_filename
        assert snapshot.pair.task_info_path.name == recovered_entry.tasks_info_filename
    else:
        recovered_entry = resolve_generation_run_index_entry(run_dir, old_entry.identity)
    assert recovered_entry == old_entry
    tasks_document = json.loads(
        (run_dir / recovered_entry.tasks_filename).read_text(encoding="utf-8")
    )
    info_document = json.loads(
        (run_dir / recovered_entry.tasks_info_filename).read_text(encoding="utf-8")
    )
    pair_markers = {
        tasks_document[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"],
        info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"],
    }
    assert pair_markers in ({"old"}, {"new"})
    assert not (run_dir / ".generation_pair_transaction.json").exists()


@pytest.mark.parametrize(
    "fault_phase",
    [
        "after_staging",
        "after_first_pair_replace",
        "before_index_publication",
        "after_index_publication",
        "before_manifest_cleanup",
    ],
)
def test_first_registration_crash_keeps_new_pair_and_mapping_atomic(
    monkeypatch, tmp_path, fault_phase
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        GenerationRunIndexEntry,
        build_generation_run_identity_key,
        generation_run_index_bytes,
        read_generation_run_index,
    )

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()

    def persist(args, marker: str):
        parser = build_generation_parser()
        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = marker
        tasks_info["0"]["marker"] = marker
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=None,
            prev_tasks_info_path_str=None,
            logger=logging.getLogger("test.first_registration_transaction"),
        )

    _parser, old_args = _build_generation_args(tmp_path)
    old_args.seed = 3
    persist(old_args, "old")
    [old_entry] = read_generation_run_index(run_dir)
    index_path = run_dir / GENERATION_RUN_INDEX_FILENAME
    old_index_bytes = index_path.read_bytes()

    _parser, new_args = _build_generation_args(tmp_path)
    new_args.seed = 4
    new_identity = build_generation_run_identity_key(new_args)
    new_tasks_filename, new_info_filename = (
        persistence_module.build_generation_run_pair_filenames(new_identity)
    )
    expected_new_entry = GenerationRunIndexEntry(
        new_identity, new_tasks_filename, new_info_filename
    )

    def crash(phase: str):
        if phase == fault_phase:
            raise SystemExit(f"simulated process crash at {phase}")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match=fault_phase):
        persist(new_args, "new")

    persistence_module.recover_generation_pair_transaction(run_dir)
    recovered_entries = read_generation_run_index(run_dir)
    recovered_by_digest = {entry.identity.digest: entry for entry in recovered_entries}
    new_tasks_path = run_dir / new_tasks_filename
    new_info_path = run_dir / new_info_filename

    assert recovered_by_digest[old_entry.identity.digest] == old_entry
    new_is_mapped = new_identity.digest in recovered_by_digest
    new_pair_exists = new_tasks_path.is_file() and new_info_path.is_file()
    assert new_is_mapped is new_pair_exists
    assert new_tasks_path.exists() is new_info_path.exists()
    if new_is_mapped:
        assert recovered_by_digest[new_identity.digest] == expected_new_entry
        assert index_path.read_bytes() == generation_run_index_bytes(
            run_dir, [old_entry, expected_new_entry]
        )
        task_document = json.loads(new_tasks_path.read_text(encoding="utf-8"))
        info_document = json.loads(new_info_path.read_text(encoding="utf-8"))
        assert task_document[GEN_KEYS.ARGS]["seed"] == 4
        assert info_document[GEN_KEYS.ARGS]["seed"] == 4
    else:
        assert index_path.read_bytes() == old_index_bytes
        assert not new_tasks_path.exists()
        assert not new_info_path.exists()

    assert not (run_dir / ".generation_pair_transaction.json").exists()


def test_old_state_recovery_is_itself_crash_idempotent(monkeypatch, tmp_path):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        read_generation_run_index,
        resolve_generation_run_index_entry,
    )

    run_dir = tmp_path / "gen" / "header"
    encoded, hidden, exposed = get_generation_arg_groups()
    parser, args = _build_generation_args(tmp_path)

    def persist(marker: str, *, previous=None):
        tasks, tasks_info = _sample_tasks()
        tasks["0"]["initial_database"]["marker"] = marker
        tasks_info["0"]["marker"] = marker
        args_dict = {
            key: value for key, value in vars(args).items() if key not in set(hidden)
        }
        return persistence_module.persist_generation_state(
            data_dir=str(run_dir),
            write_output_bool=True,
            parser=parser,
            args=args,
            encoded_arg_keys=encoded,
            hidden_arg_keys=hidden,
            exposed_arg_keys=exposed,
            args_dict=args_dict,
            generation_run_info={"status": "running"},
            task_counter=1,
            requested_task_sequences=1,
            seen_sequence_keys=set(),
            tasks=tasks,
            tasks_info=tasks_info,
            prev_tasks_path_str=(previous[0] if previous else None),
            prev_tasks_info_path_str=(previous[1] if previous else None),
            logger=logging.getLogger("test.idempotent_old_recovery"),
        )

    old_paths = persist("old")
    old_entry = read_generation_run_index(run_dir)[0]
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_first_pair_replace"
        else None,
    )
    with pytest.raises(SystemExit, match="after_first_pair_replace"):
        persist("new", previous=old_paths)

    manifest_path = run_dir / ".generation_pair_transaction.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    corrupt_manifest = copy.deepcopy(manifest)
    corrupt_manifest["identity_digest"] = "0" * 64
    manifest_path.write_text(json.dumps(corrupt_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="identity digest disagreement"):
        resolve_generation_run_index_entry(run_dir, old_entry.identity)
    assert manifest_path.exists()
    manifest_path.write_bytes(manifest_bytes)

    # Make completing the new state impossible so recovery must restore the old state.
    (run_dir / manifest["records"][1]["staged"]).unlink()
    crash_once = {"armed": True}

    def crash_during_restore(phase: str):
        if phase == "after_old_restore_0" and crash_once["armed"]:
            crash_once["armed"] = False
            raise SystemExit(phase)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", crash_during_restore
    )
    with pytest.raises(SystemExit, match="after_old_restore_0"):
        resolve_generation_run_index_entry(run_dir, old_entry.identity)

    recovered_entry = resolve_generation_run_index_entry(run_dir, old_entry.identity)
    task_doc = json.loads(
        (run_dir / recovered_entry.tasks_filename).read_text(encoding="utf-8")
    )
    info_doc = json.loads(
        (run_dir / recovered_entry.tasks_info_filename).read_text(encoding="utf-8")
    )
    assert task_doc[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"] == "old"
    assert info_doc[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "old"
    assert not (run_dir / ".generation_pair_transaction.json").exists()


def test_manifest_destination_position_swap_hard_fails_without_recovery(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    old_index_bytes = (run_dir / "generation_run_index.json").read_bytes()
    old_pair_bytes = tuple(Path(path).read_bytes() for path in old_paths)

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_staging"
        else None,
    )
    with pytest.raises(SystemExit, match="after_staging"):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    manifest_path = run_dir / ".generation_pair_transaction.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["records"][0]["destination"], manifest["records"][1]["destination"] = (
        manifest["records"][1]["destination"],
        manifest["records"][0]["destination"],
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="destination.*disagree"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert manifest_path.exists()
    assert tuple(Path(path).read_bytes() for path in old_paths) == old_pair_bytes
    assert (run_dir / "generation_run_index.json").read_bytes() == old_index_bytes
    assert len(read_generation_run_index(run_dir)) == 1


def test_restore_stage_symlink_cannot_overwrite_outside_file(monkeypatch, tmp_path):
    import env.gen_helpers.generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_first_pair_replace"
        else None,
    )
    with pytest.raises(SystemExit, match="after_first_pair_replace"):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    manifest = json.loads(
        (run_dir / ".generation_pair_transaction.json").read_text(encoding="utf-8")
    )
    (run_dir / manifest["records"][1]["staged"]).unlink()
    outside = tmp_path / "outside-sentinel"
    outside.write_bytes(b"do-not-overwrite")
    restore_stage = run_dir / (
        f".generation-pair-restore-{manifest['transaction_id']}-0.tmp"
    )
    restore_stage.symlink_to(outside)
    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", lambda _phase: None)

    with pytest.raises(ValueError, match="regular|symlink|exclusive"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert outside.read_bytes() == b"do-not-overwrite"
    assert (run_dir / ".generation_pair_transaction.json").exists()


def test_recovery_reuses_verified_restore_stage_after_crash_before_replace(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    old_entry = read_generation_run_index(run_dir)[0]
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_first_pair_replace"
        else None,
    )
    with pytest.raises(SystemExit, match="after_first_pair_replace"):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    manifest_path = run_dir / ".generation_pair_transaction.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (run_dir / manifest["records"][1]["staged"]).unlink()
    restore_stage = run_dir / (
        f".generation-pair-restore-{manifest['transaction_id']}-0.tmp"
    )
    crash_once = {"armed": True}

    def crash_before_replace(phase: str):
        if phase == "after_old_restore_stage_write_0" and crash_once["armed"]:
            crash_once["armed"] = False
            raise SystemExit(phase)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", crash_before_replace
    )
    with pytest.raises(SystemExit, match="after_old_restore_stage_write_0"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    valid_restore_bytes = restore_stage.read_bytes()
    restore_stage.write_bytes(b"mismatched restore stage")
    with pytest.raises(ValueError, match="restore stage hash disagreement"):
        persistence_module.recover_generation_pair_transaction(run_dir)
    assert manifest_path.exists()

    restore_stage.write_bytes(valid_restore_bytes)
    persistence_module.recover_generation_pair_transaction(run_dir)
    recovered_entry = read_generation_run_index(run_dir)[0]
    assert recovered_entry == old_entry
    task_document = json.loads(
        (run_dir / recovered_entry.tasks_filename).read_text(encoding="utf-8")
    )
    info_document = json.loads(
        (run_dir / recovered_entry.tasks_info_filename).read_text(encoding="utf-8")
    )
    assert task_document[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"] == "old"
    assert info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "old"
    assert not manifest_path.exists()


@pytest.mark.parametrize(
    "fault_phase",
    [
        "after_backup_dir_create",
        "after_stage_write_0",
        "after_backup_write_0",
        "after_stage_write_1",
        "after_backup_write_1",
        "after_stage_write_2",
        "after_backup_write_2",
    ],
)
def test_pre_manifest_preparation_exception_cleans_artifacts_and_preserves_old_state(
    monkeypatch, tmp_path, fault_phase
):
    import env.gen_helpers.generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    index_path = run_dir / "generation_run_index.json"
    before = {
        Path(old_paths[0]): Path(old_paths[0]).read_bytes(),
        Path(old_paths[1]): Path(old_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    def fail(phase: str):
        if phase == fault_phase:
            raise RuntimeError(phase)

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", fail)
    with pytest.raises(RuntimeError, match=fault_phase):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    assert {path: path.read_bytes() for path in before} == before
    assert not (run_dir / ".generation_pair_transaction.json").exists()
    assert not list(run_dir.glob(".generation-pair-*.tmp"))
    backup_root = tmp_path / ".generation_pair_backups"
    assert not backup_root.exists() or not list(backup_root.iterdir())


@pytest.mark.parametrize(
    "artifact_kind", ["staged", "backup", "manifest_temp", "manifest", "backup_root"]
)
def test_transaction_artifact_symlinks_never_escape_owned_storage(
    monkeypatch, tmp_path, artifact_kind
):
    import env.gen_helpers.generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    index_path = run_dir / "generation_run_index.json"
    before = {
        Path(old_paths[0]): Path(old_paths[0]).read_bytes(),
        Path(old_paths[1]): Path(old_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    transaction_id = "1" * 32

    class _FixedUuid:
        hex = transaction_id

    monkeypatch.setattr(persistence_module.uuid, "uuid4", lambda: _FixedUuid())
    outside = tmp_path / "outside-artifact"
    outside.write_bytes(b"outside-sentinel")
    backup_root = tmp_path / ".generation_pair_backups"

    if artifact_kind == "staged":
        (run_dir / f".generation-pair-{transaction_id}-0.tmp").symlink_to(outside)
    elif artifact_kind == "manifest_temp":
        (run_dir / f".generation-pair-manifest-{transaction_id}.tmp").symlink_to(outside)
    elif artifact_kind == "manifest":
        (run_dir / ".generation_pair_transaction.json").symlink_to(outside)
    elif artifact_kind == "backup_root":
        backup_root.rmdir()
        outside_dir = tmp_path / "outside-backup-root"
        outside_dir.mkdir()
        (outside_dir / "sentinel").write_bytes(b"outside-sentinel")
        backup_root.symlink_to(outside_dir, target_is_directory=True)
    else:
        def create_backup_symlink(phase: str):
            if phase == "after_stage_write_0":
                (backup_root / transaction_id / "0.backup").symlink_to(outside)

        monkeypatch.setattr(
            persistence_module, "_inject_pair_transaction_fault", create_backup_symlink
        )

    with pytest.raises(ValueError, match="regular|symlink|exclusive|directory"):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    assert outside.read_bytes() == b"outside-sentinel"
    if artifact_kind == "backup_root":
        assert (tmp_path / "outside-backup-root" / "sentinel").read_bytes() == b"outside-sentinel"
    assert {path: path.read_bytes() for path in before} == before


def test_crash_after_manifest_cleanup_exposes_only_complete_new_state(
    monkeypatch, tmp_path
):
    import env.gen_helpers.generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        read_generation_run_index,
        resolve_generation_run_index_entry,
    )

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old")
    identity = read_generation_run_index(run_dir)[0].identity

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_manifest_cleanup"
        else None,
    )
    with pytest.raises(SystemExit, match="after_manifest_cleanup"):
        _persist_indexed_marker(tmp_path, args, "new", previous=old_paths)

    assert not (run_dir / ".generation_pair_transaction.json").exists()
    entry = resolve_generation_run_index_entry(run_dir, identity)
    task_document = json.loads(
        (run_dir / entry.tasks_filename).read_text(encoding="utf-8")
    )
    info_document = json.loads(
        (run_dir / entry.tasks_info_filename).read_text(encoding="utf-8")
    )
    assert task_document[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"] == "new"
    assert info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "new"


def test_selected_snapshot_repair_does_not_touch_unplanned_index_siblings(tmp_path):
    from env.gen_helpers.generation_dry_run import (
        load_generation_run_pair_snapshot,
    )
    from env.gen_helpers.generation_persistence import (
        persist_repaired_generation_pair_snapshot,
    )
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    parser, selected_args = _build_generation_args(tmp_path, num_sequences=1)
    selected_paths = _persist_indexed_marker(tmp_path, selected_args, "selected-old")
    _parser, unplanned_args = _build_generation_args(tmp_path, num_sequences=2)
    _persist_indexed_marker(tmp_path, unplanned_args, "unplanned")
    entries_before = read_generation_run_index(run_dir)
    snapshot = load_generation_run_pair_snapshot(
        selected_args, parser, get_generation_arg_groups()
    )
    unplanned_entry = next(
        entry
        for entry in entries_before
        if entry.tasks_filename != Path(selected_paths[0]).name
    )
    unplanned_paths = (
        run_dir / unplanned_entry.tasks_filename,
        run_dir / unplanned_entry.tasks_info_filename,
    )
    for path in unplanned_paths:
        path.unlink()

    repaired_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    repaired_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    repaired_tasks["0"]["initial_database"]["marker"] = "selected-repaired"
    repaired_tasks_info["0"]["marker"] = "selected-repaired"

    _persist_repaired_with_complete_acceptance(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=_repair_outcome(),
    )

    selected_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    selected_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert (
        selected_tasks[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"]
        == "selected-repaired"
    )
    assert (
        selected_info[GEN_KEYS.TASKS_INFO]["0"]["marker"]
        == "selected-repaired"
    )
    assert read_generation_run_index(run_dir, require_files=False) == entries_before
    assert all(not path.exists() for path in unplanned_paths)


@pytest.mark.parametrize(
    "invalid_part",
    [
        "unsupported_issue_code",
        "bad_issue_relationship",
        "malformed_keys",
        "invalid_coverage",
        "derived_status_disagreement",
        "no_repaired_id",
    ],
)
def test_invalid_repair_metadata_is_rejected_before_any_persistence_mutation(
    monkeypatch, tmp_path, invalid_part
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    run_dir = tmp_path / "gen" / "header"
    parser, args = _build_generation_args(tmp_path, num_sequences=1)
    _persist_indexed_marker(tmp_path, args, "original")
    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    repaired_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    repaired_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    repaired_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "must-not-persist"
    repaired_tasks_info["0"]["marker"] = "must-not-persist"
    metadata = _repair_outcome()
    groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
    if invalid_part == "unsupported_issue_code":
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {"0": "TASK_INFO_DRIFT"}
    elif invalid_part == "bad_issue_relationship":
        groups[RepairClassification.REPAIRED.value] = []
        groups[RepairClassification.UNCHANGED.value] = ["0"]
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {
            "0": "SEMANTIC_REPLAY_MISMATCH"
        }
    elif invalid_part == "malformed_keys":
        metadata.pop(GEN_KEYS.SCHEMA_VERSION)
    elif invalid_part == "invalid_coverage":
        groups[RepairClassification.REPAIRED.value] = ["1"]
    elif invalid_part == "derived_status_disagreement":
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
    elif invalid_part == "no_repaired_id":
        groups[RepairClassification.REPAIRED.value] = []
        groups[RepairClassification.UNCHANGED.value] = ["0"]
    else:
        raise AssertionError(f"unhandled invalid part {invalid_part}")

    before = _directory_snapshot(run_dir)
    transaction_calls = []

    def unexpected_transaction(**kwargs):
        transaction_calls.append(kwargs)
        raise AssertionError("invalid metadata reached the pair transaction")

    monkeypatch.setattr(
        persistence_module,
        "_persist_pair_transaction_locked",
        unexpected_transaction,
    )

    with pytest.raises(ValueError, match="repair outcome metadata"):
        _persist_repaired_with_complete_acceptance(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
        )

    assert transaction_calls == []
    assert _directory_snapshot(run_dir) == before


@pytest.mark.parametrize(
    "post_repair_issues",
    [{}, {"0": "SEMANTIC_REPLAY_MISMATCH"}],
    ids=["complete", "mixed"],
)
def test_valid_built_repair_metadata_persists_and_remains_readable(
    tmp_path, post_repair_issues
):
    from env.gen_helpers.generation_dry_run import (
        build_generation_dry_run_plan,
        load_generation_run_pair_snapshot,
    )
    from env.gen_helpers.generation_persistence import (
        persist_repaired_generation_pair_snapshot,
    )

    run_dir = tmp_path / "gen" / "header"
    parser, args = _build_generation_args(tmp_path, num_sequences=1)
    _persist_indexed_marker(tmp_path, args, "original")
    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    repaired_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    repaired_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    repaired_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "repaired"
    repaired_tasks_info["0"]["marker"] = "repaired"
    result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues=post_repair_issues,
    )
    metadata = build_repair_outcome_metadata(result)

    _persist_repaired_with_complete_acceptance(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
    )

    reloaded = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    assert reloaded.tasks_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == metadata
    assert (
        reloaded.tasks_info_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME]
        == metadata
    )
    plan = build_generation_dry_run_plan(args, reloaded)
    assert plan.run_issues == []


def test_repair_transaction_rollback_restores_prior_metadata_with_pair_and_index(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    parser, args = _build_generation_args(tmp_path, num_sequences=1)
    selected_paths = _persist_indexed_marker(tmp_path, args, "initial")
    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    first_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    first_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    first_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "first-repair"
    first_tasks_info["0"]["marker"] = "first-repair"
    first_outcome = _repair_outcome()
    _persist_repaired_with_complete_acceptance(
        snapshot,
        first_tasks,
        first_tasks_info,
        repair_outcome=first_outcome,
    )

    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    index_before = (run_dir / "generation_run_index.json").read_bytes()
    second_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    second_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    second_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "second-repair"
    second_tasks_info["0"]["marker"] = "second-repair"
    second_outcome = _repair_outcome(issue_code="SEMANTIC_REPLAY_MISMATCH")

    def crash(phase: str):
        if phase == "after_first_pair_replace":
            raise SystemExit(phase)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", crash
    )
    with pytest.raises(SystemExit, match="after_first_pair_replace"):
        _persist_repaired_with_complete_acceptance(
            snapshot,
            second_tasks,
            second_tasks_info,
            repair_outcome=second_outcome,
        )

    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (run_dir / manifest["records"][1]["staged"]).write_bytes(b"corrupt-stage")
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True

    [entry] = read_generation_run_index(run_dir)
    assert entry.tasks_filename == Path(selected_paths[0]).name
    assert entry.tasks_info_filename == Path(selected_paths[1]).name
    assert (run_dir / "generation_run_index.json").read_bytes() == index_before
    tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    tasks_info_document = json.loads(
        Path(selected_paths[1]).read_text(encoding="utf-8")
    )
    assert tasks_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE][
        "marker"
    ] == "first-repair"
    assert tasks_info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "first-repair"
    assert tasks_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == first_outcome
    assert tasks_info_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == first_outcome
    assert not manifest_path.exists()


def _complete_validation_plan(result: str = "PASS"):
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan

    plan = GenerationValidationPlan()
    plan.sequence_results["0"] = result
    return plan


def _complete_repair_candidate(tmp_path: Path, args, parser):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    run_dir = tmp_path / "gen" / "header"
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    repaired_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    repaired_tasks_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    repaired_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "new"
    repaired_tasks_info["0"]["marker"] = "new"
    metadata = _repair_outcome()
    view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
    )
    return (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        view,
    )


def _persist_stale_complete_repair_candidate(
    persistence_module,
    snapshot,
    repaired_tasks,
    repaired_tasks_info,
    metadata,
    candidate_view,
):
    def validator(_view):
        return persistence_module.CompleteValidationDecision(
            accepted=True,
            artifact=_complete_validation_plan(),
        )

    return persistence_module.persist_repaired_generation_pair_snapshot(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
        complete_validator=validator,
        precommit_decision=validator(candidate_view),
    )


def test_stale_snapshot_source_pair_rejects_before_complete_transaction_publication(
    tmp_path: Path,
):
    """The real persistence boundary rejects a selected pair changed after inspection."""
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    selected_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    selected_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = (
        "changed-after-inspection"
    )
    Path(selected_paths[0]).write_text(
        json.dumps(selected_document, indent=2), encoding="utf-8"
    )
    before = _recovery_evidence_snapshot(tmp_path)

    with pytest.raises(RuntimeError, match="generation pair changed after inspection"):
        _persist_stale_complete_repair_candidate(
            persistence_module,
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            metadata,
            candidate_view,
        )

    assert _recovery_evidence_snapshot(tmp_path) == before
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    assert not list(run_dir.glob(".generation-pair-*.tmp"))


def test_stale_snapshot_index_mapping_rejects_before_complete_transaction_publication(
    tmp_path: Path,
):
    """The real persistence boundary rejects a selected index mapping removed after inspection."""
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import generation_run_index_bytes

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        _selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    index_path.write_bytes(generation_run_index_bytes(run_dir, [], require_files=False))
    before = _recovery_evidence_snapshot(tmp_path)

    with pytest.raises(ValueError, match="index no longer has one exact mapping"):
        _persist_stale_complete_repair_candidate(
            persistence_module,
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            metadata,
            candidate_view,
        )

    assert _recovery_evidence_snapshot(tmp_path) == before
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    assert not list(run_dir.glob(".generation-pair-*.tmp"))


def test_canonical_json_normalizer_matches_strict_persisted_representation():
    from env.gen_helpers import generation_persistence as persistence_module

    normalized = persistence_module.canonical_persisted_json_value(
        {
            "dependency": ("single", "logged_in_user", {"keys": ("a", "b")}),
            "label": "银行",
        }
    )

    assert normalized == {
        "dependency": ["single", "logged_in_user", {"keys": ["a", "b"]}],
        "label": "银行",
    }
    with pytest.raises(ValueError):
        persistence_module.canonical_persisted_json_value({"invalid": float("nan")})


def test_json_round_trip_keeps_precommit_and_committed_validation_signatures_equal(
    tmp_path: Path,
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        _run_dir,
        _selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    repaired_tasks["0"]["tuple_dependency"] = (
        "single",
        "logged_in_user",
        {"keys": ("username", "account_id")},
    )
    repaired_tasks_info["0"]["tuple_task_info"] = (
        "authored",
        {"fields": ("username", "account_id")},
    )
    expected_tasks = json.loads(
        json.dumps(repaired_tasks, ensure_ascii=False, allow_nan=False)
    )
    expected_tasks_info = json.loads(
        json.dumps(repaired_tasks_info, ensure_ascii=False, allow_nan=False)
    )
    observed_maps = []

    def validator(view):
        tasks_map = view.tasks_run.document[GEN_KEYS.TASKS]
        tasks_info_map = view.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
        observed_maps.append((copy.deepcopy(tasks_map), copy.deepcopy(tasks_info_map)))
        result = (
            "PASS"
            if tasks_map == expected_tasks and tasks_info_map == expected_tasks_info
            else "TASK_INFO_DRIFT: candidate differs from persisted JSON"
        )
        return persistence_module.CompleteValidationDecision(
            accepted=True,
            artifact=_complete_validation_plan(result),
        )

    candidate_view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
    )
    precommit = validator(candidate_view)
    artifact = persistence_module.persist_repaired_generation_pair_snapshot(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
        complete_validator=validator,
        precommit_decision=precommit,
    )

    assert artifact.sequence_results == {"0": "PASS"}
    assert observed_maps == [
        (expected_tasks, expected_tasks_info),
        (expected_tasks, expected_tasks_info),
    ]


def test_rollback_rejects_genuine_canonical_json_value_change_and_restores_pair_index_metadata(
    tmp_path: Path,
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import (
        evaluate_repaired_generation_pair,
        generation_pair_snapshot_from_committed_view,
    )

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    repaired_tasks["0"]["persisted_values"] = ["expected", "unchanged"]
    repaired_tasks_info["0"][
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
    ] = REPLAY_EVIDENCE_SCHEMA_VERSION
    repair_result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={},
    )
    candidate_view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
    )
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    source_plan = _complete_validation_plan(
        "TASK_INFO_DRIFT: source deterministic issue"
    )
    candidate_plan = _complete_validation_plan()

    def evaluate(view):
        return evaluate_repaired_generation_pair(
            source_snapshot=snapshot,
            source_plan=source_plan,
            candidate_snapshot=generation_pair_snapshot_from_committed_view(view),
            candidate_plan=candidate_plan,
            repair_result=repair_result,
            expected_repair_outcome=metadata,
        )

    precommit = evaluate(candidate_view)
    assert precommit.accepted is True

    def validator(view):
        view.tasks_run.document[GEN_KEYS.TASKS]["0"]["persisted_values"][0] = (
            "changed"
        )
        return evaluate(view)

    with pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="committed validator rejected the pair",
    ):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=precommit,
        )

    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


@pytest.mark.parametrize(
    ("candidate_code", "encoded"),
    [("PASS", 7), ("SEMANTIC_REPLAY_MISMATCH", 4)],
    ids=["full-pass", "final-step-terminal"],
)
@pytest.mark.parametrize(
    "evidence_case",
    ["actual-flip", "non-binary", "duplicate-key", "wrong-key"],
)
def test_no_marker_actual_flip_or_malformed_vector_rejection_restores_pair_index_and_metadata(
    monkeypatch,
    tmp_path: Path,
    candidate_code: str,
    encoded: int,
    evidence_case: str,
):
    from argparse import Namespace

    from env.gen_helpers import generation_dry_run
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import (
        evaluate_repaired_generation_pair,
        generation_pair_snapshot_from_committed_view,
    )
    from env.gen_helpers.sequence_identity import decode_constraint_result_vectors

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        _repaired_tasks,
        _repaired_tasks_info,
        _metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    repaired_tasks, repaired_tasks_info = _sample_canonical_resume_tasks()
    repaired_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "new"
    [expected_results] = decode_constraint_result_vectors(
        repaired_tasks_info["0"][GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"]
    )
    [dependency] = expected_results
    repaired_tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 0", dependency]]
    ]
    repaired_tasks_info["0"][
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
    ] = REPLAY_EVIDENCE_SCHEMA_VERSION
    diagnostics = repaired_tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST][0]
    if evidence_case == "non-binary":
        diagnostics[0][0] = "expected 9 actual 8"
    elif evidence_case == "duplicate-key":
        diagnostics.append(copy.deepcopy(diagnostics[0]))
    elif evidence_case == "wrong-key":
        diagnostics[0][1] = ("single", "other_constraint", None)
    elif evidence_case != "actual-flip":
        raise AssertionError(evidence_case)
    repair_result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues=(
            {} if candidate_code == "PASS" else {"0": candidate_code}
        ),
    )
    metadata = build_repair_outcome_metadata(repair_result)
    context = Namespace(
        innate_dependencies={"sample_action": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"username"}},
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )

    def fresh_actual_one(*_args, **_kwargs):
        return encoded, {}, {dependency: (1, 1)}, set(), []

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        fresh_actual_one,
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )
    monkeypatch.setattr(
        generation_dry_run,
        "SEQUENCE_VALIDATION_LAYERS",
        (
            generation_dry_run._validate_task_info,
            generation_dry_run._validate_semantic_replay,
        ),
    )
    validation_args = copy.copy(args)
    validation_args.domain = "no_marker_transaction"
    source_plan = _complete_validation_plan(
        "TASK_INFO_DRIFT: source deterministic issue"
    )
    expected_result = (
        "PASS"
        if candidate_code == "PASS"
        else "SEMANTIC_REPLAY_MISMATCH: step 0 action 'sample_action' "
        "responsible action 'sample_action': verification bits were 100"
    )
    precommit_decision = persistence_module.CompleteValidationDecision(
        accepted=True,
        artifact=_complete_validation_plan(expected_result),
    )

    def validator(view):
        candidate_snapshot = generation_pair_snapshot_from_committed_view(view)
        candidate_plan = generation_dry_run.build_generation_dry_run_plan(
            validation_args, candidate_snapshot
        )
        return evaluate_repaired_generation_pair(
            source_snapshot=snapshot,
            source_plan=source_plan,
            candidate_snapshot=candidate_snapshot,
            candidate_plan=candidate_plan,
            repair_result=repair_result,
            expected_repair_outcome=metadata,
        )

    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    with pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="committed validator rejected the pair",
    ):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=precommit_decision,
        )

    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_normal_layer_order_malformed_vector_rejection_restores_pair_index_and_metadata(
    monkeypatch,
    tmp_path: Path,
):
    from argparse import Namespace

    from env.gen_helpers import generation_dry_run
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import (
        evaluate_repaired_generation_pair,
        generation_pair_snapshot_from_committed_view,
    )

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        _repaired_tasks,
        _repaired_tasks_info,
        _metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    repaired_tasks, repaired_tasks_info = _sample_canonical_resume_tasks()
    task = repaired_tasks["0"]
    task_info = repaired_tasks_info["0"]
    example_database = copy.deepcopy(task[GEN_KEYS.INITIAL_DATABASE])
    task[GEN_KEYS.INITIAL_DATABASE]["accounts"] = []
    dependency = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"]
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 9 actual 8", dependency]]
    ]
    task_info[
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
    ] = REPLAY_EVIDENCE_SCHEMA_VERSION
    repair_result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={"0": "INITIAL_DATABASE_FORMAT_INVALID"},
    )
    metadata = build_repair_outcome_metadata(repair_result)
    selector = Namespace(
        action_list_dependencies={"sample_action": [dependency]},
        enforce_semantic_constraint_groups=False,
    )
    context = Namespace(
        original_dependencies={"sample_action": [dependency]},
        dependency_selector=selector,
        innate_dependencies={"sample_action": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"username"}},
        example_database=example_database,
        example_dependency_parameters=copy.deepcopy(
            task[GEN_KEYS.DEPENDENCY_PARAMETERS]
        ),
        action_parameter_types={"username": "string"},
        database_consistency_exception_rules=[],
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )
    validation_args = copy.copy(args)
    validation_args.domain = "malformed_vector_transaction_layer_order"
    source_plan = _complete_validation_plan(
        "TASK_INFO_DRIFT: source deterministic issue"
    )
    precommit_decision = persistence_module.CompleteValidationDecision(
        accepted=True,
        artifact=_complete_validation_plan(
            "INITIAL_DATABASE_FORMAT_INVALID: persisted database format is invalid"
        ),
    )

    def validator(view):
        candidate_snapshot = generation_pair_snapshot_from_committed_view(view)
        candidate_plan = generation_dry_run.build_generation_dry_run_plan(
            validation_args, candidate_snapshot
        )
        return evaluate_repaired_generation_pair(
            source_snapshot=snapshot,
            source_plan=source_plan,
            candidate_snapshot=candidate_snapshot,
            candidate_plan=candidate_plan,
            repair_result=repair_result,
            expected_repair_outcome=metadata,
        )

    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    with pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="committed validator rejected the pair",
    ):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=precommit_decision,
        )

    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def _manifest_temp_phase(run_dir: Path) -> tuple[Path, str]:
    candidates = list(run_dir.glob(".generation-pair-manifest-*.tmp"))
    assert len(candidates) == 1
    document = json.loads(candidates[0].read_text(encoding="utf-8"))
    return candidates[0], document["phase"]


def _assert_transaction_artifacts_cleaned(tmp_path: Path, run_dir: Path) -> None:
    assert not (
        run_dir / ".generation_pair_transaction.json"
    ).exists()
    assert not list(run_dir.glob(".generation-pair-*.tmp"))
    backup_root = tmp_path / ".generation_pair_backups"
    assert not backup_root.exists() or not list(backup_root.iterdir())


def test_complete_validator_runs_under_exactly_one_outer_lock_and_returns_artifact(
    monkeypatch, tmp_path
):
    from contextlib import contextmanager

    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        _selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    lock_depth = 0
    lock_calls = 0
    callback_depths = []
    original_lock = persistence_module.dir_lock

    @contextmanager
    def tracked_lock(*lock_args, **lock_kwargs):
        nonlocal lock_depth, lock_calls
        lock_calls += 1
        with original_lock(*lock_args, **lock_kwargs):
            lock_depth += 1
            try:
                yield
            finally:
                lock_depth -= 1

    artifacts = [_complete_validation_plan(), _complete_validation_plan()]

    def validator(view):
        callback_depths.append(lock_depth)
        assert view.scope_id == snapshot.pair.scope_id
        return persistence_module.CompleteValidationDecision(
            accepted=True,
            artifact=artifacts[len(callback_depths) - 1],
        )

    precommit = validator(candidate_view)
    monkeypatch.setattr(persistence_module, "dir_lock", tracked_lock)
    monkeypatch.setattr(
        persistence_module,
        "recover_generation_pair_transaction",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("public recovery path reentered")
        ),
    )

    accepted_artifact = persistence_module.persist_repaired_generation_pair_snapshot(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
        complete_validator=validator,
        precommit_decision=precommit,
    )

    assert accepted_artifact is artifacts[1]
    assert callback_depths == [0, 1]
    assert lock_calls == 1
    assert lock_depth == 0
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()


def test_complete_pair_persistence_result_exposes_actual_transaction_uuid(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        _run_dir,
        _selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    actual_transaction_id = "a" * 32
    monkeypatch.setattr(
        persistence_module.uuid,
        "uuid4",
        lambda: SimpleNamespace(hex=actual_transaction_id),
    )
    artifacts = [_complete_validation_plan(), _complete_validation_plan()]
    validator_calls = 0

    def validator(_view):
        nonlocal validator_calls
        artifact = artifacts[validator_calls]
        validator_calls += 1
        return persistence_module.CompleteValidationDecision(True, artifact)

    result = persistence_module.persist_repaired_generation_pair_snapshot_with_result(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
        complete_validator=validator,
        precommit_decision=validator(candidate_view),
    )

    assert result.artifact is artifacts[1]
    assert result.transaction_id == actual_transaction_id


@pytest.mark.parametrize(
    "rejection_kind",
    ["exception", "accepted_false", "malformed", "decision_disagreement"],
)
def test_complete_validator_rejection_restores_exact_old_pair_index_and_metadata(
    monkeypatch, tmp_path, rejection_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True,
        artifact=_complete_validation_plan(),
    )

    def validator(_view):
        if rejection_kind == "exception":
            raise RuntimeError("raw validator exception with /private/path")
        if rejection_kind == "accepted_false":
            return persistence_module.CompleteValidationDecision(
                accepted=False,
                artifact=_complete_validation_plan("TASK_INFO_DRIFT: retained"),
                reason="complete repair policy rejected the committed pair",
            )
        if rejection_kind == "malformed":
            malformed = persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            )
            object.__setattr__(malformed, "accepted", "yes")
            return malformed
        if rejection_kind == "decision_disagreement":
            return persistence_module.CompleteValidationDecision(
                accepted=True,
                artifact=_complete_validation_plan(
                    "SEMANTIC_REPLAY_MISMATCH: changed after publication"
                ),
            )
        raise AssertionError(rejection_kind)

    with pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="complete generation pair validation rejected",
    ) as exc_info:
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=precommit,
        )

    assert "/private/path" not in str(exc_info.value)
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()


@pytest.mark.parametrize(
    ("schema_version", "accepted"),
    [
        (None, False),
        (1, False),
        (REPLAY_EVIDENCE_SCHEMA_VERSION, True),
    ],
)
def test_scenario_maintenance_candidate_requires_current_replay_evidence_schema(
    monkeypatch, tmp_path, schema_version, accepted
):
    import env.generation as generation_module
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_directory_handles import (
        GenerationDirectoryHandles,
    )

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        _metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    if schema_version is None:
        repaired_tasks_info["0"].pop(
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION, None
        )
    else:
        repaired_tasks_info["0"][
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
        ] = schema_version
    result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={},
    )
    source_plan = _complete_validation_plan(
        "SEMANTIC_REPLAY_MISMATCH: source scenario issue"
    )
    candidate_plan = _complete_validation_plan()
    monkeypatch.setattr(
        generation_module,
        "build_generation_dry_run_plan",
        lambda *_args, **_kwargs: candidate_plan,
    )
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    with GenerationDirectoryHandles.open(
        args.data_dir, args.data_stage, args.data_header
    ) as directory_handles:
        if accepted:
            artifact = generation_module._commit_generation_maintenance_wave(
                args,
                snapshot,
                source_plan,
                result,
                authorized_sequence_ids=frozenset({"0"}),
                directory_handles=directory_handles,
            )
            assert artifact is candidate_plan
        else:
            with pytest.raises(
                persistence_module.CompletePairValidationRejected,
                match="complete generation pair validation rejected",
            ):
                generation_module._commit_generation_maintenance_wave(
                    args,
                    snapshot,
                    source_plan,
                    result,
                    authorized_sequence_ids=frozenset({"0"}),
                    directory_handles=directory_handles,
                )

    if not accepted:
        assert {path: path.read_bytes() for path in old_bytes} == old_bytes
        restored_tasks = json.loads(
            Path(selected_paths[0]).read_text(encoding="utf-8")
        )
        restored_info = json.loads(
            Path(selected_paths[1]).read_text(encoding="utf-8")
        )
        assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
        assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
        return

    persisted_tasks = json.loads(
        Path(selected_paths[0]).read_text(encoding="utf-8")
    )
    persisted_info = json.loads(
        Path(selected_paths[1]).read_text(encoding="utf-8")
    )
    assert persisted_tasks[GEN_KEYS.TASKS]["0"] == repaired_tasks["0"]
    assert persisted_info[GEN_KEYS.TASKS_INFO]["0"] == repaired_tasks_info["0"]
    assert GEN_KEYS.REPAIR_OUTCOME in persisted_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME in persisted_info[GEN_KEYS.INFO]
    assert index_path.read_bytes() == old_bytes[index_path]


@pytest.mark.parametrize(
    ("fault_phase", "expect_new"),
    [
        ("after_staging", False),
        ("after_first_pair_replace", False),
        ("before_index_publication", False),
        ("after_index_publication", False),
        ("before_complete_validator", False),
        ("after_complete_validator", False),
        ("before_durable_acceptance", False),
        ("after_durable_acceptance", True),
    ],
)
def test_complete_transaction_crash_recovery_selects_exact_old_or_new_by_acceptance(
    monkeypatch, tmp_path, fault_phase, expect_new
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True,
        artifact=_complete_validation_plan(),
    )

    def crash(phase: str):
        if phase == fault_phase:
            raise SystemExit(phase)

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match=fault_phase):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            ),
            precommit_decision=precommit,
        )

    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    assert manifest_path.exists()
    bytes_before_recovery = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True

    if expect_new:
        assert {path: path.read_bytes() for path in bytes_before_recovery} == bytes_before_recovery
        tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
        info_document = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
        assert tasks_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE][
            "marker"
        ] == "new"
        assert info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "new"
        assert tasks_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == metadata
        assert info_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == metadata
    else:
        assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not manifest_path.exists()


@pytest.mark.parametrize(
    ("fault_phase", "expect_migrated"),
    [
        pytest.param("after_complete_validator", False, id="rollback"),
        pytest.param("after_durable_acceptance", True, id="accepted-recovery"),
    ],
)
def test_post_state_replay_evidence_migration_crash_restores_complete_pair(
    monkeypatch,
    tmp_path: Path,
    fault_phase: str,
    expect_migrated: bool,
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    repaired_tasks_info["0"][
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
    ] = REPLAY_EVIDENCE_SCHEMA_VERSION
    repaired_tasks_info["0"][GEN_KEYS.VERIFICATION_RESULTS_LIST] = ["no issue"]
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    candidate_view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        repair_outcome=metadata,
    )

    def validator(view):
        task_info = view.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["0"]
        accepted = (
            task_info.get(GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION)
            == REPLAY_EVIDENCE_SCHEMA_VERSION
        )
        return persistence_module.CompleteValidationDecision(
            accepted=accepted,
            artifact=_complete_validation_plan(
                "PASS" if accepted else "TASK_INFO_DRIFT: obsolete replay evidence"
            ),
            reason=None if accepted else "obsolete replay evidence",
        )

    def crash(phase: str):
        if phase == fault_phase:
            raise SystemExit(phase)

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match=fault_phase):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=validator(candidate_view),
        )
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    if expect_migrated:
        tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
        info_document = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
        assert info_document[GEN_KEYS.TASKS_INFO]["0"][
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
        ] == REPLAY_EVIDENCE_SCHEMA_VERSION
        assert tasks_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == metadata
        assert info_document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == metadata
    else:
        assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not (
        run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()


@pytest.mark.parametrize(
    ("candidate_code", "transaction_case", "expect_migrated"),
    [
        pytest.param("PASS", "rejected", False, id="pass-rejected"),
        pytest.param(
            "PASS", "after_complete_validator", False, id="pass-crash-rollback"
        ),
        pytest.param(
            "PASS", "after_durable_acceptance", True, id="pass-crash-accepted"
        ),
        pytest.param(
            "SEMANTIC_REPLAY_MISMATCH", "rejected", False,
            id="later-mismatch-rejected",
        ),
        pytest.param(
            "SEMANTIC_REPLAY_MISMATCH",
            "after_complete_validator",
            False,
            id="later-mismatch-crash-rollback",
        ),
        pytest.param(
            "SEMANTIC_REPLAY_MISMATCH",
            "after_durable_acceptance",
            True,
            id="later-mismatch-crash-accepted",
        ),
    ],
)
def test_legacy_post_state_metadata_composes_real_controller_transaction(
    monkeypatch,
    tmp_path: Path,
    candidate_code: str,
    transaction_case: str,
    expect_migrated: bool,
):
    from argparse import Namespace

    from env import generation as generation_module
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_directory_handles import (
        GenerationDirectoryHandles,
    )
    from env.gen_helpers.generation_outputs import build_task_sequence_data
    from env.gen_helpers.generation_repair import repair_generation_run
    from env.gen_helpers.sequence_identity import build_sequence_identity
    from env.helpers import Dep

    actions = ["first_action", "second_action", "third_action"]
    complete_dependencies: dict[str, Dep] = {action: None for action in actions}
    action_parameters = {action: set() for action in actions}
    initial_database = {"stable": {"value": "preserved"}}
    dependency_parameters = {"mode": "test"}
    user_knowns = [{}, {}, {}]
    redaction_plan = [
        {"action_index": index, "action": action, "fields": []}
        for index, action in enumerate(actions)
    ]
    identity = build_sequence_identity(
        actions,
        complete_dependencies,
        [{}, {}, {}],
        [1, 1, 1],
    )
    task = build_task_sequence_data(
        actions=actions,
        seq_seed="migration-seed",
        list_user_known=user_knowns,
        action_task_results=[1, 1, 1],
        constr_action_results=[-1, -1, -1],
        action_dependencies_original_full=complete_dependencies,
        action_dependencies_full=complete_dependencies,
        initial_database=initial_database,
        dep_param=dependency_parameters,
        list_post_generation_info=[
            {
                "prompt_simulated_user": f"prompt {index}",
                "prompt_simulated_user_oneround": f"one round {index}",
            }
            for index in range(3)
        ],
    )
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue", "no issue", "no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: identity,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: redaction_plan,
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: 1,
    }
    legacy_metadata = {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "mixed",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["0"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {"0": "POST_STATE_INVALID"},
    }

    parser, args = _build_generation_args(tmp_path, num_sequences=1)
    args.domain = "migration_integration"
    args.num_tasks_in_single_sequence = 3
    encoded, hidden, exposed = get_generation_arg_groups()
    args_dict = {
        key: value for key, value in vars(args).items() if key not in set(hidden)
    }
    run_dir = tmp_path / "gen" / "header"
    selected_paths = persistence_module.persist_generation_state(
        data_dir=str(run_dir),
        write_output_bool=True,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded,
        hidden_arg_keys=hidden,
        exposed_arg_keys=exposed,
        args_dict=args_dict,
        generation_run_info={
            "status": "completed",
            GEN_KEYS.REPAIR_OUTCOME: copy.deepcopy(legacy_metadata),
        },
        task_counter=1,
        requested_task_sequences=1,
        seen_sequence_keys=set(),
        tasks={"0": task},
        tasks_info={"0": task_info},
        prev_tasks_path_str=None,
        prev_tasks_info_path_str=None,
        logger=logging.getLogger("test.obsolete_replay_composed_migration"),
    )
    assert selected_paths[0] is not None and selected_paths[1] is not None

    def validation_context():
        return Namespace(
            innate_dependencies=copy.deepcopy(complete_dependencies),
            original_dependencies={action: [None] for action in actions},
            constraint_links={},
            constraint_dependencies={},
            action_parameters=copy.deepcopy(action_parameters),
            action_parameter_types={},
            example_database=copy.deepcopy(initial_database),
            example_dependency_parameters=copy.deepcopy(dependency_parameters),
            database_consistency_exception_rules=[],
            dependency_selector=Namespace(
                action_list_dependencies={action: [None] for action in actions},
                enforce_semantic_constraint_groups=False,
            ),
            sensitive_randomization_mapping=[],
            replay_traces={},
            replay_diagnostics={},
        )

    def deterministic_semantic_replay(
        payload,
        *_args,
        sequence_step_index,
        **_kwargs,
    ):
        encoded_result = (
            4
            if candidate_code == "SEMANTIC_REPLAY_MISMATCH"
            and sequence_step_index == 1
            else 7
        )
        return (
            encoded_result,
            json.loads(payload.initial_database_str),
            {},
            set(),
            [],
        )

    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: validation_context()
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        deterministic_semantic_replay,
    )

    snapshot = generation_dry_run.load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    original_task = persistence_module.canonical_persisted_json_value(
        snapshot.tasks_run.document[GEN_KEYS.TASKS]["0"]
    )
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    assert snapshot.tasks_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == (
        legacy_metadata
    )
    assert snapshot.tasks_info_run.document[GEN_KEYS.INFO][
        GEN_KEYS.REPAIR_OUTCOME
    ] == legacy_metadata
    source_plan = generation_dry_run.build_generation_dry_run_plan(args, snapshot)
    assert source_plan.run_issues == []
    assert source_plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")

    def replay(sequence_id, replay_task, replay_info, expected_results):
        return generation_dry_run.replay_repaired_generation_sequence(
            args,
            sequence_id,
            replay_task,
            replay_info,
            validation_context(),
        )

    repaired = repair_generation_run(
        tasks=snapshot.tasks_run.document[GEN_KEYS.TASKS],
        tasks_info=snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO],
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={action: [None] for action in actions},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_innate_dependencies=complete_dependencies,
        action_parameters=action_parameters,
        replay_callback=replay,
    )
    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert persistence_module.canonical_persisted_json_value(
        repaired.tasks["0"]
    ) == original_task
    assert repaired.tasks["0"][GEN_KEYS.ACTION_DEPENDENCIES] == (
        snapshot.tasks_run.document[GEN_KEYS.TASKS]["0"][
            GEN_KEYS.ACTION_DEPENDENCIES
        ]
    )

    expected_evidence: list[Any] = ["no issue", "no issue", "no issue"]
    expected_post_repair_issues: dict[str, str] = {}
    if candidate_code == "SEMANTIC_REPLAY_MISMATCH":
        expected_evidence[2] = {
            GEN_KEYS.REPLAY_UNREACHED: {
                GEN_KEYS.TERMINAL_STEP_INDEX: 1,
                GEN_KEYS.TERMINAL_ISSUE_CODE: candidate_code,
            }
        }
        expected_post_repair_issues = {"0": candidate_code}
    expected_task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: expected_evidence,
        GEN_KEYS.SEQUENCE_IDENTITY: persistence_module.canonical_persisted_json_value(
            identity
        ),
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: redaction_plan,
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
    }
    assert persistence_module.canonical_persisted_json_value(
        repaired.tasks_info["0"]
    ) == expected_task_info
    assert repaired.post_repair_issues == expected_post_repair_issues
    metadata = build_repair_outcome_metadata(repaired)
    assert metadata != legacy_metadata
    candidate_view = persistence_module.build_repaired_generation_pair_view(
        snapshot,
        repaired.tasks,
        repaired.tasks_info,
        repair_outcome=metadata,
    )
    validation_observations: list[tuple[dict[str, str], bool]] = []
    real_evaluate = generation_module.evaluate_repaired_generation_pair

    def evaluate_with_optional_rejection(**kwargs):
        decision = real_evaluate(**kwargs)
        validation_observations.append(
            (decision.artifact.sequence_results.copy(), decision.accepted)
        )
        if transaction_case == "rejected" and len(validation_observations) == 2:
            return persistence_module.CompleteValidationDecision(
                accepted=False,
                artifact=decision.artifact,
                reason="injected committed rejection",
            )
        return decision

    monkeypatch.setattr(
        generation_module,
        "evaluate_repaired_generation_pair",
        evaluate_with_optional_rejection,
    )

    def crash(phase: str):
        if phase == transaction_case:
            raise SystemExit(phase)

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    expected_error = (
        persistence_module.CompletePairValidationRejected
        if transaction_case == "rejected"
        else SystemExit
    )
    expected_message = (
        "committed validator rejected the pair"
        if transaction_case == "rejected"
        else transaction_case
    )
    with GenerationDirectoryHandles.open(
        args.data_dir, args.data_stage, args.data_header
    ) as directory_handles:
        with pytest.raises(expected_error, match=expected_message):
            generation_module._commit_generation_maintenance_wave(
                args,
                snapshot,
                source_plan,
                repaired,
                authorized_sequence_ids=frozenset({"0"}),
                directory_handles=directory_handles,
            )
    assert len(validation_observations) == 2
    assert validation_observations[0][0]["0"].partition(":")[0] == candidate_code
    assert validation_observations[0][1] is True
    assert validation_observations[1] == validation_observations[0]
    bytes_at_failure = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is (
        transaction_case != "rejected"
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    reloaded = generation_dry_run.load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )

    if not expect_migrated:
        assert {path: path.read_bytes() for path in old_bytes} == old_bytes
        assert reloaded.tasks_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ] == legacy_metadata
        assert reloaded.tasks_info_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ] == legacy_metadata
        restored_plan = generation_dry_run.build_generation_dry_run_plan(args, reloaded)
        assert restored_plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")
    else:
        assert {
            path: path.read_bytes() for path in bytes_at_failure
        } == bytes_at_failure
        assert reloaded.tasks_run.document == candidate_view.tasks_run.document
        assert reloaded.tasks_info_run.document == candidate_view.tasks_info_run.document
        assert reloaded.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["0"] == (
            expected_task_info
        )
        tasks_metadata = reloaded.tasks_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ]
        info_metadata = reloaded.tasks_info_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ]
        assert tasks_metadata == info_metadata == metadata
        reloaded_plan = generation_dry_run.build_generation_dry_run_plan(args, reloaded)
        reloaded_decision = generation_dry_run.evaluate_repaired_generation_pair(
            source_snapshot=snapshot,
            source_plan=source_plan,
            candidate_snapshot=reloaded,
            candidate_plan=reloaded_plan,
            repair_result=repaired,
            expected_repair_outcome=metadata,
        )
        assert reloaded_decision.accepted is True
        assert reloaded_plan.sequence_results["0"].partition(":")[0] == candidate_code
        accepted_bytes = {
            Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
            Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
            index_path: index_path.read_bytes(),
        }
        generation_module.run_generation_maintenance_pass_sync(
            args, parser, get_generation_arg_groups()
        )
        assert {path: path.read_bytes() for path in accepted_bytes} == accepted_bytes
        assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    assert not (
        run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()
    assert not list(run_dir.glob(".generation-pair-*.tmp"))
    backup_root = tmp_path / ".generation_pair_backups"
    assert not backup_root.exists() or not list(backup_root.iterdir())


def test_crash_during_accepted_manifest_temp_write_recovers_exact_old_state(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    callback_completed = False

    def validator(_view):
        nonlocal callback_completed
        callback_completed = True
        return persistence_module.CompleteValidationDecision(
            accepted=True, artifact=_complete_validation_plan()
        )

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and callback_completed:
            raise SystemExit("accepted manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="accepted manifest temp"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=validator,
            precommit_decision=precommit,
        )

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes


def test_initial_manifest_temp_crash_cleans_orphan_without_publishing_any_state(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        build_generation_run_identity_key,
    )

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    identity = build_generation_run_identity_key(args)
    tasks_filename, tasks_info_filename = (
        persistence_module.build_generation_run_pair_filenames(identity)
    )
    observed_temp: Path | None = None

    def crash(phase: str):
        nonlocal observed_temp
        if phase != "after_manifest_temp_write":
            return
        temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase != "staged":
            return
        observed_temp = temp
        assert not (
            run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
        ).exists()
        raise SystemExit("initial staged manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="initial staged manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new")

    assert observed_temp is not None
    assert not observed_temp.exists()
    assert not (run_dir / tasks_filename).exists()
    assert not (run_dir / tasks_info_filename).exists()
    assert not (run_dir / GENERATION_RUN_INDEX_FILENAME).exists()
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_initial_manifest_temp_hard_crash_is_recovered_and_cleaned_idempotently(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    def crash(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase == "staged":
            raise SystemExit("hard crash after initial manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    # Preserve the exact on-disk cut point a hard process death leaves behind:
    # the fsynced staged manifest temp exists, but the in-process exception
    # cleanup never executes and no live manifest has been published.
    monkeypatch.setattr(
        persistence_module,
        "_cleanup_pre_manifest_artifacts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(SystemExit, match="hard crash after initial manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    assert not manifest_path.exists()
    assert _manifest_temp_phase(run_dir)[1] == "staged"
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_first_registration_initial_manifest_temp_hard_crash_restores_nonexistence(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import (
        GENERATION_RUN_INDEX_FILENAME,
        build_generation_run_identity_key,
    )

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    identity = build_generation_run_identity_key(args)
    tasks_filename, tasks_info_filename = (
        persistence_module.build_generation_run_pair_filenames(identity)
    )

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "staged":
            raise SystemExit("first registration initial manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    monkeypatch.setattr(
        persistence_module,
        "_cleanup_pre_manifest_artifacts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(SystemExit, match="first registration initial manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new")

    assert not (
        run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()
    assert _manifest_temp_phase(run_dir)[1] == "staged"
    assert not (run_dir / tasks_filename).exists()
    assert not (run_dir / tasks_info_filename).exists()
    assert not (run_dir / GENERATION_RUN_INDEX_FILENAME).exists()

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert not (run_dir / tasks_filename).exists()
    assert not (run_dir / tasks_info_filename).exists()
    assert not (run_dir / GENERATION_RUN_INDEX_FILENAME).exists()
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_complete_initial_manifest_temp_hard_crash_restores_old_pair_index_and_metadata(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    run_dir = tmp_path / "gen" / "header"
    parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    first_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    first_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    first_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "first"
    first_info["0"]["marker"] = "first"
    first_metadata = _repair_outcome()
    _persist_repaired_with_complete_acceptance(
        snapshot,
        first_tasks,
        first_info,
        repair_outcome=first_metadata,
    )

    snapshot = load_generation_run_pair_snapshot(
        args, parser, get_generation_arg_groups()
    )
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    second_tasks = copy.deepcopy(snapshot.tasks_run.document[GEN_KEYS.TASKS])
    second_info = copy.deepcopy(
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
    )
    second_tasks["0"][GEN_KEYS.INITIAL_DATABASE]["marker"] = "second"
    second_info["0"]["marker"] = "second"

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "staged":
            raise SystemExit("complete initial manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    monkeypatch.setattr(
        persistence_module,
        "_cleanup_pre_manifest_artifacts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(SystemExit, match="complete initial manifest temp"):
        _persist_repaired_with_complete_acceptance(
            snapshot,
            second_tasks,
            second_info,
            repair_outcome=_repair_outcome(
                issue_code="SEMANTIC_REPLAY_MISMATCH"
            ),
        )

    assert not (
        run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()
    assert _manifest_temp_phase(run_dir)[1] == "staged"
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert restored_tasks[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == first_metadata
    assert restored_info[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] == first_metadata
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


@pytest.mark.parametrize(
    "foreign_name",
    [
        f".generation-pair-manifest-{'f' * 32}.tmp",
        ".generation-pair-manifest-invalid.tmp",
    ],
)
def test_live_manifest_with_foreign_orphan_temp_fails_before_recovery_mutation(
    monkeypatch, tmp_path, foreign_name
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")

    def crash(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase == "tasks_replaced":
            raise SystemExit("tasks-replaced manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="tasks-replaced manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    own_temp, _phase = _manifest_temp_phase(run_dir)
    foreign_temp = run_dir / foreign_name
    foreign_temp.write_bytes(own_temp.read_bytes())
    before = _directory_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    with pytest.raises(ValueError, match="ambiguous orphan manifest temps"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    after = _directory_snapshot(tmp_path)
    assert after == before


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "malformed",
        "transaction_id",
        "identity",
        "destinations",
        "unexpected_phase",
        "symlink",
    ],
)
def test_live_manifest_expected_temp_disagreement_fails_before_recovery_mutation(
    monkeypatch, tmp_path, tamper_kind
):
    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "tasks_replaced":
            raise SystemExit("tasks-replaced manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="tasks-replaced manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    temp, _phase = _manifest_temp_phase(run_dir)
    if tamper_kind == "malformed":
        temp.write_bytes(b"truncated expected manifest temp")
    elif tamper_kind == "symlink":
        outside = tmp_path / "outside-live-expected-temp"
        outside.write_bytes(temp.read_bytes())
        temp.unlink()
        temp.symlink_to(outside)
    else:
        document = json.loads(temp.read_text(encoding="utf-8"))
        if tamper_kind == "transaction_id":
            document["transaction_id"] = "f" * 32
            document["backup_dir"] = str(
                tmp_path / ".generation_pair_backups" / ("f" * 32)
            )
        elif tamper_kind == "identity":
            changed_args = copy.deepcopy(document["identity"])
            changed_args["seed"] += 1
            changed_identity = build_generation_run_identity_key(changed_args)
            document["identity"] = changed_identity.payload
            document["identity_digest"] = changed_identity.digest
        elif tamper_kind == "destinations":
            document["tasks"] = "foreign_tasks.json"
            document["records"][0]["destination"] = "foreign_tasks.json"
        else:
            document["phase"] = "index_published"
        temp.write_text(json.dumps(document, indent=2), encoding="utf-8")

    before = _directory_snapshot(tmp_path)
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )

    with pytest.raises(ValueError, match="manifest|transaction"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    after = _directory_snapshot(tmp_path)
    assert after == before


@pytest.mark.parametrize("source_kind", ["orphan", "live"])
@pytest.mark.parametrize("swap_kind", ["file", "symlink"])
def test_manifest_temp_pinned_read_rejects_path_swap_before_recovery_mutation(
    monkeypatch, tmp_path, source_kind, swap_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    target_phase = "staged" if source_kind == "orphan" else "tasks_replaced"

    def initial_crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == target_phase:
            raise SystemExit(f"{source_kind} manifest temp")

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", initial_crash
    )
    if source_kind == "orphan":
        monkeypatch.setattr(
            persistence_module,
            "_cleanup_pre_manifest_artifacts",
            lambda *_args, **_kwargs: None,
        )
    with pytest.raises(SystemExit, match=f"{source_kind} manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    temp, _phase = _manifest_temp_phase(run_dir)
    attacked_snapshot = None

    def swap_after_open(phase: str):
        nonlocal attacked_snapshot
        if phase != "after_manifest_temp_evidence_open":
            return
        original_bytes = temp.read_bytes()
        displaced = run_dir / f"{temp.name}.displaced"
        temp.rename(displaced)
        if swap_kind == "symlink":
            outside = tmp_path / f"outside-{source_kind}-manifest-temp"
            outside.write_bytes(original_bytes)
            temp.symlink_to(outside)
        else:
            temp.write_bytes(original_bytes)
        attacked_snapshot = _directory_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", swap_after_open
    )
    with pytest.raises(ValueError, match="ownership|manifest|transaction"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert attacked_snapshot is not None
    assert _directory_snapshot(tmp_path) == attacked_snapshot


def _interrupt_with_live_and_expected_manifest_temp(monkeypatch, tmp_path: Path):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "tasks_replaced":
            raise SystemExit("tasks-replaced manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="tasks-replaced manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)
    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    temp_path, _phase = _manifest_temp_phase(run_dir)
    return persistence_module, run_dir, manifest_path, temp_path


@pytest.mark.parametrize("evidence_kind", ["live", "temp"])
def test_recovery_reauthenticates_pinned_manifest_bytes_after_preflight(
    monkeypatch, tmp_path, evidence_kind
):
    persistence_module, run_dir, manifest_path, temp_path = (
        _interrupt_with_live_and_expected_manifest_temp(monkeypatch, tmp_path)
    )
    target = manifest_path if evidence_kind == "live" else temp_path
    original_bytes = target.read_bytes()
    assert b'  "' in original_bytes
    rewritten_bytes = original_bytes.replace(b'  "', b'\t "', 1)
    assert len(rewritten_bytes) == len(original_bytes)
    original_stat = target.stat()
    attacked_snapshot = None

    def rewrite_after_preflight_open(phase: str):
        nonlocal attacked_snapshot
        if phase != "after_backup_root_preflight_open":
            return
        target.write_bytes(rewritten_bytes)
        os.utime(
            target,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        attacked_snapshot = _recovery_evidence_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        rewrite_after_preflight_open,
    )

    with pytest.raises(ValueError, match="manifest|transaction|evidence"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert attacked_snapshot is not None
    assert _recovery_evidence_snapshot(tmp_path) == attacked_snapshot


@pytest.mark.parametrize(
    "mutation_kind",
    ["add_canonical", "add_malformed", "add_symlink", "remove", "swap"],
)
def test_recovery_reauthenticates_reserved_temp_namespace_after_preflight(
    monkeypatch, tmp_path, mutation_kind
):
    persistence_module, run_dir, _manifest_path, temp_path = (
        _interrupt_with_live_and_expected_manifest_temp(monkeypatch, tmp_path)
    )
    original_bytes = temp_path.read_bytes()
    attacked_snapshot = None

    def mutate_namespace_after_preflight_open(phase: str):
        nonlocal attacked_snapshot
        if phase != "after_backup_root_preflight_open":
            return
        if mutation_kind == "add_canonical":
            late_entry = run_dir / f".generation-pair-manifest-{'f' * 32}.tmp"
            late_entry.write_bytes(b"late reserved evidence")
        elif mutation_kind == "add_malformed":
            late_entry = run_dir / ".generation-pair-manifest-late-invalid.tmp"
            late_entry.write_bytes(b"late malformed reserved evidence")
        elif mutation_kind == "add_symlink":
            outside = tmp_path / "late-reserved-symlink-target"
            outside.write_bytes(b"outside evidence")
            late_entry = run_dir / f".generation-pair-manifest-{'e' * 32}.tmp"
            late_entry.symlink_to(outside)
        elif mutation_kind == "remove":
            temp_path.unlink()
        else:
            displaced = temp_path.with_name(f"{temp_path.name}.late-displaced")
            temp_path.rename(displaced)
            temp_path.write_bytes(original_bytes)
        attacked_snapshot = _recovery_evidence_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        mutate_namespace_after_preflight_open,
    )

    with pytest.raises(ValueError, match="manifest|transaction|evidence|ownership"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert attacked_snapshot is not None
    assert _recovery_evidence_snapshot(tmp_path) == attacked_snapshot


def test_recovery_reauthenticates_absent_live_marker_after_orphan_preflight(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")

    def initial_crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "staged":
            raise SystemExit("orphan staged manifest temp")

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", initial_crash
    )
    monkeypatch.setattr(
        persistence_module,
        "_cleanup_pre_manifest_artifacts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(SystemExit, match="orphan staged manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)
    temp_path, _phase = _manifest_temp_phase(run_dir)
    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    attacked_snapshot = None

    def publish_live_marker_after_preflight_open(phase: str):
        nonlocal attacked_snapshot
        if phase != "after_backup_root_preflight_open":
            return
        manifest_path.write_bytes(temp_path.read_bytes())
        attacked_snapshot = _recovery_evidence_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        publish_live_marker_after_preflight_open,
    )

    with pytest.raises(ValueError, match="manifest|transaction|evidence"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert attacked_snapshot is not None
    assert _recovery_evidence_snapshot(tmp_path) == attacked_snapshot


@pytest.mark.parametrize(
    "reserved_name",
    [
        ".generation-pair-manifest-invalid.tmp",
        ".generation-pair-manifest-.tmp",
        f".generation-pair-manifest-{'A' * 32}.tmp",
    ],
)
def test_malformed_reserved_manifest_temp_fails_closed_without_recovery_mutation(
    tmp_path, reserved_name
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    _persist_indexed_marker(tmp_path, args, "old")
    (run_dir / reserved_name).write_bytes(b"operator transaction evidence")
    before = _directory_snapshot(tmp_path)

    with pytest.raises(ValueError, match="manifest temp"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    after = _directory_snapshot(tmp_path)
    assert after == before


@pytest.mark.parametrize(
    "tamper_kind",
    ["malformed_document", "symlink", "multiple", "embedded_id_mismatch"],
)
def test_orphan_manifest_temp_tampering_fails_closed_before_recovery_mutation(
    monkeypatch, tmp_path, tamper_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")

    def crash(phase: str):
        if phase == "after_manifest_temp_write" and _manifest_temp_phase(run_dir)[
            1
        ] == "staged":
            raise SystemExit("orphan manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    monkeypatch.setattr(
        persistence_module,
        "_cleanup_pre_manifest_artifacts",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(SystemExit, match="orphan manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    temp, _phase = _manifest_temp_phase(run_dir)
    if tamper_kind == "malformed_document":
        temp.write_bytes(b"not-json transaction evidence")
    elif tamper_kind == "symlink":
        outside = tmp_path / "outside-orphan-temp"
        outside.write_bytes(temp.read_bytes())
        temp.unlink()
        temp.symlink_to(outside)
    elif tamper_kind == "multiple":
        (run_dir / ".generation-pair-manifest-invalid.tmp").write_bytes(
            b"second transaction evidence"
        )
    else:
        mismatched = run_dir / f".generation-pair-manifest-{'f' * 32}.tmp"
        temp.rename(mismatched)

    before = _directory_snapshot(tmp_path)
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )

    with pytest.raises(ValueError, match="manifest|transaction"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    after = _directory_snapshot(tmp_path)
    assert after == before


def test_orphan_accepted_temp_after_recovery_cleanup_crash_restores_old_idempotently(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )

    def crash_on_accepted_temp(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase == "accepted":
            raise SystemExit("accepted manifest temp")

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        crash_on_accepted_temp,
    )
    with pytest.raises(SystemExit, match="accepted manifest temp"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            ),
            precommit_decision=precommit,
        )

    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit("cleanup crash"))
        if phase == "after_manifest_cleanup"
        else None,
    )
    with pytest.raises(SystemExit, match="cleanup crash"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert not (
        run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    ).exists()
    assert _manifest_temp_phase(run_dir)[1] == "accepted"
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


@pytest.mark.parametrize(
    ("target_phase", "live_phase"),
    [
        ("tasks_replaced", "staged"),
        ("pair_replaced", "tasks_replaced"),
        ("index_published", "pair_replaced"),
        ("hashes_verified", "index_published"),
        ("accepted", "hashes_verified"),
    ],
)
def test_structural_manifest_temp_crash_restores_exact_old_state_for_every_publication(
    monkeypatch, tmp_path, target_phase, live_phase
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }

    def crash(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase != target_phase:
            return
        manifest = json.loads(
            (
                run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
            ).read_text(encoding="utf-8")
        )
        assert manifest["phase"] == live_phase
        raise SystemExit(f"{target_phase} manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match=f"{target_phase} manifest temp"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    assert _manifest_temp_phase(run_dir)[1] == target_phase
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


@pytest.mark.parametrize(
    ("target_phase", "live_phase"),
    [
        ("tasks_replaced", "staged"),
        ("pair_replaced", "tasks_replaced"),
        ("index_published", "pair_replaced"),
        ("hashes_verified", "index_published"),
        ("accepted", "hashes_verified"),
    ],
)
def test_complete_manifest_temp_crash_restores_exact_old_pair_index_and_metadata(
    monkeypatch, tmp_path, target_phase, live_phase
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )

    def crash(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase != target_phase:
            return
        manifest = json.loads(
            (
                run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
            ).read_text(encoding="utf-8")
        )
        assert manifest["phase"] == live_phase
        raise SystemExit(f"{target_phase} complete manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match=f"{target_phase} complete manifest temp"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            ),
            precommit_decision=precommit,
        )

    assert _manifest_temp_phase(run_dir)[1] == target_phase
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    restored_tasks = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    restored_info = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_tasks[GEN_KEYS.INFO]
    assert GEN_KEYS.REPAIR_OUTCOME not in restored_info[GEN_KEYS.INFO]
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_rollback_manifest_temp_crash_restores_exact_old_state_idempotently(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )

    def crash(phase: str):
        if phase != "after_manifest_temp_write":
            return
        _temp, temp_phase = _manifest_temp_phase(run_dir)
        if temp_phase != "rollback_started":
            return
        manifest = json.loads(
            (
                run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
            ).read_text(encoding="utf-8")
        )
        assert manifest["phase"] == "hashes_verified"
        raise SystemExit("rollback manifest temp")

    monkeypatch.setattr(persistence_module, "_inject_pair_transaction_fault", crash)
    with pytest.raises(SystemExit, match="rollback manifest temp"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=False,
                artifact=_complete_validation_plan("TASK_INFO_DRIFT: retained"),
                reason="complete repair policy rejected the committed pair",
            ),
            precommit_decision=precommit,
        )

    assert _manifest_temp_phase(run_dir)[1] == "rollback_started"
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    _assert_transaction_artifacts_cleaned(tmp_path, run_dir)


def test_version_one_pending_manifest_restores_old_conservatively_and_idempotently(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "before_durable_acceptance"
        else None,
    )
    with pytest.raises(SystemExit, match="before_durable_acceptance"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            ),
            precommit_decision=precommit,
        )

    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = 1
    manifest["phase"] = "verified"
    manifest.pop("acceptance_policy")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes


_AUXILIARY_CLEANUP_FAILURE_KINDS = (
    "stage",
    "temp",
    "backup_file",
    "backup_dir",
    "backup_parent_fsync",
)


def _inject_auxiliary_cleanup_failure(
    monkeypatch,
    persistence_module,
    failure_kind: str,
):
    state = {"manifest_removed": False, "failed": False}
    backup_root_identity = None
    original_unlink_and_fsync = persistence_module.unlink_and_fsync
    original_os_unlink = persistence_module.os.unlink
    original_os_rmdir = persistence_module.os.rmdir
    original_os_fsync = persistence_module.os.fsync
    original_os_open = persistence_module.os.open
    original_fsync_directory = persistence_module.fsync_directory

    def fail_once(message: str):
        if not state["failed"]:
            state["failed"] = True
            raise OSError(message)

    def tracked_unlink_and_fsync(path):
        candidate = Path(path)
        if candidate.name == persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME:
            result = original_unlink_and_fsync(candidate)
            state["manifest_removed"] = True
            return result
        if state["manifest_removed"] and failure_kind == "stage" and (
            candidate.name.startswith(".generation-pair-")
            and "manifest" not in candidate.name
            and "restore" not in candidate.name
        ):
            fail_once("stage cleanup failed")
        if state["manifest_removed"] and failure_kind == "temp" and (
            candidate.name.startswith(".generation-pair-restore-")
        ):
            fail_once("temp cleanup failed")
        return original_unlink_and_fsync(candidate)

    def tracked_os_unlink(path, *args, **kwargs):
        if (
            state["manifest_removed"]
            and failure_kind == "backup_file"
            and str(path).endswith(".backup")
        ):
            fail_once("backup file cleanup failed")
        return original_os_unlink(path, *args, **kwargs)

    def tracked_os_rmdir(path, *args, **kwargs):
        if (
            state["manifest_removed"]
            and failure_kind == "backup_dir"
            and kwargs.get("dir_fd") is not None
        ):
            fail_once("backup directory cleanup failed")
        return original_os_rmdir(path, *args, **kwargs)

    def tracked_os_open(path, *args, **kwargs):
        nonlocal backup_root_identity
        descriptor = original_os_open(path, *args, **kwargs)
        if str(path) == ".generation_pair_backups":
            descriptor_stat = persistence_module.os.fstat(descriptor)
            backup_root_identity = (descriptor_stat.st_dev, descriptor_stat.st_ino)
        return descriptor

    def tracked_os_fsync(descriptor):
        descriptor_identity = None
        try:
            descriptor_stat = persistence_module.os.fstat(descriptor)
            descriptor_identity = (descriptor_stat.st_dev, descriptor_stat.st_ino)
        except OSError:
            pass
        if (
            state["manifest_removed"]
            and failure_kind == "backup_parent_fsync"
            and descriptor_identity == backup_root_identity
        ):
            fail_once("backup parent fsync failed")
        return original_os_fsync(descriptor)

    def tracked_fsync_directory(path):
        nonlocal backup_root_identity
        candidate = Path(path)
        if candidate.name == ".generation_pair_backups":
            candidate_stat = candidate.stat()
            backup_root_identity = (candidate_stat.st_dev, candidate_stat.st_ino)
        if (
            state["manifest_removed"]
            and failure_kind == "backup_parent_fsync"
            and candidate.name == ".generation_pair_backups"
        ):
            fail_once("backup parent fsync failed")
        return original_fsync_directory(candidate)

    monkeypatch.setattr(
        persistence_module, "unlink_and_fsync", tracked_unlink_and_fsync
    )
    monkeypatch.setattr(persistence_module.os, "unlink", tracked_os_unlink)
    monkeypatch.setattr(persistence_module.os, "rmdir", tracked_os_rmdir)
    monkeypatch.setattr(persistence_module.os, "fsync", tracked_os_fsync)
    monkeypatch.setattr(persistence_module.os, "open", tracked_os_open)
    monkeypatch.setattr(
        persistence_module, "fsync_directory", tracked_fsync_directory
    )
    return state


class _RaisingCleanupWarningHandler(logging.Handler):
    def __init__(self, failure: BaseException):
        super().__init__(level=logging.WARNING)
        self.failure = failure
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        raise self.failure


def _add_raising_cleanup_warning_handler(persistence_module, failure: BaseException):
    logger = logging.getLogger(persistence_module.__name__)
    handler = _RaisingCleanupWarningHandler(failure)
    logger.addHandler(handler)
    return logger, handler


class _RaisingCleanupWarningFilter(logging.Filter):
    def __init__(self, failure: BaseException):
        super().__init__()
        self.failure = failure
        self.records: list[logging.LogRecord] = []

    def filter(self, record: logging.LogRecord) -> bool:
        self.records.append(record)
        raise self.failure


class _RaisingCleanupWarningFormatter(logging.Formatter):
    def __init__(self, failure: BaseException):
        super().__init__()
        self.failure = failure
        self.records: list[logging.LogRecord] = []

    def format(self, record: logging.LogRecord) -> str:
        self.records.append(record)
        raise self.failure


class _FormattingCleanupWarningHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.format(record)


def _add_raising_cleanup_warning_component(
    persistence_module, component_kind: str, failure: BaseException
):
    logger = logging.getLogger(persistence_module.__name__)
    if component_kind == "handler":
        handler = _RaisingCleanupWarningHandler(failure)
        component = handler
    else:
        handler = _FormattingCleanupWarningHandler()
        if component_kind == "filter":
            component = _RaisingCleanupWarningFilter(failure)
            handler.addFilter(component)
        elif component_kind == "formatter":
            component = _RaisingCleanupWarningFormatter(failure)
            handler.setFormatter(component)
        else:
            raise AssertionError(component_kind)
    logger.addHandler(handler)
    return logger, handler, component


def _inject_owned_descriptor_close_failure(
    monkeypatch,
    persistence_module,
    *,
    owner_kind: str,
    fail_position: int,
    failure: BaseException,
    additional_failures: dict[int, BaseException] | None = None,
):
    if owner_kind == "live":
        owner_type = persistence_module._LiveBackupDirectories
        descriptor_fields = (
            "backup_transaction_fd",
            "backup_root_fd",
            "backup_parent_fd",
        )
    elif owner_kind == "recovery":
        owner_type = persistence_module._RecoveryArtifactPreflight
        descriptor_fields = ("backup_transaction_fd", "backup_root_fd")
    else:
        raise AssertionError(owner_kind)
    original_owner_close = owner_type.close
    original_os_close = persistence_module.os.close
    failures = {fail_position: failure, **(additional_failures or {})}
    state = {
        "armed": False,
        "expected": [],
        "attempts": [],
        "owner": None,
        "descriptor_fields": descriptor_fields,
    }

    def tracked_owner_close(owner):
        if state["owner"] is None:
            state["owner"] = owner
            state["expected"] = [
                getattr(owner, field) for field in descriptor_fields
            ]
        state["armed"] = True
        try:
            return original_owner_close(owner)
        finally:
            state["armed"] = False

    def tracked_os_close(descriptor):
        if state["armed"] and descriptor in state["expected"]:
            state["attempts"].append(descriptor)
            original_os_close(descriptor)
            close_failure = failures.get(len(state["attempts"]) - 1)
            if close_failure is not None:
                raise close_failure
            return None
        return original_os_close(descriptor)

    monkeypatch.setattr(owner_type, "close", tracked_owner_close)
    monkeypatch.setattr(persistence_module.os, "close", tracked_os_close)
    return state


def _inject_local_directory_close_failure(
    monkeypatch,
    persistence_module,
    *,
    fail_position: int,
    failure: BaseException,
):
    original_os_open = persistence_module.os.open
    original_os_close = persistence_module.os.close
    state = {"expected": [], "attempts": []}

    def tracked_os_open(path, flags, *args, **kwargs):
        descriptor = original_os_open(path, flags, *args, **kwargs)
        if flags & persistence_module.os.O_DIRECTORY:
            state["expected"].append(descriptor)
        return descriptor

    def tracked_os_close(descriptor):
        if descriptor in state["expected"]:
            state["attempts"].append(descriptor)
            original_os_close(descriptor)
            if len(state["attempts"]) - 1 == fail_position:
                raise failure
            return None
        return original_os_close(descriptor)

    monkeypatch.setattr(persistence_module.os, "open", tracked_os_open)
    monkeypatch.setattr(persistence_module.os, "close", tracked_os_close)
    return state


@pytest.mark.parametrize("close_position", [0, 1, 2])
@pytest.mark.parametrize("transaction_kind", ["structural", "complete"])
def test_live_close_oserror_preserves_accepted_outcome_and_closes_all_descriptors(
    monkeypatch, tmp_path, transaction_kind, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    if transaction_kind == "structural":
        previous = _persist_indexed_marker(tmp_path, args, "old")

        def persist_structural_accepted():
            return _persist_indexed_marker(
                tmp_path, args, "new", previous=previous
            )

        persist_accepted = persist_structural_accepted
        run_dir = tmp_path / "gen" / "header"
    else:
        (
            run_dir,
            _selected_paths,
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            metadata,
            _candidate_view,
        ) = _complete_repair_candidate(tmp_path, args, parser)

        def persist_complete_accepted():
            return _persist_repaired_with_complete_acceptance(
                snapshot,
                repaired_tasks,
                repaired_tasks_info,
                repair_outcome=metadata,
            )

        persist_accepted = persist_complete_accepted

    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=close_position,
        failure=OSError("injected live descriptor close failure"),
    )

    result = persist_accepted()

    assert result is not None
    assert state["attempts"] == state["expected"]
    assert len(state["attempts"]) == 3
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("close_position", [0, 1, 2])
def test_live_close_oserror_preserves_typed_rejection_and_closes_all_descriptors(
    monkeypatch, tmp_path, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=close_position,
        failure=OSError("injected live descriptor close failure"),
    )
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )

    with pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="committed validator rejected the pair",
    ):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=False,
                artifact=_complete_validation_plan(),
                reason="policy rejection",
            ),
            precommit_decision=precommit,
        )

    assert state["attempts"] == state["expected"]
    assert len(state["attempts"]) == 3
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("close_position", [0, 1])
def test_recovery_close_oserror_preserves_true_and_closes_all_descriptors(
    monkeypatch, tmp_path, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    expected_bytes = {
        run_dir / record["destination"]: (run_dir / record["destination"]).read_bytes()
        for record in manifest["records"]
    }
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="recovery",
        fail_position=close_position,
        failure=OSError("injected recovery descriptor close failure"),
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True

    assert state["attempts"] == state["expected"]
    assert len(state["attempts"]) == 2
    assert {path: path.read_bytes() for path in expected_bytes} == expected_bytes
    assert not manifest_path.exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("close_position", [0, 1, 2])
def test_live_close_oserror_preserves_primary_error_and_closes_all_descriptors(
    monkeypatch, tmp_path, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, args = _build_generation_args(tmp_path)
    previous = _persist_indexed_marker(tmp_path, args, "old")
    run_dir = tmp_path / "gen" / "header"
    before = _recovery_evidence_snapshot(tmp_path)
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=close_position,
        failure=OSError("injected live descriptor close failure"),
    )
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(RuntimeError("primary transaction failure"))
        if phase == "after_backup_dir_create"
        else None,
    )

    with pytest.raises(RuntimeError, match="primary transaction failure"):
        _persist_indexed_marker(tmp_path, args, "new", previous=previous)

    assert state["attempts"] == state["expected"]
    assert len(state["attempts"]) == 3
    assert _recovery_evidence_snapshot(tmp_path) == before
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("close_position", [0, 1])
def test_recovery_preflight_close_oserror_preserves_primary_error_and_evidence(
    monkeypatch, tmp_path, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    Path(manifest["records"][0]["backup"]).write_bytes(b"corrupt backup")
    before = _recovery_evidence_snapshot(tmp_path)
    state = _inject_local_directory_close_failure(
        monkeypatch,
        persistence_module,
        fail_position=close_position,
        failure=OSError("injected recovery descriptor close failure"),
    )

    with pytest.raises(ValueError, match="backup hash disagreement"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert state["attempts"] == list(reversed(state["expected"]))
    assert len(state["attempts"]) == 3
    assert _recovery_evidence_snapshot(tmp_path) == before
    assert manifest_path.exists()


@pytest.mark.parametrize("close_position", [0, 1])
def test_live_open_close_oserror_preserves_root_ownership_error(
    monkeypatch, tmp_path, close_position
):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, args = _build_generation_args(tmp_path)
    previous = _persist_indexed_marker(tmp_path, args, "old")
    backup_root = tmp_path / ".generation_pair_backups"
    moved_root = tmp_path / "moved-close-failure-backup-root"
    external_root = tmp_path / "external-close-failure-backup-root"
    external_root.mkdir()
    state = _inject_local_directory_close_failure(
        monkeypatch,
        persistence_module,
        fail_position=close_position,
        failure=OSError("injected live descriptor close failure"),
    )

    def swap_root(phase: str):
        if phase == "after_live_backup_root_open":
            backup_root.rename(moved_root)
            backup_root.symlink_to(external_root, target_is_directory=True)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", swap_root
    )

    with pytest.raises(ValueError, match="backup root ownership changed"):
        _persist_indexed_marker(tmp_path, args, "new", previous=previous)

    assert state["attempts"] == list(reversed(state["expected"]))
    assert len(state["attempts"]) == 2
    assert list(external_root.iterdir()) == []


@pytest.mark.parametrize("owner_kind", ["live", "recovery"])
def test_owned_descriptor_close_is_idempotent(monkeypatch, owner_kind):
    from env.gen_helpers import generation_persistence as persistence_module

    descriptor_count = 3 if owner_kind == "live" else 2
    descriptors = [
        persistence_module.os.open("/dev/null", persistence_module.os.O_RDONLY)
        for _ in range(descriptor_count)
    ]
    attempts = []
    original_os_close = persistence_module.os.close

    def tracked_close(descriptor):
        attempts.append(descriptor)
        return original_os_close(descriptor)

    monkeypatch.setattr(persistence_module.os, "close", tracked_close)
    if owner_kind == "live":
        owner = persistence_module._LiveBackupDirectories(
            backup_parent_fd=descriptors[2],
            backup_root_fd=descriptors[1],
            backup_transaction_fd=descriptors[0],
            backup_root=Path("/unused"),
            transaction_id="unused",
        )
    else:
        owner = persistence_module._RecoveryArtifactPreflight(
            backup_bytes=(None, None, None),
            restore_stage_bytes=(None, None, None),
            backup_root_fd=descriptors[1],
            backup_transaction_fd=descriptors[0],
        )

    owner.close()
    owner.close()

    assert attempts == descriptors


@pytest.mark.parametrize("failure", [KeyboardInterrupt("close"), SystemExit("close")])
def test_live_descriptor_close_does_not_swallow_base_exception(
    monkeypatch, tmp_path, failure
):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, args = _build_generation_args(tmp_path)
    previous = _persist_indexed_marker(tmp_path, args, "old")
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=0,
        failure=failure,
    )

    with pytest.raises(type(failure), match="close"):
        _persist_indexed_marker(tmp_path, args, "new", previous=previous)

    assert state["attempts"] == state["expected"]


def test_descriptor_close_warning_failure_does_not_replace_accepted_outcome(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, args = _build_generation_args(tmp_path)
    previous = _persist_indexed_marker(tmp_path, args, "old")
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=0,
        failure=OSError("injected live descriptor close failure"),
    )
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, RuntimeError("warning handler failed")
    )
    try:
        result = _persist_indexed_marker(
            tmp_path, args, "new", previous=previous
        )
    finally:
        logger.removeHandler(handler)

    assert result[0] is not None and result[1] is not None
    assert state["attempts"] == state["expected"]
    assert handler.records


def _assert_owned_descriptors_relinquished_once(state) -> None:
    owner = state["owner"]
    assert owner is not None
    assert state["attempts"] == state["expected"]
    assert all(
        getattr(owner, field) == -1 for field in state["descriptor_fields"]
    )
    attempts = list(state["attempts"])
    owner.close()
    assert state["attempts"] == attempts


@pytest.mark.parametrize("warning_component", ["filter", "formatter", "handler"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("transaction_kind", ["structural", "complete"])
def test_live_warning_base_exception_after_close_error_attempts_all_descriptors(
    monkeypatch, tmp_path, transaction_kind, failure_type, warning_component
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    expected_tasks = None
    expected_tasks_info = None
    if transaction_kind == "structural":
        selected_paths = _persist_indexed_marker(tmp_path, args, "old")

        def persist_accepted():
            _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    else:
        (
            _run_dir,
            selected_paths,
            snapshot,
            expected_tasks,
            expected_tasks_info,
            metadata,
            _candidate_view,
        ) = _complete_repair_candidate(tmp_path, args, parser)

        def persist_accepted():
            _persist_repaired_with_complete_acceptance(
                snapshot,
                expected_tasks,
                expected_tasks_info,
                repair_outcome=metadata,
            )

    run_dir = tmp_path / "gen" / "header"
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=0,
        failure=OSError("close failed before warning interruption"),
    )
    warning_failure = failure_type("warning interrupted")
    logger, handler, component = _add_raising_cleanup_warning_component(
        persistence_module, warning_component, warning_failure
    )
    try:
        with pytest.raises(failure_type, match="warning interrupted"):
            persist_accepted()
    finally:
        logger.removeHandler(handler)

    _assert_owned_descriptors_relinquished_once(state)
    assert component.records
    tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    info_document = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    if transaction_kind == "structural":
        assert tasks_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE][
            "marker"
        ] == "new"
        assert info_document[GEN_KEYS.TASKS_INFO]["0"]["marker"] == "new"
    else:
        assert tasks_document[GEN_KEYS.TASKS] == expected_tasks
        assert info_document[GEN_KEYS.TASKS_INFO] == expected_tasks_info
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("warning_component", ["filter", "formatter", "handler"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
def test_rollback_warning_base_exception_preserves_exact_old_state_after_close_all(
    monkeypatch, tmp_path, failure_type, warning_component
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=0,
        failure=OSError("close failed before warning interruption"),
    )
    logger, handler, component = _add_raising_cleanup_warning_component(
        persistence_module,
        warning_component,
        failure_type("rollback warning interrupted"),
    )
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    try:
        with pytest.raises(failure_type, match="rollback warning interrupted"):
            persistence_module.persist_repaired_generation_pair_snapshot(
                snapshot,
                repaired_tasks,
                repaired_tasks_info,
                repair_outcome=metadata,
                complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                    accepted=False,
                    artifact=_complete_validation_plan(),
                    reason="policy rejection",
                ),
                precommit_decision=precommit,
            )
    finally:
        logger.removeHandler(handler)

    _assert_owned_descriptors_relinquished_once(state)
    assert component.records
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("warning_component", ["filter", "formatter", "handler"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
def test_recovery_warning_base_exception_keeps_accepted_state_after_close_all(
    monkeypatch, tmp_path, failure_type, warning_component
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    expected_bytes = {
        run_dir / record["destination"]: (run_dir / record["destination"]).read_bytes()
        for record in manifest["records"]
    }
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="recovery",
        fail_position=0,
        failure=OSError("close failed before warning interruption"),
    )
    logger, handler, component = _add_raising_cleanup_warning_component(
        persistence_module,
        warning_component,
        failure_type("recovery warning interrupted"),
    )
    try:
        with pytest.raises(failure_type, match="recovery warning interrupted"):
            persistence_module.recover_generation_pair_transaction(run_dir)
    finally:
        logger.removeHandler(handler)

    _assert_owned_descriptors_relinquished_once(state)
    assert component.records
    assert {path: path.read_bytes() for path in expected_bytes} == expected_bytes
    assert not manifest_path.exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("warning_component", ["filter", "formatter", "handler"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("owner_kind", ["live", "recovery"])
def test_partial_open_warning_base_exception_attempts_every_open_descriptor(
    monkeypatch, tmp_path, owner_kind, failure_type, warning_component
):
    from env.gen_helpers import generation_persistence as persistence_module

    old_bytes = None
    if owner_kind == "live":
        _parser, args = _build_generation_args(tmp_path)
        previous = _persist_indexed_marker(tmp_path, args, "old")
        run_dir = tmp_path / "gen" / "header"
        old_bytes = {
            Path(previous[0]): Path(previous[0]).read_bytes(),
            Path(previous[1]): Path(previous[1]).read_bytes(),
            run_dir / "generation_run_index.json": (
                run_dir / "generation_run_index.json"
            ).read_bytes(),
        }
        backup_root = tmp_path / ".generation_pair_backups"
        moved_root = tmp_path / "moved-warning-backup-root"
        external_root = tmp_path / "external-warning-backup-root"
        external_root.mkdir()

        def fail_primary(phase: str):
            if phase == "after_live_backup_root_open":
                backup_root.rename(moved_root)
                backup_root.symlink_to(external_root, target_is_directory=True)

        monkeypatch.setattr(
            persistence_module, "_inject_pair_transaction_fault", fail_primary
        )

        def run_partial_open():
            _persist_indexed_marker(tmp_path, args, "new", previous=previous)

    else:
        run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
            monkeypatch, tmp_path, existing=True
        )
        Path(manifest["records"][0]["backup"]).write_bytes(b"corrupt backup")
        before = _recovery_evidence_snapshot(tmp_path)
        external_root = None

        def run_partial_open():
            persistence_module.recover_generation_pair_transaction(run_dir)

    state = _inject_local_directory_close_failure(
        monkeypatch,
        persistence_module,
        fail_position=0,
        failure=OSError("close failed before warning interruption"),
    )
    logger, handler, component = _add_raising_cleanup_warning_component(
        persistence_module,
        warning_component,
        failure_type("partial-open warning interrupted"),
    )
    try:
        with pytest.raises(failure_type, match="partial-open warning interrupted"):
            run_partial_open()
    finally:
        logger.removeHandler(handler)

    assert state["attempts"] == list(reversed(state["expected"]))
    assert len(state["attempts"]) == (2 if owner_kind == "live" else 3)
    assert component.records
    if owner_kind == "live":
        assert external_root is not None
        assert old_bytes is not None
        assert {path: path.read_bytes() for path in old_bytes} == old_bytes
        assert list(external_root.iterdir()) == []
    else:
        assert _recovery_evidence_snapshot(tmp_path) == before
        assert manifest_path.exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize(
    ("direct_first", "first_failure_type", "second_failure_type"),
    [
        (False, SystemExit, KeyboardInterrupt),
        (True, KeyboardInterrupt, SystemExit),
    ],
)
def test_descriptor_close_re_raises_first_direct_or_warning_base_exception(
    monkeypatch, direct_first, first_failure_type, second_failure_type
):
    from env.gen_helpers import generation_persistence as persistence_module

    first_failure = first_failure_type("first deliberate exception")
    second_failure = second_failure_type("second deliberate exception")
    additional_failures: dict[int, BaseException]
    if direct_first:
        close_failure = first_failure
        warning_failure = second_failure
        additional_failures = {1: OSError("second close warning")}
    else:
        close_failure = OSError("first close warning")
        warning_failure = first_failure
        additional_failures = {1: second_failure}
    state = _inject_owned_descriptor_close_failure(
        monkeypatch,
        persistence_module,
        owner_kind="live",
        fail_position=0,
        failure=close_failure,
        additional_failures=additional_failures,
    )
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, warning_failure
    )
    descriptors = [
        persistence_module.os.open("/dev/null", persistence_module.os.O_RDONLY)
        for _ in range(3)
    ]
    owner = persistence_module._LiveBackupDirectories(
        backup_parent_fd=descriptors[2],
        backup_root_fd=descriptors[1],
        backup_transaction_fd=descriptors[0],
        backup_root=Path("/unused"),
        transaction_id="unused",
    )
    try:
        with pytest.raises(first_failure_type, match="first deliberate exception"):
            owner.close()
    finally:
        logger.removeHandler(handler)

    _assert_owned_descriptors_relinquished_once(state)
    assert handler.records


@pytest.mark.parametrize("failure_kind", _AUXILIARY_CLEANUP_FAILURE_KINDS)
def test_accepted_transaction_ignores_auxiliary_cleanup_failure_after_manifest_removal(
    monkeypatch, tmp_path, caplog, failure_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    index_bytes = index_path.read_bytes()
    committed_artifact = _complete_validation_plan()
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    state = _inject_auxiliary_cleanup_failure(
        monkeypatch, persistence_module, failure_kind
    )

    with caplog.at_level(logging.WARNING):
        artifact = persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=committed_artifact
            ),
            precommit_decision=precommit,
        )

    assert artifact is committed_artifact
    assert state == {"manifest_removed": True, "failed": True}
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    info_document = json.loads(Path(selected_paths[1]).read_text(encoding="utf-8"))
    assert tasks_document == candidate_view.tasks_run.document
    assert info_document == candidate_view.tasks_info_run.document
    assert index_path.read_bytes() == index_bytes
    with persistence_module.dir_lock(run_dir):
        pass
    assert any("auxiliary cleanup" in record.message for record in caplog.records)
    backup_root = tmp_path / ".generation_pair_backups"
    if failure_kind == "backup_file":
        assert list(backup_root.rglob("*.backup"))
    if failure_kind == "backup_dir":
        assert any(path.is_dir() for path in backup_root.iterdir())


@pytest.mark.parametrize("failure_kind", _AUXILIARY_CLEANUP_FAILURE_KINDS)
def test_validator_rejection_ignores_auxiliary_cleanup_failure_after_old_restore(
    monkeypatch, tmp_path, caplog, failure_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    state = _inject_auxiliary_cleanup_failure(
        monkeypatch, persistence_module, failure_kind
    )

    with caplog.at_level(logging.WARNING), pytest.raises(
        persistence_module.CompletePairValidationRejected,
        match="committed validator rejected the pair",
    ):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=False,
                artifact=_complete_validation_plan("TASK_INFO_DRIFT: retained"),
                reason="policy rejection",
            ),
            precommit_decision=precommit,
        )

    assert state == {"manifest_removed": True, "failed": True}
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass
    assert any("auxiliary cleanup" in record.message for record in caplog.records)
    backup_root = tmp_path / ".generation_pair_backups"
    if failure_kind == "backup_file":
        assert list(backup_root.rglob("*.backup"))
    if failure_kind == "backup_dir":
        assert any(path.is_dir() for path in backup_root.iterdir())


def test_accepted_transaction_ignores_cleanup_warning_handler_failure(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    index_bytes = index_path.read_bytes()
    committed_artifact = _complete_validation_plan()
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    cleanup_state = _inject_auxiliary_cleanup_failure(
        monkeypatch, persistence_module, "backup_file"
    )
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, RuntimeError("warning handler failed")
    )

    try:
        artifact = persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=committed_artifact
            ),
            precommit_decision=precommit,
        )
    finally:
        logger.removeHandler(handler)

    assert artifact is committed_artifact
    assert cleanup_state == {"manifest_removed": True, "failed": True}
    assert handler.records
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    assert json.loads(Path(selected_paths[0]).read_text(encoding="utf-8")) == (
        candidate_view.tasks_run.document
    )
    assert json.loads(Path(selected_paths[1]).read_text(encoding="utf-8")) == (
        candidate_view.tasks_info_run.document
    )
    assert index_path.read_bytes() == index_bytes
    assert list((tmp_path / ".generation_pair_backups").rglob("*.backup"))
    with persistence_module.dir_lock(run_dir):
        pass


def test_validator_rejection_ignores_cleanup_warning_handler_failure(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    index_path = run_dir / "generation_run_index.json"
    old_bytes = {
        Path(selected_paths[0]): Path(selected_paths[0]).read_bytes(),
        Path(selected_paths[1]): Path(selected_paths[1]).read_bytes(),
        index_path: index_path.read_bytes(),
    }
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    cleanup_state = _inject_auxiliary_cleanup_failure(
        monkeypatch, persistence_module, "backup_file"
    )
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, RuntimeError("warning handler failed")
    )

    try:
        with pytest.raises(
            persistence_module.CompletePairValidationRejected,
            match="committed validator rejected the pair",
        ):
            persistence_module.persist_repaired_generation_pair_snapshot(
                snapshot,
                repaired_tasks,
                repaired_tasks_info,
                repair_outcome=metadata,
                complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                    accepted=False,
                    artifact=_complete_validation_plan("TASK_INFO_DRIFT: retained"),
                    reason="policy rejection",
                ),
                precommit_decision=precommit,
            )
    finally:
        logger.removeHandler(handler)

    assert cleanup_state == {"manifest_removed": True, "failed": True}
    assert handler.records
    assert {path: path.read_bytes() for path in old_bytes} == old_bytes
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    assert list((tmp_path / ".generation_pair_backups").rglob("*.backup"))
    with persistence_module.dir_lock(run_dir):
        pass


def test_recovery_ignores_cleanup_warning_handler_failure(monkeypatch, tmp_path):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_durable_acceptance"
        else None,
    )
    with pytest.raises(SystemExit, match="after_durable_acceptance"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                accepted=True, artifact=_complete_validation_plan()
            ),
            precommit_decision=precommit,
        )

    selected_paths_and_index = [
        Path(selected_paths[0]),
        Path(selected_paths[1]),
        run_dir / "generation_run_index.json",
    ]
    accepted_bytes = {
        path: path.read_bytes() for path in selected_paths_and_index
    }
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    cleanup_state = _inject_auxiliary_cleanup_failure(
        monkeypatch, persistence_module, "backup_file"
    )
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, RuntimeError("warning handler failed")
    )

    try:
        recovered = persistence_module.recover_generation_pair_transaction(run_dir)
    finally:
        logger.removeHandler(handler)

    assert recovered is True
    assert cleanup_state == {"manifest_removed": True, "failed": True}
    assert handler.records
    assert {path: path.read_bytes() for path in accepted_bytes} == accepted_bytes
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    assert list((tmp_path / ".generation_pair_backups").rglob("*.backup"))
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize(
    "warning_failure", [KeyboardInterrupt("warning"), SystemExit("warning")]
)
def test_cleanup_warning_does_not_swallow_base_exception(
    monkeypatch, tmp_path, warning_failure
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        _selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    _inject_auxiliary_cleanup_failure(monkeypatch, persistence_module, "backup_file")
    logger, handler = _add_raising_cleanup_warning_handler(
        persistence_module, warning_failure
    )

    try:
        with pytest.raises(type(warning_failure), match="warning"):
            persistence_module.persist_repaired_generation_pair_snapshot(
                snapshot,
                repaired_tasks,
                repaired_tasks_info,
                repair_outcome=metadata,
                complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                    accepted=True, artifact=_complete_validation_plan()
                ),
                precommit_decision=precommit,
            )
    finally:
        logger.removeHandler(handler)

    assert handler.records
    assert not (run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME).exists()
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("transaction_result", ["accepted", "rejected"])
def test_manifest_removal_failure_remains_strict_and_skips_auxiliary_cleanup(
    monkeypatch, tmp_path, transaction_result
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    (
        run_dir,
        selected_paths,
        snapshot,
        repaired_tasks,
        repaired_tasks_info,
        metadata,
        _candidate_view,
    ) = _complete_repair_candidate(tmp_path, args, parser)
    original_unlink_and_fsync = persistence_module.unlink_and_fsync
    auxiliary_attempts = []

    def fail_manifest_removal(path):
        candidate = Path(path)
        if candidate.name == persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME:
            raise OSError("manifest removal failed")
        auxiliary_attempts.append(candidate)
        return original_unlink_and_fsync(candidate)

    monkeypatch.setattr(
        persistence_module, "unlink_and_fsync", fail_manifest_removal
    )
    precommit = persistence_module.CompleteValidationDecision(
        accepted=True, artifact=_complete_validation_plan()
    )
    committed_decision = persistence_module.CompleteValidationDecision(
        accepted=transaction_result == "accepted",
        artifact=_complete_validation_plan(
            "PASS" if transaction_result == "accepted" else "TASK_INFO_DRIFT: retained"
        ),
        reason=None if transaction_result == "accepted" else "policy rejection",
    )

    with pytest.raises(OSError, match="manifest removal failed"):
        persistence_module.persist_repaired_generation_pair_snapshot(
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            repair_outcome=metadata,
            complete_validator=lambda _view: committed_decision,
            precommit_decision=precommit,
        )

    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == (
        "accepted" if transaction_result == "accepted" else "rollback_started"
    )
    assert auxiliary_attempts == []
    if transaction_result == "accepted":
        tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
        assert tasks_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE][
            "marker"
        ] == "new"
    else:
        tasks_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
        assert tasks_document[GEN_KEYS.TASKS]["0"][GEN_KEYS.INITIAL_DATABASE][
            "marker"
        ] == "old"
    with persistence_module.dir_lock(run_dir):
        pass


def _interrupt_real_pair_transaction(monkeypatch, tmp_path: Path, *, existing: bool):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    old_paths = _persist_indexed_marker(tmp_path, args, "old") if existing else None
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_staging"
        else None,
    )
    with pytest.raises(SystemExit, match="after_staging"):
        _persist_indexed_marker(
            tmp_path,
            args,
            "new",
            previous=old_paths,
        )
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return run_dir, manifest_path, manifest, old_paths


def _set_pending_manifest_version(manifest: dict[str, Any], version: int) -> None:
    manifest["version"] = version
    manifest["phase"] = "staged"
    if version == 1:
        manifest.pop("acceptance_policy")


def _recovery_evidence_snapshot(root: Path):
    return _directory_snapshot(root)


def _assert_manifest_tamper_hard_fails_without_evidence_change(
    *, tmp_path: Path, run_dir: Path, manifest_path: Path, manifest: dict[str, Any]
) -> None:
    from env.gen_helpers import generation_persistence as persistence_module

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    before = _recovery_evidence_snapshot(tmp_path)

    with pytest.raises(ValueError, match="transaction|manifest|backup|hash"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert _recovery_evidence_snapshot(tmp_path) == before
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize("version", [1, 2], ids=["v1", "v2_preaccepted"])
@pytest.mark.parametrize(
    "record_position", [0, 1, 2], ids=["tasks", "task_info", "index"]
)
def test_flipped_existing_old_state_marker_hard_fails_without_evidence_change(
    monkeypatch, tmp_path, version, record_position
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    _set_pending_manifest_version(manifest, version)
    record = manifest["records"][record_position]
    assert record["old_exists"] is True
    assert record["old_hash"] is not None
    assert Path(record["backup"]).is_file()
    record["old_exists"] = False

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "record_position", "invalid_hash"),
    [
        (1, 0, None),
        (2, 1, {"digest": "a" * 64}),
        (1, 2, "g" * 64),
        (2, 0, "A" * 64),
        (2, 2, "a" * 63),
    ],
    ids=["null", "noncanonical", "nonhex", "uppercase", "wrong_length"],
)
def test_existing_old_state_requires_canonical_hash_before_recovery(
    monkeypatch, tmp_path, version, record_position, invalid_hash
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    _set_pending_manifest_version(manifest, version)
    manifest["records"][record_position]["old_hash"] = invalid_hash

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "record_position", "backup_tamper"),
    [(1, 0, "missing"), (2, 1, "non_owned"), (2, 2, "symlink")],
    ids=["tasks_missing", "task_info_non_owned", "index_symlink"],
)
def test_existing_old_state_requires_owned_regular_backup_before_recovery(
    monkeypatch, tmp_path, version, record_position, backup_tamper
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    _set_pending_manifest_version(manifest, version)
    record = manifest["records"][record_position]
    backup = Path(record["backup"])
    if backup_tamper == "missing":
        backup.unlink()
    elif backup_tamper == "non_owned":
        outside = tmp_path / "outside-non-owned.backup"
        outside.write_bytes(backup.read_bytes())
        record["backup"] = str(outside)
    elif backup_tamper == "symlink":
        outside = tmp_path / "outside-backup-target"
        outside.write_bytes(backup.read_bytes())
        backup.unlink()
        backup.symlink_to(outside)
    else:
        raise AssertionError(backup_tamper)

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "record_position"),
    [(1, 1), (2, 2)],
    ids=["v1_task_info", "v2_index"],
)
def test_absent_old_state_rejects_non_null_hash_before_recovery(
    monkeypatch, tmp_path, version, record_position
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=False
    )
    _set_pending_manifest_version(manifest, version)
    record = manifest["records"][record_position]
    assert record["old_exists"] is False
    assert record["old_hash"] is None
    record["old_hash"] = "a" * 64

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "record_position", "backup_tamper"),
    [(1, 0, "file"), (2, 1, "symlink")],
    ids=["v1_tasks_file", "v2_task_info_symlink"],
)
def test_absent_old_state_rejects_backup_artifact_before_recovery(
    monkeypatch, tmp_path, version, record_position, backup_tamper
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=False
    )
    _set_pending_manifest_version(manifest, version)
    record = manifest["records"][record_position]
    backup = Path(record["backup"])
    assert record["old_exists"] is False
    assert record["old_hash"] is None
    if backup_tamper == "file":
        backup.write_bytes(b"unexpected old-state evidence")
    else:
        outside = tmp_path / "outside-absent-backup-target"
        outside.write_bytes(b"outside sentinel")
        backup.symlink_to(outside)

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "record_position", "invalid_hash"),
    [
        (1, 0, {"digest": "a" * 64}),
        (2, 1, "g" * 64),
        (1, 2, "A" * 64),
        (2, 0, "a" * 63),
        (2, 2, None),
    ],
    ids=["noncanonical", "nonhex", "uppercase", "wrong_length", "null"],
)
def test_new_state_requires_canonical_hash_before_recovery(
    monkeypatch, tmp_path, version, record_position, invalid_hash
):
    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    _set_pending_manifest_version(manifest, version)
    manifest["records"][record_position]["new_hash"] = invalid_hash

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize("version", [1, 2], ids=["v1", "v2_preaccepted"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "absent"])
def test_valid_old_state_record_schema_recovers_idempotently(
    monkeypatch, tmp_path, version, existing
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest, old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=existing
    )
    _set_pending_manifest_version(manifest, version)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    destinations = [run_dir / record["destination"] for record in manifest["records"]]
    expected_old_bytes = (
        {path: path.read_bytes() for path in destinations} if existing else {}
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    if existing:
        assert {path: path.read_bytes() for path in destinations} == expected_old_bytes
        assert old_paths is not None
    else:
        assert all(not path.exists() for path in destinations)
        assert old_paths is None
    assert not manifest_path.exists()


_RECOVERY_MANIFEST_PHASES = (
    (1, "staged"),
    (1, "tasks_replaced"),
    (1, "pair_replaced"),
    (1, "index_published"),
    (1, "verified"),
    (2, "staged"),
    (2, "tasks_replaced"),
    (2, "pair_replaced"),
    (2, "index_published"),
    (2, "hashes_verified"),
    (2, "rollback_started"),
    (2, "accepted"),
)


def _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path: Path):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, selected_args = _build_generation_args(tmp_path, num_sequences=1)
    selected_paths = _persist_indexed_marker(
        tmp_path, selected_args, "selected-old"
    )
    _parser, sibling_args = _build_generation_args(tmp_path, num_sequences=2)
    sibling_paths = _persist_indexed_marker(tmp_path, sibling_args, "sibling")
    run_dir = tmp_path / "gen" / "header"
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_durable_acceptance"
        else None,
    )
    with pytest.raises(SystemExit, match="after_durable_acceptance"):
        _persist_indexed_marker(
            tmp_path,
            selected_args,
            "selected-new",
            previous=selected_paths,
        )
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return run_dir, manifest_path, manifest, selected_paths, sibling_paths


def _set_manifest_recovery_phase(
    manifest: dict[str, Any], version: int, phase: str
) -> None:
    manifest["version"] = version
    manifest["phase"] = phase
    if version == 1:
        manifest.pop("acceptance_policy")


@pytest.mark.parametrize(
    ("version", "phase"),
    _RECOVERY_MANIFEST_PHASES,
    ids=[f"v{version}_{phase}" for version, phase in _RECOVERY_MANIFEST_PHASES],
)
def test_snapshot_loader_reports_pending_transaction_without_mutating_evidence(
    monkeypatch, tmp_path, version, phase
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_dry_run import GenerationRecoveryRequired

    run_dir, manifest_path, manifest, _old_paths = _interrupt_real_pair_transaction(
        monkeypatch, tmp_path, existing=True
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    extra_artifact = run_dir / ".generation-pair-unrelated.tmp"
    extra_artifact.write_bytes(b"operator evidence")
    parser, args = _build_generation_args(tmp_path)
    before = _directory_snapshot(tmp_path)

    with pytest.raises(
        GenerationRecoveryRequired,
        match="^generation pair transaction recovery is required$",
    ):
        generation_dry_run.load_generation_run_pair_snapshot(
            args, parser, get_generation_arg_groups()
        )

    assert _directory_snapshot(tmp_path) == before


@pytest.mark.parametrize("manifest_kind", ["malformed", "symlink"])
def test_snapshot_loader_does_not_parse_or_follow_pending_manifest(
    tmp_path, manifest_kind
):
    from env.gen_helpers import generation_dry_run, generation_persistence
    from env.gen_helpers.generation_dry_run import GenerationRecoveryRequired

    parser, args = _build_generation_args(tmp_path)
    run_dir = tmp_path / "gen" / "header"
    _persist_indexed_marker(tmp_path, args, "old")
    manifest_path = run_dir / generation_persistence.PAIR_TRANSACTION_MANIFEST_FILENAME
    if manifest_kind == "malformed":
        manifest_path.write_bytes(b"not-json\x00operator-evidence")
    else:
        outside = tmp_path / "outside-manifest-evidence"
        outside.write_bytes(b"outside operator evidence")
        manifest_path.symlink_to(outside)
    extra_backup = tmp_path / ".generation_pair_backups" / "operator-extra"
    extra_backup.mkdir(parents=True)
    (extra_backup / "evidence").write_bytes(b"keep me")
    before = _directory_snapshot(tmp_path)

    with pytest.raises(
        GenerationRecoveryRequired,
        match="^generation pair transaction recovery is required$",
    ):
        generation_dry_run.load_generation_run_pair_snapshot(
            args, parser, get_generation_arg_groups()
        )

    assert _directory_snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "temp_kind",
    ["canonical", "malformed_name", "canonical_symlink"],
)
def test_snapshot_loader_treats_reserved_manifest_temp_as_pending_without_inspection(
    tmp_path, temp_kind
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_dry_run import GenerationRecoveryRequired

    parser, args = _build_generation_args(tmp_path)
    run_dir = tmp_path / "gen" / "header"
    _persist_indexed_marker(tmp_path, args, "old")
    name = (
        f".generation-pair-manifest-{'a' * 32}.tmp"
        if temp_kind != "malformed_name"
        else ".generation-pair-manifest-invalid.tmp"
    )
    evidence = run_dir / name
    if temp_kind == "canonical_symlink":
        outside = tmp_path / "outside-temp-evidence"
        outside.write_bytes(b"do not read or mutate")
        evidence.symlink_to(outside)
    else:
        evidence.write_bytes(b"not a parsed transaction document")
    before = _directory_snapshot(tmp_path)

    with pytest.raises(
        GenerationRecoveryRequired,
        match="^generation pair transaction recovery is required$",
    ):
        generation_dry_run.load_generation_run_pair_snapshot(
            args, parser, get_generation_arg_groups()
        )

    assert _directory_snapshot(tmp_path) == before


@pytest.mark.parametrize(
    ("version", "phase"),
    _RECOVERY_MANIFEST_PHASES,
    ids=[f"v{version}_{phase}" for version, phase in _RECOVERY_MANIFEST_PHASES],
)
@pytest.mark.parametrize(
    ("record_position", "manifest_field", "sibling_position"),
    [(0, "tasks", 0), (1, "tasks_info", 1)],
    ids=["tasks", "task_info"],
)
def test_recovery_rejects_pair_destination_retargeted_to_indexed_sibling(
    monkeypatch,
    tmp_path,
    version,
    phase,
    record_position,
    manifest_field,
    sibling_position,
):
    run_dir, manifest_path, manifest, _selected_paths, sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    sibling_name = Path(sibling_paths[sibling_position]).name
    manifest[manifest_field] = sibling_name
    manifest["records"][record_position]["destination"] = sibling_name

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "phase"), [(1, "verified"), (2, "accepted")]
)
def test_recovery_rejects_pair_destination_equal_to_index_destination(
    monkeypatch, tmp_path, version, phase
):
    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    manifest["tasks"] = "generation_run_index.json"
    manifest["records"][0]["destination"] = "generation_run_index.json"

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "phase"),
    _RECOVERY_MANIFEST_PHASES,
    ids=[f"v{version}_{phase}" for version, phase in _RECOVERY_MANIFEST_PHASES],
)
@pytest.mark.parametrize(
    "record_position", [0, 1, 2], ids=["tasks", "task_info", "index"]
)
def test_recovery_preflights_all_backup_hashes_before_destination_mutation(
    monkeypatch, tmp_path, version, phase, record_position
):
    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    Path(manifest["records"][record_position]["backup"]).write_bytes(
        b"corrupt backup bytes"
    )

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("version", "phase"),
    _RECOVERY_MANIFEST_PHASES,
    ids=[f"v{version}_{phase}" for version, phase in _RECOVERY_MANIFEST_PHASES],
)
@pytest.mark.parametrize(
    "record_position", [0, 1, 2], ids=["tasks", "task_info", "index"]
)
def test_recovery_preflights_all_existing_restore_stages_before_mutation(
    monkeypatch, tmp_path, version, phase, record_position
):
    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    restore_stage = run_dir / (
        f".generation-pair-restore-{manifest['transaction_id']}-{record_position}.tmp"
    )
    restore_stage.write_bytes(b"corrupt restore-stage bytes")

    _assert_manifest_tamper_hard_fails_without_evidence_change(
        tmp_path=tmp_path,
        run_dir=run_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def test_recovery_rejects_backup_root_ancestor_symlink_without_external_access(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, _manifest_path, _manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    backup_root = tmp_path / ".generation_pair_backups"
    external_root = tmp_path / "external-backup-root"
    backup_root.rename(external_root)
    backup_root.symlink_to(external_root, target_is_directory=True)
    before = _recovery_evidence_snapshot(tmp_path)
    original_read_bytes = Path.read_bytes
    external_reads = []
    armed = True

    def tracked_read_bytes(path):
        if armed and external_root in path.resolve().parents:
            external_reads.append(path)
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    try:
        with pytest.raises(ValueError, match="backup|transaction|safe"):
            persistence_module.recover_generation_pair_transaction(run_dir)
    finally:
        armed = False

    assert external_reads == []
    assert _recovery_evidence_snapshot(tmp_path) == before
    with persistence_module.dir_lock(run_dir):
        pass


@pytest.mark.parametrize(
    "artifact_kind", ["manifest", "backup_root", "transaction_dir", "backup_file"]
)
def test_recovery_fails_closed_when_opened_artifact_has_foreign_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, artifact_kind: str
) -> None:
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    backup_root = tmp_path / ".generation_pair_backups"
    targets = {
        "manifest": manifest_path,
        "backup_root": backup_root,
        "transaction_dir": backup_root / manifest["transaction_id"],
        "backup_file": backup_root / manifest["transaction_id"] / "0.backup",
    }
    target_stat = targets[artifact_kind].stat()
    before = _recovery_evidence_snapshot(tmp_path)
    real_fstat = persistence_module.os.fstat

    def foreign_owned_fstat(descriptor: int):
        descriptor_stat = real_fstat(descriptor)
        if os.path.samestat(descriptor_stat, target_stat):
            fields = list(descriptor_stat)
            fields[4] = os.geteuid() + 1
            return os.stat_result(fields)
        return descriptor_stat

    monkeypatch.setattr(persistence_module.os, "fstat", foreign_owned_fstat)

    with pytest.raises(ValueError, match="owned by the current user|ownership"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert _recovery_evidence_snapshot(tmp_path) == before


def test_live_backup_write_fails_closed_when_created_file_has_foreign_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from env.gen_helpers import generation_persistence as persistence_module

    backup_root = tmp_path / ".generation_pair_backups"
    transaction_id = "transaction"
    transaction_dir = backup_root / transaction_id
    transaction_dir.mkdir(parents=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    live_backup = persistence_module._LiveBackupDirectories(
        backup_parent_fd=os.open(tmp_path, flags),
        backup_root_fd=os.open(backup_root, flags),
        backup_transaction_fd=os.open(transaction_dir, flags),
        backup_root=backup_root,
        transaction_id=transaction_id,
    )
    real_fstat = persistence_module.os.fstat

    def foreign_regular_file_fstat(descriptor: int):
        descriptor_stat = real_fstat(descriptor)
        if stat.S_ISREG(descriptor_stat.st_mode):
            fields = list(descriptor_stat)
            fields[4] = os.geteuid() + 1
            return os.stat_result(fields)
        return descriptor_stat

    monkeypatch.setattr(
        persistence_module.os, "fstat", foreign_regular_file_fstat
    )
    try:
        with pytest.raises(ValueError, match="owned by the current user|ownership"):
            persistence_module._write_live_backup_bytes(
                live_backup, "0.backup", b"old state"
            )
    finally:
        live_backup.close()


@pytest.mark.parametrize("swap_kind", ["root", "backup_file"])
def test_recovery_detects_backup_check_use_swap_without_external_access(
    monkeypatch, tmp_path, swap_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, _manifest_path, manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    backup_root = tmp_path / ".generation_pair_backups"
    transaction_id = manifest["transaction_id"]
    external_root = tmp_path / f"external-{swap_kind}"
    external_root.mkdir()
    external_sentinel = external_root / "sentinel"
    external_sentinel.write_bytes(b"external sentinel")
    state = {"swapped": False, "expected": None}

    def swap_after_open(phase: str):
        expected_phase = (
            "after_backup_root_preflight_open"
            if swap_kind == "root"
            else "after_backup_file_preflight_open_0"
        )
        if phase != expected_phase or state["swapped"]:
            return
        state["swapped"] = True
        if swap_kind == "root":
            moved_root = tmp_path / "moved-real-backup-root"
            backup_root.rename(moved_root)
            backup_root.symlink_to(external_root, target_is_directory=True)
        else:
            backup = backup_root / transaction_id / "0.backup"
            backup.rename(backup.with_name("0.original"))
            backup.symlink_to(external_sentinel)
        state["expected"] = _recovery_evidence_snapshot(tmp_path)

    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", swap_after_open
    )

    with pytest.raises(ValueError, match="backup|transaction|ownership"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert state["swapped"] is True
    assert _recovery_evidence_snapshot(tmp_path) == state["expected"]
    assert external_sentinel.read_bytes() == b"external sentinel"
    with persistence_module.dir_lock(run_dir):
        pass


def test_recovery_fails_closed_without_safe_backup_dir_fd_primitives(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, _manifest_path, _manifest, _selected_paths, _sibling_paths = (
        _interrupt_existing_pair_with_indexed_sibling(monkeypatch, tmp_path)
    )
    monkeypatch.setattr(
        persistence_module,
        "_safe_backup_dir_fd_primitives_available",
        lambda: False,
        raising=False,
    )
    before = _recovery_evidence_snapshot(tmp_path)

    with pytest.raises(ValueError, match="safe|backup|platform"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert _recovery_evidence_snapshot(tmp_path) == before


@pytest.mark.parametrize(
    "transaction_kind",
    ["structural", "complete_accepted", "complete_rejected"],
)
def test_live_transaction_fails_closed_without_safe_backup_dir_fd_primitives(
    monkeypatch, tmp_path, transaction_kind
):
    from env.gen_helpers import generation_persistence as persistence_module

    parser, args = _build_generation_args(tmp_path)
    if transaction_kind == "structural":
        previous = _persist_indexed_marker(tmp_path, args, "old")

        def persist_structural():
            return _persist_indexed_marker(
                tmp_path, args, "new", previous=previous
            )

        persist_call = persist_structural
        run_dir = tmp_path / "gen" / "header"
    else:
        (
            run_dir,
            _selected_paths,
            snapshot,
            repaired_tasks,
            repaired_tasks_info,
            metadata,
            candidate_view,
        ) = _complete_repair_candidate(tmp_path, args, parser)
        precommit = persistence_module.CompleteValidationDecision(
            accepted=True, artifact=_complete_validation_plan()
        )

        def persist_complete():
            accepted = transaction_kind == "complete_accepted"
            return persistence_module.persist_repaired_generation_pair_snapshot(
                snapshot,
                repaired_tasks,
                repaired_tasks_info,
                repair_outcome=metadata,
                complete_validator=lambda _view: persistence_module.CompleteValidationDecision(
                    accepted=accepted,
                    artifact=_complete_validation_plan(),
                    reason=None if accepted else "policy rejection",
                ),
                precommit_decision=precommit,
            )

        persist_call = persist_complete

    before = _recovery_evidence_snapshot(tmp_path)
    monkeypatch.setattr(
        persistence_module,
        "_safe_backup_dir_fd_primitives_available",
        lambda: False,
    )

    with pytest.raises(
        ValueError,
        match="safe generation pair backup recovery is unavailable on this platform",
    ):
        persist_call()

    assert _recovery_evidence_snapshot(tmp_path) == before
    with persistence_module.dir_lock(run_dir):
        pass


def test_live_transaction_detects_backup_root_swap_before_backup_creation(
    monkeypatch, tmp_path
):
    from env.gen_helpers import generation_persistence as persistence_module

    _parser, args = _build_generation_args(tmp_path)
    previous = _persist_indexed_marker(tmp_path, args, "old")
    run_dir = tmp_path / "gen" / "header"
    backup_root = tmp_path / ".generation_pair_backups"
    moved_root = tmp_path / "moved-real-backup-root"
    external_root = tmp_path / "external-live-backup-root"
    external_root.mkdir()
    external_sentinel = external_root / "sentinel"
    external_sentinel.write_bytes(b"external sentinel")
    state = {"swapped": False, "expected": None, "tracking": True}
    external_reads = []
    original_read_bytes = Path.read_bytes

    def tracked_read_bytes(path):
        if state["tracking"] and external_root in path.resolve().parents:
            external_reads.append(path)
        return original_read_bytes(path)

    def swap_backup_root(phase: str):
        if phase != "after_live_backup_root_open" or state["swapped"]:
            return
        state["swapped"] = True
        backup_root.rename(moved_root)
        backup_root.symlink_to(external_root, target_is_directory=True)
        state["tracking"] = False
        state["expected"] = _recovery_evidence_snapshot(tmp_path)
        state["tracking"] = True

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", swap_backup_root
    )

    with pytest.raises(ValueError, match="backup root ownership changed"):
        _persist_indexed_marker(tmp_path, args, "new", previous=previous)

    state["tracking"] = False
    assert state["swapped"] is True
    assert _recovery_evidence_snapshot(tmp_path) == state["expected"]
    assert external_reads == []
    assert external_sentinel.read_bytes() == b"external sentinel"
    assert list(external_root.iterdir()) == [external_sentinel]
    with persistence_module.dir_lock(run_dir):
        pass


def _interrupt_first_registration_transaction(
    monkeypatch, tmp_path: Path, *, old_index_exists: bool
):
    from env.gen_helpers import generation_persistence as persistence_module

    if old_index_exists:
        _parser, old_args = _build_generation_args(tmp_path, num_sequences=1)
        _persist_indexed_marker(tmp_path, old_args, "old-index-entry")
        target_sequences = 2
    else:
        target_sequences = 1
    _parser, target_args = _build_generation_args(
        tmp_path, num_sequences=target_sequences
    )
    run_dir = tmp_path / "gen" / "header"
    monkeypatch.setattr(
        persistence_module,
        "_inject_pair_transaction_fault",
        lambda phase: (_ for _ in ()).throw(SystemExit(phase))
        if phase == "after_staging"
        else None,
    )
    with pytest.raises(SystemExit, match="after_staging"):
        _persist_indexed_marker(tmp_path, target_args, "new-registration")
    monkeypatch.setattr(
        persistence_module, "_inject_pair_transaction_fault", lambda _phase: None
    )
    manifest_path = run_dir / persistence_module.PAIR_TRANSACTION_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["records"][0]["old_exists"] is False
    assert manifest["records"][1]["old_exists"] is False
    assert manifest["records"][2]["old_exists"] is old_index_exists
    return run_dir, manifest_path, manifest


@pytest.mark.parametrize(
    ("version", "phase"),
    _RECOVERY_MANIFEST_PHASES,
    ids=[f"v{version}_{phase}" for version, phase in _RECOVERY_MANIFEST_PHASES],
)
@pytest.mark.parametrize(
    "old_index_exists", [False, True], ids=["empty_index", "existing_index"]
)
@pytest.mark.parametrize(
    ("evidence_location", "damage"),
    [
        ("stage", "missing"),
        ("stage", "corrupt"),
        ("destination", "missing"),
        ("destination", "corrupt"),
    ],
    ids=[
        "stage_missing",
        "stage_corrupt",
        "destination_missing",
        "destination_corrupt",
    ],
)
def test_first_registration_recovers_old_when_new_index_is_unavailable(
    monkeypatch,
    tmp_path,
    version,
    phase,
    old_index_exists,
    evidence_location,
    damage,
):
    from env.gen_helpers import generation_persistence as persistence_module

    run_dir, manifest_path, manifest = _interrupt_first_registration_transaction(
        monkeypatch, tmp_path, old_index_exists=old_index_exists
    )
    _set_manifest_recovery_phase(manifest, version, phase)
    index_record = manifest["records"][2]
    index_destination = run_dir / index_record["destination"]
    index_stage = run_dir / index_record["staged"]
    old_index_bytes = (
        Path(index_record["backup"]).read_bytes()
        if index_record["old_exists"]
        else None
    )
    if evidence_location == "destination":
        index_destination.write_bytes(index_stage.read_bytes())
        index_stage.unlink()
        target = index_destination
    else:
        target = index_stage
    if damage == "missing":
        target.unlink(missing_ok=True)
    else:
        target.write_bytes(b"corrupt prospective index bytes")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    finish_calls = []
    original_finish = persistence_module._finish_new_transaction_state

    def tracked_finish(*args, **kwargs):
        finish_calls.append(True)
        return original_finish(*args, **kwargs)

    monkeypatch.setattr(
        persistence_module, "_finish_new_transaction_state", tracked_finish
    )

    assert persistence_module.recover_generation_pair_transaction(run_dir) is True
    assert persistence_module.recover_generation_pair_transaction(run_dir) is False
    assert finish_calls == ([True] if version == 2 and phase == "accepted" else [])
    assert not (run_dir / manifest["tasks"]).exists()
    assert not (run_dir / manifest["tasks_info"]).exists()
    if old_index_bytes is None:
        assert not index_destination.exists()
    else:
        assert index_destination.read_bytes() == old_index_bytes
    assert not manifest_path.exists()


def _make_index_identity_noncanonical(
    index_bytes: bytes, mutation: str
) -> bytes:
    document = json.loads(index_bytes.decode("utf-8"))
    identity = document["entries"][0]["identity"]
    if mutation == "extra_key":
        identity["ignored_extra_key"] = "attacker-controlled"
    elif mutation == "legacy_alias":
        identity["gpt_model"] = identity.pop("generation_model")
    elif mutation == "normalized_away":
        assert identity["generation_type"] != "future_aware"
        identity["planner_model"] = "ignored-planner"
    else:
        raise AssertionError(mutation)
    return (json.dumps(document, indent=2) + "\n").encode("utf-8")


@pytest.mark.parametrize("evidence_kind", ["old", "new"])
@pytest.mark.parametrize(
    "mutation", ["extra_key", "legacy_alias", "normalized_away"]
)
def test_recovery_rejects_noncanonical_index_identity_bytes_without_mutation(
    monkeypatch, tmp_path, evidence_kind, mutation
):
    from env.gen_helpers import generation_persistence as persistence_module

    if evidence_kind == "old":
        run_dir, manifest_path, manifest, _old_paths = (
            _interrupt_real_pair_transaction(monkeypatch, tmp_path, existing=True)
        )
        index_record = manifest["records"][2]
        evidence_path = Path(index_record["backup"])
        tampered = _make_index_identity_noncanonical(
            evidence_path.read_bytes(), mutation
        )
        evidence_path.write_bytes(tampered)
        index_record["old_hash"] = hashlib.sha256(tampered).hexdigest()
    else:
        run_dir, manifest_path, manifest = (
            _interrupt_first_registration_transaction(
                monkeypatch, tmp_path, old_index_exists=False
            )
        )
        manifest["phase"] = "accepted"
        index_record = manifest["records"][2]
        evidence_path = run_dir / index_record["staged"]
        tampered = _make_index_identity_noncanonical(
            evidence_path.read_bytes(), mutation
        )
        evidence_path.write_bytes(tampered)
        index_record["new_hash"] = hashlib.sha256(tampered).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    before = _recovery_evidence_snapshot(tmp_path)

    with pytest.raises(ValueError, match="index|identity|schema|canonical"):
        persistence_module.recover_generation_pair_transaction(run_dir)

    assert _recovery_evidence_snapshot(tmp_path) == before


def test_normal_selected_persistence_tolerates_absent_unplanned_siblings(tmp_path):
    from env.gen_helpers.generation_run_index import read_generation_run_index

    run_dir = tmp_path / "gen" / "header"
    _parser, selected_args = _build_generation_args(tmp_path, num_sequences=1)
    selected_paths = _persist_indexed_marker(tmp_path, selected_args, "selected-old")
    _parser, unplanned_args = _build_generation_args(tmp_path, num_sequences=2)
    _persist_indexed_marker(tmp_path, unplanned_args, "unplanned")
    entries_before = read_generation_run_index(run_dir)
    selected_name = Path(selected_paths[0]).name
    unplanned_entry = next(
        entry for entry in entries_before if entry.tasks_filename != selected_name
    )
    unplanned_paths = (
        run_dir / unplanned_entry.tasks_filename,
        run_dir / unplanned_entry.tasks_info_filename,
    )
    for path in unplanned_paths:
        path.unlink()

    _persist_indexed_marker(
        tmp_path, selected_args, "selected-new", previous=selected_paths
    )

    selected_document = json.loads(Path(selected_paths[0]).read_text(encoding="utf-8"))
    assert (
        selected_document[GEN_KEYS.TASKS]["0"]["initial_database"]["marker"]
        == "selected-new"
    )
    assert read_generation_run_index(run_dir, require_files=False) == entries_before
    assert all(not path.exists() for path in unplanned_paths)


def test_normal_selected_persistence_rejects_missing_owned_target(tmp_path):
    run_dir = tmp_path / "gen" / "header"
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    tasks_path, info_path = map(Path, selected_paths)
    index_path = run_dir / "generation_run_index.json"
    info_before = info_path.read_bytes()
    index_before = index_path.read_bytes()
    tasks_path.unlink()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    assert not tasks_path.exists()
    assert info_path.read_bytes() == info_before
    assert index_path.read_bytes() == index_before


def test_normal_selected_persistence_rejects_symlink_without_reading_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    _parser, args = _build_generation_args(tmp_path)
    selected_paths = _persist_indexed_marker(tmp_path, args, "old")
    tasks_path, info_path = map(Path, selected_paths)
    outside = tmp_path / "outside-sentinel.json"
    outside.write_bytes(b"outside-sentinel")
    info_before = info_path.read_bytes()
    tasks_path.unlink()
    tasks_path.symlink_to(outside)
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path: Path):
        if path == tasks_path:
            raise AssertionError("selected symlink content was read")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    with pytest.raises(ValueError, match="regular|symlink"):
        _persist_indexed_marker(tmp_path, args, "new", previous=selected_paths)

    assert tasks_path.is_symlink()
    assert outside.read_bytes() == b"outside-sentinel"
    assert info_path.read_bytes() == info_before


@pytest.mark.asyncio
async def test_generation_handler_refuses_default_resume_without_matching_cost_sidecar(monkeypatch, tmp_path):
    import env.generation as generation_module

    parser, first_args = _build_generation_args(tmp_path, num_sequences=2)
    first_args.write_output_disable = True
    first_args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_make_sequence_generator_stub(
            [{}, generation_module.GenerationFailureException("resume later")]
        ),
    )

    with pytest.raises(generation_module.GenerationFailureException, match="resume later"):
        await generation_module.async_generation_handler(
            first_args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    for sidecar_path in _cost_records_dir(tmp_path).glob("*.json"):
        sidecar_path.unlink()

    resume_calls = {"count": 0}

    def _unexpected_sequence_generator(*_args, **_kwargs):
        resume_calls["count"] += 1
        return (
            [{}],
            {},
            [{}],
            [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
            [{}],
            [],
            [],
        )

    parser, resume_args = _build_generation_args(tmp_path, num_sequences=2)
    resume_args.write_output_disable = True
    resume_args.failure_mode = 0
    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_unexpected_sequence_generator,
    )

    with pytest.raises(generation_module.GenerationFailureException, match="no matching generation cost sidecar"):
        await generation_module.async_generation_handler(
            resume_args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    output_dir = tmp_path / "gen" / "header"
    encoded_arg_keys, _, _ = get_generation_arg_groups()
    important_args = {key: getattr(resume_args, key) for key in encoded_arg_keys}
    generation_state = read_generation_state(
        output_dir,
        resume_args.domain,
        resume_args.num_tasks_in_single_sequence,
        resume_args.num_sequences,
        important_args=important_args,
    )
    assert resume_calls["count"] == 0
    assert len(generation_state.tasks) == 1
    assert _load_cost_run_summaries(tmp_path) == []


@pytest.mark.asyncio
async def test_generation_handler_refuses_zero_task_default_resume_without_matching_cost_sidecar(monkeypatch, tmp_path):
    import env.generation as generation_module

    parser, args = _build_generation_args(tmp_path, num_sequences=2)
    args.write_output_disable = True
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    output_dir = tmp_path / "gen" / "header"
    write_generation_split_state(
        output_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"log_path": "log.txt", "start_time": 123.0, "status": "running"},
        tasks={},
        tasks_info={},
        indent_amount=args.indent_amount,
    )
    backfill_generation_run_index(output_dir)

    resume_calls = {"count": 0}

    def _unexpected_sequence_generator(*_args, **_kwargs):
        resume_calls["count"] += 1
        return (
            [{}],
            {},
            [{}],
            [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
            [{}],
            [],
            [],
        )

    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_unexpected_sequence_generator,
    )

    with pytest.raises(generation_module.GenerationFailureException, match="no matching generation cost sidecar"):
        await generation_module.async_generation_handler(
            args,
            parser,
            get_generation_arg_groups(),
            ["openai_api_key"],
        )

    assert resume_calls["count"] == 0
    assert _load_cost_run_summaries(tmp_path) == []


@pytest.mark.asyncio
async def test_generation_handler_preserves_historical_sidecar_totals_on_resume(monkeypatch, tmp_path):
    resumed_usage = [_canonical_generation_usage(4, 6)]

    def _sequence_generator_with_usage(*_args, **_kwargs):
        return (
            [{}],
            {},
            [{}],
            [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
            [{}],
            resumed_usage,
            [],
        )

    parser, args = _build_generation_args(tmp_path, num_sequences=2)
    args.write_output_disable = True
    args.failure_mode = 0
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    args_dict = {key: value for key, value in vars(args).items() if key not in {"openai_api_key", "key_file"}}
    tasks, tasks_info = _sample_canonical_resume_tasks()
    output_dir = tmp_path / "gen" / "header"
    start_time = 123.0
    write_generation_split_state(
        output_dir,
        parser=parser,
        args=args,
        encoded_arg_keys=encoded_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        args_dict=args_dict,
        info={"log_path": "log.txt", "start_time": start_time, "status": "running"},
        tasks=tasks,
        tasks_info=tasks_info,
        indent_amount=args.indent_amount,
    )
    backfill_generation_run_index(output_dir)
    write_cost_run_json(
        _costs_gen_dir(tmp_path),
        GenerationCostSummary.from_mapping(
            {
                "run_id": "persisted-run",
                "domain": args.domain,
                "status": "failed",
                "status_reason": "GenerationFailureException: previous failure",
                "num_tasks_in_single_sequence": args.num_tasks_in_single_sequence,
                "requested_sequences": 2,
                "completed_sequences": 1,
                "start_time": start_time,
                "end_time": 200.0,
                "primary_model": args.gpt_model,
                "planner_model": args.planner_model,
                "critic_model": args.critic_model,
                "models_used": ["unknown-model"],
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_cost_usd": 123.45,
                "cost_unavailable": True,
                "unavailable_models": ["unknown-model"],
                "usage_entries": [
                    {
                        "model": "unknown-model",
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                        "cost_usd": 123.45,
                        "cost_available": False,
                    }
                ],
                "per_model": {
                    "unknown-model": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                        "cost_usd": 123.45,
                        "cost_available": False,
                    }
                },
            }
        ),
    )

    generation_module = _configure_generation_handler_stubs(
        monkeypatch,
        tmp_path,
        sequence_generator=_sequence_generator_with_usage,
    )

    await generation_module.async_generation_handler(
        args,
        parser,
        get_generation_arg_groups(),
        ["openai_api_key"],
    )

    resumed_summaries = _load_cost_run_summaries(tmp_path)
    assert len(resumed_summaries) == 1
    assert resumed_summaries[0].run_id == "persisted-run"
    assert resumed_summaries[0].status == "completed"
    assert resumed_summaries[0].status_reason is None
    assert resumed_summaries[0].num_tasks_in_single_sequence == 1
    assert resumed_summaries[0].requested_sequences == 2
    assert resumed_summaries[0].completed_sequences == 2
    assert resumed_summaries[0].total_cost_usd > 123.45
    assert resumed_summaries[0].cost_unavailable is True
    assert resumed_summaries[0].unavailable_models == ("unknown-model",)
    assert resumed_summaries[0].prompt_tokens == 14
    assert resumed_summaries[0].completion_tokens == 11
    assert resumed_summaries[0].per_model["unknown-model"]["cost_usd"] == 123.45
    assert resumed_summaries[0].per_model["unknown-model"]["cost_available"] is False
    assert resumed_summaries[0].per_model[args.gpt_model]["prompt_tokens"] == 4
    assert resumed_summaries[0].per_model[args.gpt_model]["completion_tokens"] == 6


def test_read_gendata_errors_on_ambiguous_under_specified_lookup(tmp_path):
    parser, args = _build_generation_args(tmp_path)
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()
    output_dir = tmp_path / "gen" / "header"
    tasks, tasks_info = _sample_tasks()

    for dependency_option in ("required", "full"):
        current_args = parser.parse_args(
            [
                "--domain", "bank",
                "--num_tasks_in_single_sequence", "1",
                "--num_sequences", "1",
                "--dependency_option", dependency_option,
                "--data_dir", str(tmp_path),
                "--data_stage", "gen",
                "--data_header", "header",
                "--diagnostics_dir", str(tmp_path / "diagnostics"),
                "--metadata_dir", str(tmp_path / "metadata"),
            ]
        )
        args_dict = {key: value for key, value in vars(current_args).items() if key not in {"openai_api_key", "key_file"}}
        write_generation_split_state(
            output_dir,
            parser=parser,
            args=current_args,
            encoded_arg_keys=encoded_arg_keys,
            hidden_arg_keys=hidden_arg_keys,
            exposed_arg_keys=exposed_arg_keys,
            args_dict=args_dict,
            info={"status": "running"},
            tasks=tasks,
            tasks_info=tasks_info,
            indent_amount=current_args.indent_amount,
        )

    with pytest.raises(FileSearchError, match=r"more than one matches found"):
        read_gendata(
            output_dir,
            {"domain": args.domain},
            run_type="tasks",
            logger=logging.getLogger("testing.generation_run_persistence_test"),
        )
