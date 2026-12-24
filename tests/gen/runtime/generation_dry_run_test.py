import json
import copy
import gzip
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

import run_generation

from env.gen_helpers.generation_jobs import build_generation_stage_args_from_row
from env.gen_helpers.generation_persistence import persist_generation_state
from env.gen_helpers.generation_repair import RepairClassification
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION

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

    actual_dir_lock = lock_module.dir_lock

    def scoped_dir_lock(directory, *args, **kwargs):
        kwargs.setdefault("project_root", tmp_path.parent)
        return actual_dir_lock(directory, *args, **kwargs)

    monkeypatch.setattr(data_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(dry_run_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(index_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(lock_module, "dir_lock", scoped_dir_lock)
    monkeypatch.setattr(persistence_module, "dir_lock", scoped_dir_lock)

def test_diagnostic_catalog_has_exact_codes_labels_and_policy_partition():
    from env.gen_helpers.generation_diagnostics import (
        DETERMINISTIC_REPAIR_ISSUE_CODES,
        FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
        GENERATION_DIAGNOSTIC_LABELS,
        SCENARIO_REGENERATION_ISSUE_CODES,
        TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
        UNAVAILABLE_OR_ERROR_ISSUE_CODES,
    )

    expected_labels = {
        "GENERATION_RUN_UNAVAILABLE": "generation run unavailable",
        "GENERATION_RECOVERY_REQUIRED": "generation recovery required",
        "INVALID_RUN_FILE": "invalid run file",
        "INVALID_SEQUENCE_ID": "invalid sequence ID",
        "UNEXPECTED_SEQUENCE": "unexpected sequence",
        "ORPHAN_TASK_INFO_SEQUENCE": "orphan task-info sequence",
        "MISSING_SEQUENCE": "missing sequence",
        "MISSING_TASK_INFO_SEQUENCE": "missing task-info sequence",
        "MISSING_SEQUENCE_FIELD": "missing sequence field",
        "INVALID_SEQUENCE_FIELD": "invalid sequence field",
        "SEQUENCE_LENGTH_MISMATCH": "sequence length mismatch",
        "ORIGINAL_DEPENDENCY_DRIFT": "authored dependency drift",
        "DEPENDENCY_NOT_SELECTABLE": "dependency not selectable",
        "DEPENDENCY_GROUP_INCOMPATIBLE": "dependency-group incompatibility",
        "EXPANDED_DEPENDENCY_DRIFT": "expanded dependency drift",
        "TASK_INFO_DRIFT": "task-info drift",
        "INITIAL_DATABASE_FORMAT_INVALID": "invalid initial-database format",
        "INITIAL_DATABASE_FILTER_REJECTED": "initial-database filter rejection",
        "DEPENDENCY_PARAMETERS_FORMAT_INVALID": (
            "invalid dependency-parameter format"
        ),
        "DEPENDENCY_PARAMETERS_FILTER_REJECTED": (
            "dependency-parameter filter rejection"
        ),
        "SEQUENCE_FILTER_REJECTED": "sequence-filter rejection",
        "SEQUENCE_STATE_FILTER_REJECTED": "sequence-state filter rejection",
        "USER_KNOWN_FORMAT_INVALID": "invalid user-known format",
        "USER_KNOWN_FILTER_REJECTED": "user-known filter rejection",
        "SEMANTIC_REPLAY_ERROR": "semantic replay error",
        "SEMANTIC_REPLAY_MISMATCH": "semantic replay mismatch",
        "SEQUENCE_SUFFIX_FILTER_REJECTED": "sequence-suffix filter rejection",
        "DERIVED_OUTPUT_INVALID": "invalid derived output",
        "VALIDATION_CONTEXT_ERROR": "validation-context error",
        "VALIDATION_LAYER_ERROR": "validation-layer error",
        "PASS": "pass",
    }
    issue_codes = set(expected_labels) - {"PASS"}
    policy_sets = (
        DETERMINISTIC_REPAIR_ISSUE_CODES,
        SCENARIO_REGENERATION_ISSUE_CODES,
        TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES,
        FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES,
        UNAVAILABLE_OR_ERROR_ISSUE_CODES,
    )

    assert GENERATION_DIAGNOSTIC_LABELS == expected_labels
    assert DETERMINISTIC_REPAIR_ISSUE_CODES == {
        "ORIGINAL_DEPENDENCY_DRIFT",
        "EXPANDED_DEPENDENCY_DRIFT",
        "TASK_INFO_DRIFT",
    }
    assert SCENARIO_REGENERATION_ISSUE_CODES == {
        "INITIAL_DATABASE_FORMAT_INVALID",
        "INITIAL_DATABASE_FILTER_REJECTED",
        "DEPENDENCY_PARAMETERS_FORMAT_INVALID",
        "DEPENDENCY_PARAMETERS_FILTER_REJECTED",
        "SEQUENCE_STATE_FILTER_REJECTED",
        "USER_KNOWN_FORMAT_INVALID",
        "USER_KNOWN_FILTER_REJECTED",
        "SEMANTIC_REPLAY_MISMATCH",
        "DERIVED_OUTPUT_INVALID",
    }
    assert TERMINAL_REPAIR_UNAVAILABLE_ISSUE_CODES == {
        "DEPENDENCY_GROUP_INCOMPATIBLE",
    }
    assert FROZEN_BLUEPRINT_TERMINAL_ISSUE_CODES == {
        "SEQUENCE_FILTER_REJECTED",
        "SEQUENCE_SUFFIX_FILTER_REJECTED",
    }
    assert set().union(*policy_sets) == issue_codes
    assert sum(map(len, policy_sets)) == len(issue_codes)


def test_diagnostic_context_is_json_safe_and_plan_captures_structured_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from env.gen_helpers import generation_dry_run as dry_run_module

    issue = dry_run_module.GenerationValidationIssue(
        "SEQUENCE_STATE_FILTER_REJECTED",
        "the progressive sequence state was rejected",
        context={
            "step_indices": (0, 1),
            "responsible_action": "sample_action",
            "state_position": "final",
        },
    )
    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )
    monkeypatch.setattr(
        dry_run_module, "_build_validation_context", lambda _args: Namespace(replay_traces={})
    )
    monkeypatch.setattr(
        dry_run_module,
        "SEQUENCE_VALIDATION_LAYERS",
        ((lambda *_args: issue),),
    )

    plan = dry_run_module.build_generation_dry_run_plan(
        Namespace(num_sequences=1), snapshot
    )

    assert issue.render() == (
        "SEQUENCE_STATE_FILTER_REJECTED: the progressive sequence state was rejected"
    )
    assert plan.sequence_results == {"0": issue.render()}
    assert plan.sequence_diagnostics == {
        "0": {
            "code": "SEQUENCE_STATE_FILTER_REJECTED",
            "explanation": "the progressive sequence state was rejected",
            "context": {
                "step_indices": [0, 1],
                "responsible_action": "sample_action",
                "state_position": "final",
            },
        }
    }
    assert json.loads(json.dumps(plan.sequence_diagnostics)) == plan.sequence_diagnostics


@pytest.mark.parametrize(
    "context",
    [
        {1: "integer", "1": "string"},
        {"nested": {1: "integer", "1": "string"}},
    ],
    ids=["top-level-collision", "nested-collision"],
)
def test_diagnostic_context_rejects_non_string_object_keys(context: Any):
    from env.gen_helpers.generation_dry_run import GenerationValidationIssue

    with pytest.raises(TypeError, match="context must be JSON-safe"):
        GenerationValidationIssue(
            "SEQUENCE_STATE_FILTER_REJECTED", "rejected", context=context
        )


def _valid_sequence_payload():
    dep = ["single", "sample_constraint", {"account_id": "account_id"}]
    return {
        GEN_KEYS.USER_GOAL_LIST: ["sample_action"],
        GEN_KEYS.SEQ_SEED: "sequence-seed",
        GEN_KEYS.USER_KNOWN_LIST: [{"account_id": "A1"}],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {"sample_action": dep},
        GEN_KEYS.ACTION_DEPENDENCIES: {"sample_action": dep},
        GEN_KEYS.INITIAL_DATABASE: {"accounts": {}},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
        GEN_KEYS.SIMULATED_USER_PROMPT_LIST: ["prompt"],
        GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST: ["one round"],
    }


def _valid_sequence_info():
    return {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: {
            "key": "identity",
            "step_keys": [["sample_action", None, 1, []]],
            "constraint_results": [{}],
        },
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [
            {"action_index": 0, "action": "sample_action", "fields": []}
        ],
    }


def _snapshot(tmp_path: Path, tasks: dict, tasks_info: dict):
    from env.gen_helpers.generation_dry_run import (
        GenerationRunPair,
        GenerationRunPairSnapshot,
    )
    from env.misc_helpers.arg_encoding import LoadedRun

    task_path = tmp_path / "selected_tasks.json"
    info_path = tmp_path / "selected_tasks_info.json"
    args = {"domain": "bank", "num_sequences": 3, "dependency_option": "random"}
    task_doc = {
        GEN_KEYS.ARGS: args,
        GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS, "status": "completed"},
        GEN_KEYS.TASKS: tasks,
    }
    info_doc = {
        GEN_KEYS.ARGS: args,
        GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO, "status": "completed"},
        GEN_KEYS.TASKS_INFO: tasks_info,
    }
    pair = GenerationRunPair(task_path, info_path, "scope")
    return GenerationRunPairSnapshot(
        pair,
        LoadedRun(task_path, task_doc, args, GEN_KEYS.RUN_TYPE_TASKS),
        LoadedRun(info_path, info_doc, args, GEN_KEYS.RUN_TYPE_TASKS_INFO),
    )


def _valid_repair_outcome_metadata():
    return {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "complete",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: ["0"],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: ["1", "2"],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {},
    }


def _generation_job(tmp_path: Path, **overrides):
    row = {
        "data_dir": str(tmp_path),
        "data_stage": "gen",
        "domain": "bank",
        "num_tasks_in_single_sequence": 3,
        "num_sequences": 3,
        "generation_type": "legacy",
        "gpt_model": "gpt-5-nano",
        "openai_api_key": "test-key",
    }
    row.update(overrides)
    return build_generation_stage_args_from_row(row)


def _write_pair(job, *, task_args=None, info_args=None):
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key

    args, parser, arg_groups, _sensitive = job
    run_dir = Path(args.data_dir) / args.data_stage / args.data_header
    embedded_args = {
        key: value for key, value in vars(args).items() if key not in set(arg_groups[1])
    }
    tasks_path, info_path = persist_generation_state(
        data_dir=str(run_dir),
        write_output_bool=True,
        parser=parser,
        args=args,
        encoded_arg_keys=arg_groups[0],
        hidden_arg_keys=arg_groups[1],
        exposed_arg_keys=arg_groups[2],
        args_dict=task_args or embedded_args,
        generation_run_info={"status": "running"},
        task_counter=0,
        requested_task_sequences=args.num_sequences,
        seen_sequence_keys=set(),
        tasks={},
        tasks_info={},
        prev_tasks_path_str=None,
        prev_tasks_info_path_str=None,
        logger=__import__("logging").getLogger("test.generation_dry_run"),
    )
    assert tasks_path is not None and info_path is not None
    if info_args is not None:
        document = json.loads(Path(info_path).read_text(encoding="utf-8"))
        document[GEN_KEYS.ARGS] = info_args
        Path(info_path).write_text(json.dumps(document), encoding="utf-8")
    identity_key = build_generation_run_identity_key(vars(args))
    return run_dir, Path(tasks_path), Path(info_path), identity_key

def _use_direct_pair_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    from env.gen_helpers import generation_persistence as persistence_module

    def publish_pair_without_transaction(**transaction):
        run_dir = Path(transaction["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir.joinpath(transaction["tasks_filename"]).write_bytes(
            transaction["tasks_bytes"]
        )
        run_dir.joinpath(transaction["tasks_info_filename"]).write_bytes(
            transaction["tasks_info_bytes"]
        )
        run_dir.joinpath("generation_run_index.json").write_bytes(
            transaction["index_bytes"]
        )

    monkeypatch.setattr(
        persistence_module,
        "_recover_generation_pair_transaction_locked",
        lambda _run_dir: False,
    )
    monkeypatch.setattr(
        persistence_module,
        "_persist_pair_transaction_locked",
        publish_pair_without_transaction,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("generation_type", ["legacy", "future_aware", "interactive"])
async def test_direct_dry_run_front_controller_is_pure_and_returns_shared_report(
    tmp_path: Path, monkeypatch, generation_type: str
):
    from env import generation as generation_module
    from env import generation_interactive as generation_interactive_module
    from env.gen_helpers import generation_persistence
    from env.misc_helpers.pipeline_progress_display import ProgressReport

    overrides = {"generation_type": generation_type}
    if generation_type == "future_aware":
        overrides.update(
            planner_model="gpt-5-nano",
            critic_model="gpt-5-nano",
        )
    job = _generation_job(tmp_path, **overrides)
    _write_pair(job)
    args, parser, arg_groups, sensitive = job
    args.dry_run = True
    args.display_dry_run_report = False
    args.api_keys = {}

    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run crossed the side-effect boundary")

    async def async_forbidden(*_args, **_kwargs):
        forbidden()

    monkeypatch.setattr(run_generation, "async_generation_handler", async_forbidden)
    monkeypatch.setattr(
        run_generation, "async_generation_handler_interactive", async_forbidden
    )
    monkeypatch.setattr(generation_module, "setup_generation_diagnostics", forbidden)
    monkeypatch.setattr(generation_module, "build_generation_llm_handler", forbidden)
    monkeypatch.setattr(generation_module, "setup_generation_cost_tracking", forbidden)
    monkeypatch.setattr(generation_module, "GenerationPersistenceManager", forbidden)
    monkeypatch.setattr(generation_module, "tqdm", forbidden)
    monkeypatch.setattr(
        generation_interactive_module, "resolve_generation_diagnostics_identity", forbidden
    )
    monkeypatch.setattr(generation_interactive_module, "InteractiveRuntime", forbidden)
    monkeypatch.setattr(generation_interactive_module, "InteractiveEventLogger", forbidden)
    monkeypatch.setattr(generation_persistence, "persist_generation_state", forbidden)
    monkeypatch.setattr(generation_persistence, "persist_generation_cost_state", forbidden)

    report = await run_generation.async_dispatch_generation_handler(
        args, parser, arg_groups, sensitive
    )

    assert isinstance(report, ProgressReport)
    assert report.status == "pending"
    assert report.summary_counts == {
        "checked_sequences": 3,
        "passed_sequences": 0,
        "pending_sequences": 3,
    }


def test_indexed_snapshot_read_cleans_ephemeral_runtime_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot
    from env.misc_helpers.lock_manager import RuntimeLayout

    _use_direct_pair_persistence(monkeypatch)
    job = _generation_job(tmp_path)
    run_dir, *_ = _write_pair(job)
    layout = RuntimeLayout.for_project(tmp_path.parent)
    lock_path = layout.get_resource_lock_path(run_dir)
    assert not (run_dir / ".runs.lock").exists()

    load_generation_run_pair_snapshot(*job[:3])

    assert layout.registry_mutex_path.is_file()
    assert not lock_path.exists()
    assert not tuple(layout.invocations_dir.glob("*.json"))
    assert not tuple(layout.sessions_dir.glob("*.json"))
    assert not (run_dir / ".runs.lock").exists()


def test_descriptor_relative_snapshot_load_stays_on_opened_run_after_path_swap(
    tmp_path: Path,
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    job = _generation_job(tmp_path)
    run_dir, tasks_path, info_path, _identity = _write_pair(job)
    args, parser, arg_groups, _sensitive = job
    with GenerationDirectoryHandles.open(
        args.data_dir, args.data_stage, args.data_header
    ) as directories:
        original_gen = Path(args.data_dir) / "gen-original"
        (Path(args.data_dir) / args.data_stage).rename(original_gen)
        replacement_run = Path(args.data_dir) / args.data_stage / args.data_header
        replacement_run.mkdir(parents=True)
        (replacement_run / tasks_path.name).write_text("{}", encoding="utf-8")
        (replacement_run / info_path.name).write_text("{}", encoding="utf-8")

        snapshot = load_generation_run_pair_snapshot(
            args, parser, arg_groups, directory_handles=directories
        )

    assert snapshot.tasks_run.document[GEN_KEYS.TASKS] == {}
    assert snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO] == {}


def test_descriptor_relative_snapshot_load_stays_on_independently_opened_selected_run(
    tmp_path: Path,
) -> None:
    from env.gen_helpers.generation_directory_handles import GenerationDirectoryHandles
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    job = _generation_job(tmp_path)
    run_dir, tasks_path, info_path, _identity = _write_pair(job)
    args, parser, arg_groups, _sensitive = job
    with GenerationDirectoryHandles.open(
        args.data_dir, args.data_stage, args.data_header
    ) as directories:
        original_run = run_dir.with_name(f"{run_dir.name}-original")
        run_dir.rename(original_run)
        run_dir.mkdir()
        (run_dir / tasks_path.name).write_text("not selected", encoding="utf-8")
        (run_dir / info_path.name).write_text("not selected", encoding="utf-8")

        snapshot = load_generation_run_pair_snapshot(
            args, parser, arg_groups, directory_handles=directories
        )

    assert snapshot.pair.task_path == tasks_path
    assert snapshot.pair.task_info_path == info_path
    assert snapshot.tasks_run.document[GEN_KEYS.TASKS] == {}
    assert snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO] == {}


def test_indexed_snapshot_read_does_not_require_preexisting_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from env.gen_helpers.generation_dry_run import load_generation_run_pair_snapshot

    _use_direct_pair_persistence(monkeypatch)
    job = _generation_job(tmp_path)
    run_dir, *_ = _write_pair(job)
    lock_path = run_dir / ".runs.lock"
    assert not lock_path.exists()

    snapshot = load_generation_run_pair_snapshot(*job[:3])

    assert snapshot.pair.task_path.parent == run_dir
    assert not lock_path.exists()


@pytest.mark.parametrize(
    "resolver_error",
    [
        ValueError(
            "embedded identity secret-token disagrees at "
            "/private/sensitive/generation_run_index.json digest=attacker-digest"
        ),
        FileNotFoundError(
            "platform says /Users/private/run/.runs.lock is absent for evil_tasks.json"
        ),
        RuntimeError(
            "symlink loop under /private/hostile/run leaked-secret-runtime"
        ),
        RecursionError(
            "hostile nested JSON at /Users/private/run leaked-secret-recursion"
        ),
    ],
)
def test_direct_dry_run_sanitizes_index_resolution_failures(
    monkeypatch, resolver_error: Exception
):
    from env.gen_helpers import generation_dry_run
    from env.misc_helpers.pipeline_progress_display import format_progress_report

    def fail_resolution(*_args, **_kwargs):
        raise resolver_error

    monkeypatch.setattr(
        generation_dry_run, "load_generation_run_pair_snapshot", fail_resolution
    )
    args = Namespace(num_sequences=1, display_dry_run_report=False)

    report = run_generation.run_generation_dry_run(
        args, __import__("argparse").ArgumentParser(), (["num_sequences"], [], [])
    )
    rendered = "\n".join(format_progress_report(report))

    stable_reason = (
        "GENERATION_RUN_UNAVAILABLE: indexed generation run could not be safely resolved"
    )
    assert report.status == "unavailable"
    assert report.summary_reason == stable_reason
    assert report.body_lines == [stable_reason]
    assert "secret-token" not in rendered
    assert "attacker-digest" not in rendered
    assert "/private/" not in rendered
    assert "/Users/" not in rendered
    assert "evil_tasks.json" not in rendered


@pytest.mark.parametrize("evidence_kind", ["live_manifest", "orphan_temp"])
def test_direct_dry_run_reports_pending_transaction_as_recovery_required(
    tmp_path: Path, evidence_kind: str
):
    from env.gen_helpers import generation_persistence

    job = _generation_job(tmp_path)
    run_dir, *_ = _write_pair(job)
    manifest_path = (
        run_dir / generation_persistence.PAIR_TRANSACTION_MANIFEST_FILENAME
        if evidence_kind == "live_manifest"
        else run_dir / ".generation-pair-manifest-invalid.tmp"
    )
    manifest_path.write_bytes(b"malformed pending transaction evidence")
    before = {
        str(path.relative_to(tmp_path)): (
            "symlink",
            str(path.readlink()),
        )
        if path.is_symlink()
        else ("directory", None)
        if path.is_dir()
        else ("file", path.read_bytes())
        for path in sorted(tmp_path.rglob("*"))
    }

    report = run_generation.run_generation_dry_run(*job[:3])

    stable_reason = (
        "GENERATION_RECOVERY_REQUIRED: pending generation pair transaction "
        "requires normal-mode recovery"
    )
    assert report.status == "unavailable"
    assert report.summary_reason == stable_reason
    assert report.body_lines == [stable_reason]
    after = {
        str(path.relative_to(tmp_path)): (
            "symlink",
            str(path.readlink()),
        )
        if path.is_symlink()
        else ("directory", None)
        if path.is_dir()
        else ("file", path.read_bytes())
        for path in sorted(tmp_path.rglob("*"))
    }
    assert after == before


def test_resolver_selects_only_the_canonical_task_and_info_pair(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import (
        GenerationRunPair,
        resolve_generation_run_pair,
    )

    job = _generation_job(tmp_path)
    run_dir, tasks_path, info_path, identity = _write_pair(job)

    pair = resolve_generation_run_pair(*job[:3])

    assert pair == GenerationRunPair(
        task_path=tasks_path,
        task_info_path=info_path,
        scope_id=f"{run_dir.resolve()}|{identity.digest}",
    )


def test_resolver_does_not_scan_sibling_generation_files(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    job = _generation_job(tmp_path)
    run_dir, tasks_path, info_path, _identity = _write_pair(job)
    (run_dir / "unrelated_tasks.json").write_text("not json", encoding="utf-8")
    nested = run_dir / "unrelated"
    nested.mkdir()
    (nested / "also_bad_tasks_info.json").write_text("{", encoding="utf-8")

    pair = resolve_generation_run_pair(*job[:3])

    assert pair.task_path == tasks_path
    assert pair.task_info_path == info_path


def test_resolver_rejects_a_missing_canonical_tasks_file(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    job = _generation_job(tmp_path)
    _run_dir, tasks_path, _info_path, _identity = _write_pair(job)
    tasks_path.unlink()

    with pytest.raises(FileNotFoundError, match="generation tasks file"):
        resolve_generation_run_pair(*job[:3])


def test_resolver_rejects_a_missing_task_info_sibling(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    job = _generation_job(tmp_path)
    _run_dir, _tasks_path, info_path, _identity = _write_pair(job)
    info_path.unlink()

    with pytest.raises(FileNotFoundError, match="task-info sibling"):
        resolve_generation_run_pair(*job[:3])


@pytest.mark.parametrize(
    ("field", "alternate"),
    [
        ("domain", "dmv"),
        ("num_sequences", 9),
        ("goal_selection_exponent", -1.0),
        ("generation_model", "model-beta"),
        ("seed", 91),
        ("temperature", 0.9),
        ("planner_max_retries", 8),
        ("generation_limit_task", 11),
        ("failure_mode", 2),
        ("manual_task_dir", "alternate-manual"),
        ("enforce_semantic_constraint_groups", False),
    ],
)
def test_resolver_rejects_embedded_identity_disagreement(
    tmp_path: Path, field: str, alternate: object
):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    job = (
        _generation_job(
            tmp_path,
            generation_type="future_aware",
            planner_model="gpt-5-nano",
            critic_model="gpt-5-nano",
        )
        if field == "planner_max_retries"
        else _generation_job(tmp_path)
    )
    args, _parser, arg_groups, _sensitive = job
    mismatched_args = dict(vars(args))
    mismatched_args[field] = alternate
    _write_pair(job, info_args=mismatched_args)

    with pytest.raises(ValueError, match="embedded generation identity"):
        resolve_generation_run_pair(*job[:3])


def test_context_dependent_model_ordinals_resolve_through_index(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    alpha = _generation_job(
        tmp_path,
        generation_type="future_aware",
        generation_model="model-alpha",
        planner_model="model-alpha-planner",
        critic_model="model-alpha-critic",
    )
    beta = _generation_job(
        tmp_path,
        generation_type="future_aware",
        generation_model="model-beta",
        planner_model="model-beta-planner",
        critic_model="model-beta-critic",
    )
    _alpha_dir, alpha_tasks, _alpha_info, _ = _write_pair(alpha)
    _beta_dir, beta_tasks, _beta_info, _ = _write_pair(beta)

    assert alpha_tasks.name != beta_tasks.name
    assert resolve_generation_run_pair(*alpha[:3]).task_path == alpha_tasks
    assert resolve_generation_run_pair(*beta[:3]).task_path == beta_tasks


def test_index_tracks_existing_pair_when_new_model_reorders_writer_ordinals(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    zeta = _generation_job(
        tmp_path,
        generation_type="future_aware",
        generation_model="model-zeta",
        planner_model="model-zeta-planner",
        critic_model="model-zeta-critic",
    )
    alpha = _generation_job(
        tmp_path,
        generation_type="future_aware",
        generation_model="model-alpha",
        planner_model="model-alpha-planner",
        critic_model="model-alpha-critic",
    )
    _write_pair(zeta)
    _write_pair(alpha)

    assert resolve_generation_run_pair(*zeta[:3]).task_path.is_file()
    assert resolve_generation_run_pair(*alpha[:3]).task_path.is_file()


def test_missing_or_corrupt_index_fails_without_runtime_scan(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair
    from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME

    job = _generation_job(tmp_path)
    run_dir, _tasks, _info, _ = _write_pair(job)
    index_path = run_dir / GENERATION_RUN_INDEX_FILENAME
    index_path.unlink()
    (run_dir / "unrelated_tasks.json").write_text("not json", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="generation run index"):
        resolve_generation_run_pair(*job[:3])

    index_path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="generation run index"):
        resolve_generation_run_pair(*job[:3])


def test_resolver_rejects_run_type_but_ignores_nonsemantic_pair_arg_difference(tmp_path: Path):
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair

    job = _generation_job(tmp_path)
    _run_dir, tasks_path, info_path, _ = _write_pair(job)
    info_doc = json.loads(info_path.read_text(encoding="utf-8"))
    info_doc[GEN_KEYS.INFO][GEN_KEYS.RUN_TYPE] = GEN_KEYS.RUN_TYPE_TASKS
    info_path.write_text(json.dumps(info_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="run type"):
        resolve_generation_run_pair(*job[:3])

    info_doc[GEN_KEYS.INFO][GEN_KEYS.RUN_TYPE] = GEN_KEYS.RUN_TYPE_TASKS_INFO
    task_doc = json.loads(tasks_path.read_text(encoding="utf-8"))
    task_doc[GEN_KEYS.ARGS]["indent_amount"] = 7
    tasks_path.write_text(json.dumps(task_doc), encoding="utf-8")
    info_path.write_text(json.dumps(info_doc), encoding="utf-8")
    assert resolve_generation_run_pair(*job[:3]).task_path == tasks_path

def test_indexed_reader_waits_for_migrating_writer_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from env.gen_helpers import generation_persistence as persistence_module
    from env.gen_helpers.generation_dry_run import resolve_generation_run_pair
    from env.gen_helpers.generation_run_index import (
        GenerationRunIndexEntry,
        _publish_generation_run_index_locked,
        read_generation_run_index,
    )
    from env.misc_helpers.lock_manager import dir_lock

    def publish_pair_without_transaction(**transaction):
        run_dir = Path(transaction["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir.joinpath(transaction["tasks_filename"]).write_bytes(
            transaction["tasks_bytes"]
        )
        run_dir.joinpath(transaction["tasks_info_filename"]).write_bytes(
            transaction["tasks_info_bytes"]
        )
        run_dir.joinpath("generation_run_index.json").write_bytes(
            transaction["index_bytes"]
        )

    monkeypatch.setattr(
        persistence_module,
        "_recover_generation_pair_transaction_locked",
        lambda _run_dir: False,
    )
    monkeypatch.setattr(
        persistence_module,
        "_persist_pair_transaction_locked",
        publish_pair_without_transaction,
    )
    job = _generation_job(tmp_path)
    run_dir, tasks_path, info_path, _identity = _write_pair(job)
    writer_locked = threading.Event()
    finish_writer = threading.Event()
    reader_done = threading.Event()

    def migrate_pair():
        with dir_lock(run_dir, project_root=tmp_path.parent):
            [entry] = read_generation_run_index(run_dir, require_files=False)
            writer_locked.set()
            finish_writer.wait(timeout=2)
            new_tasks = run_dir / f"migrated_{tasks_path.name}"
            new_info = run_dir / f"migrated_{info_path.name}"
            tasks_path.rename(new_tasks)
            info_path.rename(new_info)
            _publish_generation_run_index_locked(
                run_dir,
                [GenerationRunIndexEntry(entry.identity, new_tasks.name, new_info.name)],
            )

    def read_pair():
        pair = resolve_generation_run_pair(*job[:3])
        reader_done.set()
        return pair

    with ThreadPoolExecutor(max_workers=2) as executor:
        writer = executor.submit(migrate_pair)
        assert writer_locked.wait(timeout=1)
        reader = executor.submit(read_pair)
        assert not reader_done.wait(timeout=0.05)
        finish_writer.set()
        writer.result(timeout=2)
        pair = reader.result(timeout=2)

    assert pair.task_path.name.startswith("migrated_")

def test_dry_run_validates_expected_hex_ids_in_numeric_order(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_diagnostics import int_to_hex_counter

    payload = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    expected_ids = [int_to_hex_counter(index, 16) for index in range(16)]
    tasks = {task_id: copy.deepcopy(payload) for task_id in reversed(expected_ids)}
    tasks_info = {task_id: copy.deepcopy(task_info) for task_id in expected_ids}
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    visited: list[str] = []

    def pass_layer(_args, sequence_id, _task, _task_info, _context):
        visited.append(sequence_id)
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (pass_layer,))
    args = Namespace(domain="bank", num_sequences=16, dependency_option="random")

    plan = generation_dry_run.build_generation_dry_run_plan(args, snapshot)

    assert plan.sequence_results == {task_id: "PASS" for task_id in expected_ids}
    assert visited == expected_ids


@pytest.mark.parametrize(
    ("extra_id", "in_tasks", "in_info", "expected_code"),
    [
        ("bad", True, True, "INVALID_SEQUENCE_ID"),
        ("A", True, True, "UNEXPECTED_SEQUENCE"),
        ("A", False, True, "ORPHAN_TASK_INFO_SEQUENCE"),
    ],
)
def test_extra_sequence_id_is_authoritative_run_pending_work(
    tmp_path: Path,
    monkeypatch,
    extra_id: str,
    in_tasks: bool,
    in_info: bool,
    expected_code: str,
):
    from env.gen_helpers import generation_dry_run
    from env.misc_helpers.pipeline_progress_display import build_generation_progress_report

    tasks = {"0": _valid_sequence_payload()}
    tasks_info = {"0": _valid_sequence_info()}
    if in_tasks:
        tasks[extra_id] = _valid_sequence_payload()
    if in_info:
        tasks_info[extra_id] = _valid_sequence_info()
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    monkeypatch.setattr(generation_dry_run, "_build_validation_context", lambda _args: Namespace())
    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", ())

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    expected_reason = plan.sequence_results[extra_id]
    assert expected_reason.startswith(expected_code)
    assert plan.sequence_results["0"] == "PASS"
    assert plan.has_pending_work is True
    assert plan.status == "pending"
    assert plan.pending_run_reasons == [expected_reason]
    assert plan.num_pending_sequences == 0

    report = build_generation_progress_report(
        {"num_sequences": 1},
        str(snapshot.pair.task_path),
        str(snapshot.pair.task_info_path),
        plan,
    )
    assert report.status == "pending"
    assert report.summary_counts["pending_sequences"] == 1
    assert sum(line == f"Task {extra_id}: FAIL — {expected_code}" for line in report.body_lines) == 1


@pytest.mark.parametrize(
    ("first_layer", "expected_code"),
    [
        (0, "MISSING_SEQUENCE_FIELD"),
        (1, "ORIGINAL_DEPENDENCY_DRIFT"),
        (2, "EXPANDED_DEPENDENCY_DRIFT"),
        (3, "TASK_INFO_DRIFT"),
        (4, "USER_KNOWN_FORMAT_INVALID"),
        (5, "SEMANTIC_REPLAY_MISMATCH"),
        (6, "DERIVED_OUTPUT_INVALID"),
    ],
)
def test_dry_run_emits_only_first_issue_per_sequence(
    tmp_path: Path, monkeypatch, first_layer: int, expected_code: str
):
    from env.gen_helpers import generation_dry_run

    tasks = {task_id: _valid_sequence_payload() for task_id in ("0", "1", "2")}
    tasks_info = {task_id: _valid_sequence_info() for task_id in ("0", "1", "2")}
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    calls: list[int] = []

    def layer(index):
        def validate(_args, sequence_id, _task, _task_info, _context):
            calls.append(index)
            if sequence_id == "1" and index >= first_layer:
                return generation_dry_run.GenerationValidationIssue(
                    expected_code if index == first_layer else "LOWER_PRIORITY",
                    f"layer {index}",
                )
            return None
        return validate

    monkeypatch.setattr(
        generation_dry_run,
        "SEQUENCE_VALIDATION_LAYERS",
        tuple(layer(index) for index in range(7)),
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    assert plan.sequence_results["1"].startswith(expected_code)
    assert "LOWER_PRIORITY" not in plan.sequence_results["1"]
    if first_layer + 1 < 7:
        assert calls.count(first_layer + 1) == 2  # unaffected sequences continue deeper


def test_dry_run_reports_pair_completeness_before_sequence_layers(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload(), "2": _valid_sequence_payload(), "F": {}, "bad": {}},
        {"0": _valid_sequence_info(), "1": _valid_sequence_info(), "2": _valid_sequence_info()},
    )
    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", ())

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    assert plan.sequence_results["0"] == "PASS"
    assert plan.sequence_results["1"].startswith("MISSING_SEQUENCE")
    assert plan.sequence_results["bad"].startswith("INVALID_SEQUENCE_ID")
    assert plan.sequence_results["F"].startswith("UNEXPECTED_SEQUENCE")


def test_dry_run_plan_renders_through_shared_generation_report_without_replay_trace(
    tmp_path: Path, monkeypatch
):
    from env.gen_helpers import generation_dry_run
    from env.misc_helpers.pipeline_progress_display import build_generation_progress_report

    snapshot = _snapshot(
        tmp_path,
        {task_id: _valid_sequence_payload() for task_id in ("0", "1", "2")},
        {task_id: _valid_sequence_info() for task_id in ("0", "1", "2")},
    )

    def fail_one(_args, sequence_id, _task, _task_info, context):
        context.replay_traces[sequence_id] = ("large immutable trace",)
        if sequence_id == "1":
            return generation_dry_run.GenerationValidationIssue(
                "ORIGINAL_DEPENDENCY_DRIFT", "refund dependency changed"
            )
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (fail_one,))
    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    report = build_generation_progress_report(
        {"num_sequences": 3},
        str(snapshot.pair.task_path),
        str(snapshot.pair.task_info_path),
        plan,
    )

    assert plan.get_sequence_status("0") == "PASS"
    assert plan.get_sequence_status("1") == "FAIL"
    assert report.body_lines == [
        "selected_tasks.json:",
        "2 pass",
        "1 authored dependency drift",
        "Task 1: FAIL — ORIGINAL_DEPENDENCY_DRIFT",
        "refund dependency changed",
        "---",
    ]
    assert all("large immutable trace" not in line for line in report.body_lines)


def test_semantic_trace_records_bound_action_result_and_post_state():
    from env.gen_helpers.task_verification import SemanticReplayTrace, append_semantic_replay_trace

    trace = SemanticReplayTrace()
    database = {"orders": {"O1": {"status": "returned"}}}
    append_semantic_replay_trace(
        trace,
        step_index=2,
        action="return_item",
        parameters={"order_id": "O1"},
        result=True,
        database=database,
    )
    database["orders"]["O1"]["status"] = "changed-after-capture"

    [entry] = trace.entries
    assert entry.action == "return_item"
    assert entry.parameters == {"order_id": "O1"}
    assert entry.result is True
    assert entry.post_database["orders"]["O1"]["status"] == "returned"


def test_semantic_trace_evidence_is_recursively_immutable():
    from env.gen_helpers.task_verification import SemanticReplayTrace, append_semantic_replay_trace

    trace = SemanticReplayTrace()
    append_semantic_replay_trace(
        trace,
        step_index=0,
        action="return_item",
        parameters={"items": ["shirt"], "metadata": {"order_id": "O1"}},
        result={"accepted": True, "ids": ["R1"]},
        database={"orders": {"O1": {"returns": ["shirt"]}}},
    )

    [entry] = trace.entries
    with pytest.raises(TypeError):
        entry.parameters["metadata"]["order_id"] = "O2"
    with pytest.raises(AttributeError):
        entry.parameters["items"].append("pants")
    with pytest.raises(TypeError):
        entry.result["accepted"] = False
    with pytest.raises(TypeError):
        entry.post_database["orders"]["O1"]["returns"][0] = "pants"


def test_planner_surfaces_sequence_replay_trace(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.task_verification import (
        SemanticReplayTrace,
        append_semantic_replay_trace,
    )

    context = Namespace(replay_traces={})

    def trace_layer(_args, sequence_id, _task, _task_info, layer_context):
        trace = SemanticReplayTrace()
        append_semantic_replay_trace(
            trace,
            step_index=0,
            action="prerequisite_action",
            parameters={"account_id": "A1"},
            result=True,
            database={"accounts": {"A1": {"ready": True}}},
        )
        layer_context.replay_traces[sequence_id] = tuple(trace.entries)
        return None

    monkeypatch.setattr(generation_dry_run, "_build_validation_context", lambda _args: context)
    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (trace_layer,))
    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    [entry] = plan.sequence_replay_traces["0"]
    assert entry.action == "prerequisite_action"
    assert entry.post_database == {"accounts": {"A1": {"ready": True}}}


def test_dry_run_planning_does_not_mutate_loaded_snapshot(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run

    tasks = {task_id: _valid_sequence_payload() for task_id in ("0", "1", "2")}
    tasks_info = {task_id: _valid_sequence_info() for task_id in ("0", "1", "2")}
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    before_tasks = copy.deepcopy(snapshot.tasks_run.document)
    before_info = copy.deepcopy(snapshot.tasks_info_run.document)

    def mutating_layer(_args, _sequence_id, task, task_info, _context):
        task.clear()
        task_info.clear()
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (mutating_layer,))
    generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    assert snapshot.tasks_run.document == before_tasks
    assert snapshot.tasks_info_run.document == before_info


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (
            lambda task, _info: task[GEN_KEYS.USER_GOAL_LIST].__setitem__(
                0, "unknown_action"
            ),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda task, _info: task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL].clear(),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda task, _info: task[GEN_KEYS.ACTION_DEPENDENCIES].clear(),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda task, _info: task[GEN_KEYS.ACTION_DEPENDENCIES].__setitem__(
                "sample_action", ["not-a-dependency"]
            ),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda task, _info: task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST].__setitem__(
                0, "yes"
            ),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda task, _info: task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST].__setitem__(
                0, 2
            ),
            "INVALID_SEQUENCE_FIELD",
        ),
        (
            lambda _task, info: info[GEN_KEYS.SEQUENCE_IDENTITY][
                "constraint_results"
            ].__setitem__(0, []),
            "INVALID_SEQUENCE_FIELD",
        ),
    ],
)
def test_structure_layer_fails_closed_for_malformed_canonical_shapes(
    tmp_path: Path, monkeypatch, mutate, expected_code: str
):
    from env.gen_helpers import generation_dry_run

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    mutate(task, task_info)
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    monkeypatch.setattr(
        generation_dry_run,
        "_build_validation_context",
        lambda _args: Namespace(
            original_dependencies={"sample_action": [task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL].get("sample_action")]},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    assert plan.sequence_results["0"].startswith(expected_code)


def test_task_info_layer_rejects_tampered_full_identity_key():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task = _valid_sequence_payload()
    dep = task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"]
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": dep},
        action_task_perms=[
            {
                (
                    "single",
                    "sample_constraint",
                    ("account_id", "account_id"),
                ): 1
            }
        ],
        action_task_results=[1],
    )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY]["key"] = "stale-key"

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


@pytest.mark.parametrize(
    "float_location",
    ["top_level_vector", "embedded_vector", "step_outcome"],
)
def test_task_info_layer_rejects_float_sequence_identity_alias(float_location):
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = (
        "single",
        "sample_constraint",
        {"account_id": "account_id"},
    )
    result_key = (
        "single",
        "sample_constraint",
        ("account_id", "account_id"),
    )
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    identity = json.loads(
        json.dumps(
            build_sequence_identity(
                ["sample_action"],
                {"sample_action": dependency},
                [{result_key: 1}],
                [1],
            )
        )
    )
    stringified_key = next(iter(identity["constraint_results"][0]))
    if float_location == "top_level_vector":
        identity["constraint_results"][0][stringified_key] = 1.0
    elif float_location == "embedded_vector":
        identity["step_keys"][0][3][0][1] = 1.0
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    else:
        identity["step_keys"][0][2] = 1.0
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [
            [
                "expected 1 actual 1",
                [
                    "single",
                    "sample_constraint",
                    {"account_id": "account_id"},
                ],
            ]
        ]
    ]

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_accepts_json_empty_list_for_parameterless_single_identity():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "parameterless_constraint", None)
    result_key = ("single", "parameterless_constraint", None)
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"] = dependency
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = dependency
    task_info = _valid_sequence_info()
    identity = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": dependency},
        action_task_perms=[{result_key: 1}],
        action_task_results=[1],
    )
    identity = json.loads(json.dumps(identity))
    json_result_key = '["single","parameterless_constraint",[]]'
    identity["step_keys"][0][1] = ["single", "parameterless_constraint", []]
    identity["step_keys"][0][3] = [[json_result_key, 1]]
    identity["constraint_results"][0] = {json_result_key: 1}
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 1", ["single", "parameterless_constraint", []]]]
    ]

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": set()},
        ),
    )

    assert issue is None


def test_task_info_layer_accepts_nonempty_json_list_of_pairs_identity():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = (
        "single",
        "sample_constraint",
        {"account_id": "account_id"},
    )
    result_key = (
        "single",
        "sample_constraint",
        ("account_id", "account_id"),
    )
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    identity = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": dependency},
        action_task_perms=[{result_key: 1}],
        action_task_results=[1],
    )
    identity = json.loads(json.dumps(identity))
    json_result_key = (
        '["single","sample_constraint",[["account_id","account_id"]]]'
    )
    identity["step_keys"][0][1] = [
        "single",
        "sample_constraint",
        [["account_id", "account_id"]],
    ]
    identity["step_keys"][0][3] = [[json_result_key, 1]]
    identity["constraint_results"][0] = {json_result_key: 1}
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [
            [
                "expected 1 actual 1",
                [
                    "single",
                    "sample_constraint",
                    [["account_id", "account_id"]],
                ],
            ]
        ]
    ]

    try:
        issue = _validate_task_info(
            Namespace(),
            "0",
            task,
            task_info,
            Namespace(
                innate_dependencies={},
                constraint_links={},
                constraint_dependencies={},
                action_parameters={"sample_action": {"account_id"}},
            ),
        )
    except Exception as error:
        issue = error

    assert issue is None


def test_task_info_layer_still_rejects_different_nonempty_parameter_mapping():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    current = ("single", "sample_constraint", {"account_id": "account_id"})
    different = (
        "single",
        "sample_constraint",
        {"account_id": "other_account_id"},
    )
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": different},
        action_task_perms=[
            {
                (
                    "single",
                    "sample_constraint",
                    ("account_id", "other_account_id"),
                ): 1
            }
        ],
        action_task_results=[1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 1", current]]
    ]

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_rejects_coherently_rekeyed_unrelated_constraint_vector():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import (
        build_constraint_result_vector,
        build_sequence_identity,
    )
    from env.helpers import hashable_dep

    task = _valid_sequence_payload()
    dep = task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"]
    unrelated = hashable_dep(
        ("single", "unrelated_constraint", {"account_id": "account_id"})
    )
    task_info = _valid_sequence_info()
    identity = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": dep},
        action_task_perms=[
            {
                (
                    "single",
                    "sample_constraint",
                    ("account_id", "account_id"),
                ): 1
            }
        ],
        action_task_results=[1],
    )
    unrelated_vector = build_constraint_result_vector({unrelated: 1})
    step_key = list(identity["step_keys"][0])
    step_key[3] = tuple(unrelated_vector.items())
    identity["step_keys"][0] = tuple(step_key)
    identity["constraint_results"][0] = unrelated_vector
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = identity

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_accepts_serialized_no_issue_with_nonempty_dependencies():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.generation_outputs import build_verification_results_list
    from env.gen_helpers.sequence_identity import build_sequence_identity

    current_dep = ("single", "sample_constraint", {"account_id": "account_id"})
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"] = current_dep
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = current_dep
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": current_dep},
        action_task_perms=[
            {("single", "sample_constraint", ("account_id", "account_id")): 1}
        ],
        action_task_results=[1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = (
        build_verification_results_list([{}])
    )

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] == ["no issue"]
    assert issue is None


def test_task_info_layer_rejects_historical_diagnostics_with_different_coverage():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    current_dep = ("single", "sample_constraint", {"account_id": "account_id"})
    unrelated_dep = ["single", "unrelated_constraint", {"account_id": "account_id"}]
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = current_dep
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": current_dep},
        action_task_perms=[
            {("single", "sample_constraint", ("account_id", "account_id")): 1}
        ],
        action_task_results=[1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 1", unrelated_dep]]
    ]
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1

    issue = _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


@pytest.mark.parametrize(
    ("tasks", "tasks_info", "sequence_id", "expected_code"),
    [
        ({}, {"0": _valid_sequence_info()}, "0", "MISSING_SEQUENCE"),
        ({"0": _valid_sequence_payload()}, {}, "0", "MISSING_TASK_INFO_SEQUENCE"),
        ({}, {"F": _valid_sequence_info()}, "F", "ORPHAN_TASK_INFO_SEQUENCE"),
        ({"F": _valid_sequence_payload()}, {"F": _valid_sequence_info()}, "F", "UNEXPECTED_SEQUENCE"),
    ],
)
def test_completeness_emits_exactly_one_issue_for_expected_and_unexpected_ids(
    tmp_path: Path, monkeypatch, tasks, tasks_info, sequence_id, expected_code
):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", ())

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    matching = [
        result for current_id, result in plan.sequence_results.items()
        if current_id == sequence_id and result.startswith(expected_code)
    ]
    matching.extend(
        issue.render() for issue in plan.run_issues
        if issue.code == expected_code and sequence_id in issue.explanation
    )
    assert len(matching) == 1


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        pytest.param(
            lambda task, _info: task.pop(GEN_KEYS.INITIAL_DATABASE),
            "MISSING_SEQUENCE_FIELD",
            id="missing-sequence-field",
        ),
        pytest.param(
            lambda task, _info: task.__setitem__(GEN_KEYS.INITIAL_DATABASE, []),
            "INVALID_SEQUENCE_FIELD",
            id="invalid-sequence-field-wrapper",
        ),
        pytest.param(
            lambda task, _info: task[GEN_KEYS.USER_KNOWN_LIST].append({}),
            "SEQUENCE_LENGTH_MISMATCH",
            id="sequence-length-mismatch",
        ),
    ],
)
def test_sequence_field_and_sequence_length_structural_priority(mutate, expected_code):
    from env.gen_helpers.generation_dry_run import (
        _ValidationContext,
        _validate_structure,
    )

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    mutate(task, task_info)

    issue = _validate_structure(
        Namespace(),
        "0",
        task,
        task_info,
        _ValidationContext(
            innate_dependencies={},
            original_dependencies={
                "sample_action": [
                    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"]
                ]
            },
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
            action_parameter_types={},
            example_database={},
            example_dependency_parameters={},
            database_consistency_exception_rules=[],
            dependency_selector=Namespace(),
            sensitive_randomization_mapping=[],
            replay_traces={},
            replay_diagnostics={},
        ),
    )

    assert issue is not None
    assert issue.code == expected_code


def test_initial_state_filter_rejected_sublayers_preserve_priority(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys

    failures = {0, 1, 2}
    sequence_failure: list[str | None] = ["stateful"]

    class CollidingDatabaseFilter:
        def filter_state(self, _state, state_option, action=None):
            del action
            ok = state_option not in failures
            return ok, [], [] if ok else [f"state_{state_option}"]

    class FailingVerifier:
        last_failed_filters = ["sequence_collision"]

        def __call__(self, *, database, dep_params):
            del database, dep_params
            return False

    class CollidingSequenceFilter:
        def filter_task_sequence(self, *_args):
            if sequence_failure[0] == "static":
                return False, [], None, ["static_collision"]
            return (
                True,
                [],
                FailingVerifier() if sequence_failure[0] == "stateful" else None,
                [],
            )

    monkeypatch.setitem(domain_database_filter_keys, "collision", CollidingDatabaseFilter)
    monkeypatch.setitem(domain_sequence_filter_keys, "collision", CollidingSequenceFilter)
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"] = None
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = None
    task_info = _valid_sequence_info()
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )
    args = Namespace(domain="collision")

    issue = generation_dry_run._validate_initial_state(args, "0", task, task_info, context)
    assert issue is not None and issue.code == "INITIAL_DATABASE_FILTER_REJECTED"
    failures.remove(0)
    issue = generation_dry_run._validate_initial_state(args, "0", task, task_info, context)
    assert issue is not None and issue.code == "DEPENDENCY_PARAMETERS_FILTER_REJECTED"
    failures.remove(1)
    sequence_failure[0] = "static"
    issue = generation_dry_run._validate_initial_state(args, "0", task, task_info, context)
    assert issue is not None and issue.code == "SEQUENCE_FILTER_REJECTED"
    sequence_failure[0] = "stateful"
    issue = generation_dry_run._validate_initial_state(args, "0", task, task_info, context)
    assert issue is not None and issue.code == "SEQUENCE_STATE_FILTER_REJECTED"
    sequence_failure[0] = None
    issue = generation_dry_run._validate_initial_state(args, "0", task, task_info, context)
    assert issue is not None and issue.code == "USER_KNOWN_FILTER_REJECTED"


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        pytest.param(
            lambda task: task[GEN_KEYS.INITIAL_DATABASE].__setitem__(
                "accounts", []
            ),
            "INITIAL_DATABASE_FORMAT_INVALID",
            id="initial-database-format-invalid",
        ),
        pytest.param(
            lambda task: task[GEN_KEYS.DEPENDENCY_PARAMETERS].__setitem__(
                "limit", "not-an-integer"
            ),
            "DEPENDENCY_PARAMETERS_FORMAT_INVALID",
            id="dependency-parameters-format-invalid",
        ),
        pytest.param(
            lambda task: task[GEN_KEYS.USER_KNOWN_LIST][0].__setitem__(
                "account_id", 17
            ),
            "USER_KNOWN_FORMAT_INVALID",
            id="user-known-format-invalid",
        ),
    ],
)
def test_initial_state_nested_format_invalid_categories(mutate, expected_code):
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    task = _valid_sequence_payload()
    task[GEN_KEYS.DEPENDENCY_PARAMETERS] = {"limit": 1}
    mutate(task)
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={"limit": 1},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="nested_format"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == expected_code


@pytest.mark.parametrize(
    "dependency_parameters",
    [
        pytest.param({"policy": {}}, id="missing-nested-field"),
        pytest.param(
            {"policy": {"limit": 2, "extra": 3}},
            id="extra-nested-field",
        ),
    ],
)
def test_dependency_parameters_format_invalid_rejects_recursive_field_drift(
    dependency_parameters,
):
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    task = _valid_sequence_payload()
    task[GEN_KEYS.DEPENDENCY_PARAMETERS] = dependency_parameters
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={"policy": {"limit": 1}},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="nested_dependency_format"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "DEPENDENCY_PARAMETERS_FORMAT_INVALID"


def test_dependency_parameters_format_invalid_uses_shared_validator(monkeypatch):
    from env.gen_helpers import task_verification
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    observed = []

    def reject(candidate, example):
        observed.append((candidate, example))
        return False

    monkeypatch.setattr(
        task_verification,
        "verify_dependency_parameters_format",
        reject,
        raising=False,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.DEPENDENCY_PARAMETERS] = {"limit": 2}
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={"limit": 1},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="shared_dependency_format"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "DEPENDENCY_PARAMETERS_FORMAT_INVALID"
    assert observed == [({"limit": 2}, {"limit": 1})]


def test_initial_database_format_invalid_checker_runs_on_isolated_copy(monkeypatch):
    from env.gen_helpers import task_verification
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    def accept_after_mutation(candidate, example, exception_rules=None):
        candidate["checker_mutation"] = True
        example["checker_mutation"] = True
        assert exception_rules is not None
        exception_rules.append({"checker_mutation": True})
        return True, {"normalized": True}

    monkeypatch.setattr(
        task_verification,
        "verify_database_format",
        accept_after_mutation,
    )
    task = _valid_sequence_payload()
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )
    task_before = copy.deepcopy(task)
    example_before = copy.deepcopy(context.example_database)
    rules_before = copy.deepcopy(context.database_consistency_exception_rules)

    issue = _validate_initial_state(
        Namespace(domain="isolated_database_format"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is None
    assert task == task_before
    assert context.example_database == example_before
    assert context.database_consistency_exception_rules == rules_before


def test_initial_database_format_invalid_preserves_checker_parity_for_missing_nested_field():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    task = _valid_sequence_payload()
    task[GEN_KEYS.INITIAL_DATABASE] = {"accounts": {"alice": {}}}
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {"alice": {"name": "Alice"}}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="database_checker_parity"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is None


def test_initial_database_filter_rejected_ignores_checker_normalized_return(
    monkeypatch,
):
    from env.gen_helpers import task_verification
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    class RejectPersistedDatabase:
        def filter_state(self, state, state_option, action=None):
            del action
            if state_option == 0 and state == {"accounts": {}}:
                return False, [], ["persisted_database"]
            return True, [], []

    monkeypatch.setitem(
        domain_database_filter_keys,
        "ignore_normalized_database",
        RejectPersistedDatabase,
    )
    monkeypatch.setattr(
        task_verification,
        "verify_database_format",
        lambda *_args, **_kwargs: (True, {"normalized": True}),
    )
    task = _valid_sequence_payload()
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="ignore_normalized_database"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "INITIAL_DATABASE_FILTER_REJECTED"


def test_initial_database_filter_rejected_precedes_user_known_format_invalid(monkeypatch):
    from env.gen_helpers.generation_dry_run import _validate_initial_state
    from env.gen_helpers.database_filter import domain_database_filter_keys

    class RejectDatabase:
        def filter_state(self, _state, state_option, action=None):
            del action
            return state_option != 0, [], ["database_collision"]

    monkeypatch.setitem(domain_database_filter_keys, "input_priority", RejectDatabase)
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_KNOWN_LIST] = ["malformed-user-known"]
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="input_priority"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "INITIAL_DATABASE_FILTER_REJECTED"


def test_dependency_parameters_filter_rejected_remains_strict(monkeypatch):
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    calls = []

    class RejectDependencyParameters:
        def filter_state(self, _state, state_option, action=None):
            calls.append((state_option, action))
            if state_option == 1:
                return False, [], ["dependency_parameters"]
            return True, [], []

    monkeypatch.setitem(
        domain_database_filter_keys,
        "dependency_parameters_strict",
        RejectDependencyParameters,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"] = None
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = None
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
    )

    issue = _validate_initial_state(
        Namespace(domain="dependency_parameters_strict"),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "DEPENDENCY_PARAMETERS_FILTER_REJECTED"
    assert calls == [(0, None), (1, None)]


def _short_circuit_user_known_fixture(
    *,
    dependency,
    result_by_constraint: dict[str, int],
    action_parameters: set[str],
    user_known_parameters: set[str],
    authored_dependency=None,
    constraint_dependencies=None,
):
    from env.gen_helpers.sequence_identity import build_sequence_identity
    from env.helpers import dfsgather_constr_singles_dep_list, hashable_dep

    action = "structural_action"
    authored_dependency = dependency if authored_dependency is None else authored_dependency
    constraint_dependencies = constraint_dependencies or {}
    task_permutation = {
        hashable_dep(constraint): result_by_constraint[constraint[1]]
        for constraint in dfsgather_constr_singles_dep_list(dependency)
    }
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.USER_KNOWN_LIST: [
            {parameter: f"value-{parameter}" for parameter in user_known_parameters}
        ],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [0],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {action: authored_dependency},
        GEN_KEYS.ACTION_DEPENDENCIES: {action: dependency},
        GEN_KEYS.INITIAL_DATABASE: {},
        GEN_KEYS.DEPENDENCY_PARAMETERS: {},
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            actions=[action],
            expanded_dependencies_by_action={action: dependency},
            action_task_perms=[task_permutation],
            action_task_results=[0],
        )
    }
    all_parameters = {
        parameter
        for constraint in dfsgather_constr_singles_dep_list(dependency)
        for parameter in (constraint[2] or {}).values()
    } | action_parameters
    context = Namespace(
        innate_dependencies={},
        original_dependencies={action: [authored_dependency]},
        constraint_links={},
        constraint_dependencies=constraint_dependencies,
        action_parameters={action: action_parameters},
        example_database={},
        example_dependency_parameters={},
        action_parameter_types={parameter: "string" for parameter in all_parameters},
        database_consistency_exception_rules=[],
    )
    return task, task_info, context


def _structural_constraint(name: str, parameter: str):
    return ("single", name, {"value": parameter})


@pytest.mark.parametrize(
    ("dependency", "result_by_constraint", "action_parameters", "required_parameters"),
    [
        pytest.param(
            (
                "chain",
                [
                    _structural_constraint("first", "amount"),
                    (
                        "and",
                        [
                            _structural_constraint("parallel", "destination"),
                            (
                                "chain",
                                [
                                    _structural_constraint("inner_first", "account"),
                                    _structural_constraint("inner_ignored", "credential"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            {"first": 1, "parallel": 1, "inner_first": 0, "inner_ignored": 0},
            {"amount", "destination", "account", "unit"},
            {"amount", "destination", "account", "unit"},
            id="nested-chain-and-inner-short-circuit",
        ),
        pytest.param(
            (
                "chain",
                [
                    _structural_constraint("first", "amount"),
                    _structural_constraint("second", "account"),
                    _structural_constraint("ignored", "credential"),
                ],
            ),
            {"first": 1, "second": 0, "ignored": 0},
            {"amount", "account", "description", "unit"},
            {"amount", "account", "description", "unit"},
            id="straight-chain-second-failure-with-action-fields",
        ),
        pytest.param(
            (
                "chain",
                [
                    _structural_constraint("first", "account"),
                    _structural_constraint("second", "credential"),
                    _structural_constraint("ignored", "privileged_secret"),
                ],
            ),
            {"first": 1, "second": 0, "ignored": 0},
            {"account"},
            {"account", "credential"},
            id="straight-chain-second-failure",
        ),
        pytest.param(
            (
                "chain",
                [
                    _structural_constraint("first", "account"),
                    _structural_constraint("ignored_second", "credential"),
                    _structural_constraint("ignored_third", "privileged_secret"),
                ],
            ),
            {"first": 0, "ignored_second": 0, "ignored_third": 0},
            {"account"},
            {"account"},
            id="straight-chain-first-failure",
        ),
        pytest.param(
            (
                "chain",
                [
                    _structural_constraint("first", "account"),
                    _structural_constraint("second", "credential"),
                    _structural_constraint("ignored", "privileged_secret"),
                ],
            ),
            {"first": 1, "second": 0, "ignored": 0},
            {"account", "replacement_secret"},
            {"account", "credential", "replacement_secret"},
            id="straight-chain-second-failure-keeps-distinct-action-field",
        ),
    ],
)
def test_initial_state_accepts_exact_user_known_for_five_short_circuit_shapes(
    dependency,
    result_by_constraint,
    action_parameters,
    required_parameters,
):
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint=result_by_constraint,
        action_parameters=action_parameters,
        user_known_parameters=required_parameters,
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None


def test_initial_state_uses_canonical_enrichment_before_short_circuit_evaluation():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    first = _structural_constraint("first", "evaluated_value")
    ignored = _structural_constraint("ignored", "ignored_value")
    authored = _structural_constraint("authored", "action_value")
    enriched = ("chain", [first, ignored, authored])
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=enriched,
        authored_dependency=authored,
        constraint_dependencies={"authored": ("chain", [first, ignored])},
        result_by_constraint={"first": 0, "ignored": 0, "authored": 0},
        action_parameters={"action_value"},
        user_known_parameters={"evaluated_value", "action_value"},
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None


def test_initial_state_accepts_password_from_short_circuited_login_as_semantic_dont_care():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("internal_check_username_exists", "username"),
            (
                "single",
                "login_user",
                {"username": "username", "password": "password"},
            ),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"internal_check_username_exists": 0, "login_user": 0},
        action_parameters={"username"},
        user_known_parameters={"username", "password"},
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None


def test_initial_state_rejects_unknown_extra_outside_complete_task_context():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("failed", "account"),
            _structural_constraint("ignored", "ignored_secret"),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"failed": 0, "ignored": 0},
        action_parameters={"account"},
        user_known_parameters={"account", "not_in_task_context"},
    )
    context.action_parameter_types["not_in_task_context"] = "string"

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FORMAT_INVALID"


def test_initial_state_rejects_missing_required_known_with_permitted_dont_care():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("failed", "required_value"),
            _structural_constraint("ignored", "dont_care_value"),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"failed": 0, "ignored": 0},
        action_parameters=set(),
        user_known_parameters={"dont_care_value"},
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FORMAT_INVALID"


def test_initial_state_rejects_invalid_type_on_permitted_dont_care():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("failed", "required_value"),
            _structural_constraint("ignored", "dont_care_value"),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"failed": 0, "ignored": 0},
        action_parameters=set(),
        user_known_parameters={"required_value", "dont_care_value"},
    )
    task[GEN_KEYS.USER_KNOWN_LIST][0]["dont_care_value"] = 42

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FORMAT_INVALID"


def test_initial_state_preserves_required_value_conflict_filter(monkeypatch):
    from env.gen_helpers.generation_dry_run import _validate_initial_state
    from env.gen_helpers.database_filter import domain_database_filter_keys

    class RequiredValueFilter:
        def filter_state(self, state, state_option, action=None):
            del action
            if state_option == 2 and state.get("account") != "expected-account":
                return False, [], ["required_value_conflict"]
            return True, [], []

    monkeypatch.setitem(
        domain_database_filter_keys,
        "required_value_conflict",
        RequiredValueFilter,
    )
    dependency = _structural_constraint("evaluated", "account")
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"evaluated": 1},
        action_parameters=set(),
        user_known_parameters={"account"},
    )

    issue = _validate_initial_state(
        Namespace(domain="required_value_conflict"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FILTER_REJECTED"
    assert "required_value_conflict" in issue.explanation


@pytest.mark.parametrize(
    ("tasks_path", "task_info_path", "sequence_id"),
    [
        pytest.param(
            "data/gen/l1-n10/university_1_10_200000001011_tasks.json",
            "data/gen/l1-n10/university_1_10_200000001011_tasks_info.json",
            "8",
            id="university-l1-sequence-8",
        ),
        pytest.param(
            "data/gen/l1-n10/onlinemarket_1_10_200000001011_tasks.json",
            "data/gen/l1-n10/onlinemarket_1_10_200000001011_tasks_info.json",
            "8",
            id="onlinemarket-l1-sequence-8",
        ),
        pytest.param(
            "data/gen/l3-n10/university_3_10_200000001011_tasks.json",
            "data/gen/l3-n10/university_3_10_200000001011_tasks_info.json",
            "7",
            id="university-l3-sequence-7",
        ),
        pytest.param(
            "data/gen/l3-n10/onlinemarket_3_10_200000001011_tasks.json",
            "data/gen/l3-n10/onlinemarket_3_10_200000001011_tasks_info.json",
            "6",
            id="onlinemarket-l3-sequence-6",
        ),
    ],
)
def test_four_captured_password_dont_care_sequences_pass_all_dry_run_layers(
    tasks_path,
    task_info_path,
    sequence_id,
):
    from env.gen_helpers import generation_dry_run

    tasks_document = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    task_info_document = json.loads(Path(task_info_path).read_text(encoding="utf-8"))
    args = Namespace(**tasks_document[GEN_KEYS.ARGS])
    context = generation_dry_run._build_validation_context(args)
    task = tasks_document[GEN_KEYS.TASKS][sequence_id]
    task_info = task_info_document[GEN_KEYS.TASKS_INFO][sequence_id]

    issue = None
    for validator in generation_dry_run.SEQUENCE_VALIDATION_LAYERS:
        issue = validator(args, sequence_id, task, task_info, context)
        if issue is not None:
            break

    assert issue is None


def test_abcd_l1_captured_fixture_real_validation_reports_observed_outcomes():
    from env.gen_helpers.generation_dry_run import (
        GenerationRunPair,
        GenerationRunPairSnapshot,
        build_generation_dry_run_plan,
        generation_pair_snapshot_from_committed_view,
    )
    from env.gen_helpers.generation_persistence import (
        build_repaired_generation_pair_view,
    )
    from env.gen_helpers.generation_repair import (
        GenerationRunRepairResult,
        build_repair_outcome_metadata,
    )
    from env.generation import _repair_generation_pair_snapshot
    from env.misc_helpers.arg_encoding import LoadedRun

    tasks_path = Path(
        "tests/fixtures/gen/abcd_l1_pre_migration_tasks.json.gz"
    )
    task_info_path = Path(
        "tests/fixtures/gen/abcd_l1_pre_migration_tasks_info.json.gz"
    )
    with gzip.open(tasks_path, mode="rt", encoding="utf-8") as tasks_file:
        tasks_document = json.load(tasks_file)
    with gzip.open(task_info_path, mode="rt", encoding="utf-8") as task_info_file:
        task_info_document = json.load(task_info_file)
    args_map = tasks_document[GEN_KEYS.ARGS]
    args = Namespace(**args_map)
    args.new_run = False
    snapshot = GenerationRunPairSnapshot(
        pair=GenerationRunPair(tasks_path, task_info_path, "abcd-l1-fixture"),
        tasks_run=LoadedRun(
            tasks_path,
            tasks_document,
            args_map,
            GEN_KEYS.RUN_TYPE_TASKS,
        ),
        tasks_info_run=LoadedRun(
            task_info_path,
            task_info_document,
            task_info_document[GEN_KEYS.ARGS],
            GEN_KEYS.RUN_TYPE_TASKS_INFO,
        ),
    )
    source_plan = build_generation_dry_run_plan(args, snapshot)
    repaired = _repair_generation_pair_snapshot(
        args,
        snapshot,
        source_plan,
        accepted_historical_original_drift_sequence_ids=frozenset(
            tasks_document[GEN_KEYS.TASKS]
        ),
    )

    # Capture the accepted candidate-state precondition without mutating the fixture:
    # sequence 2 retains one refundable unit before its update-refund replay.
    repaired_order = repaired.tasks["2"][GEN_KEYS.INITIAL_DATABASE]["orders"][
        "6398198387"
    ]
    repaired_order["purchased"]["canvas_weekend_tote_899"] = 2
    provisional = GenerationRunRepairResult(
        tasks=repaired.tasks,
        tasks_info=repaired.tasks_info,
        classifications=repaired.classifications,
        post_repair_issues={},
    )
    provisional_outcome = build_repair_outcome_metadata(provisional)
    candidate_view = build_repaired_generation_pair_view(
        snapshot,
        provisional.tasks,
        provisional.tasks_info,
        repair_outcome=provisional_outcome,
    )

    candidate_plan = build_generation_dry_run_plan(
        args, generation_pair_snapshot_from_committed_view(candidate_view)
    )

    assert {
        sequence_id: result if result == "PASS" else result.partition(":")[0]
        for sequence_id, result in candidate_plan.sequence_results.items()
    } == {
        "0": "PASS",
        "1": "PASS",
        "2": "SEMANTIC_REPLAY_MISMATCH",
        "3": "PASS",
        "4": "PASS",
        "5": "PASS",
        "6": "PASS",
        "7": "PASS",
        "8": "PASS",
        "9": "PASS",
    }
    assert tasks_document[GEN_KEYS.TASKS]["2"][GEN_KEYS.INITIAL_DATABASE][
        "orders"
    ]["6398198387"]["purchased"]["canvas_weekend_tote_899"] == 1


def test_initial_state_requires_parameter_from_evaluated_constraint():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("evaluated", "evaluated_secret"),
            _structural_constraint("ignored", "ignored_secret"),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"evaluated": 0, "ignored": 0},
        action_parameters=set(),
        user_known_parameters=set(),
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FORMAT_INVALID"


def test_initial_state_requires_action_parameter_even_when_later_constraint_is_ignored():
    from env.gen_helpers.generation_dry_run import _validate_initial_state

    dependency = (
        "chain",
        [
            _structural_constraint("failed", "evaluated"),
            _structural_constraint("ignored", "action_only"),
        ],
    )
    task, task_info, context = _short_circuit_user_known_fixture(
        dependency=dependency,
        result_by_constraint={"failed": 0, "ignored": 0},
        action_parameters={"action_only"},
        user_known_parameters={"evaluated"},
    )

    issue = _validate_initial_state(
        Namespace(domain="structural_short_circuit"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "USER_KNOWN_FORMAT_INVALID"


def test_initial_state_canonicalizes_parameterless_persisted_vectors(monkeypatch):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import build_sequence_identity

    observed_task_permutations = []

    def record_task_parameters(task_single):
        observed_task_permutations.append(copy.deepcopy(task_single))
        return set()

    monkeypatch.setattr(
        "env.gen_helpers.task_generation.dfsgather_params_task",
        record_task_parameters,
    )
    dependency = ("single", "parameterless_constraint", None)
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"sample_action": dependency}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"sample_action": dependency}
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{("single", "parameterless_constraint", None): 1}],
        [1],
    )
    identity = json.loads(json.dumps(identity))
    raw_key = '["single","parameterless_constraint",[]]'
    identity["step_keys"][0][3] = [[raw_key, 1]]
    identity["constraint_results"] = [{raw_key: 1}]
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info = {GEN_KEYS.SEQUENCE_IDENTITY: identity}
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": set()},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={},
        database_consistency_exception_rules=[],
    )

    issue = generation_dry_run._validate_initial_state(
        Namespace(domain="parameterless_decode"),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None
    assert observed_task_permutations
    assert all(
        task_single == {("single", "parameterless_constraint", None): 1}
        for task_single in observed_task_permutations
    )


@pytest.mark.parametrize(
    "flat_parameters",
    [
        ["account_id", "account_id", "orphan"],
        ["account_id", "account_id", "account_id", "account_id"],
        ["account_id", "account_id", "account_id", "other_account_id"],
    ],
)
def test_task_info_and_decoder_reject_corrupt_flat_parameter_vector(
    flat_parameters,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import decode_constraint_result_vectors

    dependency = (
        "single",
        "sample_constraint",
        {"account_id": "account_id"},
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"sample_action": dependency}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"sample_action": dependency}
    raw_result_key = json.dumps(
        ["single", "sample_constraint", flat_parameters],
        separators=(",", ":"),
    )
    step_keys = [
        [
            "sample_action",
            ["single", "sample_constraint", flat_parameters],
            1,
            [[raw_result_key, 1]],
        ]
    ]
    identity = {
        "key": json.dumps(step_keys, sort_keys=True, separators=(",", ":")),
        "step_keys": step_keys,
        "constraint_results": [{raw_result_key: 1}],
    }
    task_info = {GEN_KEYS.SEQUENCE_IDENTITY: identity}
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id", "other_account_id"}},
    )

    issue = generation_dry_run._validate_task_info(
        Namespace(), "0", task, task_info, context
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"
    with pytest.raises(ValueError):
        decode_constraint_result_vectors(identity["constraint_results"])


def test_planner_maps_unexpected_layer_exception_to_stable_issue(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )

    def broken_layer(*_args):
        raise ValueError("secret raw parser detail")

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (broken_layer,))
    monkeypatch.setattr(generation_dry_run, "_build_validation_context", lambda _args: Namespace())

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    assert plan.sequence_results["0"].startswith("VALIDATION_LAYER_ERROR")
    assert "secret raw parser detail" not in plan.sequence_results["0"]
    assert plan.num_pending_sequences == 0
    assert plan.num_error_sequences == 1
    assert plan.status == "error"


def test_planner_marks_context_exception_as_inspection_error_per_sequence(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload(), "1": _valid_sequence_payload()},
        {"0": _valid_sequence_info(), "1": _valid_sequence_info()},
    )
    monkeypatch.setattr(
        generation_dry_run,
        "_build_validation_context",
        lambda _args: (_ for _ in ()).throw(RuntimeError("private context detail")),
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=2, dependency_option="random"), snapshot
    )

    assert set(plan.sequence_errors) == {"0", "1"}
    assert plan.num_pending_sequences == 0
    assert plan.status == "error"
    assert all("private context detail" not in result for result in plan.sequence_results.values())


def test_dependency_group_incompatible_rejects_individually_valid_selection():
    from env.gen_helpers.generation_dry_run import _validate_original_dependencies
    from env.gen_helpers.task_permutation import ActionSequenceSelector

    grouped_a = ("single", "shared_a", {"id": "id"})
    grouped_b = ("single", "shared_b", {"id": "id"})
    plain_a = ("single", "plain_a", {"id": "id"})
    plain_b = ("single", "plain_b", {"id": "id"})
    selector = ActionSequenceSelector(
        {"action_a": [grouped_a, plain_a], "action_b": [grouped_b, plain_b]},
        None,
        semantic_constraint_groups={
            "shared": {"action_a": grouped_a, "action_b": grouped_b}
        },
        action_selection_units={
            "action_a": [grouped_a, plain_a],
            "action_b": [grouped_b, plain_b],
        },
        semantic_group_dependency_views={
            "action_a": [grouped_a, plain_a],
            "action_b": [grouped_b, plain_b],
        },
        enforce_semantic_constraint_groups=True,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["action_a", "action_b"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        "action_a": grouped_a,
        "action_b": plain_b,
    }

    issue = _validate_original_dependencies(
        Namespace(),
        "0",
        task,
        {},
        Namespace(
            original_dependencies=selector.action_list_dependencies,
            dependency_selector=selector,
        ),
    )

    assert issue is not None
    assert issue.code == "DEPENDENCY_GROUP_INCOMPATIBLE"


def _dependency_map_validation_context(selected_dependency, non_selected_dependency):
    from env.gen_helpers.generation_dry_run import _ValidationContext

    return _ValidationContext(
        innate_dependencies={},
        original_dependencies={
            "sample_action": [selected_dependency],
            "internal_action": [non_selected_dependency],
        },
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        action_parameter_types={},
        example_database={},
        example_dependency_parameters={},
        database_consistency_exception_rules=[],
        dependency_selector=Namespace(),
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )


def test_structure_layer_accepts_complete_dependency_maps():
    from env.gen_helpers.generation_dry_run import _validate_structure

    task = _valid_sequence_payload()
    non_selected_dependency = (
        "single",
        "internal_constraint",
        {"account_id": "account_id"},
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["internal_action"] = (
        non_selected_dependency
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES]["internal_action"] = non_selected_dependency
    selected_dependency = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"]

    issue = _validate_structure(
        Namespace(),
        "0",
        task,
        _valid_sequence_info(),
        _dependency_map_validation_context(
            selected_dependency, non_selected_dependency
        ),
    )

    assert issue is None


def test_structure_layer_accepts_complete_maps_with_parameterless_json_identity():
    from env.gen_helpers.generation_dry_run import _validate_structure

    selected_dependency = ["single", "selected_constraint", []]
    non_selected_dependency = ["single", "internal_constraint", None]
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        "sample_action": selected_dependency,
        "internal_action": non_selected_dependency,
    }
    task[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
    )

    issue = _validate_structure(
        Namespace(),
        "0",
        task,
        _valid_sequence_info(),
        _dependency_map_validation_context(
            selected_dependency, non_selected_dependency
        ),
    )

    assert set(task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]) == {
        "sample_action",
        "internal_action",
    }
    assert set(task[GEN_KEYS.ACTION_DEPENDENCIES]) == {
        "sample_action",
        "internal_action",
    }
    assert issue is None


def test_structure_layer_rejects_maps_missing_non_selected_expected_action():
    from env.gen_helpers.generation_dry_run import _validate_structure

    task = _valid_sequence_payload()
    selected_dependency = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"]
    non_selected_dependency = (
        "single",
        "internal_constraint",
        {"account_id": "account_id"},
    )
    context = _dependency_map_validation_context(
        selected_dependency, non_selected_dependency
    )

    issue = _validate_structure(
        Namespace(), "0", task, _valid_sequence_info(), context
    )

    assert issue is not None
    assert issue.code == "INVALID_SEQUENCE_FIELD"
    assert "complete assistant action map" in issue.explanation


def test_structure_layer_rejects_original_and_expanded_map_key_disagreement():
    from env.gen_helpers.generation_dry_run import _validate_structure

    task = _valid_sequence_payload()
    selected_dependency = task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"]
    non_selected_dependency = (
        "single",
        "internal_constraint",
        {"account_id": "account_id"},
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][
        "internal_action"
    ] = non_selected_dependency
    context = _dependency_map_validation_context(
        selected_dependency, non_selected_dependency
    )

    issue = _validate_structure(
        Namespace(), "0", task, _valid_sequence_info(), context
    )

    assert issue is not None
    assert issue.code == "INVALID_SEQUENCE_FIELD"
    assert "same complete assistant action map" in issue.explanation


def test_authored_dependency_layer_accepts_valid_non_selectable_full_map_action():
    from env.gen_helpers.generation_dry_run import _validate_original_dependencies

    selected = ("single", "selected_constraint", {"id": "id"})
    non_selectable = ("single", "internal_constraint", {"id": "id"})
    task = {
        GEN_KEYS.USER_GOAL_LIST: ["selected_action"],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "selected_action": selected,
            "internal_action": non_selectable,
        },
    }
    selector = Namespace(
        action_list_dependencies={"selected_action": [selected]},
        enforce_semantic_constraint_groups=False,
    )

    issue = _validate_original_dependencies(
        Namespace(),
        "0",
        task,
        {},
        Namespace(
            original_dependencies={
                "selected_action": [selected],
                "internal_action": [non_selectable],
            },
            dependency_selector=selector,
        ),
    )

    assert issue is None


def test_original_dependency_drift_rejects_stale_non_selected_full_map_action():
    from env.gen_helpers.generation_dry_run import _validate_original_dependencies

    selected = ("single", "selected_constraint", {"id": "id"})
    current_non_selectable = ("single", "current_internal_constraint", {"id": "id"})
    stale_non_selectable = ("single", "stale_internal_constraint", {"id": "id"})
    task = {
        GEN_KEYS.USER_GOAL_LIST: ["selected_action"],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "selected_action": selected,
            "internal_action": stale_non_selectable,
        },
    }
    selector = Namespace(
        action_list_dependencies={"selected_action": [selected]},
        enforce_semantic_constraint_groups=False,
    )

    issue = _validate_original_dependencies(
        Namespace(),
        "0",
        task,
        {},
        Namespace(
            original_dependencies={
                "selected_action": [selected],
                "internal_action": [current_non_selectable],
            },
            dependency_selector=selector,
        ),
    )

    assert issue is not None
    assert issue.code == "ORIGINAL_DEPENDENCY_DRIFT"
    assert "internal_action" in issue.explanation


@pytest.mark.parametrize(
    "selectable_variants",
    [
        None,
        [("single", "different_selectable_constraint", {"id": "id"})],
    ],
)
def test_dependency_not_selectable_rejects_selected_action_not_matching_selector(
    selectable_variants,
):
    from env.gen_helpers.generation_dry_run import _validate_original_dependencies

    full_map_only = ("single", "full_map_only_constraint", {"id": "id"})
    task = {
        GEN_KEYS.USER_GOAL_LIST: ["selected_action"],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "selected_action": full_map_only,
        },
    }
    selector_dependencies = (
        {} if selectable_variants is None else {"selected_action": selectable_variants}
    )

    issue = _validate_original_dependencies(
        Namespace(),
        "0",
        task,
        {},
        Namespace(
            original_dependencies={"selected_action": [full_map_only]},
            dependency_selector=Namespace(
                action_list_dependencies=selector_dependencies,
                enforce_semantic_constraint_groups=False,
            ),
        ),
    )

    assert issue is not None
    assert issue.code == "DEPENDENCY_NOT_SELECTABLE"
    assert "selected_action" in issue.explanation


def test_validation_context_keeps_complete_authored_map_and_filtered_selector():
    from env.gen_helpers.generation_dry_run import _build_validation_context

    context = _build_validation_context(
        Namespace(domain="bank", dependency_option="random")
    )

    assert "login_user" in context.original_dependencies
    assert "login_user" not in context.dependency_selector.action_list_dependencies


def _captured_generation_pair(tasks_path: Path):
    tasks_document = json.loads(tasks_path.read_text(encoding="utf-8"))
    task_info_path = Path(str(tasks_path).replace("_tasks.json", "_tasks_info.json"))
    task_info_document = json.loads(task_info_path.read_text(encoding="utf-8"))
    return tasks_document, task_info_document


def test_original_dependency_drift_unifies_all_abcd_and_bank_historical_cases():
    from env.gen_helpers import generation_dry_run

    cases = json.loads(
        Path(
            "tests/fixtures/gen/historical_original_dependency_drift_cases.json"
        ).read_text(encoding="utf-8")
    )
    observed: dict[str, str] = {}
    for case in cases:
        args = Namespace(domain=case["domain"], dependency_option="random")
        context = generation_dry_run._build_validation_context(args)
        action = case["action"]
        task = {
            GEN_KEYS.USER_GOAL_LIST: [action],
            GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
                action: case["stale_dependency"]
            },
        }

        issue = generation_dry_run._validate_original_dependencies(
            args, case["domain"], task, {}, context
        )

        assert issue is not None
        observed[case["domain"]] = issue.code

    assert observed == {
        "abcd": "ORIGINAL_DEPENDENCY_DRIFT",
        "bank": "ORIGINAL_DEPENDENCY_DRIFT",
    }


def test_dependency_group_incompatible_classifies_exact_hotel_maximum_stay_case():
    from env.gen_helpers import generation_dry_run

    issues: list[tuple[str, str, str]] = []
    for tasks_path in sorted(Path("data/gen").glob("*/hotel_*_tasks.json")):
        tasks_document, _ = _captured_generation_pair(tasks_path)
        args = Namespace(**tasks_document[GEN_KEYS.ARGS])
        context = generation_dry_run._build_validation_context(args)
        for sequence_id, task in tasks_document[GEN_KEYS.TASKS].items():
            issue = generation_dry_run._validate_original_dependencies(
                args, sequence_id, task, {}, context
            )
            if issue is not None:
                issues.append((tasks_path.parent.name, sequence_id, issue.code))

    assert issues == [("l3-n10", "1", "DEPENDENCY_GROUP_INCOMPATIBLE")]


def test_selected_constraints_accept_former_university_opportunity_false_positives():
    from env.gen_helpers import generation_dry_run

    tasks_path = Path(
        "data/gen/l3-n10/university_3_10_200000001011_tasks.json"
    )
    tasks_document, task_info_document = _captured_generation_pair(tasks_path)
    args = Namespace(**tasks_document[GEN_KEYS.ARGS])
    context = generation_dry_run._build_validation_context(args)
    for sequence_id in ("3", "8", "9"):
        issue = generation_dry_run._validate_initial_state(
            args,
            sequence_id,
            tasks_document[GEN_KEYS.TASKS][sequence_id],
            task_info_document[GEN_KEYS.TASKS_INFO][sequence_id],
            context,
        )
        assert issue is None


def _bank_enriched_task_info_fixture():
    from env.gen_helpers.generation_dry_run import _build_validation_context
    from env.gen_helpers.sequence_identity import (
        build_sequence_identity,
        canonical_dependency_identity,
    )
    from env.helpers import (
        dfsgather_constr_singles_dep_list,
        dfsgather_constr_singles_dep_set,
        expand_action_dependencies_for_persistence,
        gather_action_deps_with_additional_info,
        hashable_dep,
        insert_top_level_aid_into_action_deps,
    )

    context = _build_validation_context(
        Namespace(domain="bank", dependency_option="random")
    )
    action = "transfer_funds"
    original = {
        action_name: copy.deepcopy(variants[0])
        for action_name, variants in context.original_dependencies.items()
    }
    original[action] = copy.deepcopy(
        next(
            variant
            for variant in context.original_dependencies[action]
            if any(
                dependency[1] == "logged_in_user"
                for dependency in dfsgather_constr_singles_dep_set(variant)
            )
        )
    )
    expanded = expand_action_dependencies_for_persistence(
        original,
        context.constraint_links,
        context.constraint_dependencies,
        context.action_parameters,
        prune_dep=True,
    )
    enriched = gather_action_deps_with_additional_info(
        original,
        prune_dep=True,
        constr_links=context.constraint_links,
        act_innate_deps=context.innate_dependencies,
        constr_deps=context.constraint_dependencies,
        action_parameters=context.action_parameters,
    )
    enriched = insert_top_level_aid_into_action_deps(
        enriched,
        context.innate_dependencies,
        prune_dep=True,
    )
    dependencies = dfsgather_constr_singles_dep_list(enriched[action])
    task_perm = {
        hashable_dep(dependency): int(not dependency[1].startswith("not "))
        for dependency in dependencies
    }
    unique_diagnostics = {
        canonical_dependency_identity(dependency): dependency
        for dependency in dependencies
    }
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original,
        GEN_KEYS.ACTION_DEPENDENCIES: expanded,
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            actions=[action],
            expanded_dependencies_by_action=enriched,
            action_task_perms=[task_perm],
            action_task_results=[1],
        ),
        GEN_KEYS.VERIFICATION_RESULTS_LIST: [
            [
                ["expected 1 actual 1", dependency]
                for dependency in unique_diagnostics.values()
            ]
        ],
    }
    return context, task, task_info, enriched


def test_task_info_layer_accepts_normal_enriched_tree_with_complete_persisted_maps():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.helpers import dfsgather_constr_singles_dep_set

    context, task, task_info, enriched = _bank_enriched_task_info_fixture()
    action = task[GEN_KEYS.USER_GOAL_LIST][0]
    enriched_names = {
        dependency[1]
        for dependency in dfsgather_constr_singles_dep_set(enriched[action])
    }

    assert set(task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]) == set(
        context.original_dependencies
    )
    assert set(task[GEN_KEYS.ACTION_DEPENDENCIES]) == set(
        context.original_dependencies
    )
    persisted_names = {
        dependency[1]
        for dependency in dfsgather_constr_singles_dep_set(
            task[GEN_KEYS.ACTION_DEPENDENCIES][action]
        )
    }
    assert {"login_user", "amount_positive_restr"}.issubset(enriched_names)
    assert "internal_check_username_exist" in enriched_names
    assert "logged_in_user" in persisted_names
    assert "logged_in_user" not in enriched_names
    assert _validate_task_info(
        Namespace(), "0", task, task_info, context
    ) is None


def test_task_info_layer_rejects_altered_enriched_constraint_vector():
    from env.gen_helpers.generation_dry_run import _validate_task_info

    context, task, task_info, _enriched = _bank_enriched_task_info_fixture()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"][0][
        '["single","fabricated_constraint",null]'
    ] = 1

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None and issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_rejects_altered_enriched_sequence_identity():
    from env.gen_helpers.generation_dry_run import _validate_task_info

    context, task, task_info, _enriched = _bank_enriched_task_info_fixture()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY]["key"] = "altered-key"

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None and issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_uses_shared_paired_identity_reconstruction(monkeypatch):
    from env.gen_helpers import generation_dry_run

    context, task, task_info, _enriched = _bank_enriched_task_info_fixture()

    def reject_paired_identity(*_args, **_kwargs):
        raise ValueError("shared paired rejection")

    monkeypatch.setattr(
        generation_dry_run,
        "reconstruct_paired_sequence_identity",
        reject_paired_identity,
        raising=False,
    )

    issue = generation_dry_run._validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_task_info_layer_rejects_incomplete_retained_diagnostics_after_tree_change():
    from env.gen_helpers.generation_dry_run import _validate_task_info

    context, task, task_info, _enriched = _bank_enriched_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0].pop()
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def _abcd_refund_dry_run_fixture(*, exhausted: bool):
    from env.gen_helpers.generation_dry_run import _build_validation_context
    from env.gen_helpers.sequence_identity import build_sequence_identity
    from env.helpers import (
        dfsgather_constr_singles_dep_list,
        expand_action_dependencies_for_persistence,
        gather_action_deps_with_additional_info,
        hashable_dep,
        insert_top_level_aid_into_action_deps,
    )
    from env.variables import domain_keys

    args = Namespace(domain="abcd", dependency_option="random", seed=17)
    context = _build_validation_context(args)
    action = "initiate_refund"
    current_original = copy.deepcopy(context.original_dependencies[action][0])
    expanded = expand_action_dependencies_for_persistence(
        {action: current_original},
        context.constraint_links,
        context.constraint_dependencies,
        context.action_parameters,
    )
    permutation = gather_action_deps_with_additional_info(
        {action: current_original},
        constr_links=context.constraint_links,
        act_innate_deps=context.innate_dependencies,
        constr_deps=context.constraint_dependencies,
        action_parameters=context.action_parameters,
    )
    permutation = insert_top_level_aid_into_action_deps(
        permutation, context.innate_dependencies
    )
    task_perm = {
        hashable_dep(dep): 0 if dep[1].startswith("not ") else 1
        for dep in dfsgather_constr_singles_dep_list(permutation[action])
    }
    database = domain_keys["abcd_strict"]().evaluation_get_database()
    dep_params = domain_keys["abcd_strict"]().evaluation_get_dependency_parameters()
    if exhausted:
        user_known = {
            "account_id": "xjiw8ufp3b", "email": "cminh730@email.com",
            "items": ["michael_kors jeans"], "order_id": "3348917502",
            "quantities": [1], "real_name": "crystal minh",
            "refund_method": "gift_card", "username": "cminh730",
        }
    else:
        user_known = {
            "account_id": "ptpmf0kksa", "email": "aphoenix939@email.com",
            "items": ["michael_kors shirt"], "order_id": "7916676427",
            "quantities": [1], "real_name": "alessandro phoenix",
            "refund_method": "gift_card", "username": "aphoenix939",
        }
    task = {
        GEN_KEYS.USER_GOAL_LIST: [action], GEN_KEYS.SEQ_SEED: "sequence-seed",
        GEN_KEYS.USER_KNOWN_LIST: [user_known],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [1],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {action: current_original},
        GEN_KEYS.ACTION_DEPENDENCIES: expanded,
        GEN_KEYS.INITIAL_DATABASE: database,
        GEN_KEYS.DEPENDENCY_PARAMETERS: dep_params,
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            actions=[action],
            expanded_dependencies_by_action={action: permutation[action]},
            action_task_perms=[task_perm], action_task_results=[1],
        )
    }
    return args, context, task, task_info


def test_abcd_dependency_drift_then_corrected_fixture_exposes_concrete_capacity_failure():
    from env.gen_helpers.generation_dry_run import (
        _validate_original_dependencies,
        _validate_semantic_replay,
        replay_repaired_generation_sequence,
    )

    args, context, task, task_info = _abcd_refund_dry_run_fixture(exhausted=True)
    corrected = copy.deepcopy(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["initiate_refund"]
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["initiate_refund"] = (
        corrected[0],
        [
            dep for dep in corrected[1]
            if not (dep[0] == "single" and dep[1] == "all_products_refundable")
        ],
    )

    first_issue = _validate_original_dependencies(args, "0", task, task_info, context)
    assert first_issue is not None and first_issue.code == "ORIGINAL_DEPENDENCY_DRIFT"

    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["initiate_refund"] = corrected
    semantic_issue = _validate_semantic_replay(args, "0", task, task_info, context)
    assert semantic_issue is not None and semantic_issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert "all_products_refundable" in semantic_issue.explanation
    replayed = replay_repaired_generation_sequence(
        args, "0", task, task_info, context
    )
    assert replayed.issue_code == "SEMANTIC_REPLAY_MISMATCH"
    assert replayed.actual_results[0][
        next(
            key
            for key in replayed.actual_results[0]
            if key[1] == "all_products_refundable"
        )
    ] == 0
    assert "order_id" not in first_issue.explanation  # no placeholder-name linkage inference


def test_real_domain_sensitive_replay_preserves_seeded_carried_state_and_trace_parity(monkeypatch):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers import sensitive_randomization
    from env.variables import gather_sensitive_randomization_mapping

    tasks_path = Path("data/gen/l5-n10/onlinemarket_5_10_200001001100_tasks.json")
    info_path = Path("data/gen/l5-n10/onlinemarket_5_10_200001001100_tasks_info.json")
    tasks_doc = json.loads(tasks_path.read_text(encoding="utf-8"))
    info_doc = json.loads(info_path.read_text(encoding="utf-8"))
    args = Namespace(
        domain="onlinemarket",
        dependency_option=tasks_doc[GEN_KEYS.ARGS]["dependency_option"],
        seed=tasks_doc[GEN_KEYS.ARGS].get("seed", 0),
    )
    task = tasks_doc[GEN_KEYS.TASKS]["8"]
    task_info = info_doc[GEN_KEYS.TASKS_INFO]["8"]
    protected_calls = []
    original_register = sensitive_randomization.register_protected_return_values

    def recording_register(mapping, action_log, final_seen, step_index):
        protected_calls.append((step_index, copy.deepcopy(action_log)))
        return original_register(mapping, action_log, final_seen, step_index)

    monkeypatch.setattr(
        "env.gen_helpers.sensitive_randomization.register_protected_return_values",
        recording_register,
    )
    traces = []
    for _ in range(2):
        context = generation_dry_run._build_validation_context(args)
        assert context.sensitive_randomization_mapping == gather_sensitive_randomization_mapping("onlinemarket")
        issue = generation_dry_run._validate_semantic_replay(args, "8", task, task_info, context)
        assert issue is None
        traces.append(context.replay_traces["8"])

    assert traces[0] == traces[1]
    actions = [entry.action for entry in traces[0]]
    assert "add_shipping_address" in actions and "place_order" in actions
    assert any(action == "place_order" for _, log in protected_calls for action, _ in log)
    place_order_trace = next(entry for entry in traces[0] if entry.action == "place_order")
    assert place_order_trace.post_database != task[GEN_KEYS.INITIAL_DATABASE]


def test_semantic_replay_post_action_filter_does_not_override_constraint_mismatch(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    filter_calls = []

    class RejectMutatedDatabase:
        def filter_state(self, state, state_option, action=None):
            filter_calls.append((copy.deepcopy(state), state_option, action))
            if state_option == 0 and state.get("valid_db") is not True:
                return False, ["database must remain valid"], ["valid_database"]
            return True, [], []

    def encoded_constraint_failure(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="mutate_state",
            parameters={"token": "value"},
            result=True,
            database={"valid_db": False},
        )
        return (
            6,
            {"valid_db": False},
            {("single", "constraint", None): (1, 0)},
            set(),
            [("mutate_state", True)],
        )

    monkeypatch.setitem(domain_database_filter_keys, "post_state_test", RejectMutatedDatabase)
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_constraint_failure,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.INITIAL_DATABASE] = {"valid_db": True}
    task_info = _valid_sequence_info()
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="post_state_test", seed=3), "0", task, task_info, context
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert "constraint" in issue.explanation
    assert issue.replay_trace[-1].action == "mutate_state"
    assert filter_calls == []


def test_semantic_replay_post_action_filter_is_not_invoked_for_final_mutation(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    filter_calls = []

    class RejectMutatedDatabase:
        def filter_state(self, state, state_option, action=None):
            filter_calls.append((copy.deepcopy(state), state_option, action))
            if state_option == 0 and state.get("valid_db") is not True:
                return False, ["database must remain valid"], ["valid_database"]
            return True, [], []

    def encoded_post_state_failure(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="final_lookup",
            parameters={},
            result=True,
            database={"valid_db": False},
        )
        return 7, {"valid_db": False}, {}, set(), [("final_lookup", True)]

    monkeypatch.setitem(
        domain_database_filter_keys, "final_post_state_test", RejectMutatedDatabase
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_post_state_failure,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.INITIAL_DATABASE] = {"valid_db": True}
    task_info = _valid_sequence_info()
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="final_post_state_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None
    assert filter_calls == []


def test_semantic_replay_sequence_state_filter_final_is_last_mutation_not_last_step(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace
    import env.gen_helpers.task_verification as task_verification

    class RejectStatefulSuffix:
        last_failed_filters = ["stateful_suffix_filter"]

        def __call__(self, *, database, dep_params):
            del database, dep_params
            return False

    class AdmitStaticSuffix:
        def filter_task_sequence(self, *_args):
            return True, [], RejectStatefulSuffix(), []

    def successful_replay(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="first_action",
            parameters={},
            result=True,
            database={"valid_db": False},
        )
        return 7, {"valid_db": False}, {}, set(), [("first_action", True)]

    monkeypatch.setitem(
        domain_sequence_filter_keys, "last_mutation_test", AdmitStaticSuffix
    )
    monkeypatch.setattr(
        task_verification,
        "_action_may_change_database",
        lambda _domain, action: action == "first_action",
    )
    monkeypatch.setattr(
        task_verification,
        "verify_generation_success",
        successful_replay,
    )
    task, task_info, context = _two_step_semantic_replay_task()
    task[GEN_KEYS.INITIAL_DATABASE] = {"valid_db": True}

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="last_mutation_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "SEQUENCE_STATE_FILTER_REJECTED"
    assert issue.context["state_position"] == "final"


def _prerequisite_mutation_sequence_state_issue(
    monkeypatch,
    *,
    include_later_mutation: bool,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace
    import env.gen_helpers.task_verification as task_verification

    class RejectStatefulSuffix:
        last_failed_filters = ["stateful_suffix_filter"]

        def __call__(self, *, database, dep_params):
            del database, dep_params
            return False

    class AdmitStaticSuffix:
        def filter_task_sequence(self, *_args):
            return True, [], RejectStatefulSuffix(), []

    def successful_prerequisite_replay(
        *_args, replay_trace, sequence_step_index, **_kwargs
    ):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="mutating_prerequisite",
            parameters={},
            result=True,
            database={"mutated": True},
        )
        return 7, {"mutated": True}, {}, set(), [
            ("mutating_prerequisite", True),
            ("read_only_goal", True),
        ]

    monkeypatch.setitem(
        domain_sequence_filter_keys,
        "prerequisite_state_position_test",
        AdmitStaticSuffix,
    )
    monkeypatch.setattr(
        task_verification,
        "_action_may_change_database",
        lambda _domain, action: action
        in {"mutating_prerequisite", "later_mutation"},
    )
    monkeypatch.setattr(
        task_verification,
        "verify_generation_success",
        successful_prerequisite_replay,
    )
    task = _valid_sequence_payload()
    actions = [
        "read_only_goal",
        "later_mutation" if include_later_mutation else "later_read_only",
    ]
    task[GEN_KEYS.USER_GOAL_LIST] = actions
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        action: None for action in actions
    }
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {action: None for action in actions}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{} for _action in actions]
    task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST] = [1 for _action in actions]
    task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST] = [-1 for _action in actions]
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"] = [
        {} for _action in actions
    ]
    context = Namespace(
        innate_dependencies={
            "mutating_prerequisite": None,
            **{action: None for action in actions},
        },
        constraint_links={},
        constraint_dependencies={},
        action_parameters={
            "mutating_prerequisite": set(),
            **{action: set() for action in actions},
        },
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    return generation_dry_run._validate_semantic_replay(
        Namespace(domain="prerequisite_state_position_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )


def test_sequence_state_position_is_final_for_prerequisite_mutation_before_read_only_goal(
    monkeypatch,
):
    issue = _prerequisite_mutation_sequence_state_issue(
        monkeypatch,
        include_later_mutation=False,
    )

    assert issue is not None
    assert issue.code == "SEQUENCE_STATE_FILTER_REJECTED"
    assert issue.context["responsible_action"] == "mutating_prerequisite"
    assert issue.context["state_position"] == "final"


def test_sequence_state_position_is_intermediate_when_later_step_may_mutate(
    monkeypatch,
):
    issue = _prerequisite_mutation_sequence_state_issue(
        monkeypatch,
        include_later_mutation=True,
    )

    assert issue is not None
    assert issue.code == "SEQUENCE_STATE_FILTER_REJECTED"
    assert issue.context["responsible_action"] == "mutating_prerequisite"
    assert issue.context["state_position"] == "intermediate"


@pytest.mark.parametrize("failure_kind", ["exception", "unusable_result"])
def test_semantic_replay_error_distinguishes_execution_failure_from_mismatch(
    monkeypatch, failure_kind,
):
    from env.gen_helpers import generation_dry_run

    def failed_replay(*_args, **_kwargs):
        if failure_kind == "exception":
            raise RuntimeError("action execution failed")
        return 7, None, {}, set(), []

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success", failed_replay
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="semantic_error_test", seed=3),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None
    assert issue.code == "SEMANTIC_REPLAY_ERROR"


def test_semantic_replay_error_rejects_malformed_action_log_and_preserves_trace(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.task_verification import append_semantic_replay_trace
    from env.variables import gather_sensitive_randomization_mapping

    def replay_with_malformed_action_log(
        *_args, replay_trace, sequence_step_index, **_kwargs
    ):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="final_lookup",
            parameters={},
            result=True,
            database={"accounts": {}},
        )
        return 7, {"accounts": {}}, {}, set(), [(42, (True, "protected"))]

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        replay_with_malformed_action_log,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.INITIAL_DATABASE] = {"accounts": {}}
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=gather_sensitive_randomization_mapping(
            "onlinemarket"
        ),
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="malformed_action_log_test", seed=3),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_ERROR"
    assert [entry.action for entry in issue.replay_trace] == ["final_lookup"]
    assert context.replay_traces["0"] == issue.replay_trace


def _two_step_semantic_replay_task():
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["first_action", "second_action"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        "first_action": None,
        "second_action": None,
    }
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {
        "first_action": None,
        "second_action": None,
    }
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}, {}]
    task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST] = [1, 1]
    task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST] = [-1, -1]
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY]["constraint_results"] = [{}, {}]
    context = Namespace(
        innate_dependencies={"first_action": None, "second_action": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"first_action": set(), "second_action": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )
    return task, task_info, context


def _unreached_replay_marker(
    terminal_step_index: int = 0,
    issue_code: str = "SEQUENCE_STATE_FILTER_REJECTED",
):
    return {
        GEN_KEYS.REPLAY_UNREACHED: {
            GEN_KEYS.TERMINAL_STEP_INDEX: terminal_step_index,
            GEN_KEYS.TERMINAL_ISSUE_CODE: issue_code,
        }
    }


def _two_step_unreached_task_info_fixture():
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task, task_info, context = _two_step_semantic_replay_task()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["first_action", "second_action"],
        {"first_action": None, "second_action": None},
        [{}, {}],
        [1, 1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        "no issue",
        _unreached_replay_marker(),
    ]
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    return task, task_info, context


def test_replay_evidence_v1_post_state_termination_is_task_info_drift():
    from env.gen_helpers.generation_dry_run import _validate_task_info

    task, task_info, context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
        _unreached_replay_marker(issue_code="POST_STATE_INVALID")
    )

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"
    assert "scenario" not in issue.explanation.lower()


def test_task_info_accepts_contiguous_executed_prefix_and_unreached_suffix():
    from env.gen_helpers.generation_dry_run import _validate_task_info

    task, task_info, context = _two_step_unreached_task_info_fixture()

    assert _validate_task_info(
        Namespace(), "0", task, task_info, context
    ) is None


@pytest.mark.parametrize("schema_version", [None, True, "1", 3])
def test_task_info_rejects_marker_without_exact_replay_schema(schema_version):
    from env.gen_helpers.generation_dry_run import _validate_task_info

    task, task_info, context = _two_step_unreached_task_info_fixture()
    if schema_version is None:
        task_info.pop(GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION)
    else:
        task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = schema_version

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


@pytest.mark.parametrize("corruption", ["missing", "malformed"])
def test_unreached_suffix_rejects_incomplete_executed_diagnostics(corruption: str):
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task, task_info, context = _two_step_unreached_task_info_fixture()
    dependency = ("single", "ready", None)
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["first_action"] = dependency
    task[GEN_KEYS.ACTION_DEPENDENCIES]["first_action"] = dependency
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["first_action", "second_action"],
        {"first_action": dependency, "second_action": None},
        [{dependency: 1}, {}],
        [1, 1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] = [
        ["expected 1 actual 1", dependency]
    ]
    if corruption == "missing":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] = "no issue"
    else:
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0][0][0] = (
            "expected 1 actual 2"
        )

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


@pytest.mark.parametrize(
    "corruption",
    [
        "malformed_marker",
        "marker_key_collision",
        "misordered_marker",
        "marker_before_terminal_step",
        "terminal_code_disagreement",
    ],
)
def test_task_info_rejects_malformed_or_misordered_unreached_markers(corruption: str):
    from env.gen_helpers.generation_dry_run import _validate_task_info

    task, task_info, context = _two_step_unreached_task_info_fixture()
    if corruption == "malformed_marker":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = {
            GEN_KEYS.REPLAY_UNREACHED: {
                GEN_KEYS.TERMINAL_STEP_INDEX: 0,
            }
        }
    elif corruption == "marker_key_collision":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1]["stale_actual"] = 1
    elif corruption == "misordered_marker":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST].reverse()
    elif corruption == "marker_before_terminal_step":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] = (
            _unreached_replay_marker(terminal_step_index=1)
        )
    else:
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
            _unreached_replay_marker(issue_code="SEMANTIC_REPLAY_MISMATCH")
        )
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST].append(
            _unreached_replay_marker(issue_code="SEQUENCE_STATE_FILTER_REJECTED")
        )
        task[GEN_KEYS.USER_GOAL_LIST].append("third_action")
        task[GEN_KEYS.USER_KNOWN_LIST].append({})
        task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST].append(1)
        task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST].append(-1)
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["third_action"] = None
        task[GEN_KEYS.ACTION_DEPENDENCIES]["third_action"] = None
        context.innate_dependencies["third_action"] = None
        context.action_parameters["third_action"] = set()
        from env.gen_helpers.sequence_identity import build_sequence_identity

        task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
            ["first_action", "second_action", "third_action"],
            {
                "first_action": None,
                "second_action": None,
                "third_action": None,
            },
            [{}, {}, {}],
            [1, 1, 1],
        )

    issue = _validate_task_info(Namespace(), "0", task, task_info, context)

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_early_termination_replay_result_reproduces_exact_terminal_step_and_code(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run

    calls: list[int] = []

    def terminal_mismatch(*_args, sequence_step_index, **_kwargs):
        calls.append(sequence_step_index)
        return 4, {"step": sequence_step_index}, {}, set(), []

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        terminal_mismatch,
    )
    task, task_info, context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
        _unreached_replay_marker(issue_code="SEMANTIC_REPLAY_MISMATCH")
    )

    replay = generation_dry_run.replay_repaired_generation_sequence(
        Namespace(domain="terminal_step_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert calls == [0]
    assert replay.issue_code == "SEMANTIC_REPLAY_MISMATCH"
    assert replay.terminal_step_index == 0
    assert replay.unreached_step_indices == (1,)
    assert replay.actual_results == [{}]


def test_complete_validation_rejects_canonical_executed_actual_flip_at_same_terminal(
    monkeypatch,
    tmp_path: Path,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_repair import (
        GenerationRunRepairResult,
        RepairClassification,
        build_repair_outcome_metadata,
    )
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "ready", None)
    task, task_info, context = _two_step_unreached_task_info_fixture()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["first_action"] = dependency
    task[GEN_KEYS.ACTION_DEPENDENCIES]["first_action"] = dependency
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["first_action", "second_action"],
        {"first_action": dependency, "second_action": None},
        [{dependency: 1}, {}],
        [1, 1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] = [
        ["expected 1 actual 0", dependency]
    ]
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
        _unreached_replay_marker(issue_code="SEMANTIC_REPLAY_MISMATCH")
    )

    def same_terminal_with_actual_one(*_args, sequence_step_index, **_kwargs):
        assert sequence_step_index == 0
        return 4, {}, {dependency: (1, 1)}, set(), []

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        same_terminal_with_actual_one,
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
    repaired = GenerationRunRepairResult(
        tasks={"0": copy.deepcopy(task)},
        tasks_info={"0": copy.deepcopy(task_info)},
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={"0": "SEMANTIC_REPLAY_MISMATCH"},
    )
    repair_outcome = build_repair_outcome_metadata(repaired)
    candidate_snapshot = _snapshot(
        tmp_path,
        canonical_persisted_json_value(repaired.tasks),
        canonical_persisted_json_value(repaired.tasks_info),
    )
    candidate_snapshot.tasks_run.document[GEN_KEYS.INFO][
        GEN_KEYS.REPAIR_OUTCOME
    ] = copy.deepcopy(repair_outcome)
    candidate_snapshot.tasks_info_run.document[GEN_KEYS.INFO][
        GEN_KEYS.REPAIR_OUTCOME
    ] = copy.deepcopy(repair_outcome)
    candidate_plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(num_sequences=1, domain="actual_flip_test", seed=3),
        candidate_snapshot,
    )
    source_task = copy.deepcopy(task)
    source_task[GEN_KEYS.SEQ_SEED] = "source-seed"
    source_plan = generation_dry_run.GenerationValidationPlan()
    source_plan.sequence_results["0"] = "TASK_INFO_DRIFT: source repair issue"

    decision = generation_dry_run.evaluate_repaired_generation_pair(
        source_snapshot=_snapshot(tmp_path, {"0": source_task}, {"0": {"old": True}}),
        source_plan=source_plan,
        candidate_snapshot=candidate_snapshot,
        candidate_plan=candidate_plan,
        repair_result=repaired,
        expected_repair_outcome=repair_outcome,
    )

    assert decision.accepted is False
    assert candidate_plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")


@pytest.mark.parametrize(
    ("candidate_code", "terminal_step"),
    [("PASS", None), ("SEMANTIC_REPLAY_MISMATCH", 1)],
    ids=["full-pass", "final-step-terminal"],
)
@pytest.mark.parametrize(
    "evidence_case",
    ["actual-flip", "non-binary", "duplicate-key", "wrong-key"],
)
def test_complete_validation_rejects_no_marker_actual_flip_or_malformed_vector(
    monkeypatch,
    tmp_path: Path,
    candidate_code: str,
    terminal_step: int | None,
    evidence_case: str,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value
    from env.gen_helpers.generation_repair import (
        GenerationRunRepairResult,
        RepairClassification,
        build_repair_outcome_metadata,
    )
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "ready", None)
    task, task_info, context = _two_step_semantic_replay_task()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {
        "first_action": dependency,
        "second_action": dependency,
    }
    task[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
    )
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["first_action", "second_action"],
        task[GEN_KEYS.ACTION_DEPENDENCIES],
        [{dependency: 1}, {dependency: 1}],
        [1, 1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 1", dependency]],
        [["expected 1 actual 0", dependency]],
    ]
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    final_diagnostics = task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1]
    if evidence_case == "non-binary":
        final_diagnostics[0][0] = "expected 9 actual 8"
    elif evidence_case == "duplicate-key":
        final_diagnostics.append(copy.deepcopy(final_diagnostics[0]))
    elif evidence_case == "wrong-key":
        final_diagnostics[0][1] = ("single", "other_constraint", None)
    elif evidence_case != "actual-flip":
        raise AssertionError(evidence_case)

    def fresh_actual_one(*_args, sequence_step_index, **_kwargs):
        encoded = 4 if sequence_step_index == terminal_step else 7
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
    repaired = GenerationRunRepairResult(
        tasks={"0": copy.deepcopy(task)},
        tasks_info={"0": copy.deepcopy(task_info)},
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues=(
            {} if candidate_code == "PASS" else {"0": candidate_code}
        ),
    )
    repair_outcome = build_repair_outcome_metadata(repaired)
    candidate_snapshot = _snapshot(
        tmp_path,
        canonical_persisted_json_value(repaired.tasks),
        canonical_persisted_json_value(repaired.tasks_info),
    )
    candidate_snapshot.tasks_run.document[GEN_KEYS.INFO][
        GEN_KEYS.REPAIR_OUTCOME
    ] = copy.deepcopy(repair_outcome)
    candidate_snapshot.tasks_info_run.document[GEN_KEYS.INFO][
        GEN_KEYS.REPAIR_OUTCOME
    ] = copy.deepcopy(repair_outcome)
    candidate_plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(num_sequences=1, domain="no_marker_actual_flip", seed=3),
        candidate_snapshot,
    )
    source_plan = generation_dry_run.GenerationValidationPlan()
    source_plan.sequence_results["0"] = "TASK_INFO_DRIFT: source repair issue"

    decision = generation_dry_run.evaluate_repaired_generation_pair(
        source_snapshot=_snapshot(
            tmp_path,
            {"0": {GEN_KEYS.SEQ_SEED: "source-seed"}},
            {"0": {"old": True}},
        ),
        source_plan=source_plan,
        candidate_snapshot=candidate_snapshot,
        candidate_plan=candidate_plan,
        repair_result=repaired,
        expected_repair_outcome=repair_outcome,
    )

    assert decision.accepted is False
    assert candidate_plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")


def test_normal_layer_order_malformed_no_marker_vector_precedes_initial_state_issue(
    monkeypatch,
    tmp_path: Path,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "sample_constraint", {"account_id": "account_id"})
    result_key = (
        "single",
        "sample_constraint",
        ("account_id", "account_id"),
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.INITIAL_DATABASE]["accounts"] = []
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 9 actual 8", dependency]]
    ]
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    selector = Namespace(
        action_list_dependencies={"sample_action": [dependency]},
        enforce_semantic_constraint_groups=False,
    )
    context = Namespace(
        original_dependencies={"sample_action": [dependency]},
        dependency_selector=selector,
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
        example_database={"accounts": {}},
        example_dependency_parameters={},
        action_parameter_types={"account_id": "string"},
        database_consistency_exception_rules=[],
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(
            domain="malformed_vector_layer_order",
            num_sequences=1,
            dependency_option="random",
        ),
        _snapshot(tmp_path, {"0": task}, {"0": task_info}),
    )

    assert plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")


def test_legacy_ignored_complete_vector_is_not_reclassified_by_new_schema():
    from env.gen_helpers.generation_dry_run import _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "sample_constraint", {"account_id": "account_id"})
    result_key = (
        "single",
        "sample_constraint",
        ("account_id", "account_id"),
    )
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected -1 actual 0", dependency]]
    ]
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
    )

    assert _validate_task_info(Namespace(), "0", task, task_info, context) is None
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    strict_issue = _validate_task_info(
        Namespace(), "0", task, task_info, context
    )
    assert strict_issue is not None
    assert strict_issue.code == "TASK_INFO_DRIFT"


def test_hotel_l5_n10_sequence_0_step_1_captured_legacy_ignored_vector_remains_outside_v1():
    from env.gen_helpers.generation_dry_run import (
        _canonical_versioned_replay_evidence,
    )

    fixture_path = Path(
        "tests/fixtures/gen/"
        "hotel_l5_n10_200001001100_sequence_0_step_1_legacy_replay_evidence.json"
    )
    assert fixture_path.is_file(), "captured legacy replay fixture is missing"
    captured = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert captured["context"]["sequence_id"] == "0"
    assert captured["context"]["step_index"] == 1
    task = captured["task"]
    task_info = captured["task_info"]
    ignored_diagnostic = task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0][1]
    identity_results = task_info[GEN_KEYS.SEQUENCE_IDENTITY][
        "constraint_results"
    ][0]

    assert GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION not in task_info
    assert ignored_diagnostic[0] == "expected -1 actual 0"
    assert identity_results[
        '["single","has_confirmed_reservation",'
        '["check_in_date","check_in_date","check_out_date",'
        '"check_out_date","guest_name","guest_name"]]'
    ] == 0
    assert _canonical_versioned_replay_evidence(task, task_info) == (None, None)


def test_legacy_stale_complete_actuals_skip_versioned_fresh_reconciliation(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "sample_constraint", {"account_id": "account_id"})
    result_key = (
        "single",
        "sample_constraint",
        ("account_id", "account_id"),
    )
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 0", dependency]]
    ]

    def fresh_actual_one(*_args, **_kwargs):
        return 7, {}, {result_key: (1, 1)}, set(), []

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        fresh_actual_one,
    )

    def context():
        return Namespace(
            innate_dependencies={"sample_action": None},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
            sensitive_randomization_mapping=[],
            replay_traces={},
        )

    assert generation_dry_run._validate_semantic_replay(
        Namespace(domain="legacy_stale_replay", seed=3),
        "0",
        task,
        task_info,
        context(),
    ) is None
    task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    strict_issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="legacy_stale_replay", seed=3),
        "0",
        task,
        task_info,
        context(),
    )
    assert strict_issue is not None
    assert strict_issue.code == "TASK_INFO_DRIFT"


def test_repair_time_replay_rebuilds_stale_marker_while_committed_replay_stays_strict(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.generation_repair import (
        RepairClassification,
        repair_generation_run,
    )
    from env.gen_helpers.sequence_identity import build_sequence_identity

    action = "return_item"
    old_dependency = ("single", "all_products_purchased", None)
    current_dependency = ("single", "all_products_returnable", None)
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = [action, action]
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}, {}]
    task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST] = [1, 1]
    task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST] = [-1, -1]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {action: old_dependency}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
    )
    task[GEN_KEYS.SIMULATED_USER_PROMPT_LIST] = ["first", "second"]
    task[GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] = ["first", "second"]
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            [action, action],
            {action: old_dependency},
            [{old_dependency: 1}, {old_dependency: 1}],
            [1, 1],
        ),
        GEN_KEYS.VERIFICATION_RESULTS_LIST: [
            [["expected 1 actual 1", old_dependency]],
            _unreached_replay_marker(issue_code="SEMANTIC_REPLAY_MISMATCH"),
        ],
        GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: 1,
        GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST: [
            {"action_index": 0, "action": action, "fields": []},
            {"action_index": 1, "action": action, "fields": []},
        ],
    }

    def context(*, constraint_dependencies):
        return Namespace(
            innate_dependencies={action: None},
            constraint_links={},
            constraint_dependencies=constraint_dependencies,
            action_parameters={action: set()},
            sensitive_randomization_mapping=[],
            replay_traces={},
            replay_diagnostics={},
        )

    assert generation_dry_run._validate_task_info(
        Namespace(), "0", task, task_info, context(constraint_dependencies={})
    ) is None

    fresh_expected: list[dict[tuple, int]] = []

    def fresh_terminal(*_args, sequence_step_index, **_kwargs):
        step_results = fresh_expected[sequence_step_index]
        return (
            4,
            {},
            {
                constraint: (expected, expected)
                for constraint, expected in step_results.items()
            },
            set(),
            [],
        )

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        fresh_terminal,
    )
    repair_context = context(
        constraint_dependencies={"all_products_returnable": old_dependency}
    )

    def replay(sequence_id, replay_task, replay_info, expected_results):
        fresh_expected[:] = copy.deepcopy(expected_results)
        return generation_dry_run.replay_repaired_generation_sequence(
            Namespace(domain="stale_marker_repair", seed=3),
            sequence_id,
            replay_task,
            replay_info,
            repair_context,
        )

    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "ORIGINAL_DEPENDENCY_DRIFT"},
        original_drift_migration_domain="abcd",
        current_original_variants={action: [current_dependency]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={action: current_dependency},
        current_customizable_dependencies={action: []},
        constraint_links={},
        constraint_dependencies={"all_products_returnable": old_dependency},
        action_innate_dependencies={action: None},
        action_parameters={action: set()},
        replay_callback=replay,
    )

    assert repaired.classifications == {"0": RepairClassification.REPAIRED}
    assert repaired.post_repair_issues == {"0": "SEMANTIC_REPLAY_MISMATCH"}
    assert task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] == [
        ["expected 1 actual 1", old_dependency]
    ]
    repaired_info = repaired.tasks_info["0"]
    assert repaired_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] == (
        _unreached_replay_marker(issue_code="SEMANTIC_REPLAY_MISMATCH")
    )
    assert repaired_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] != task_info[
        GEN_KEYS.VERIFICATION_RESULTS_LIST
    ]

    committed_context = context(
        constraint_dependencies={"all_products_returnable": old_dependency}
    )
    assert generation_dry_run._validate_task_info(
        Namespace(), "0", repaired.tasks["0"], repaired_info, committed_context
    ) is None
    corrupted_info = copy.deepcopy(repaired_info)
    diagnostic = corrupted_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0][0]
    message = diagnostic[0]
    actual = int(message.rsplit(" ", 1)[1])
    corrupted_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0][0] = (
        f"{message.rsplit(' ', 1)[0]} {1 - actual}",
        diagnostic[1],
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="stale_marker_repair", seed=3),
        "0",
        repaired.tasks["0"],
        corrupted_info,
        committed_context,
    )

    assert issue is not None
    assert issue.code == "TASK_INFO_DRIFT"


def test_semantic_replay_sequence_suffix_filter_rejected_uses_typed_rejection(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    class RejectStaticSuffix:
        def filter_task_sequence(self, *_args):
            return False, [], None, ["static_suffix_filter"]

    def successful_replay(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="first_action",
            parameters={},
            result=True,
            database={"step": sequence_step_index},
        )
        return 7, {"step": sequence_step_index}, {}, set(), []

    monkeypatch.setitem(
        domain_sequence_filter_keys, "static_suffix_test", RejectStaticSuffix
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        successful_replay,
    )
    task, task_info, context = _two_step_semantic_replay_task()

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="static_suffix_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None
    assert issue.code == "SEQUENCE_SUFFIX_FILTER_REJECTED"
    assert issue.context["failed_filter"] == "static_suffix_filter"


def test_semantic_replay_suffix_construction_exception_is_error_not_text_rejection(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    def successful_replay(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="first_action",
            parameters={},
            result=True,
            database={"step": sequence_step_index},
        )
        return 7, {"step": sequence_step_index}, {}, set(), []

    def unexpected_suffix_error(*_args, **_kwargs):
        raise RuntimeError("static suffix filter rejected according to arbitrary text")

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        successful_replay,
    )
    monkeypatch.setattr(
        "env.gen_helpers.verification.progressive_suffix.build_progressive_suffix_check",
        unexpected_suffix_error,
    )
    task, task_info, context = _two_step_semantic_replay_task()

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="unexpected_suffix_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None
    assert issue.code == "SEMANTIC_REPLAY_ERROR"


def test_semantic_replay_post_action_stateful_progressive_rejection_is_sequence_state_filter_rejected(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    class RejectStatefulSuffix:
        last_failed_filters = ["stateful_suffix_filter", "later_filter"]

        def __call__(self, *, database, dep_params):
            del database, dep_params
            return False

    class AdmitStaticSuffix:
        def filter_task_sequence(self, *_args):
            return True, [], RejectStatefulSuffix(), []

    def successful_replay(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="first_action",
            parameters={},
            result=True,
            database={"step": sequence_step_index},
        )
        return 7, {"step": sequence_step_index}, {}, set(), []

    monkeypatch.setitem(
        domain_sequence_filter_keys, "stateful_suffix_test", AdmitStaticSuffix
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        successful_replay,
    )
    task, task_info, context = _two_step_semantic_replay_task()

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="stateful_suffix_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "SEQUENCE_STATE_FILTER_REJECTED"
    assert issue.context == {
        "step_index": 0,
        "responsible_action": "first_action",
        "failed_filter": "stateful_suffix_filter",
        "state_position": "intermediate",
    }


@pytest.mark.parametrize(
    ("evidence_mode", "expected_code", "expected_filter"),
    [
        ("missing", "SEQUENCE_STATE_FILTER_REJECTED", "progressive state filter"),
        ("empty", "SEQUENCE_STATE_FILTER_REJECTED", "progressive state filter"),
        ("valid", "SEQUENCE_STATE_FILTER_REJECTED", "first_stateful_filter"),
        ("none", "SEMANTIC_REPLAY_ERROR", None),
        ("non_string", "SEMANTIC_REPLAY_ERROR", None),
    ],
)
def test_semantic_replay_post_action_sequence_state_filter_evidence_contract(
    monkeypatch, evidence_mode, expected_code, expected_filter,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    class RejectStatefulSuffix:
        def __call__(self, *, database, dep_params):
            del database, dep_params
            return False

    suffix_verifier = RejectStatefulSuffix()
    evidence = {
        "empty": [],
        "valid": ["first_stateful_filter", "second_stateful_filter"],
        "none": None,
        "non_string": ["first_stateful_filter", 2],
    }
    if evidence_mode != "missing":
        setattr(suffix_verifier, "last_failed_filters", evidence[evidence_mode])

    class AdmitStaticSuffix:
        def filter_task_sequence(self, *_args):
            return True, [], suffix_verifier, []

    def successful_replay(*_args, replay_trace, sequence_step_index, **_kwargs):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="first_action",
            parameters={},
            result=True,
            database={"step": sequence_step_index},
        )
        return 7, {"step": sequence_step_index}, {}, set(), []

    monkeypatch.setitem(
        domain_sequence_filter_keys, "stateful_evidence_test", AdmitStaticSuffix
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        successful_replay,
    )
    task, task_info, context = _two_step_semantic_replay_task()

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="stateful_evidence_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == expected_code
    assert [entry.action for entry in issue.replay_trace] == ["first_action"]
    assert context.replay_traces["0"] == issue.replay_trace
    if expected_filter is not None:
        assert issue.context["failed_filter"] == expected_filter
    if evidence_mode in {"missing", "empty"}:
        assert issue.explanation.endswith(f": {expected_filter}")


@pytest.mark.parametrize(
    "evidence_mode",
    ["empty", "valid_failures", "valid_prompts", "missing", "none", "non_string"],
)
def test_semantic_replay_post_action_database_filter_evidence_is_ignored(
    monkeypatch, evidence_mode,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    filter_calls = []

    class EvidenceDatabaseFilter:
        def filter_state(self, _state, state_option, action=None):
            filter_calls.append((state_option, action))
            if state_option != 0:
                return True, [], []
            results = {
                "empty": (False, [], []),
                "valid_failures": (
                    False,
                    ["first_database_prompt"],
                    ["first_database_filter", "second_database_filter"],
                ),
                "valid_prompts": (
                    False,
                    ["first_database_prompt", "second_database_prompt"],
                    [],
                ),
                "missing": (False, []),
                "none": (False, None, []),
                "non_string": (False, [], ["first_database_filter", 2]),
            }
            return results[evidence_mode]

    def encoded_post_state_failure(
        *_args, replay_trace, sequence_step_index, **_kwargs
    ):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="final_lookup",
            parameters={},
            result=True,
            database={"valid_db": False},
        )
        return 4, {"valid_db": False}, {}, set(), [("final_lookup", True)]

    monkeypatch.setitem(
        domain_database_filter_keys, "database_evidence_test", EvidenceDatabaseFilter
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_post_state_failure,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.INITIAL_DATABASE] = {"valid_db": True}
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="database_evidence_test", seed=3),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert [entry.action for entry in issue.replay_trace] == ["final_lookup"]
    assert context.replay_traces["0"] == issue.replay_trace
    assert filter_calls == []


def test_semantic_replay_keeps_true_constraint_mismatch_semantic(monkeypatch):
    from env.gen_helpers import generation_dry_run

    def encoded_semantic_failure(*_args, **_kwargs):
        return (
            6,
            {"valid_db": True},
            {("single", "constraint", None): (1, 0)},
            set(),
            [],
        )

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_semantic_failure,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task_info = _valid_sequence_info()
    context = Namespace(
        innate_dependencies={"final_lookup": None}, constraint_links={},
        constraint_dependencies={}, action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[], replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="semantic_test", seed=3), "0", task, task_info, context
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"


def test_semantic_replay_rejected_post_action_filter_does_not_precede_relevant_mismatch(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    filter_calls = []

    class RejectPostState:
        def filter_state(self, _state, state_option, action=None):
            filter_calls.append((state_option, action))
            if state_option != 0:
                return True, [], []
            return False, [], ["invalid_mutation_state"]

    def encoded_mismatch_with_invalid_post_state(
        *_args, replay_trace, sequence_step_index, **_kwargs
    ):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="final_lookup",
            parameters={},
            result=True,
            database={"valid_db": False},
        )
        return (
            4,
            {"valid_db": False},
            {("single", "constraint", None): (1, 0)},
            set(),
            [("final_lookup", True)],
        )

    monkeypatch.setitem(
        domain_database_filter_keys,
        "post_state_precedence_test",
        RejectPostState,
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_mismatch_with_invalid_post_state,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="post_state_precedence_test", seed=3),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert "constraint" in issue.explanation
    assert context.replay_traces["0"] == issue.replay_trace
    assert filter_calls == []


def _semantic_replay_evidence_issue(
    monkeypatch,
    *,
    encoded=7,
    diagnostics,
    ignored=None,
):
    from env.gen_helpers import generation_dry_run

    def replay_with_evidence(*_args, **_kwargs):
        return (
            encoded,
            {"valid_db": True},
            diagnostics,
            set() if ignored is None else ignored,
            [],
        )

    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        replay_with_evidence,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="semantic_evidence_test", seed=3),
        "0",
        task,
        _valid_sequence_info(),
        context,
    )
    return issue, context


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (True, 0),
        ("1", 0),
        (2, 0),
        (1, True),
        (1, "0"),
        (1, 2),
    ],
)
def test_semantic_replay_error_rejects_noncanonical_diagnostic_values(
    monkeypatch, expected, actual,
):
    issue, _context = _semantic_replay_evidence_issue(
        monkeypatch,
        diagnostics={("single", "constraint", None): (expected, actual)},
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_ERROR"


def test_semantic_replay_error_rejects_noncanonical_diagnostic_key(monkeypatch):
    issue, _context = _semantic_replay_evidence_issue(
        monkeypatch,
        diagnostics={("constraint",): (1, 1)},
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_ERROR"


def test_semantic_replay_error_rejects_ignored_key_absent_from_diagnostics(
    monkeypatch,
):
    missing_key = ("single", "missing_constraint", None)
    issue, _context = _semantic_replay_evidence_issue(
        monkeypatch,
        diagnostics={("single", "constraint", None): (1, 1)},
        ignored={missing_key},
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_ERROR"


def test_semantic_replay_mismatch_uses_relevant_details_even_when_encoded_passes(
    monkeypatch,
):
    completed_key = ("single", "completed_constraint", None)
    ignored_key = ("single", "ignored_constraint", None)
    dont_care_key = ("single", "dont_care_constraint", None)
    issue, context = _semantic_replay_evidence_issue(
        monkeypatch,
        diagnostics={
            completed_key: (1, 0),
            ignored_key: (1, 0),
            dont_care_key: (-1, 0),
        },
        ignored={ignored_key},
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert "completed_constraint" in issue.explanation
    assert "ignored_constraint" not in issue.explanation
    assert "dont_care_constraint" not in issue.explanation
    assert context.replay_diagnostics["0"] == [
        {completed_key: 0, ignored_key: 0, dont_care_key: 0}
    ]


def test_semantic_replay_accepts_ignored_and_dont_care_mismatches(monkeypatch):
    ignored_key = ("single", "ignored_constraint", None)
    dont_care_key = ("single", "dont_care_constraint", None)
    issue, context = _semantic_replay_evidence_issue(
        monkeypatch,
        diagnostics={
            ignored_key: (1, 0),
            dont_care_key: (-1, 0),
        },
        ignored={ignored_key},
    )

    assert issue is None
    assert context.replay_diagnostics["0"] == [
        {ignored_key: 0, dont_care_key: 0}
    ]


def test_semantic_replay_accepts_parameterless_raw_json_vector(monkeypatch):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import build_sequence_identity
    import env.gen_helpers.task_verification as task_verification

    class _ParameterlessDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            return True

        def target(self) -> bool:
            return True

    class _ParameterlessStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None, seed=None):
            del action_deps_innate, action_deps, dep_params, seed
            self.data = data or {}
            self.domain = _ParameterlessDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setitem(
        task_verification.domain_keys, "parameterless_replay", _ParameterlessDomain
    )
    monkeypatch.setitem(
        task_verification.domain_keys,
        "parameterless_replay_strict",
        _ParameterlessStrict,
    )
    observed_task_permutations = []
    real_verify_generation_success = task_verification.verify_generation_success

    def recording_verify_generation_success(*args, **kwargs):
        observed_task_permutations.append(copy.deepcopy(args[6]))
        return real_verify_generation_success(*args, **kwargs)

    monkeypatch.setattr(
        task_verification,
        "verify_generation_success",
        recording_verify_generation_success,
    )
    dependency = ("single", "ready", None)
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["target"]
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"target": dependency}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"target": dependency}
    identity = build_sequence_identity(
        ["target"],
        {"target": dependency},
        [{("single", "ready", None): 1}],
        [1],
    )
    identity = json.loads(json.dumps(identity))
    raw_key = '["single","ready",[]]'
    identity["step_keys"][0][3] = [[raw_key, 1]]
    identity["constraint_results"] = [{raw_key: 1}]
    identity["key"] = json.dumps(
        identity["step_keys"], sort_keys=True, separators=(",", ":")
    )
    task_info = {GEN_KEYS.SEQUENCE_IDENTITY: identity}
    context = Namespace(
        innate_dependencies={"target": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"target": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="parameterless_replay", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is None
    assert observed_task_permutations == [{("single", "ready", None): 1}]
    assert context.replay_diagnostics["0"] == [
        {("single", "ready", None): 1}
    ]


def test_semantic_replay_rejects_coherently_altered_parameterless_vector(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.sequence_identity import build_sequence_identity
    import env.gen_helpers.task_verification as task_verification

    class _ParameterlessDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {}

        def ready(self) -> bool:
            return True

        def target(self) -> bool:
            return True

    class _ParameterlessStrict:
        def __init__(self, data=None, action_deps_innate=None, action_deps=None, dep_params=None, seed=None):
            del action_deps_innate, action_deps, dep_params, seed
            self.data = data or {}
            self.domain = _ParameterlessDomain(self.data)

        def evaluation_get_domain_system(self):
            return self.domain

        def evaluation_get_state_tracker(self):
            return object()

        def evaluation_get_database(self):
            return self.data

        def target(self, **kwargs):
            kwargs.pop("disable_addons", None)
            return self.domain.target(**kwargs)

    monkeypatch.setitem(
        task_verification.domain_keys,
        "parameterless_replay_mismatch",
        _ParameterlessDomain,
    )
    monkeypatch.setitem(
        task_verification.domain_keys,
        "parameterless_replay_mismatch_strict",
        _ParameterlessStrict,
    )
    dependency = ("single", "ready", {})
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["target"]
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"target": dependency}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"target": dependency}
    task_info = {
        GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            ["target"],
            {"target": dependency},
            [{("single", "ready", None): 0}],
            [1],
        )
    }
    context = Namespace(
        innate_dependencies={"target": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"target": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
        replay_diagnostics={},
    )

    assert generation_dry_run._validate_task_info(
        Namespace(), "0", task, task_info, context
    ) is None

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="parameterless_replay_mismatch", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None
    assert issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert "expected 0 actual 1" in issue.explanation


def test_semantic_replay_does_not_thaw_trace_state_for_initial_database_filter(
    monkeypatch,
):
    from env.gen_helpers import generation_dry_run
    from env.gen_helpers.database_filter import domain_database_filter_keys
    from env.gen_helpers.task_verification import append_semantic_replay_trace

    filter_calls = []

    class DictSensitiveDatabaseFilter:
        def filter_state(self, state, state_option, action=None):
            filter_calls.append((state, state_option, action))
            valid = (
                state_option != 0
                or type(state) is dict
                and type(state.get("nested")) is dict
                and state["nested"].get("valid") is True
            )
            return valid, [], [] if valid else ["ordinary_nested_dict_required"]

    def encoded_semantic_failure_with_prior_mutation(
        *_args, replay_trace, sequence_step_index, **_kwargs
    ):
        append_semantic_replay_trace(
            replay_trace,
            step_index=sequence_step_index,
            action="earlier_mutation",
            parameters={"items": ["value"]},
            result=True,
            database={"nested": {"valid": True}},
        )
        return (
            6,
            {"nested": {"valid": True}},
            {("single", "constraint", None): (1, 0)},
            set(),
            [],
        )

    monkeypatch.setitem(
        domain_database_filter_keys,
        "dict_sensitive_semantic_test",
        DictSensitiveDatabaseFilter,
    )
    monkeypatch.setattr(
        "env.gen_helpers.task_verification.verify_generation_success",
        encoded_semantic_failure_with_prior_mutation,
    )
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["final_lookup"]
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {"final_lookup": None}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {"final_lookup": None}
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}]
    task_info = _valid_sequence_info()
    context = Namespace(
        innate_dependencies={"final_lookup": None},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"final_lookup": set()},
        sensitive_randomization_mapping=[],
        replay_traces={},
    )

    issue = generation_dry_run._validate_semantic_replay(
        Namespace(domain="dict_sensitive_semantic_test", seed=3),
        "0",
        task,
        task_info,
        context,
    )

    assert issue is not None and issue.code == "SEMANTIC_REPLAY_MISMATCH"
    assert issue.replay_trace[-1].action == "earlier_mutation"
    assert filter_calls == []


@pytest.mark.parametrize(
    ("tasks_status", "info_status", "expected_code"),
    [
        (None, "completed", "INVALID_RUN_FILE"),
        ("not-a-status", "not-a-status", "INVALID_RUN_FILE"),
        ("completed", "running", "INVALID_RUN_FILE"),
    ],
)
def test_pair_status_corruption_is_one_layer_one_issue_before_sequence_validation(
    tmp_path: Path, monkeypatch, tasks_status, info_status, expected_code
):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )
    tasks_info = snapshot.tasks_run.document[GEN_KEYS.INFO]
    sibling_info = snapshot.tasks_info_run.document[GEN_KEYS.INFO]
    if tasks_status is None:
        tasks_info.pop("status")
    else:
        tasks_info["status"] = tasks_status
    sibling_info["status"] = info_status
    visited = []

    def sequence_layer(*_args):
        visited.append(True)
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (sequence_layer,))

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    assert [issue.code for issue in plan.run_issues] == [expected_code]
    assert visited == []
    assert plan.sequence_results == {}


@pytest.mark.parametrize(
    "invalid_part",
    [
        "one_sided",
        "disagreeing",
        "malformed",
        "extra_schema_key",
        "unknown_version",
        "unknown_status",
        "unknown_classification",
        "malformed_classification_ids",
        "missing_id",
        "duplicate_id",
        "extra_id",
        "wrong_id_order",
        "wrong_issue_order",
        "bad_post_issue_classification",
        "bad_post_issue_code",
        "derived_status_disagreement",
        "no_repaired_id",
    ],
)
def test_pair_repair_metadata_corruption_stops_before_sequence_validation(
    tmp_path: Path, monkeypatch, invalid_part: str
):
    from env.gen_helpers import generation_dry_run

    tasks = {str(index): _valid_sequence_payload() for index in range(3)}
    tasks_info = {str(index): _valid_sequence_info() for index in range(3)}
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    tasks_run_info = snapshot.tasks_run.document[GEN_KEYS.INFO]
    sibling_run_info = snapshot.tasks_info_run.document[GEN_KEYS.INFO]
    metadata = _valid_repair_outcome_metadata()
    tasks_run_info[GEN_KEYS.REPAIR_OUTCOME] = metadata
    sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)

    if invalid_part == "one_sided":
        sibling_run_info.pop(GEN_KEYS.REPAIR_OUTCOME)
    elif invalid_part == "disagreeing":
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME][GEN_KEYS.OVERALL_STATUS] = "mixed"
    elif invalid_part == "malformed":
        tasks_run_info[GEN_KEYS.REPAIR_OUTCOME] = []
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = []
    elif invalid_part == "extra_schema_key":
        metadata["unexpected"] = True
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "unknown_version":
        metadata[GEN_KEYS.SCHEMA_VERSION] = 2
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "unknown_status":
        metadata[GEN_KEYS.OVERALL_STATUS] = "accepted"
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "unknown_classification":
        groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
        groups["UNKNOWN"] = groups.pop(RepairClassification.UNCHANGED.value)
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "malformed_classification_ids":
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.REPAIRED.value
        ] = "0"
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "missing_id":
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.UNCHANGED.value
        ] = ["1"]
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "duplicate_id":
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.UNCHANGED.value
        ] = ["0", "1", "2"]
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "extra_id":
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.UNCHANGED.value
        ] = ["1", "2", "3"]
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "wrong_id_order":
        groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
        groups[RepairClassification.REPAIRED.value] = ["1", "0"]
        groups[RepairClassification.UNCHANGED.value] = ["2"]
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "wrong_issue_order":
        groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
        groups[RepairClassification.REPAIRED.value] = ["0", "1"]
        groups[RepairClassification.UNCHANGED.value] = ["2"]
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {
            "1": "SEMANTIC_REPLAY_MISMATCH",
            "0": "DERIVED_OUTPUT_INVALID",
        }
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "bad_post_issue_classification":
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {
            "1": "SEMANTIC_REPLAY_MISMATCH"
        }
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "bad_post_issue_code":
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {"0": "TASK_INFO_DRIFT"}
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "derived_status_disagreement":
        metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    elif invalid_part == "no_repaired_id":
        groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
        groups[RepairClassification.REPAIRED.value] = []
        groups[RepairClassification.UNCHANGED.value] = ["0", "1", "2"]
        sibling_run_info[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(metadata)
    else:
        raise AssertionError(f"unhandled invalid part {invalid_part}")

    visited = []

    def sequence_layer(*_args):
        visited.append(True)
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (sequence_layer,))

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    assert [issue.code for issue in plan.run_issues] == ["INVALID_RUN_FILE"]
    assert visited == []
    assert plan.sequence_results == {}


@pytest.mark.parametrize("metadata_kind", ["legacy", "complete", "mixed"])
def test_pair_repair_metadata_legacy_and_valid_forms_reach_sequence_validation(
    tmp_path: Path, monkeypatch, metadata_kind: str
):
    from env.gen_helpers import generation_dry_run

    tasks = {str(index): _valid_sequence_payload() for index in range(3)}
    tasks_info = {str(index): _valid_sequence_info() for index in range(3)}
    snapshot = _snapshot(tmp_path, tasks, tasks_info)
    if metadata_kind != "legacy":
        metadata = _valid_repair_outcome_metadata()
        if metadata_kind == "mixed":
            metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"
            metadata[GEN_KEYS.POST_REPAIR_ISSUE_CODES] = {
                "0": "SEMANTIC_REPLAY_MISMATCH"
            }
        snapshot.tasks_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ] = copy.deepcopy(metadata)
        snapshot.tasks_info_run.document[GEN_KEYS.INFO][
            GEN_KEYS.REPAIR_OUTCOME
        ] = copy.deepcopy(metadata)
    visited = []

    def sequence_layer(_args, sequence_id, *_rest):
        visited.append(sequence_id)
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (sequence_layer,))

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=3, dependency_option="random"), snapshot
    )

    assert plan.run_issues == []
    assert visited == ["0", "1", "2"]
    assert plan.sequence_results == {"0": "PASS", "1": "PASS", "2": "PASS"}


def _install_legacy_post_state_repair_metadata(snapshot, *, sequence_id: str = "0"):
    metadata = {
        GEN_KEYS.SCHEMA_VERSION: 1,
        GEN_KEYS.OVERALL_STATUS: "mixed",
        GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION: {
            RepairClassification.REPAIRED.value: [sequence_id],
            RepairClassification.REPAIR_UNAVAILABLE.value: [],
            RepairClassification.UNSATISFIABLE_BLUEPRINT.value: [],
            RepairClassification.REGENERATION_REQUIRED.value: [],
            RepairClassification.UNCHANGED.value: [],
        },
        GEN_KEYS.POST_REPAIR_ISSUE_CODES: {
            sequence_id: "POST_STATE_INVALID"
        },
    }
    snapshot.tasks_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
        copy.deepcopy(metadata)
    )
    snapshot.tasks_info_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
        copy.deepcopy(metadata)
    )
    return metadata


@pytest.mark.parametrize("legacy_form", ["terminal_unreached", "final_step_complete"])
def test_plan_classifies_anchored_legacy_post_state_metadata_as_task_info_drift(
    tmp_path: Path, monkeypatch, legacy_form: str
):
    from env.gen_helpers import generation_dry_run

    task, task_info, context = _two_step_unreached_task_info_fixture()
    if legacy_form == "terminal_unreached":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
            _unreached_replay_marker(issue_code="POST_STATE_INVALID")
        )
    else:
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = "no issue"
    original_dependencies: dict[str, list[Any]] = {
        "first_action": [None],
        "second_action": [None],
    }
    context.original_dependencies = original_dependencies
    context.dependency_selector = Namespace(
        action_list_dependencies=context.original_dependencies,
        enforce_semantic_constraint_groups=False,
    )
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    _install_legacy_post_state_repair_metadata(snapshot)
    visited: list[str] = []

    def original_layer(*args):
        visited.append("original")
        return generation_dry_run._validate_original_dependencies(*args)

    def expanded_layer(*args):
        visited.append("expanded")
        return generation_dry_run._validate_expanded_dependencies(*args)

    monkeypatch.setattr(
        generation_dry_run,
        "SEQUENCE_VALIDATION_LAYERS",
        (
            original_layer,
            expanded_layer,
            generation_dry_run._validate_task_info,
        ),
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"),
        snapshot,
    )

    assert plan.run_issues == []
    assert visited == ["original", "expanded"]
    assert plan.sequence_results["0"].startswith("TASK_INFO_DRIFT:")


@pytest.mark.parametrize(
    ("prior_layer", "expected_code"),
    [
        ("original", "ORIGINAL_DEPENDENCY_DRIFT"),
        ("expanded", "EXPANDED_DEPENDENCY_DRIFT"),
    ],
)
def test_plan_preserves_dependency_layer_precedence_over_legacy_metadata_drift(
    tmp_path: Path,
    monkeypatch,
    prior_layer: str,
    expected_code: str,
):
    from env.gen_helpers import generation_dry_run

    task, task_info, context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = "no issue"
    original_dependencies: dict[str, list[Any]] = {
        "first_action": [None],
        "second_action": [None],
    }
    context.original_dependencies = original_dependencies
    context.dependency_selector = Namespace(
        action_list_dependencies=context.original_dependencies,
        enforce_semantic_constraint_groups=False,
    )
    if prior_layer == "original":
        original_dependencies["first_action"] = [
            ("single", "different", None)
        ]
    else:
        task[GEN_KEYS.ACTION_DEPENDENCIES]["first_action"] = (
            "single",
            "different",
            None,
        )
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    _install_legacy_post_state_repair_metadata(snapshot)
    monkeypatch.setattr(
        generation_dry_run,
        "SEQUENCE_VALIDATION_LAYERS",
        (
            generation_dry_run._validate_original_dependencies,
            generation_dry_run._validate_expanded_dependencies,
            generation_dry_run._validate_task_info,
        ),
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"),
        snapshot,
    )

    assert plan.run_issues == []
    assert plan.sequence_results["0"].startswith(f"{expected_code}:")


def test_plan_accepts_unrelated_schema_v1_evidence_without_legacy_pair_metadata(
    tmp_path: Path, monkeypatch
):
    from env.gen_helpers import generation_dry_run

    task, task_info, context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = "no issue"
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    monkeypatch.setattr(
        generation_dry_run,
        "SEQUENCE_VALIDATION_LAYERS",
        (generation_dry_run._validate_task_info,),
    )
    monkeypatch.setattr(
        generation_dry_run, "_build_validation_context", lambda _args: context
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"),
        snapshot,
    )

    assert plan.run_issues == []
    assert plan.sequence_results == {"0": "PASS"}


@pytest.mark.parametrize(
    "corruption",
    [
        "one_sided",
        "disagreeing",
        "malformed",
        "current_schema",
        "boolean_schema",
        "non_repaired",
    ],
)
def test_plan_rejects_nonexact_legacy_post_state_metadata_before_sequence_validation(
    tmp_path: Path, monkeypatch, corruption: str
):
    from env.gen_helpers import generation_dry_run

    task, task_info, _context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
        _unreached_replay_marker(issue_code="POST_STATE_INVALID")
    )
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    metadata = _install_legacy_post_state_repair_metadata(snapshot)
    if corruption == "one_sided":
        snapshot.tasks_info_run.document[GEN_KEYS.INFO].pop(GEN_KEYS.REPAIR_OUTCOME)
    elif corruption == "disagreeing":
        snapshot.tasks_info_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME][
            GEN_KEYS.POST_REPAIR_ISSUE_CODES
        ] = {"0": "SEMANTIC_REPLAY_MISMATCH"}
    elif corruption == "malformed":
        metadata["unexpected"] = True
        snapshot.tasks_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
            copy.deepcopy(metadata)
        )
        snapshot.tasks_info_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
            copy.deepcopy(metadata)
        )
    elif corruption == "current_schema":
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["0"][
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
        ] = REPLAY_EVIDENCE_SCHEMA_VERSION
    elif corruption == "boolean_schema":
        snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["0"][
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
        ] = True
    elif corruption == "non_repaired":
        for run in (snapshot.tasks_run, snapshot.tasks_info_run):
            groups = run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME][
                GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION
            ]
            groups[RepairClassification.REPAIRED.value] = []
            groups[RepairClassification.UNCHANGED.value] = ["0"]
    else:
        raise AssertionError(f"unhandled corruption {corruption}")
    visited: list[str] = []

    def sequence_layer(*_args):
        visited.append("visited")
        return None

    monkeypatch.setattr(
        generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (sequence_layer,)
    )

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"),
        snapshot,
    )

    assert [issue.code for issue in plan.run_issues] == ["INVALID_RUN_FILE"]
    assert plan.sequence_results == {}
    assert visited == []


@pytest.mark.parametrize("legacy_form", ["terminal_unreached", "final_step_complete"])
def test_pair_metadata_accepts_anchored_schema_v1_post_state_legacy_evidence(
    tmp_path: Path, legacy_form: str
):
    from env.gen_helpers.generation_dry_run import _validate_run_pair_repair_metadata

    task, task_info, _context = _two_step_unreached_task_info_fixture()
    if legacy_form == "terminal_unreached":
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
            _unreached_replay_marker(issue_code="POST_STATE_INVALID")
        )
    else:
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = "no issue"

    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    _install_legacy_post_state_repair_metadata(snapshot)

    assert _validate_run_pair_repair_metadata(
        snapshot, {"0": task}, {"0": task_info}
    ) is None


@pytest.mark.parametrize(
    "corruption", ["schema_v2", "boolean_schema", "non_repaired", "unanchored"]
)
def test_pair_metadata_rejects_unanchored_or_nonlegacy_post_state_relationship(
    tmp_path: Path, corruption: str
):
    from env.gen_helpers.generation_dry_run import _validate_run_pair_repair_metadata

    task, task_info, _context = _two_step_unreached_task_info_fixture()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = (
        _unreached_replay_marker(issue_code="POST_STATE_INVALID")
    )
    snapshot = _snapshot(tmp_path, {"0": task}, {"0": task_info})
    metadata = {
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
    if corruption == "schema_v2":
        task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 2
    elif corruption == "boolean_schema":
        task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = True
    elif corruption == "non_repaired":
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.REPAIRED.value
        ] = []
        metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION][
            RepairClassification.UNCHANGED.value
        ] = ["0"]
    else:
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][1] = "no issue"
        task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0] = {
            GEN_KEYS.REPLAY_UNREACHED: {
                GEN_KEYS.TERMINAL_STEP_INDEX: 0,
                GEN_KEYS.TERMINAL_ISSUE_CODE: "POST_STATE_INVALID",
            }
        }
    snapshot.tasks_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
        copy.deepcopy(metadata)
    )
    snapshot.tasks_info_run.document[GEN_KEYS.INFO][GEN_KEYS.REPAIR_OUTCOME] = (
        copy.deepcopy(metadata)
    )

    issue = _validate_run_pair_repair_metadata(
        snapshot, {"0": task}, {"0": task_info}
    )

    assert issue is not None
    assert issue.code == "INVALID_RUN_FILE"


@pytest.mark.parametrize("invalid_part", ["run_status", "top_level_maps"])
def test_invalid_run_level_plan_renders_as_unavailable_shared_report(
    tmp_path: Path, monkeypatch, invalid_part: str
):
    from env.gen_helpers import generation_dry_run
    from env.misc_helpers.pipeline_progress_display import build_generation_progress_report

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )
    if invalid_part == "run_status":
        snapshot.tasks_run.document[GEN_KEYS.INFO]["status"] = "invalid"
        expected_explanation = "generation pair run status is missing or invalid"
    else:
        snapshot.tasks_run.document[GEN_KEYS.TASKS] = []
        expected_explanation = "required top-level sequence maps are invalid"
    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", ())

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )
    report = build_generation_progress_report(
        {"num_sequences": 1},
        str(snapshot.pair.task_path),
        str(snapshot.pair.task_info_path),
        plan,
    )

    assert plan.sequence_results == {}
    assert report.status == "unavailable"
    assert report.summary_counts == {
        "checked_sequences": 0,
        "passed_sequences": 0,
        "pending_sequences": 0,
    }
    assert report.summary_reason == f"INVALID_RUN_FILE: {expected_explanation}"
    assert report.body_lines == [
        "selected_tasks.json:",
        "Run: FAIL — INVALID_RUN_FILE",
        expected_explanation,
        "---",
    ]


def test_pair_matching_canonical_status_allows_sequence_validation(tmp_path: Path, monkeypatch):
    from env.gen_helpers import generation_dry_run

    snapshot = _snapshot(
        tmp_path,
        {"0": _valid_sequence_payload()},
        {"0": _valid_sequence_info()},
    )
    visited = []

    def sequence_layer(_args, sequence_id, *_rest):
        visited.append(sequence_id)
        return None

    monkeypatch.setattr(generation_dry_run, "SEQUENCE_VALIDATION_LAYERS", (sequence_layer,))

    plan = generation_dry_run.build_generation_dry_run_plan(
        Namespace(domain="bank", num_sequences=1, dependency_option="random"), snapshot
    )

    assert plan.run_issues == []
    assert plan.sequence_results == {"0": "PASS"}
    assert visited == ["0"]


@pytest.mark.parametrize(
    "redaction_plan",
    [
        [None],
        [{"action_index": 0, "action": "wrong_action", "fields": []}],
        [{"action_index": 1, "action": "sample_action", "fields": []}],
        [{"action_index": 0, "action": "sample_action", "fields": None}],
        [{"action_index": 0, "action": "sample_action", "fields": [{"parameter": "account_id"}]}],
    ],
)
def test_derived_output_rejects_malformed_or_mismatched_canonical_redaction_plan(
    redaction_plan,
):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST] = redaction_plan

    issue = _validate_derived_outputs(Namespace(), "0", task, task_info, Namespace())

    assert issue is not None and issue.code == "DERIVED_OUTPUT_INVALID"
    assert "redaction" in issue.explanation


def test_missing_verification_diagnostics_reaches_precise_derived_issue():
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs, _validate_task_info
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]["sample_action"] = None
    task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = None
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        actions=["sample_action"],
        expanded_dependencies_by_action={"sample_action": None},
        action_task_perms=[{}],
        action_task_results=[1],
    )
    task_info.pop(GEN_KEYS.VERIFICATION_RESULTS_LIST)

    assert _validate_task_info(
        Namespace(),
        "0",
        task,
        task_info,
        Namespace(
            innate_dependencies={},
            constraint_links={},
            constraint_dependencies={},
            action_parameters={"sample_action": {"account_id"}},
        ),
    ) is None
    issue = _validate_derived_outputs(Namespace(), "0", task, task_info, Namespace())
    assert issue is not None and issue.code == "DERIVED_OUTPUT_INVALID"
    assert GEN_KEYS.VERIFICATION_RESULTS_LIST in issue.explanation


@pytest.mark.parametrize(
    "malformed_diagnostics",
    [
        ["unexpected status"],
        [[]],
        [[[]]],
        [[["expected 1 actual 0", ["single"]]]],
        [[["", ["single", "sample_constraint", {"account_id": "account_id"}]]]],
    ],
)
def test_malformed_verification_diagnostics_route_by_vector_presence(
    malformed_diagnostics,
):
    from env.gen_helpers.generation_dry_run import (
        _validate_derived_outputs,
        _validate_task_info,
    )
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency = ("single", "sample_constraint", {"account_id": "account_id"})
    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{("single", "sample_constraint", ("account_id", "account_id")): 1}],
        [1],
    )
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = malformed_diagnostics
    if any(isinstance(entry, list) for entry in malformed_diagnostics):
        task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION] = 1
    context = Namespace(
        innate_dependencies={},
        constraint_links={},
        constraint_dependencies={},
        action_parameters={"sample_action": {"account_id"}},
    )

    task_info_issue = _validate_task_info(
        Namespace(), "0", task, task_info, context
    )
    if any(isinstance(entry, list) for entry in malformed_diagnostics):
        assert task_info_issue is not None
        assert task_info_issue.code == "TASK_INFO_DRIFT"
    else:
        assert task_info_issue is None
    issue = _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    )

    assert issue is not None
    assert issue.code == "DERIVED_OUTPUT_INVALID"
    assert "verification" in issue.explanation


@pytest.mark.parametrize(
    ("message", "dependency"),
    [
        ("garbage", ["single", "sample_constraint", None]),
        ("expected 1 actual", ["single", "sample_constraint", None]),
        ("expected 1 actual 0 trailing", ["single", "sample_constraint", None]),
        ("expected 1 actual 0", None),
        ("expected 1 actual 0", True),
        ("expected 1 actual 0", False),
        ("expected 1 actual 0", ()),
        (
            "expected 1 actual 0",
            ["and", [["single", "sample_constraint", None]]],
        ),
        (
            "expected 1 actual 0",
            ["or", [["single", "sample_constraint", None]]],
        ),
        (
            "expected 1 actual 0",
            ["chain", [["single", "sample_constraint", None]]],
        ),
        (
            "expected 1 actual 0",
            ["gate", [["single", "sample_constraint", None]]],
        ),
        ("expected 1 actual 0", ["single", "sample_constraint"]),
        ("expected 1 actual 0", ["single", "sample_constraint", None, "extra"]),
        ("expected 1 actual 0", ["single", 7, None]),
        (
            "expected 1 actual 0",
            ["single", "sample_constraint", {"account_id": 7}],
        ),
        (
            "expected 1 actual 0",
            ["single", "sample_constraint", {7: "account_id"}],
        ),
        ("expected 1 actual 0", ["single", "sample_constraint", "account_id"]),
    ],
    ids=[
        "arbitrary-message",
        "missing-actual-token",
        "extra-message-token",
        "none-dependency",
        "true-dependency",
        "false-dependency",
        "empty-tuple-dependency",
        "and-dependency",
        "or-dependency",
        "chain-dependency",
        "gate-dependency",
        "short-single",
        "long-single",
        "non-string-name",
        "non-string-parameter-value",
        "non-string-parameter-key",
        "scalar-parameters",
    ],
)
def test_derived_output_rejects_entries_outside_producer_diagnostic_schema(
    message,
    dependency,
):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [[message, dependency]]
    ]

    issue = _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    )

    assert issue is not None
    assert issue.code == "DERIVED_OUTPUT_INVALID"
    assert "verification" in issue.explanation


def test_derived_output_accepts_no_issue_emitted_by_verification_result_builder():
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs
    from env.gen_helpers.generation_outputs import build_verification_results_list

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = (
        build_verification_results_list([{}])
    )

    assert task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] == ["no issue"]
    assert _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    ) is None


@pytest.mark.parametrize(
    "parameters",
    [
        None,
        {},
        {"account_id": "historical_account_id"},
        (),
        [],
        ("account_id", "historical_account_id"),
        ["account_id", "historical_account_id"],
    ],
    ids=[
        "none",
        "empty-dict",
        "dict",
        "empty-tuple",
        "empty-json-list",
        "flat-tuple",
        "flat-json-list",
    ],
)
def test_derived_output_accepts_schema_valid_single_parameter_encodings(
    parameters,
):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 0", ["single", "historical_constraint", parameters]]]
    ]

    assert _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    ) is None


@pytest.mark.parametrize(
    "parameters",
    [
        ("account_id", "A1", "account_id", "A1"),
        ("account_id", "A1", "account_id", "A2"),
        ["account_id", "A1", "account_id", "A1"],
        ["account_id", "A1", "account_id", "A2"],
    ],
    ids=[
        "tuple-same-value",
        "tuple-conflicting-value",
        "json-list-same-value",
        "json-list-conflicting-value",
    ],
)
def test_derived_output_rejects_duplicate_flat_parameter_keys(parameters):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = [
        [["expected 1 actual 0", ["single", "historical_constraint", parameters]]]
    ]

    issue = _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    )

    assert issue is not None
    assert issue.code == "DERIVED_OUTPUT_INVALID"
    assert "verification" in issue.explanation


@pytest.mark.parametrize("json_round_trip", [False, True])
def test_derived_output_accepts_retained_entry_emitted_by_verification_result_builder(
    json_round_trip,
):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs
    from env.gen_helpers.generation_outputs import build_verification_results_list

    task = _valid_sequence_payload()
    task_info = _valid_sequence_info()
    verification_results = build_verification_results_list(
        [
            {
                (
                    "single",
                    "historical_constraint",
                    ("account_id", "historical_account_id"),
                ): (-1, 0)
            }
        ]
    )
    if json_round_trip:
        verification_results = json.loads(json.dumps(verification_results))
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = verification_results

    assert verification_results[0][0][0] == "expected -1 actual 0"
    assert _validate_derived_outputs(
        Namespace(), "0", task, task_info, Namespace()
    ) is None


def _two_step_derived_payloads():
    task = _valid_sequence_payload()
    task[GEN_KEYS.USER_GOAL_LIST] = ["source_action", "sample_action"]
    task[GEN_KEYS.USER_KNOWN_LIST] = [{}, {"account_id": "A1"}]
    task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST] = [1, 1]
    task[GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST] = [-1, -1]
    task[GEN_KEYS.SIMULATED_USER_PROMPT_LIST] = ["source prompt", "prompt"]
    task[GEN_KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST] = ["source one round", "one round"]
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = ["no issue", "no issue"]
    task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST] = [
        {"action_index": 0, "action": "source_action", "fields": []},
        {"action_index": 1, "action": "sample_action", "fields": []},
    ]
    return task, task_info


@pytest.mark.parametrize("noncanonical_index", [True, 1.0])
def test_redaction_plan_rejects_equal_but_noncanonical_action_index(noncanonical_index):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task, task_info = _two_step_derived_payloads()
    task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST][1]["action_index"] = noncanonical_index

    issue = _validate_derived_outputs(Namespace(), "0", task, task_info, Namespace())

    assert issue is not None and issue.code == "DERIVED_OUTPUT_INVALID"


@pytest.mark.parametrize("noncanonical_source_index", [False, 0.0])
def test_redaction_plan_rejects_boolean_or_float_source_action_index(
    noncanonical_source_index,
):
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task, task_info = _two_step_derived_payloads()
    task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST][1]["fields"] = [
        {
            "parameter": "account_id",
            "object_label": "account",
            "source_action": "source_action",
            "source_action_index": noncanonical_source_index,
            "source_input_parameters": [],
            "ordinal_label": None,
        }
    ]

    issue = _validate_derived_outputs(Namespace(), "0", task, task_info, Namespace())

    assert issue is not None and issue.code == "DERIVED_OUTPUT_INVALID"


def test_redaction_plan_accepts_canonical_integer_indices():
    from env.gen_helpers.generation_dry_run import _validate_derived_outputs

    task, task_info = _two_step_derived_payloads()
    task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST][1]["fields"] = [
        {
            "parameter": "account_id",
            "object_label": "account",
            "source_action": "source_action",
            "source_action_index": 0,
            "source_input_parameters": [],
            "ordinal_label": None,
        }
    ]

    assert _validate_derived_outputs(Namespace(), "0", task, task_info, Namespace()) is None


def test_repaired_pair_dry_run_reports_only_remaining_invalid_user_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from env.gen_helpers import generation_dry_run as dry_run_module
    from env.gen_helpers.generation_repair import (
        SequenceRepairReplayResult,
        repair_generation_run,
    )
    from env.gen_helpers.sequence_identity import build_sequence_identity

    action = "sample_action"
    stale = ("single", "old_constraint", {"account_id": "account_id"})
    prerequisite = ("single", "new_constraint", {"account_id": "account_id"})
    old_key = ("single", "old_constraint", ("account_id", "account_id"))
    new_key = ("single", "new_constraint", ("account_id", "account_id"))
    task = _valid_sequence_payload()
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = {action: stale}
    task[GEN_KEYS.ACTION_DEPENDENCIES] = {action: ("chain", [prerequisite, stale])}
    task_info = _valid_sequence_info()
    task_info[GEN_KEYS.SEQUENCE_IDENTITY] = build_sequence_identity(
        [action],
        {action: ("chain", [prerequisite, stale])},
        [{new_key: 1, old_key: 1}],
        [1],
    )
    repaired = repair_generation_run(
        tasks={"0": task},
        tasks_info={"0": task_info},
        sequence_issue_codes={"0": "TASK_INFO_DRIFT"},
        current_original_variants={action: [stale]},
        old_required_dependencies={},
        old_customizable_dependencies={},
        current_required_dependencies={},
        current_customizable_dependencies={},
        constraint_links={},
        constraint_dependencies={"old_constraint": prerequisite},
        action_innate_dependencies={},
        action_parameters={action: {"account_id"}},
        replay_callback=lambda _sid, _task, _info, expected: (
            SequenceRepairReplayResult(expected, None)
        ),
    )
    snapshot = _snapshot(tmp_path, repaired.tasks, repaired.tasks_info)
    args = Namespace(num_sequences=1)
    context = Namespace(
        innate_dependencies={},
        original_dependencies={action: [stale]},
        constraint_links={},
        constraint_dependencies={"old_constraint": prerequisite},
        action_parameters={action: {"account_id"}},
        dependency_selector=Namespace(
            action_list_dependencies={action: [stale]},
            enforce_semantic_constraint_groups=False,
        ),
        replay_traces={},
    )

    def invalid_user_known(*_args, **_kwargs):
        return dry_run_module.GenerationValidationIssue(
            "USER_KNOWN_INVALID", "step 0 user-known fields are invalid"
        )

    monkeypatch.setattr(dry_run_module, "_build_validation_context", lambda _args: context)
    monkeypatch.setattr(
        dry_run_module,
        "SEQUENCE_VALIDATION_LAYERS",
        (
            dry_run_module._validate_original_dependencies,
            dry_run_module._validate_expanded_dependencies,
            dry_run_module._validate_task_info,
            invalid_user_known,
        ),
    )

    plan = dry_run_module.build_generation_dry_run_plan(args, snapshot)

    assert plan.sequence_results == {
        "0": "USER_KNOWN_INVALID: step 0 user-known fields are invalid"
    }
    assert dry_run_module.generation_validation_issue_codes(plan) == {
        "0": "USER_KNOWN_INVALID"
    }
