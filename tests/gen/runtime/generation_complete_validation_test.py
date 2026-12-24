import copy
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from env.gen_helpers.generation_dry_run import (
    GenerationRunPair,
    GenerationRunPairSnapshot,
    GenerationValidationIssue,
    GenerationValidationPlan,
)
from env.gen_helpers.generation_persistence import CommittedGenerationPairView
from env.gen_helpers.generation_run_index import GenerationRunIdentityKey
from env.gen_helpers.generation_repair import (
    GenerationRunRepairResult,
    RepairClassification,
    build_repair_outcome_metadata,
)
from env.variables import GEN_KEYS, REPLAY_EVIDENCE_SCHEMA_VERSION
from env.misc_helpers.arg_encoding import LoadedRun


def _snapshot(
    tmp_path: Path,
    tasks: Mapping[str, Any],
    tasks_info: Mapping[str, Any],
    *,
    repair_outcome: dict[str, Any] | None = None,
) -> GenerationRunPairSnapshot:
    tasks_info_map: dict[str, Any] = {
        GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS,
        "status": "completed",
    }
    sibling_info_map: dict[str, Any] = {
        GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO,
        "status": "completed",
    }
    if repair_outcome is not None:
        tasks_info_map[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(repair_outcome)
        sibling_info_map[GEN_KEYS.REPAIR_OUTCOME] = copy.deepcopy(repair_outcome)
    task_path = tmp_path / "tasks.json"
    task_info_path = tmp_path / "tasks_info.json"
    args = {"domain": "bank"}
    return GenerationRunPairSnapshot(
        pair=GenerationRunPair(
            task_path=tmp_path / "tasks.json",
            task_info_path=tmp_path / "tasks_info.json",
            scope_id="scope",
        ),
        tasks_run=LoadedRun(
            path=task_path,
            document={
                GEN_KEYS.ARGS: args,
                GEN_KEYS.INFO: tasks_info_map,
                GEN_KEYS.TASKS: copy.deepcopy(dict(tasks)),
            },
            args=args,
            run_type=GEN_KEYS.RUN_TYPE_TASKS,
        ),
        tasks_info_run=LoadedRun(
            path=task_info_path,
            document={
                GEN_KEYS.ARGS: args,
                GEN_KEYS.INFO: sibling_info_map,
                GEN_KEYS.TASKS_INFO: copy.deepcopy(dict(tasks_info)),
            },
            args=args,
            run_type=GEN_KEYS.RUN_TYPE_TASKS_INFO,
        ),
    )


def _plan(results: dict[str, str], *, run_issue: str | None = None):
    plan = GenerationValidationPlan()
    plan.sequence_results.update(results)
    if run_issue is not None:
        plan.run_issues.append(GenerationValidationIssue(run_issue, "run rejected"))
    return plan


def _evaluate(
    tmp_path: Path,
    *,
    source_tasks: Mapping[str, Any],
    source_tasks_info: Mapping[str, Any],
    candidate_tasks: Mapping[str, Any],
    candidate_tasks_info: Mapping[str, Any],
    classifications: dict[str, RepairClassification],
    source_results: dict[str, str],
    candidate_results: dict[str, str],
    post_repair_issues: dict[str, str] | None = None,
    run_issue: str | None = None,
    metadata_mutator=None,
    expected_metadata_mutator=None,
    include_replay_schema: bool = True,
):
    from env.gen_helpers import generation_dry_run

    candidate_tasks_info = copy.deepcopy(dict(candidate_tasks_info))
    if include_replay_schema:
        for sequence_id, classification in classifications.items():
            task_info = candidate_tasks_info.get(sequence_id)
            if (
                classification is RepairClassification.REPAIRED
                and isinstance(task_info, dict)
            ):
                task_info.setdefault(
                    GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION,
                    REPLAY_EVIDENCE_SCHEMA_VERSION,
                )
    result = GenerationRunRepairResult(
        tasks=copy.deepcopy(dict(candidate_tasks)),
        tasks_info=copy.deepcopy(candidate_tasks_info),
        classifications=classifications,
        post_repair_issues=post_repair_issues or {},
    )
    metadata = build_repair_outcome_metadata(result)
    if expected_metadata_mutator is not None:
        expected_metadata_mutator(metadata)
    candidate_metadata = copy.deepcopy(metadata)
    if metadata_mutator is not None:
        metadata_mutator(candidate_metadata)
    source = _snapshot(tmp_path, source_tasks, source_tasks_info)
    candidate = _snapshot(
        tmp_path,
        candidate_tasks,
        candidate_tasks_info,
        repair_outcome=candidate_metadata,
    )
    return generation_dry_run.evaluate_repaired_generation_pair(
        source_snapshot=source,
        source_plan=_plan(source_results),
        candidate_snapshot=candidate,
        candidate_plan=_plan(candidate_results, run_issue=run_issue),
        repair_result=result,
        expected_repair_outcome=metadata,
    )


@pytest.mark.parametrize(
    ("terminal_classification", "source_terminal_result"),
    [
        (RepairClassification.UNCHANGED, "PASS"),
        (
            RepairClassification.REGENERATION_REQUIRED,
            "INITIAL_DATABASE_FORMAT_INVALID: source scenario issue",
        ),
        (
            RepairClassification.UNSATISFIABLE_BLUEPRINT,
            "TASK_INFO_DRIFT: deterministic truth migration is unsatisfiable",
        ),
        (
            RepairClassification.UNSATISFIABLE_BLUEPRINT,
            "SEQUENCE_FILTER_REJECTED: source frozen blueprint issue",
        ),
        (
            RepairClassification.REPAIR_UNAVAILABLE,
            "MISSING_SEQUENCE_FIELD: source structural issue",
        ),
    ],
)
def test_complete_acceptance_allows_every_preserved_classification_beside_repair(
    tmp_path: Path,
    terminal_classification: RepairClassification,
    source_terminal_result: str,
):
    source_tasks = {"0": {"version": "old"}, "1": {"version": "preserved"}}
    source_info = {"0": {"version": "old-info"}, "1": {"version": "preserved-info"}}
    candidate_tasks = copy.deepcopy(source_tasks)
    candidate_info = copy.deepcopy(source_info)
    candidate_tasks["0"] = {"version": "repaired"}

    decision = _evaluate(
        tmp_path,
        source_tasks=source_tasks,
        source_tasks_info=source_info,
        candidate_tasks=candidate_tasks,
        candidate_tasks_info=candidate_info,
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": terminal_classification,
        },
        source_results={
            "0": "TASK_INFO_DRIFT: source deterministic issue",
            "1": source_terminal_result,
        },
        candidate_results={"0": "PASS", "1": source_terminal_result},
    )

    assert decision.accepted is True
    assert decision.reason is None
    assert decision.artifact.sequence_results["1"] == source_terminal_result


@pytest.mark.parametrize(
    "terminal_code",
    [
        "DEPENDENCY_GROUP_INCOMPATIBLE",
    ],
)
def test_complete_acceptance_allows_exact_terminal_repair_unavailable_result(
    tmp_path: Path, terminal_code: str
):
    source_terminal_result = f"{terminal_code}: exact preserved diagnostic"
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}, "1": {"version": "preserved"}},
        source_tasks_info={
            "0": {"version": "old-info"},
            "1": {"version": "preserved-info"},
        },
        candidate_tasks={
            "0": {"version": "repaired"},
            "1": {"version": "preserved"},
        },
        candidate_tasks_info={
            "0": {"version": "old-info"},
            "1": {"version": "preserved-info"},
        },
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.REPAIR_UNAVAILABLE,
        },
        source_results={
            "0": "TASK_INFO_DRIFT: source deterministic issue",
            "1": source_terminal_result,
        },
        candidate_results={"0": "PASS", "1": source_terminal_result},
    )

    assert decision.accepted is True
    assert decision.reason is None


@pytest.mark.parametrize(
    ("terminal_code", "corruption"),
    [
        ("DEPENDENCY_GROUP_INCOMPATIBLE", "entry"),
        ("SEQUENCE_STATE_FILTER_REJECTED", "diagnostic"),
    ],
)
def test_complete_acceptance_rejects_terminal_repair_unavailable_mutation_or_code_change(
    tmp_path: Path, terminal_code: str, corruption: str
):
    source_tasks = {"0": {"version": "old"}, "1": {"version": "preserved"}}
    candidate_tasks = {
        "0": {"version": "repaired"},
        "1": {"version": "preserved"},
    }
    source_terminal_result = f"{terminal_code}: exact preserved diagnostic"
    candidate_terminal_result = source_terminal_result
    if corruption == "entry":
        candidate_tasks["1"] = {"version": "mutated"}
    elif corruption == "diagnostic":
        candidate_terminal_result = "SEQUENCE_SUFFIX_FILTER_REJECTED: changed diagnostic code"
    else:
        raise AssertionError(corruption)

    decision = _evaluate(
        tmp_path,
        source_tasks=source_tasks,
        source_tasks_info={
            "0": {"version": "old-info"},
            "1": {"version": "preserved-info"},
        },
        candidate_tasks=candidate_tasks,
        candidate_tasks_info={
            "0": {"version": "old-info"},
            "1": {"version": "preserved-info"},
        },
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.REPAIR_UNAVAILABLE,
        },
        source_results={
            "0": "TASK_INFO_DRIFT: source deterministic issue",
            "1": source_terminal_result,
        },
        candidate_results={"0": "PASS", "1": candidate_terminal_result},
    )

    assert decision.accepted is False
    assert decision.reason == "terminal preserved sequence changed"


def test_scenario_maintenance_complete_validation_rejects_candidate_map_disagreement(
    tmp_path: Path,
):
    import env.generation as generation_module

    source_tasks = {
        "0": {"version": "source-scenario"},
        "1": {"version": "preserved"},
    }
    source_info = {
        "0": {"version": "source-scenario-info"},
        "1": {"version": "preserved-info"},
    }
    result = GenerationRunRepairResult(
        tasks={
            "0": {"version": "declared-regeneration"},
            "1": {"version": "preserved"},
        },
        tasks_info={
            "0": {"version": "declared-regeneration-info"},
            "1": {"version": "preserved-info"},
        },
        classifications={
            "0": RepairClassification.REPAIRED,
            "1": RepairClassification.UNCHANGED,
        },
        post_repair_issues={},
    )
    metadata = build_repair_outcome_metadata(result)
    source_snapshot = _snapshot(tmp_path, source_tasks, source_info)
    candidate_snapshot = _snapshot(
        tmp_path,
        {
            "0": {"version": "different-committed-regeneration"},
            "1": {"version": "preserved"},
        },
        {
            "0": {"version": "different-committed-regeneration-info"},
            "1": {"version": "preserved-info"},
        },
        repair_outcome=metadata,
    )

    decision = generation_module._scenario_regeneration_validation_decision(
        source_snapshot=source_snapshot,
        source_plan=_plan(
            {
                "0": "SEMANTIC_REPLAY_MISMATCH: exact source issue",
                "1": "PASS",
            }
        ),
        candidate_snapshot=candidate_snapshot,
        candidate_plan=_plan({"0": "PASS", "1": "PASS"}),
        repair_result=result,
        sequence_ids=frozenset({"0"}),
        expected_repair_outcome=metadata,
    )

    assert decision.accepted is False
    assert decision.reason == "scenario regeneration candidate disagrees with result"


@pytest.mark.parametrize(
    "repaired_result",
    [
        "PASS",
        "INITIAL_DATABASE_FORMAT_INVALID: deeper issue",
        "INITIAL_DATABASE_FILTER_REJECTED: deeper issue",
        "DEPENDENCY_PARAMETERS_FORMAT_INVALID: deeper issue",
        "DEPENDENCY_PARAMETERS_FILTER_REJECTED: deeper issue",
        "USER_KNOWN_FORMAT_INVALID: deeper issue",
        "USER_KNOWN_FILTER_REJECTED: deeper issue",
        "SEMANTIC_REPLAY_MISMATCH: deeper issue",
        "DERIVED_OUTPUT_INVALID: deeper issue",
    ],
)
def test_complete_acceptance_allows_pass_or_each_deeper_repaired_result(
    tmp_path: Path, repaired_result: str
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={"0": repaired_result},
        post_repair_issues=(
            {}
            if repaired_result == "PASS"
            else {"0": repaired_result.partition(":")[0]}
        ),
    )

    assert decision.accepted is True


@pytest.mark.parametrize(
    "candidate_code",
    [
        "SEQUENCE_STATE_FILTER_REJECTED",
        "DEPENDENCY_GROUP_INCOMPATIBLE",
        "SEQUENCE_FILTER_REJECTED",
        "SEQUENCE_SUFFIX_FILTER_REJECTED",
    ],
)
def test_post_migration_complete_acceptance_preserves_exact_legitimate_code(
    tmp_path: Path, candidate_code: str
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={"0": f"{candidate_code}: exact candidate issue"},
        post_repair_issues={"0": candidate_code},
    )

    assert decision.accepted is True
    assert decision.reason is None


@pytest.mark.parametrize(
    "candidate_code",
    [
        "TASK_INFO_DRIFT",
        "MISSING_SEQUENCE_FIELD",
        "INVALID_SEQUENCE_FIELD",
        "SEMANTIC_REPLAY_ERROR",
        "VALIDATION_CONTEXT_ERROR",
        "VALIDATION_LAYER_ERROR",
    ],
)
def test_post_migration_complete_acceptance_rejects_integrity_or_validator_code(
    tmp_path: Path, candidate_code: str
):
    result = GenerationRunRepairResult(
        tasks={"0": {"version": "repaired"}},
        tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={"0": candidate_code},
    )

    with pytest.raises(ValueError, match="post-repair issue"):
        build_repair_outcome_metadata(result)


def test_complete_acceptance_rejects_deeper_repaired_result_without_record(
    tmp_path: Path,
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={
            "0": "INITIAL_DATABASE_FORMAT_INVALID: deeper issue"
        },
    )

    assert decision.accepted is False
    assert decision.reason == "repaired sequence result disagrees with replay issue"


def test_complete_acceptance_rejects_pass_with_recorded_post_repair_issue(
    tmp_path: Path,
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={"0": "PASS"},
        post_repair_issues={"0": "SEMANTIC_REPLAY_MISMATCH"},
    )

    assert decision.accepted is False
    assert decision.reason == "repaired sequence result disagrees with replay issue"


@pytest.mark.parametrize(
    "old_broad_code",
    [
        "INITIAL_DATABASE_INVALID",
        "DEPENDENCY_PARAMETERS_INVALID",
        "USER_KNOWN_INVALID",
    ],
)
def test_complete_validation_rejects_old_broad_issue_code_policy(
    tmp_path: Path, old_broad_code: str
):
    result = GenerationRunRepairResult(
        tasks={"0": {"version": "repaired"}},
        tasks_info={"0": {"version": "old-info"}},
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={"0": old_broad_code},
    )

    with pytest.raises(ValueError, match="post-repair issue"):
        build_repair_outcome_metadata(result)


@pytest.mark.parametrize(
    "case",
    [
        "source_deterministic_retained",
        "other_structural_after_repair",
        "validation_context_error",
        "preserved_entry_mutated",
        "preserved_result_changed",
        "regeneration_source_not_scenario",
        "recorded_issue_disagrees",
        "metadata_mismatch",
        "metadata_result_disagreement",
        "run_issue",
        "missing_result",
    ],
)
def test_complete_acceptance_rejects_disallowed_or_incomplete_outcomes(
    tmp_path: Path, case: str
):
    source_tasks = {"0": {"version": "old"}, "1": {"version": "preserved"}}
    source_info = {"0": {"version": "old-info"}, "1": {"version": "preserved-info"}}
    candidate_tasks = copy.deepcopy(source_tasks)
    candidate_info = copy.deepcopy(source_info)
    candidate_tasks["0"] = {"version": "repaired"}
    classifications = {
        "0": RepairClassification.REPAIRED,
        "1": RepairClassification.UNCHANGED,
    }
    source_results = {
        "0": "TASK_INFO_DRIFT: source deterministic issue",
        "1": "PASS",
    }
    candidate_results = {"0": "PASS", "1": "PASS"}
    post_repair_issues: dict[str, str] = {}
    run_issue = None
    metadata_mutator = None
    expected_metadata_mutator = None
    if case == "source_deterministic_retained":
        candidate_results["0"] = source_results["0"]
    elif case == "other_structural_after_repair":
        candidate_results["0"] = "MISSING_SEQUENCE_FIELD: malformed repair"
    elif case == "validation_context_error":
        candidate_results["0"] = "VALIDATION_CONTEXT_ERROR: unavailable"
    elif case == "preserved_entry_mutated":
        candidate_tasks["1"] = {"version": "changed"}
    elif case == "preserved_result_changed":
        candidate_results["1"] = "TASK_INFO_DRIFT: changed result"
    elif case == "regeneration_source_not_scenario":
        classifications["1"] = RepairClassification.REGENERATION_REQUIRED
        source_results["1"] = "TASK_INFO_DRIFT: deterministic"
        candidate_results["1"] = source_results["1"]
    elif case == "recorded_issue_disagrees":
        candidate_results["0"] = "DERIVED_OUTPUT_INVALID: actual"
        post_repair_issues["0"] = "SEMANTIC_REPLAY_MISMATCH"
    elif case == "metadata_mismatch":
        metadata_mutator = lambda metadata: metadata.__setitem__(
            GEN_KEYS.OVERALL_STATUS, "mixed"
        )
    elif case == "metadata_result_disagreement":
        def disagree_with_repair_result(metadata):
            groups = metadata[GEN_KEYS.SEQUENCE_IDS_BY_CLASSIFICATION]
            groups[RepairClassification.REPAIR_UNAVAILABLE.value] = ["1"]
            groups[RepairClassification.UNCHANGED.value] = []
            metadata[GEN_KEYS.OVERALL_STATUS] = "mixed"

        expected_metadata_mutator = disagree_with_repair_result
    elif case == "run_issue":
        run_issue = "INVALID_RUN_FILE"
    elif case == "missing_result":
        candidate_results.pop("1")
    else:
        raise AssertionError(case)

    decision = _evaluate(
        tmp_path,
        source_tasks=source_tasks,
        source_tasks_info=source_info,
        candidate_tasks=candidate_tasks,
        candidate_tasks_info=candidate_info,
        classifications=classifications,
        source_results=source_results,
        candidate_results=candidate_results,
        post_repair_issues=post_repair_issues,
        run_issue=run_issue,
        metadata_mutator=metadata_mutator,
        expected_metadata_mutator=expected_metadata_mutator,
    )

    assert decision.accepted is False
    assert isinstance(decision.reason, str) and decision.reason


def test_committed_view_conversion_is_lock_free_and_isolates_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from env.gen_helpers import generation_dry_run

    args = {"domain": "bank"}
    task_path = tmp_path / "tasks.json"
    task_info_path = tmp_path / "tasks_info.json"
    view = CommittedGenerationPairView(
        task_path=tmp_path / "tasks.json",
        task_info_path=tmp_path / "tasks_info.json",
        scope_id="scope",
        identity=GenerationRunIdentityKey("{}", "0" * 64),
        tasks_run=LoadedRun(
            path=task_path,
            document={GEN_KEYS.TASKS: {"0": {"value": "candidate"}}},
            args=args,
            run_type=GEN_KEYS.RUN_TYPE_TASKS,
        ),
        tasks_info_run=LoadedRun(
            path=task_info_path,
            document={GEN_KEYS.TASKS_INFO: {"0": {"value": "candidate-info"}}},
            args=args,
            run_type=GEN_KEYS.RUN_TYPE_TASKS_INFO,
        ),
    )
    for public_name in (
        "load_generation_run_pair_snapshot",
        "resolve_generation_run_pair",
        "recover_generation_pair_transaction",
    ):
        if hasattr(generation_dry_run, public_name):
            monkeypatch.setattr(
                generation_dry_run,
                public_name,
                lambda *_args, _name=public_name, **_kwargs: (_ for _ in ()).throw(
                    AssertionError(f"public path {_name} was called")
                ),
            )

    snapshot = generation_dry_run.generation_pair_snapshot_from_committed_view(view)
    snapshot.tasks_run.document[GEN_KEYS.TASKS]["0"]["value"] = "mutated"

    assert view.tasks_run.document[GEN_KEYS.TASKS]["0"]["value"] == "candidate"
    assert snapshot.pair.scope_id == "scope"


def test_complete_validation_candidate_accepts_canonical_json_tuple_list_equivalence(
    tmp_path: Path,
):
    from env.gen_helpers import generation_dry_run

    source_tasks = {"0": {"dependency": ["old"]}}
    source_tasks_info = {"0": {"task_info": ["old"]}}
    repaired_tasks = {
        "0": {
            "dependency": (
                "single",
                "logged_in_user",
                {"keys": ("username", "account_id")},
            )
        }
    }
    repaired_tasks_info = {
        "0": {
            GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
            "task_info": ("authored", {"fields": ("username", "account_id")}),
        }
    }
    repair_result = GenerationRunRepairResult(
        tasks=repaired_tasks,
        tasks_info=repaired_tasks_info,
        classifications={"0": RepairClassification.REPAIRED},
        post_repair_issues={},
    )
    metadata = build_repair_outcome_metadata(repair_result)
    candidate_tasks = json.loads(json.dumps(repaired_tasks, allow_nan=False))
    candidate_tasks_info = json.loads(
        json.dumps(repaired_tasks_info, allow_nan=False)
    )

    decision = generation_dry_run.evaluate_repaired_generation_pair(
        source_snapshot=_snapshot(tmp_path, source_tasks, source_tasks_info),
        source_plan=_plan({"0": "TASK_INFO_DRIFT: source deterministic issue"}),
        candidate_snapshot=_snapshot(
            tmp_path,
            candidate_tasks,
            candidate_tasks_info,
            repair_outcome=metadata,
        ),
        candidate_plan=_plan({"0": "PASS"}),
        repair_result=repair_result,
        expected_repair_outcome=metadata,
    )

    assert decision.accepted is True
    assert decision.reason is None


def test_complete_validation_accepts_early_termination_unreached_evidence(
    tmp_path: Path,
):
    marker = {
        GEN_KEYS.REPLAY_UNREACHED: {
            GEN_KEYS.TERMINAL_STEP_INDEX: 0,
            GEN_KEYS.TERMINAL_ISSUE_CODE: "SEQUENCE_STATE_FILTER_REJECTED",
        }
    }
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={
            "0": {
                GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
                GEN_KEYS.VERIFICATION_RESULTS_LIST: [
                    [["expected 1 actual 1", ["single", "ready", None]]],
                    marker,
                    copy.deepcopy(marker),
                ]
            }
        },
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={"0": "SEQUENCE_STATE_FILTER_REJECTED: exact terminal issue"},
        post_repair_issues={"0": "SEQUENCE_STATE_FILTER_REJECTED"},
    )

    assert decision.accepted is True
    assert decision.reason is None


def test_complete_validation_accepts_rebuilt_post_state_replay_evidence_v2(
    tmp_path: Path,
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "unchanged-task"}},
        source_tasks_info={"0": {"version": "v1-post-state"}},
        candidate_tasks={"0": {"version": "unchanged-task"}},
        candidate_tasks_info={
            "0": {
                GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: REPLAY_EVIDENCE_SCHEMA_VERSION,
                GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue", "no issue"],
            }
        },
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: obsolete post-state replay evidence"},
        candidate_results={"0": "PASS"},
    )

    assert decision.accepted is True
    assert decision.reason is None


def test_complete_validation_rejects_unmigrated_post_state_replay_evidence_v1(
    tmp_path: Path,
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "unchanged-task"}},
        source_tasks_info={"0": {"version": "v1-post-state"}},
        candidate_tasks={"0": {"version": "unchanged-task"}},
        candidate_tasks_info={
            "0": {
                GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION: 1,
                GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"],
            }
        },
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: obsolete post-state replay evidence"},
        candidate_results={"0": "PASS"},
    )

    assert decision.accepted is False
    assert decision.reason == (
        "complete validation repaired task-info lacks replay evidence schema"
    )


def test_complete_validation_rejects_repaired_candidate_without_replay_schema(
    tmp_path: Path,
):
    decision = _evaluate(
        tmp_path,
        source_tasks={"0": {"version": "old"}},
        source_tasks_info={"0": {"version": "old-info"}},
        candidate_tasks={"0": {"version": "repaired"}},
        candidate_tasks_info={
            "0": {GEN_KEYS.VERIFICATION_RESULTS_LIST: ["no issue"]}
        },
        classifications={"0": RepairClassification.REPAIRED},
        source_results={"0": "TASK_INFO_DRIFT: source deterministic issue"},
        candidate_results={"0": "PASS"},
        include_replay_schema=False,
    )

    assert decision.accepted is False
    assert decision.reason == (
        "complete validation repaired task-info lacks replay evidence schema"
    )
