from env.variables import SIM_KEYS, EVAL_KEYS
from env.misc_helpers.util import get_and_assign
from env.misc_helpers.stage_state import (
    EvaluationRunState,
    SimulationRunState,
)
from llm.core import INTERACTION_STATE_COMPLETE, INTERACTION_STATE_INCOMPLETE
from env.misc_helpers.pipeline_progress_tracking import (
    GenerationProgressPlan,
    PipelineDataCheck,
    PipelinePathRenamePlan,
    PipelineStageProgressPlan,
    apply_pipeline_path_rename_plans,
    add_pending_item_range,
    build_evaluation_progress_plan,
    build_simulation_progress_plan,
    get_incomplete_interaction_indices,
    get_data_check_incomplete_reason,
    get_generation_data_checks,
    get_source_data_incomplete_reason,
    get_simulation_task_incomplete_reason,
    is_complete_interaction_at,
    is_incomplete_conversation,
    is_incomplete_interaction,
    progress_data_equal,
    validate_pipeline_path_rename_plans
)
from env.gen_helpers.generation_dry_run import GenerationValidationPlan
from env.misc_helpers.arg_encoding import collect_arg_value_ordering, sort_arg_values
from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file

import copy
import pytest


"""Generic progress tests"""

def test_sort_arg_values_orders_canonical_filename_values():
    assert sort_arg_values(["zeta", "alpha", None]) == ["alpha", "zeta", None]
    assert sort_arg_values([10, 2, None]) == [2, 10, None]
    assert sort_arg_values([1.5, 1.25, None]) == [1.25, 1.5, None]


def test_collect_arg_value_ordering_sorts_observed_values_by_key():
    observed = collect_arg_value_ordering([
        {"tag": "zeta", "count": 10},
        {"tag": "alpha", "count": 2},
    ])
    assert observed == {
        "tag": ["alpha", "zeta"],
        "count": [2, 10],
    }

def test_pipeline_path_rename_plans_support_swaps(tmp_path):
    first_path = tmp_path / "0.json"
    second_path = tmp_path / "1.json"
    write_data_file({"tag": "alpha"}, first_path)
    write_data_file({"tag": "zeta"}, second_path)
    apply_pipeline_path_rename_plans([
        PipelinePathRenamePlan(first_path, second_path),
        PipelinePathRenamePlan(second_path, first_path),
    ])
    assert read_data_file(first_path) == {"tag": "zeta"}
    assert read_data_file(second_path) == {"tag": "alpha"}

def test_pipeline_path_rename_plans_reject_duplicate_destination(tmp_path):
    first_path = tmp_path / "0.json"
    second_path = tmp_path / "1.json"
    dest_path = tmp_path / "2.json"
    with pytest.raises(FileExistsError, match="same destination"):
        validate_pipeline_path_rename_plans([
            PipelinePathRenamePlan(first_path, dest_path),
            PipelinePathRenamePlan(second_path, dest_path),
        ])

def test_pipeline_stage_progress_plan_tracks_generic_scope_items():
    plan = PipelineStageProgressPlan()
    add_pending_item_range(plan, "generation-batch-a", 2, "items are missing")
    assert plan.has_pending_work
    assert plan.scope_ids == ["generation-batch-a"]
    assert plan.pending_items == {"generation-batch-a": [0, 1]}
    assert plan.get_item_reason("generation-batch-a", 0) == "items are missing"

def test_pipeline_stage_progress_plan_tracks_empty_scope_with_callback():
    plan = PipelineStageProgressPlan()
    add_pending_item_range(
        plan,
        "generation-batch-a",
        0,
        "scope needs updates",
        empty_scope_fn=plan.add_pending_scope
    )
    assert plan.pending_scopes == {"generation-batch-a": "scope needs updates"}
    assert plan.scope_ids == ["generation-batch-a"]

def test_source_data_incomplete_reason_is_stage_agnostic():
    saved_data = {"source": {"dep": ["single", "x", {}]}}
    source_data = {"dep": ("single", "x", {})}
    assert get_source_data_incomplete_reason(
        saved_data,
        "source",
        source_data,
        "source is missing",
        "source changed"
    ) is None

def test_dynamic_data_checks_return_first_failed_check():
    saved_data = {
        "task": {"goal": "old"},
        "interaction": {"history": []},
    }
    data_checks = [
        PipelineDataCheck(
            "task",
            {"goal": "old"},
            "task is missing",
            "task changed"
        ),
        PipelineDataCheck(
            "interaction",
            {"history": ["new"]},
            "interaction is missing",
            "interaction changed"
        ),
    ]
    assert get_data_check_incomplete_reason(saved_data, data_checks) == "interaction changed"

def test_dynamic_data_checks_can_skip_expensive_comparison():
    saved_data = {"task": {"goal": "old"}}
    data_checks = [
        PipelineDataCheck(
            "task",
            {"goal": "new"},
            "task is missing",
            "task changed",
            validate_inputs=False
        )
    ]
    assert get_data_check_incomplete_reason(saved_data, data_checks) is None

def test_generation_progress_plan_exposes_sequence_aliases():
    plan = GenerationProgressPlan()
    plan.add_pending_task_sequence("bank-l5-n20", 0, "task sequence is missing")
    assert plan.generation_scope_ids == ["bank-l5-n20"]
    assert plan.pending_task_sequences == {"bank-l5-n20": [0]}
    assert plan.num_pending_task_sequences == 1
    assert plan.get_task_sequence_indices("bank-l5-n20") == [0]
    assert plan.get_task_sequence_reason("bank-l5-n20", 0) == "task sequence is missing"
    assert plan.pending_sequences == {"bank-l5-n20": [0]}
    assert plan.num_pending_sequences == 1
    assert plan.get_sequence_indices("bank-l5-n20") == [0]
    assert plan.get_sequence_reason("bank-l5-n20", 0) == "task sequence is missing"

def test_generation_progress_plan_exposes_status_for_every_inspected_sequence():
    plan = GenerationProgressPlan(
        sequence_results={
            "0": "PASS",
            "1": "ORIGINAL_DEPENDENCY_DRIFT: refund dependency changed",
            "2": "VALIDATION_LAYER_ERROR: inspection failed",
        },
        sequence_errors={"2": "VALIDATION_LAYER_ERROR: inspection failed"},
    )

    assert plan.inspected_sequence_ids == ["0", "1", "2"]
    assert plan.get_sequence_status("0") == "PASS"
    assert plan.get_sequence_status("1") == "FAIL"
    assert plan.get_sequence_status("2") == "ERROR"
    assert plan.num_checked_sequences == 3
    assert plan.num_passed_sequences == 1
    assert plan.num_failed_sequences == 2

def test_generation_diagnostic_category_counts_prefer_structured_machine_codes():
    plan = GenerationValidationPlan(
        sequence_results={
            "0": "PASS",
            "1": "WRONG_RENDERED_CODE: authored dependency drift in explanation",
            "2": "TASK_INFO_DRIFT: task-info identity changed",
        },
        sequence_diagnostics={
            "1": {
                "code": "ORIGINAL_DEPENDENCY_DRIFT",
                "explanation": "WRONG_RENDERED_CODE appears only as prose",
                "context": {},
            },
            "2": {
                "code": "TASK_INFO_DRIFT",
                "explanation": "task-info identity changed",
                "context": {},
            },
        },
    )

    assert plan.diagnostic_counts == {
        "PASS": 1,
        "ORIGINAL_DEPENDENCY_DRIFT": 1,
        "TASK_INFO_DRIFT": 1,
    }
    assert sum(plan.diagnostic_counts.values()) == plan.num_checked_sequences


@pytest.mark.parametrize(
    ("sequence_diagnostics", "message"),
    [
        ({}, "missing structured diagnostic"),
        ({"1": "not-an-object"}, "must be an object"),
        ({"1": {}}, "non-empty string code"),
        ({"1": {"code": 7}}, "non-empty string code"),
        ({"1": {"code": ""}}, "non-empty string code"),
    ],
    ids=["missing-entry", "non-object", "missing-code", "non-string-code", "empty-code"],
)
def test_generation_structured_diagnostic_counts_fail_closed(
    sequence_diagnostics, message
):
    plan = GenerationValidationPlan(
        sequence_results={
            "0": "PASS",
            "1": "ORIGINAL_DEPENDENCY_DRIFT: rendered fallback must not be used",
        },
        sequence_diagnostics=sequence_diagnostics,
    )

    with pytest.raises(ValueError, match=message):
        plan.diagnostic_counts


def test_generation_legacy_diagnostic_counts_use_rendered_code_prefix():
    plan = GenerationProgressPlan(
        sequence_results={
            "0": "PASS",
            "1": "ORIGINAL_DEPENDENCY_DRIFT: legacy rendered result",
        }
    )

    assert plan.diagnostic_counts == {
        "PASS": 1,
        "ORIGINAL_DEPENDENCY_DRIFT": 1,
    }
    assert sum(plan.diagnostic_counts.values()) == plan.num_checked_sequences

def test_generation_progress_plan_has_no_upstream_data_checks():
    assert get_generation_data_checks() == []


"""Simulation progress tests"""


def complete_interaction() -> dict:
    return {
        SIM_KEYS.HISTORY: [],
        SIM_KEYS.FINAL_DATABASE: {}
    }

def test_is_incomplete_interaction():
    assert not is_incomplete_interaction(complete_interaction())
    assert is_incomplete_interaction({SIM_KEYS.HISTORY: []})
    assert is_incomplete_interaction({SIM_KEYS.HISTORY: [], SIM_KEYS.FINAL_DATABASE: []})
    assert is_incomplete_interaction(None)

def test_progress_checking_finds_incomplete_interaction_indices():
    interactions = [
        complete_interaction(),
        {SIM_KEYS.HISTORY: []},
        complete_interaction(),
    ]
    assert is_complete_interaction_at(interactions, 0)
    assert not is_complete_interaction_at(interactions, 1)
    assert not is_complete_interaction_at(interactions, 3)
    assert get_incomplete_interaction_indices(interactions, 4) == [1, 3]

def test_simulation_progress_plan_scopes_to_task_and_conversations():
    tasks = {
        "task-a": {},
        "task-b": {},
    }
    env_args = {}
    exp_args = {}
    ppt_args = {}
    complete_task = {
        SIM_KEYS.TASK: tasks["task-a"],
        SIM_KEYS.INTERACTIONS: [
            complete_interaction(),
            complete_interaction(),
        ]
    }
    incomplete_task = {
        SIM_KEYS.TASK: tasks["task-a"],
        SIM_KEYS.INTERACTIONS: [
            complete_interaction(),
            {SIM_KEYS.HISTORY: []},
        ]
    }
    assert not is_incomplete_conversation(complete_task, 2)
    assert is_incomplete_conversation(incomplete_task, 2)
    sim_run_state = SimulationRunState.from_documents(
        {SIM_KEYS.CONVERSATIONS: {"task-a": complete_task}},
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE},
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE},
                    ]
                }
            }
        },
        tasks=tasks
    )
    complete_plan = build_simulation_progress_plan(
        sim_run_state,
        tasks,
        ["task-a"],
        2,
        env_args,
        exp_args,
        ppt_args,
        validate_interactions=False
    )
    assert not complete_plan.has_pending_work
    missing_task_plan = build_simulation_progress_plan(
        sim_run_state,
        tasks,
        ["task-a", "task-b"],
        2,
        env_args,
        exp_args,
        ppt_args,
        validate_interactions=False
    )
    assert missing_task_plan.pending_interactions == {"task-b": [0, 1]}
    invalid_conversations_plan = build_simulation_progress_plan(
        SimulationRunState(conversations=[]),
        tasks,
        ["task-a"],
        2,
        env_args,
        exp_args,
        ppt_args,
        validate_interactions=False
    )
    assert invalid_conversations_plan.pending_interactions == {"task-a": [0, 1]}

def test_simulation_progress_plan_marks_incomplete_metadata_pending_without_replay():
    calls = []
    task = {}
    incomplete_interaction = {
        SIM_KEYS.HISTORY: [{"content": "incomplete"}],
        SIM_KEYS.FINAL_DATABASE: {},
    }
    complete_interaction_data = {
        SIM_KEYS.HISTORY: [{"content": "complete"}],
        SIM_KEYS.FINAL_DATABASE: {},
    }
    sim_run_state = SimulationRunState.from_documents(
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.TASK: task,
                    SIM_KEYS.INTERACTIONS: [
                        incomplete_interaction,
                        complete_interaction_data,
                    ],
                }
            }
        },
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_INCOMPLETE},
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE},
                    ]
                }
            }
        },
    )
    def interaction_changed_fn(task_seq, interaction_data, env_args, exp_args, ppt_args, logger):
        calls.append(interaction_data)
        return False
    progress_plan = build_simulation_progress_plan(
        sim_run_state,
        {"task-a": task},
        ["task-a"],
        2,
        {},
        {},
        {},
        interaction_changed_fn=interaction_changed_fn,
    )
    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.get_interaction_reason("task-a", 0) == (
        "interaction metadata marks it incomplete"
    )
    assert calls == [complete_interaction_data]

def test_simulation_run_state_rejects_unknown_interaction_metadata_state():
    with pytest.raises(ValueError, match="interaction_state must be"):
        SimulationRunState.from_documents(
            {
                SIM_KEYS.CONVERSATIONS: {
                    "task-a": {
                        SIM_KEYS.TASK: {},
                        SIM_KEYS.INTERACTIONS: [complete_interaction()],
                    }
                }
            },
            {
                SIM_KEYS.CONVERSATIONS: {
                    "task-a": {
                        SIM_KEYS.INTERACTIONS: [{SIM_KEYS.INTERACTION_STATE: "unknown"}]
                    }
                }
            },
        )

def test_simulation_progress_plan_marks_changed_interaction_pending_once():
    calls = []
    task = {}
    interaction = complete_interaction()
    sim_data = {
        SIM_KEYS.CONVERSATIONS: {
            "task-a": {
                SIM_KEYS.TASK: task,
                SIM_KEYS.INTERACTIONS: [interaction]
            }
        }
    }
    def interaction_changed_fn(task_seq, interaction_data, env_args, exp_args, ppt_args, logger):
        calls.append((task_seq, interaction_data, env_args, exp_args, ppt_args))
        return True
    sim_run_state = SimulationRunState.from_documents(
        sim_data,
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE}
                    ]
                }
            }
        },
        tasks={"task-a": task}
    )
    progress_plan = build_simulation_progress_plan(
        sim_run_state,
        {"task-a": task},
        ["task-a"],
        1,
        {"domain": "bank"},
        {"conversation_mode": "interactive"},
        {"tool_list": "full"},
        interaction_changed_fn=interaction_changed_fn
    )
    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.get_interaction_reason("task-a", 0) == "interaction tool results changed"
    assert calls == [
        (
            task,
            interaction,
            {"domain": "bank"},
            {"conversation_mode": "interactive"},
            {"tool_list": "full"}
        )
    ]

def test_simulation_progress_plan_marks_task_change_pending_without_interaction_check():
    calls = []
    saved_task = {"goal": ["old"]}
    current_task = {"goal": ["new"]}
    sim_data = {
        SIM_KEYS.CONVERSATIONS: {
            "task-a": {
                SIM_KEYS.TASK: saved_task,
                SIM_KEYS.INTERACTIONS: [complete_interaction()]
            }
        }
    }
    def interaction_changed_fn(task_seq, interaction_data, env_args, exp_args, ppt_args, logger):
        calls.append((task_seq, interaction_data, env_args, exp_args, ppt_args))
        return False
    assert get_simulation_task_incomplete_reason(
        sim_data[SIM_KEYS.CONVERSATIONS]["task-a"],
        current_task,
    ) == "task source data changed"
    sim_run_state = SimulationRunState.from_documents(
        sim_data,
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE}
                    ]
                }
            }
        },
        tasks={"task-a": current_task}
    )
    progress_plan = build_simulation_progress_plan(
        sim_run_state,
        {"task-a": current_task},
        ["task-a"],
        1,
        {},
        {},
        {},
        interaction_changed_fn=interaction_changed_fn
    )
    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.invalidated_task_ids == ["task-a"]
    assert progress_plan.get_interaction_reason("task-a", 0) == "task source data changed"
    assert calls == []

def test_simulation_progress_plan_preserves_json_equivalent_task():
    calls = []
    saved_task = {
        "goal": ["lookup"],
        "dependencies": {"action": [1, {"nested": [2]}]},
    }
    current_task = {
        "goal": ("lookup",),
        "dependencies": {"action": (1, {"nested": (2,)})},
    }
    interaction = complete_interaction()
    sim_run_state = SimulationRunState.from_documents(
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.TASK: saved_task,
                    SIM_KEYS.INTERACTIONS: [interaction],
                }
            }
        },
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-a": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE}
                    ]
                }
            }
        },
    )
    def interaction_changed_fn(task_seq, interaction_data, env_args, exp_args, ppt_args, logger):
        calls.append(interaction_data)
        return False
    progress_plan = build_simulation_progress_plan(
        sim_run_state,
        {"task-a": current_task},
        ["task-a"],
        1,
        {},
        {},
        {},
        interaction_changed_fn=interaction_changed_fn,
    )
    assert progress_plan.invalidated_task_ids == []
    assert not progress_plan.has_pending_work
    assert calls == [interaction]

def test_get_and_assign_replaces_wrong_existing_type():
    data = {"conversations": []}
    conversations = get_and_assign(data, "conversations", expected_type=dict)
    interactions = get_and_assign(conversations, "task-a", [], expected_type=list)
    assert conversations == {"task-a": []}
    assert interactions == []
    assert data == {"conversations": {"task-a": []}}


"""Evaluation test helpers"""


def task_payload() -> dict:
    return {
        EVAL_KEYS.USER_GOAL_LIST: ["goal-a"],
        EVAL_KEYS.ACTION_DEPENDENCIES: {"action-a": None},
    }

def interaction_payload(content: str = "hello") -> dict:
    return {
        EVAL_KEYS.HISTORY: [
            {
                EVAL_KEYS.ROLE: "assistant",
                EVAL_KEYS.CONTENT: content,
            }
        ],
        EVAL_KEYS.FINAL_DATABASE: {},
    }

def conversation_payload(interactions: list[dict] | None = None, task: dict | None = None) -> dict:
    return {
        EVAL_KEYS.TASK: task if task is not None else task_payload(),
        EVAL_KEYS.INTERACTIONS: interactions if interactions is not None else [interaction_payload()],
    }

def interaction_eval_payload(interaction: dict | None = None) -> dict:
    return {
        EVAL_KEYS.INTERACTION: interaction if interaction is not None else interaction_payload(),
        EVAL_KEYS.INTERACTION_EVALUATION: {},
    }

def conversation_eval_payload(
    task: dict | None = None,
    interactions_eval: list[dict] | None = None,
    task_evaluation: dict | None = None
) -> dict:
    return {
        EVAL_KEYS.TASK: task if task is not None else task_payload(),
        EVAL_KEYS.INTERACTIONS: interactions_eval if interactions_eval is not None else [interaction_eval_payload()],
        EVAL_KEYS.TASK_EVALUATION: task_evaluation if task_evaluation is not None else {},
    }

def complete_eval_data() -> tuple[dict, dict]:
    task = task_payload()
    interaction = interaction_payload()
    conversations = {
        "task-a": conversation_payload([interaction], task)
    }
    eval_data = {
        EVAL_KEYS.CONVERSATIONS: {
            "task-a": conversation_eval_payload(
                copy.deepcopy(task),
                [interaction_eval_payload(copy.deepcopy(interaction))],
            )
        },
        EVAL_KEYS.RUN_EVALUATION: {},
    }
    return eval_data, conversations

def build_evaluation_progress_states(
    eval_data: dict,
    conversations: dict,
) -> tuple[EvaluationRunState, SimulationRunState]:
    sim_metadata_data = {
        SIM_KEYS.CONVERSATIONS: {
            task_id: {
                SIM_KEYS.INTERACTIONS: [
                    {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE}
                    for _interaction in conversation[SIM_KEYS.INTERACTIONS]
                ]
            }
            for task_id, conversation in conversations.items()
        }
    }
    return (
        EvaluationRunState.from_documents(eval_data),
        SimulationRunState.from_documents(
            {SIM_KEYS.CONVERSATIONS: conversations},
            sim_metadata_data,
        ),
    )


"""Evaluation run state tests"""

def test_evaluation_run_state_builds_authoritative_dev_document():
    task = task_payload()
    interaction = interaction_payload()
    interaction_evaluation = {"score": 1}
    task_evaluation = {"score": 2}
    run_evaluation = {"score": 3}
    state = EvaluationRunState(
        args={"domain": "bank"},
        info={"eval_data_path": "dev.json"},
    )
    state.record_interaction(
        "task-a",
        0,
        task=task,
        interaction=interaction,
        interaction_evaluation=interaction_evaluation,
    )
    state.record_task_evaluation("task-a", task_evaluation)
    state.record_run_evaluation(run_evaluation)

    task[EVAL_KEYS.USER_GOAL_LIST].append("changed")
    interaction[EVAL_KEYS.HISTORY].append({EVAL_KEYS.ROLE: "user"})
    interaction_evaluation["score"] = -1
    task_evaluation["score"] = -1
    run_evaluation["score"] = -1

    assert state.build_dev_data() == {
        EVAL_KEYS.ARGS: {"domain": "bank"},
        EVAL_KEYS.INFO: {
            "eval_data_path": "dev.json",
            SIM_KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_DEV,
        },
        EVAL_KEYS.CONVERSATIONS: {
            "task-a": {
                EVAL_KEYS.TASK: task_payload(),
                EVAL_KEYS.INTERACTIONS: [{
                    EVAL_KEYS.INTERACTION: interaction_payload(),
                    EVAL_KEYS.INTERACTION_EVALUATION: {"score": 1},
                }],
                EVAL_KEYS.TASK_EVALUATION: {"score": 2},
            }
        },
        EVAL_KEYS.RUN_EVALUATION: {"score": 3},
    }
    assert state.info == {"eval_data_path": "dev.json"}

def test_evaluation_run_state_initializes_from_documents_defensively():
    eval_dev_data = {
        EVAL_KEYS.ARGS: {"domain": "bank"},
        EVAL_KEYS.INFO: {
            SIM_KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_DEV,
            "eval_data_path": "dev.json",
        },
        EVAL_KEYS.CONVERSATIONS: {
            "task-a": conversation_eval_payload(
                task=task_payload(),
                interactions_eval=[interaction_eval_payload()],
                task_evaluation={"score": 2},
            )
        },
        EVAL_KEYS.RUN_EVALUATION: {"score": 3},
    }
    state = EvaluationRunState.from_documents(eval_dev_data)

    eval_dev_data[EVAL_KEYS.ARGS]["domain"] = "changed"
    eval_dev_data[EVAL_KEYS.CONVERSATIONS]["task-a"][EVAL_KEYS.TASK][
        EVAL_KEYS.USER_GOAL_LIST
    ].append("changed")
    eval_dev_data[EVAL_KEYS.INFO]["eval_data_path"] = "changed.json"

    assert state.args == {"domain": "bank"}
    assert state.conversations["task-a"].task == task_payload()
    assert state.conversations["task-a"].task_evaluation == {"score": 2}
    assert state.run_evaluation == {"score": 3}
    assert state.info == {
        SIM_KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_DEV,
        "eval_data_path": "dev.json",
    }

def test_evaluation_run_state_normalizes_tasks_on_every_installation_path():
    loaded_task = {
        EVAL_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "action": ["single", {"value": [1]}],
        }
    }
    eval_data = {
        EVAL_KEYS.CONVERSATIONS: {
            "loaded-task": {
                EVAL_KEYS.TASK: loaded_task,
                EVAL_KEYS.INTERACTIONS: [],
            }
        }
    }
    eval_data_original = copy.deepcopy(eval_data)
    loaded_state = EvaluationRunState.from_documents(eval_data)

    assert loaded_state.conversations["loaded-task"].task[
        EVAL_KEYS.ACTION_DEPENDENCIES_ORIGINAL
    ] == {
        "action": ("single", {"value": [1]}),
    }
    assert eval_data == eval_data_original

    recorded_task = {
        EVAL_KEYS.ACTION_DEPENDENCIES: {
            "action": ["single", {"value": [2]}],
        }
    }
    recorded_task_original = copy.deepcopy(recorded_task)
    state = EvaluationRunState()
    state.record_interaction(
        "task-a",
        0,
        task=recorded_task,
        interaction=interaction_payload(),
        interaction_evaluation={},
    )
    assert state.conversations["task-a"].task[EVAL_KEYS.ACTION_DEPENDENCIES] == {
        "action": ("single", {"value": [2]}),
    }
    assert recorded_task == recorded_task_original

    replacement_task = {
        EVAL_KEYS.ACTION_DEPENDENCIES: {
            "action": ["single", {"value": [3]}],
        }
    }
    replacement_task_original = copy.deepcopy(replacement_task)
    assert state.replace_task("task-a", replacement_task)
    assert state.conversations["task-a"].task[EVAL_KEYS.ACTION_DEPENDENCIES] == {
        "action": ("single", {"value": [3]}),
    }
    assert replacement_task == replacement_task_original

def test_evaluation_run_state_builds_filtered_eval_projection():
    runtime_metric_key = f"mean_{EVAL_KEYS.INTERACTION_RUNTIME_DATA}"
    state = EvaluationRunState(
        info={"eval_data_path": "dev.json"},
    )
    state.record_interaction(
        "task-a",
        0,
        task=task_payload(),
        interaction=interaction_payload(),
        interaction_evaluation={
            "retained": 1,
            EVAL_KEYS.INTERACTION_RUNTIME_DATA: {"private": True},
        },
    )
    state.record_run_evaluation({
        EVAL_KEYS.RUN_INTERACTION_EVALUATION: {
            EVAL_KEYS.RUN_INTERACTION_METRICS: {
                "retained": 2,
                runtime_metric_key: {"private": True},
            }
        }
    })

    eval_data = state.build_eval_data(eval_data_path="eval.json")

    assert eval_data[EVAL_KEYS.INFO] == {
        "eval_data_path": "eval.json",
        SIM_KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_EVAL,
    }
    interaction_evaluation = eval_data[EVAL_KEYS.CONVERSATIONS]["task-a"][
        EVAL_KEYS.INTERACTIONS
    ][0][EVAL_KEYS.INTERACTION_EVALUATION]
    assert interaction_evaluation == {"retained": 1}
    run_metrics = eval_data[EVAL_KEYS.RUN_EVALUATION][
        EVAL_KEYS.RUN_INTERACTION_EVALUATION
    ][EVAL_KEYS.RUN_INTERACTION_METRICS]
    assert run_metrics == {"retained": 2}
    assert EVAL_KEYS.INTERACTION_RUNTIME_DATA in (
        state.build_dev_data()[EVAL_KEYS.CONVERSATIONS]["task-a"][
            EVAL_KEYS.INTERACTIONS
        ][0][EVAL_KEYS.INTERACTION_EVALUATION]
    )
    assert "eval_data_path" not in state.build_eval_data(
        eval_data_path=None
    )[EVAL_KEYS.INFO]

def test_evaluation_run_state_replaces_changed_interaction_and_invalidates_aggregates():
    state = EvaluationRunState()
    state.record_interaction(
        "task-a",
        0,
        task=task_payload(),
        interaction=interaction_payload(),
        interaction_evaluation={"score": 1},
    )
    state.record_task_evaluation("task-a", {"score": 2})
    state.record_run_evaluation({"score": 3})

    with pytest.raises(
        ValueError,
        match=r"interaction 'task-a'\[0\] does not match its existing interaction data",
    ):
        state.record_interaction(
            "task-a",
            0,
            task=task_payload(),
            interaction=interaction_payload("updated"),
            interaction_evaluation={"score": 4},
        )
    interaction_record = state.conversations["task-a"].interactions[0]
    assert interaction_record.interaction == interaction_payload()
    assert interaction_record.interaction_evaluation == {"score": 1}
    assert state.conversations["task-a"].task_evaluation == {"score": 2}
    assert state.run_evaluation == {"score": 3}

    assert not state.replace_interaction("task-a", 0, interaction_payload())
    replacement = interaction_payload("updated")
    assert state.replace_interaction("task-a", 0, replacement)
    replacement[EVAL_KEYS.HISTORY][0][EVAL_KEYS.CONTENT] = "mutated"

    interaction_record = state.conversations["task-a"].interactions[0]
    assert interaction_record.interaction == interaction_payload("updated")
    assert interaction_record.interaction_evaluation is None
    assert state.conversations["task-a"].task_evaluation is None
    assert state.run_evaluation is None
    with pytest.raises(
        ValueError,
        match=r"interaction evaluation 'task-a'\[0\] is not recorded",
    ):
        state.build_interactions_eval("task-a")

    state.record_interaction(
        "task-a",
        0,
        task=task_payload(),
        interaction=interaction_payload("updated"),
        interaction_evaluation={"score": 4},
    )

    assert state.build_interactions_eval("task-a") == [{
        EVAL_KEYS.INTERACTION: interaction_payload("updated"),
        EVAL_KEYS.INTERACTION_EVALUATION: {"score": 4},
    }]
    dev_data = state.build_dev_data()
    assert EVAL_KEYS.TASK_EVALUATION not in dev_data[EVAL_KEYS.CONVERSATIONS]["task-a"]
    assert EVAL_KEYS.RUN_EVALUATION not in dev_data

def test_evaluation_run_state_accepts_json_equivalent_interaction_input():
    interaction = interaction_payload()
    state = EvaluationRunState()
    state.record_interaction(
        "task-a",
        0,
        task=task_payload(),
        interaction=interaction,
        interaction_evaluation={"score": 1},
    )
    equivalent_interaction = interaction_payload()
    equivalent_interaction[EVAL_KEYS.HISTORY] = tuple(
        equivalent_interaction[EVAL_KEYS.HISTORY]
    )

    state.record_interaction(
        "task-a",
        0,
        task=task_payload(),
        interaction=equivalent_interaction,
        interaction_evaluation={"score": 2},
    )

    interaction_record = state.conversations["task-a"].interactions[0]
    assert interaction_record.interaction == interaction
    assert interaction_record.interaction_evaluation == {"score": 2}

def test_evaluation_run_state_replaces_changed_task_and_clears_evaluations():
    state = EvaluationRunState()
    state.record_interaction(
        "task-a",
        0,
        task={"dependencies": [1]},
        interaction=interaction_payload(),
        interaction_evaluation={},
    )
    state.record_task_evaluation("task-a", {})
    state.record_run_evaluation({})

    assert not state.replace_task("task-a", {"dependencies": (1,)})
    replacement = {"dependencies": [2]}
    assert state.replace_task("task-a", replacement)
    replacement["dependencies"].append(3)

    assert state.conversations["task-a"].task == {"dependencies": [2]}
    assert state.conversations["task-a"].interactions == {}
    assert state.conversations["task-a"].task_evaluation is None
    assert state.run_evaluation is None

def test_evaluation_run_state_rejects_invalid_records_and_documents():
    state = EvaluationRunState()
    with pytest.raises(ValueError, match="contiguous index order"):
        state.record_interaction(
            "task-a",
            1,
            task={},
            interaction={},
            interaction_evaluation={},
        )
    assert state.conversations == {}
    with pytest.raises(ValueError, match="eval_data must be a dictionary"):
        EvaluationRunState.from_documents([])
    with pytest.raises(ValueError, match="interaction evaluation"):
        EvaluationRunState.from_documents(
            {
                EVAL_KEYS.CONVERSATIONS: {
                    "task-a": {
                        EVAL_KEYS.TASK: {},
                        EVAL_KEYS.INTERACTIONS: [{EVAL_KEYS.INTERACTION: {}}],
                    }
                }
            }
        )


"""Evaluation progress tests"""

def test_progress_data_equal_treats_tuple_and_list_as_same_json_value():
    assert progress_data_equal({"dep": ("single", "x", {})}, {"dep": ["single", "x", {}]})

def test_evaluation_progress_plan_has_no_pending_work_for_complete_data():
    eval_data, conversations = complete_eval_data()
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)
    assert not progress_plan.has_pending_work

def test_evaluation_progress_plan_marks_missing_task_record_pending():
    eval_data, conversations = complete_eval_data()
    eval_data[EVAL_KEYS.CONVERSATIONS] = {}
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)
    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.run_reasons == ["task evaluation needs updates"]

def test_evaluation_progress_plan_marks_missing_interaction_eval_pending():
    eval_data, conversations = complete_eval_data()
    eval_data[EVAL_KEYS.CONVERSATIONS]["task-a"][EVAL_KEYS.INTERACTIONS] = []
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)
    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.invalidated_interactions == {}
    assert progress_plan.get_interaction_reason("task-a", 0) == "interaction evaluation is missing"
    assert progress_plan.is_task_pending("task-a")

def test_evaluation_progress_plan_treats_replaced_interaction_as_missing_output():
    eval_data, conversations = complete_eval_data()
    replacement = interaction_payload("updated")
    conversations["task-a"][EVAL_KEYS.INTERACTIONS][0] = replacement
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    assert eval_run_state.replace_interaction("task-a", 0, replacement)

    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)

    assert progress_plan.pending_interactions == {"task-a": [0]}
    assert progress_plan.invalidated_interactions == {}
    assert progress_plan.get_interaction_reason("task-a", 0) == (
        "interaction evaluation is missing"
    )

def test_evaluation_progress_plan_marks_missing_task_eval_pending():
    eval_data, conversations = complete_eval_data()
    eval_data[EVAL_KEYS.CONVERSATIONS]["task-a"].pop(EVAL_KEYS.TASK_EVALUATION)
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)
    assert progress_plan.pending_interactions == {}
    assert progress_plan.pending_tasks == {"task-a": "task evaluation is missing"}
    assert progress_plan.run_reasons == ["task evaluation needs updates"]

def test_evaluation_progress_plan_invalidates_changed_task():
    eval_data, conversations = complete_eval_data()
    conversations["task-a"][EVAL_KEYS.INTERACTIONS].append(
        interaction_payload("second")
    )
    eval_data[EVAL_KEYS.CONVERSATIONS]["task-a"][EVAL_KEYS.INTERACTIONS].append(
        interaction_eval_payload(interaction_payload("second"))
    )
    conversations["task-a"][EVAL_KEYS.TASK][EVAL_KEYS.USER_GOAL_LIST] = ["changed-goal"]
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)

    assert progress_plan.invalidated_task_ids == ["task-a"]
    assert progress_plan.invalidated_interactions == {}
    assert progress_plan.pending_interactions == {"task-a": [0, 1]}
    assert progress_plan.get_interaction_reason("task-a", 0) == "task source data changed"
    assert progress_plan.pending_tasks == {"task-a": "task source data changed"}
    assert progress_plan.run_reasons == ["task evaluation needs updates"]

def test_evaluation_progress_plan_preserves_json_equivalent_task():
    eval_data, conversations = complete_eval_data()
    conversations["task-a"][EVAL_KEYS.TASK][EVAL_KEYS.USER_GOAL_LIST] = ("goal-a",)
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)

    assert progress_plan.invalidated_task_ids == []
    assert progress_plan.invalidated_interactions == {}
    assert not progress_plan.has_pending_work

def test_evaluation_progress_plan_marks_only_changed_interaction():
    eval_data, conversations = complete_eval_data()
    conversations["task-a"][EVAL_KEYS.INTERACTIONS].append(interaction_payload("new"))
    eval_data[EVAL_KEYS.CONVERSATIONS]["task-a"][EVAL_KEYS.INTERACTIONS].append(
        interaction_eval_payload(interaction_payload("old"))
    )
    eval_run_state, sim_run_state = build_evaluation_progress_states(eval_data, conversations)
    progress_plan = build_evaluation_progress_plan(eval_run_state, sim_run_state)
    assert progress_plan.pending_interactions == {"task-a": [1]}
    assert progress_plan.invalidated_interactions == {"task-a": [1]}
    assert progress_plan.get_interaction_reason("task-a", 1) == "interaction source data changed"
