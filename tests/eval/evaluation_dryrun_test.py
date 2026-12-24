import asyncio
import copy
from argparse import ArgumentParser, Namespace

import pytest

import env.evaluation as evaluation_module
from env.eval_helpers.task_metrics import FunctionToolCall
from env.misc_helpers.lock_manager import (
    RuntimeLayout,
    RuntimeRecordStore,
    own_lock_invocation,
)
from env.misc_helpers.pipeline_progress_display import ProgressReport
from env.variables import EVAL_KEYS, SIM_KEYS
from llm.core import INTERACTION_STATE_COMPLETE


IMPORTANT_ARG_KEYS = [
    "user_model",
    "assistant_model",
    "num_tasks_in_single_sequence",
    "num_sequences",
    "domain",
    "env_mode",
    "conversation_mode",
    "user_prompting_mode",
    "tool_list",
    "remove_functions_at_simulation",
]
ARG_GROUPS = (IMPORTANT_ARG_KEYS, ["dry_run", "display_dry_run_report"], [])


class FakeLogger:
    def __init__(self):
        self.messages: list[str] = []
    def info(self, message: str) -> None:
        self.messages.append(message)

class FakeEvaluationPlan:
    def __init__(
        self,
        *,
        pending: bool,
        invalidated_task_ids: list[str] | None = None,
        invalidated_interactions: dict[str, list[int]] | None = None,
    ):
        self.has_pending_work = pending
        self.invalidated_task_ids = (
            [] if invalidated_task_ids is None else list(invalidated_task_ids)
        )
        self.invalidated_interactions = {
            task_id: list(interaction_indices)
            for task_id, interaction_indices in (
                {} if invalidated_interactions is None else invalidated_interactions
            ).items()
        }
        self.task_ids = ["task-1"]
        self.pending_interactions = {"task-1": [0]} if pending else {}
        self.num_pending_interactions = 1 if pending else 0
        self.pending_tasks = {"task-1": "task evaluation is missing"} if pending else {}
        self.run_reasons = ["run evaluation is missing"] if pending else []
    def get_interaction_indices(self, task_id: str) -> list[int]:
        return self.pending_interactions.get(task_id, [])
    def get_interaction_reason(self, task_id: str, interaction_index: int) -> str:
        return "interaction evaluation is missing"
    def complete_pending_interaction(self, task_id: str, interaction_index: int) -> None:
        self.pending_interactions[task_id].remove(interaction_index)
        if not self.pending_interactions[task_id]: self.pending_interactions.pop(task_id)
        self.num_pending_interactions -= 1
    def is_task_pending(self, task_id: str) -> bool:
        return task_id in self.pending_tasks
    def complete_pending_scope(self, task_id: str) -> None:
        self.pending_tasks.pop(task_id, None)
    def complete_pending_run(self) -> None:
        self.run_reasons.clear()
        self.has_pending_work = False

@pytest.fixture
def patched_logging(monkeypatch: pytest.MonkeyPatch) -> FakeLogger:
    logger = FakeLogger()
    def fail_write(*_args, **_kwargs):
        raise AssertionError("dryrun should not write evaluation data")
    monkeypatch.setattr(evaluation_module, "setup_logger", lambda *args, **kwargs: (logger, None))
    monkeypatch.setattr(evaluation_module, "set_logger", lambda logger: object())
    monkeypatch.setattr(evaluation_module, "reset_logger", lambda token: None)
    monkeypatch.setattr(evaluation_module, "print_progress_report", lambda report: None)
    monkeypatch.setattr(
        evaluation_module,
        "write_evaluation_run",
        fail_write,
    )
    monkeypatch.setattr(
        evaluation_module,
        "evaluate_interaction",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dryrun should not evaluate interactions")),
    )
    return logger

def make_args() -> Namespace:
    return Namespace(
        display_progress=False,
        diagnostics_dir="diagnostics",
        logs_dir="logs",
        data_dir="data",
        output_data_stage="eval",
        input_data_stage="sim",
        user_model="user",
        assistant_model="assistant",
        domain="bank",
        env_mode="prompt",
        conversation_mode="one-round",
        user_prompting_mode="separate-tasks",
        tool_list="full",
        remove_functions_at_simulation=True,
        num_tasks_in_single_sequence=3,
        num_sequences=2,
        direct_input_filename="",
        direct_output_filename="",
        verify_direct_file=False,
        new_run=False,
        dry_run=True,
        display_dry_run_report=True,
    )

def make_sim_data() -> dict:
    return {
        EVAL_KEYS.CONVERSATIONS: {
            "task-1": {
                EVAL_KEYS.TASK: {
                    EVAL_KEYS.ACTION_DEPENDENCIES: {},
                },
                EVAL_KEYS.INTERACTIONS: [
                    {
                        EVAL_KEYS.HISTORY: [],
                        EVAL_KEYS.FINAL_DATABASE: {},
                    }
                ],
            }
        }
    }

def make_sim_metadata_data() -> dict:
    return {
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.INTERACTIONS: [
                    {SIM_KEYS.INTERACTION_STATE: INTERACTION_STATE_COMPLETE}
                ],
            }
        }
    }

def read_simulation_state_document(*args, run_type=None, **kwargs):
    if run_type == SIM_KEYS.RUN_TYPE_SIM:
        return make_sim_data(), "sim.json"
    if run_type == SIM_KEYS.RUN_TYPE_SIM_METADATA:
        return make_sim_metadata_data(), "sim_metadata.json"
    raise AssertionError(f"unexpected simulation run type: {run_type!r}")

@pytest.mark.asyncio
async def test_evaluation_direct_write_uses_async_writer_and_session(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    output_dir = tmp_path / "eval" / "assistant"
    args = Namespace(verify_direct_file=False, indent_amount=2, new_run=True)
    eval_data = {EVAL_KEYS.ARGS: {"domain": "bank"}, EVAL_KEYS.INFO: {}}
    write_call = {}

    async def record_direct_write(data, run_path, criteria_fn, **kwargs):
        write_call.update(
            data=data,
            run_path=run_path,
            criteria_fn=criteria_fn,
            **kwargs,
        )
        return str(run_path)

    monkeypatch.setattr(evaluation_module, "write_direct_run_async", record_direct_write)
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    with own_lock_invocation("evaluation", store=store) as owner:
        result = await evaluation_module.write_evaluation_run(
            eval_data,
            "previous.json",
            output_dir,
            ArgumentParser(),
            args,
            ["domain"],
            ["dry_run"],
            ["assistant_model"],
            "bank_run",
            lambda _content: True,
            run_type=EVAL_KEYS.RUN_TYPE_DEV,
            output_path_key="eval_data_path",
            lock_session=owner.session,
        )

        assert result == str(write_call["run_path"])
        assert write_call["data"] is eval_data
        assert write_call["lock_session"] is owner.session
        assert write_call["prev_path_str"] == "previous.json"
        assert write_call["run_type"] == EVAL_KEYS.RUN_TYPE_DEV
        assert write_call["force_write"] is True

@pytest.mark.asyncio
async def test_evaluation_encoded_write_uses_async_writer_and_session(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    output_dir = tmp_path / "eval" / "assistant"
    args = Namespace(verify_direct_file=False, indent_amount=4, new_run=False)
    parser = ArgumentParser()
    eval_data = {EVAL_KEYS.ARGS: {"domain": "bank"}, EVAL_KEYS.INFO: {}}
    write_call = {}

    async def record_encoded_write(data, run_dir, **kwargs):
        write_call.update(data=data, run_dir=run_dir, **kwargs)
        return str(output_dir / "encoded.json")

    monkeypatch.setattr(evaluation_module, "write_run_async", record_encoded_write)
    store = RuntimeRecordStore(RuntimeLayout.for_project(tmp_path))
    with own_lock_invocation("evaluation", store=store) as owner:
        result = await evaluation_module.write_evaluation_run(
            eval_data,
            "previous.json",
            output_dir,
            parser,
            args,
            ["domain"],
            ["dry_run"],
            ["assistant_model"],
            "",
            lambda _content: True,
            run_type=EVAL_KEYS.RUN_TYPE_EVAL,
            lock_session=owner.session,
        )

        assert result == str(output_dir / "encoded.json")
        assert write_call["data"] is eval_data
        assert write_call["run_dir"] == output_dir
        assert write_call["parser"] is parser
        assert write_call["lock_session"] is owner.session
        assert write_call["encoded_arg_keys"] == ["domain"]
        assert write_call["hidden_arg_keys"] == ["dry_run"]
        assert write_call["exposed_arg_keys"] == ["assistant_model"]

def test_evaluationhandler_dryrun_returns_unavailable_report_for_missing_simulation(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    monkeypatch.setattr(evaluation_module, "read_evaluation_run", lambda *args, **kwargs: ({}, "eval.json"))
    monkeypatch.setattr(evaluation_module, "read_simulation_run", lambda *args, **kwargs: (None, None))
    report = asyncio.run(evaluation_module.evaluation_handler(make_args(), ARG_GROUPS, ArgumentParser()))
    assert isinstance(report, ProgressReport)
    assert report.status == "unavailable"
    assert report.summary_reason == "Cannot inspect evaluation progress because simulation conversations are missing."

def test_evaluationhandler_dryrun_can_suppress_progress_report_display(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    printed_reports = []
    monkeypatch.setattr(evaluation_module, "print_progress_report", printed_reports.append)
    monkeypatch.setattr(evaluation_module, "read_evaluation_run", lambda *args, **kwargs: ({}, "eval.json"))
    monkeypatch.setattr(evaluation_module, "read_simulation_run", lambda *args, **kwargs: (None, None))
    args = make_args()
    args.display_dry_run_report = False
    report = asyncio.run(evaluation_module.evaluation_handler(args, ARG_GROUPS, ArgumentParser()))
    assert isinstance(report, ProgressReport)
    assert printed_reports == []

@pytest.mark.parametrize(
    ("pending", "expected_status"),
    [
        (True, "pending"),
        (False, "complete"),
    ],
)
def test_evaluationhandler_dryrun_returns_progress_report_without_evaluating_or_writing(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
    pending: bool,
    expected_status: str,
):
    monkeypatch.setattr(evaluation_module, "read_evaluation_run", lambda *args, **kwargs: ({}, "eval.json"))
    monkeypatch.setattr(evaluation_module, "read_simulation_run", read_simulation_state_document)
    monkeypatch.setattr(
        evaluation_module,
        "build_evaluation_progress_plan",
        lambda *args, **kwargs: FakeEvaluationPlan(pending=pending),
    )
    report = asyncio.run(evaluation_module.evaluation_handler(make_args(), ARG_GROUPS, ArgumentParser()))
    assert isinstance(report, ProgressReport)
    assert report.status == expected_status
    if pending:
        assert report.summary_counts == {"interactions": 1, "tasks": 1, "run": 1}

def test_evaluation_run_state_separates_runtime_and_persisted_projections():
    runtime_call = FunctionToolCall(name="goal", arguments={"id": 1})
    runtime_data_keys = [
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER_RUNTIME_DATA,
        EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_RUNTIME_DATA,
    ]
    interaction_evaluation = {
        EVAL_KEYS.LIST_MESSAGE_METRICS: {
            EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS: [],
            EVAL_KEYS.INTERACTION_USER_GOAL_METRICS: [],
            EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER: [],
            EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS: [],
        },
        EVAL_KEYS.INTERACTION_RUNTIME_DATA: {
            key: {
                EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS: [runtime_call]
            }
            for key in runtime_data_keys
        },
    }
    constraint_key = ("dependency", ("nested", 1))
    state = evaluation_module.EvaluationRunState()
    state.record_interaction(
        "task-1",
        0,
        task={},
        interaction={},
        interaction_evaluation=interaction_evaluation,
    )
    state.record_run_evaluation({
        EVAL_KEYS.RUN_CUSTOM_EVALUATION: {
            EVAL_KEYS.CONSTRAINT_RESULTS: {constraint_key: True},
            EVAL_KEYS.CONSTRAINT_DIFF_PARAM_RESULTS: {constraint_key: False},
        }
    })

    interactions_eval = state.build_interactions_eval("task-1")
    conversations_eval = state.build_conversations_eval()
    dev_data = state.build_dev_data()
    restored_state = evaluation_module.EvaluationRunState.from_documents(dev_data)
    runtime_functions = conversations_eval["task-1"][EVAL_KEYS.INTERACTIONS][0][
        EVAL_KEYS.INTERACTION_EVALUATION
    ][EVAL_KEYS.INTERACTION_RUNTIME_DATA][runtime_data_keys[0]][
        EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS
    ]
    persisted_functions = dev_data[EVAL_KEYS.CONVERSATIONS]["task-1"][
        EVAL_KEYS.INTERACTIONS
    ][0][EVAL_KEYS.INTERACTION_EVALUATION][EVAL_KEYS.INTERACTION_RUNTIME_DATA][
        runtime_data_keys[0]
    ][EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS]
    persisted_constraint_keys = dev_data[EVAL_KEYS.RUN_EVALUATION][
        EVAL_KEYS.RUN_CUSTOM_EVALUATION
    ][EVAL_KEYS.CONSTRAINT_RESULTS]
    restored_functions = restored_state.build_interactions_eval("task-1")[0][
        EVAL_KEYS.INTERACTION_EVALUATION
    ][EVAL_KEYS.INTERACTION_RUNTIME_DATA][runtime_data_keys[0]][
        EVAL_KEYS.USER_GOAL_METRIC_USER_GOAL_FUNCTIONS
    ]

    assert interactions_eval == conversations_eval["task-1"][EVAL_KEYS.INTERACTIONS]
    assert runtime_functions == [runtime_call]
    assert persisted_functions == [{"name": "goal", "arguments": {"id": 1}}]
    assert constraint_key in state.run_evaluation[EVAL_KEYS.RUN_CUSTOM_EVALUATION][
        EVAL_KEYS.CONSTRAINT_RESULTS
    ]
    assert all(isinstance(key, str) for key in persisted_constraint_keys)
    assert restored_functions == [runtime_call]
    assert constraint_key in restored_state.run_evaluation[
        EVAL_KEYS.RUN_CUSTOM_EVALUATION
    ][EVAL_KEYS.CONSTRAINT_RESULTS]

@pytest.mark.parametrize(
    ("invalidate_task", "expected_replacement_call"),
    [
        (True, ("replace_task", "task-1")),
        (False, ("replace_interaction", "task-1", 0)),
    ],
)
def test_evaluationhandler_applies_replacements_before_recording_results(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
    invalidate_task: bool,
    expected_replacement_call: tuple,
):
    state_calls = []
    writes = {}
    original_replace_task = evaluation_module.EvaluationRunState.replace_task
    original_replace_interaction = evaluation_module.EvaluationRunState.replace_interaction
    original_record_interaction = evaluation_module.EvaluationRunState.record_interaction
    original_record_task = evaluation_module.EvaluationRunState.record_task_evaluation
    original_record_run = evaluation_module.EvaluationRunState.record_run_evaluation

    def replace_task(self, task_id, task):
        state_calls.append(("replace_task", task_id))
        return original_replace_task(self, task_id, task)

    def replace_interaction(self, task_id, interaction_index, interaction):
        state_calls.append(("replace_interaction", task_id, interaction_index))
        return original_replace_interaction(
            self,
            task_id,
            interaction_index,
            interaction,
        )

    def record_interaction(self, task_id, interaction_index, **kwargs):
        state_calls.append(("interaction", task_id, interaction_index))
        return original_record_interaction(self, task_id, interaction_index, **kwargs)

    def record_task(self, task_id, task_evaluation):
        state_calls.append(("task", task_id))
        return original_record_task(self, task_id, task_evaluation)

    def record_run(self, run_evaluation):
        state_calls.append(("run",))
        return original_record_run(self, run_evaluation)

    def read_evaluation_document(*args, run_type=None, **kwargs):
        if run_type != EVAL_KEYS.RUN_TYPE_DEV: return {}, f"{run_type}.json"
        simulation_conversation = make_sim_data()[EVAL_KEYS.CONVERSATIONS]["task-1"]
        saved_task = (
            {EVAL_KEYS.ACTION_DEPENDENCIES: {"old": None}}
            if invalidate_task
            else copy.deepcopy(simulation_conversation[EVAL_KEYS.TASK])
        )
        saved_interaction = copy.deepcopy(
            simulation_conversation[EVAL_KEYS.INTERACTIONS][0]
        )
        if not invalidate_task:
            saved_interaction[EVAL_KEYS.FINAL_DATABASE] = {"old": True}
        return {
            EVAL_KEYS.CONVERSATIONS: {
                "task-1": {
                    EVAL_KEYS.TASK: saved_task,
                    EVAL_KEYS.INTERACTIONS: [{
                        EVAL_KEYS.INTERACTION: saved_interaction,
                        EVAL_KEYS.INTERACTION_EVALUATION: {"old": True},
                    }],
                    EVAL_KEYS.TASK_EVALUATION: {"old": True},
                }
            },
            EVAL_KEYS.RUN_EVALUATION: {"old": True},
        }, f"{run_type}.json"

    async def record_write(data, *args, run_type, **kwargs):
        writes[run_type] = copy.deepcopy(data)
        return f"written_{run_type}.json"

    monkeypatch.setattr(evaluation_module.EvaluationRunState, "replace_task", replace_task)
    monkeypatch.setattr(
        evaluation_module.EvaluationRunState,
        "replace_interaction",
        replace_interaction,
    )
    monkeypatch.setattr(evaluation_module.EvaluationRunState, "record_interaction", record_interaction)
    monkeypatch.setattr(evaluation_module.EvaluationRunState, "record_task_evaluation", record_task)
    monkeypatch.setattr(evaluation_module.EvaluationRunState, "record_run_evaluation", record_run)
    monkeypatch.setattr(evaluation_module, "read_evaluation_run", read_evaluation_document)
    monkeypatch.setattr(evaluation_module, "read_simulation_run", read_simulation_state_document)
    monkeypatch.setattr(
        evaluation_module,
        "build_evaluation_progress_plan",
        lambda *args, **kwargs: FakeEvaluationPlan(
            pending=True,
            invalidated_task_ids=["task-1"] if invalidate_task else [],
            invalidated_interactions={"task-1": [0]},
        ),
    )
    monkeypatch.setattr(
        evaluation_module,
        "evaluate_interaction",
        lambda *args, **kwargs: {"interaction_score": 1},
    )
    monkeypatch.setattr(
        evaluation_module,
        "aggregate_task",
        lambda *args, **kwargs: {"task_score": 2},
    )
    monkeypatch.setattr(
        evaluation_module,
        "aggregate_run",
        lambda *args, **kwargs: {"run_score": 3},
    )
    monkeypatch.setattr(evaluation_module, "write_evaluation_run", record_write)
    args = make_args()
    args.dry_run = False
    args.new_run = False

    asyncio.run(
        evaluation_module.evaluation_handler(
            args,
            ARG_GROUPS,
            ArgumentParser(),
            project_root=tmp_path,
        )
    )

    assert state_calls == [
        expected_replacement_call,
        ("interaction", "task-1", 0),
        ("task", "task-1"),
        ("run",),
    ]
    dev_data = writes[EVAL_KEYS.RUN_TYPE_DEV]
    conversation = dev_data[EVAL_KEYS.CONVERSATIONS]["task-1"]
    assert conversation[EVAL_KEYS.INTERACTIONS] == [{
        EVAL_KEYS.INTERACTION: make_sim_data()[EVAL_KEYS.CONVERSATIONS]["task-1"][EVAL_KEYS.INTERACTIONS][0],
        EVAL_KEYS.INTERACTION_EVALUATION: {"interaction_score": 1},
    }]
    assert conversation[EVAL_KEYS.TASK_EVALUATION] == {"task_score": 2}
    assert dev_data[EVAL_KEYS.RUN_EVALUATION] == {"run_score": 3}
