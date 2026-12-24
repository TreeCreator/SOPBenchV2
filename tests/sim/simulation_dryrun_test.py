import asyncio
import copy
from argparse import ArgumentParser, Namespace

import pytest

import env.simulation as simulation_module
from env.misc_helpers.pipeline_progress_display import ProgressReport
from env.variables import SIM_KEYS


IMPORTANT_ARG_KEYS = [
    "user_model",
    "assistant_model",
    "num_tasks_in_single_sequence",
    "num_sequences",
    "domain",
    "env_mode",
    "conversation_mode",
    "user_behavior",
    "user_prompting_mode",
    "constraint_descr_format",
    "shuffle_func",
    "tool_call_mode",
    "tool_list",
    "remove_functions_at_simulation",
]
ARG_GROUPS = (IMPORTANT_ARG_KEYS, ["dry_run", "display_dry_run_report"], [])


class FakeLogger:
    def __init__(self):
        self.messages: list[str] = []
    def info(self, message: str) -> None:
        self.messages.append(message)
    def error(self, message: str) -> None:
        self.messages.append(message)

class FakeSimulationPlan:
    def __init__(self, *, pending: bool, invalidated_task_ids: list[str] | None = None):
        self.has_pending_work = pending
        self.task_ids = ["task-1"]
        self.pending_interactions = {"task-1": [0]} if pending else {}
        self.num_pending_interactions = 1 if pending else 0
        self.invalidated_task_ids = [] if invalidated_task_ids is None else list(invalidated_task_ids)
        self.completed_interactions: list[tuple[str, int]] = []
    def get_interaction_indices(self, task_id: str) -> list[int]:
        return self.pending_interactions.get(task_id, [])
    def get_interaction_reason(self, task_id: str, interaction_index: int) -> str:
        return "interaction is missing"
    def complete_pending_interaction(self, task_id: str, interaction_index: int) -> None:
        self.completed_interactions.append((task_id, interaction_index))
        self.pending_interactions[task_id].remove(interaction_index)
        self.num_pending_interactions -= 1
        self.has_pending_work = self.num_pending_interactions > 0

@pytest.fixture
def patched_logging(monkeypatch: pytest.MonkeyPatch) -> FakeLogger:
    logger = FakeLogger()
    monkeypatch.setattr(simulation_module, "setup_logger", lambda *args, **kwargs: (logger, None))
    monkeypatch.setattr(simulation_module, "set_logger", lambda logger: object())
    monkeypatch.setattr(simulation_module, "reset_logger", lambda token: None)
    monkeypatch.setattr(simulation_module, "close_logger_handlers", lambda logger: None)
    monkeypatch.setattr(simulation_module, "print_progress_report", lambda report: None)
    monkeypatch.setattr(
        simulation_module,
        "write_simulation_run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dryrun should not write simulation data")),
    )
    monkeypatch.setattr(
        simulation_module,
        "OpenAIHandler",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dryrun should not construct model handlers")),
    )
    return logger

def make_args() -> Namespace:
    return Namespace(
        display_progress=False,
        remove_functions_at_simulation=True,
        diagnostics_dir="diagnostics",
        logs_dir="logs",
        data_dir="data",
        output_data_stage="sim",
        input_data_stage="gen",
        user_model="user",
        assistant_model="assistant",
        domain="bank",
        env_mode="prompt",
        conversation_mode="one-round",
        user_behavior="task-oriented",
        user_prompting_mode="separate-tasks",
        constraint_descr_format="structured",
        shuffle_func=True,
        tool_call_mode="fc",
        tool_list="full",
        num_tasks_in_single_sequence=3,
        num_sequences=2,
        num_interactions_per_task=1,
        max_num_turns_per_goal=8,
        max_num_actions_per_goal=8,
        max_num_retries=4,
        max_num_turns_per_conversation=200,
        direct_input_filename="",
        direct_output_filename="",
        verify_direct_file=False,
        new_run=False,
        dry_run=True,
        display_dry_run_report=True,
    )

def make_gen_data() -> dict:
    return {
        SIM_KEYS.TASKS: {
            "task-1": {
                SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {},
                SIM_KEYS.ACTION_DEPENDENCIES: {},
            }
        }
    }

@pytest.mark.asyncio
async def test_simulation_metadata_direct_write_uses_run_type_suffix(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    sim_metadata_data = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {},
    }
    args = Namespace(verify_direct_file=False, indent_amount=2)
    criteria_fn = lambda content: content[SIM_KEYS.ARGS]["domain"] == "bank"
    write_call = {}
    async def record_direct_write(data, run_path, selected_criteria_fn, **kwargs):
        write_call.update(
            data=data,
            run_path=run_path,
            criteria_fn=selected_criteria_fn,
            run_type=kwargs.get("run_type"),
        )
        return str(run_path)
    monkeypatch.setattr(simulation_module, "write_direct_run_async", record_direct_write)
    sim_metadata_path = await simulation_module.write_simulation_run(
        sim_metadata_data,
        None,
        tmp_path,
        ArgumentParser(),
        args,
        [],
        [],
        [],
        "bank_run",
        criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
    )
    assert sim_metadata_path == str(tmp_path / "bank_run_sim_metadata.json")
    assert write_call == {
        "data": sim_metadata_data,
        "run_path": tmp_path / "bank_run_sim_metadata.json",
        "criteria_fn": criteria_fn,
        "run_type": SIM_KEYS.RUN_TYPE_SIM_METADATA,
    }

@pytest.mark.asyncio
async def test_simulation_encoded_write_uses_async_writer(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
):
    sim_data = {SIM_KEYS.ARGS: {"domain": "bank"}, SIM_KEYS.INFO: {}}
    args = Namespace(verify_direct_file=False, indent_amount=2)
    parser = ArgumentParser()
    write_call = {}

    async def record_encoded_write(data, run_dir, **kwargs):
        write_call.update(data=data, run_dir=run_dir, **kwargs)
        return str(tmp_path / "encoded.json")

    monkeypatch.setattr(simulation_module, "write_run_async", record_encoded_write)
    result = await simulation_module.write_simulation_run(
        sim_data,
        "previous.json",
        tmp_path,
        parser,
        args,
        ["domain"],
        ["dry_run"],
        ["assistant_model"],
        "",
        lambda _content: True,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        force_write=True,
    )

    assert result == str(tmp_path / "encoded.json")
    assert write_call["data"] is sim_data
    assert write_call["run_dir"] == tmp_path
    assert write_call["prev_path_str"] == "previous.json"
    assert write_call["parser"] is parser
    assert write_call["args"] is args
    assert write_call["encoded_arg_keys"] == ["domain"]
    assert write_call["hidden_arg_keys"] == ["dry_run"]
    assert write_call["exposed_arg_keys"] == ["assistant_model"]
    assert write_call["run_type"] == SIM_KEYS.RUN_TYPE_SIM
    assert write_call["force_write"] is True

@pytest.mark.asyncio
@pytest.mark.parametrize("run_type", [None, "unknown"])
async def test_simulation_write_requires_supported_run_type(tmp_path, run_type):
    args = Namespace(verify_direct_file=False, indent_amount=2)

    with pytest.raises(ValueError, match="run_type must be 'sim' or 'sim_metadata'"):
        await simulation_module.write_simulation_run(
            {},
            None,
            tmp_path,
            ArgumentParser(),
            args,
            [],
            [],
            [],
            "",
            lambda _content: True,
            run_type=run_type,
        )

@pytest.mark.asyncio
async def test_write_simulation_run_state_precommits_metadata_and_syncs_paths():
    state = simulation_module.SimulationRunState(
        args={"domain": "bank"},
        sim_info={"sim_data_path": "old_sim.json"},
        sim_metadata_info={
            "sim_data_path": "old_sim.json",
            "sim_metadata_data_path": "old_sim_metadata.json",
        },
    )
    state.record_interaction(
        "task-1",
        0,
        task={},
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )
    write_calls = []
    async def write_sim_data(data, previous_path):
        write_calls.append((SIM_KEYS.RUN_TYPE_SIM, previous_path, data))
        return "new_sim.json"
    async def write_sim_metadata_data(data, previous_path):
        write_calls.append((SIM_KEYS.RUN_TYPE_SIM_METADATA, previous_path, data))
        return "new_sim_metadata.json"

    paths = await simulation_module.write_simulation_run_state(
        state,
        "old_sim.json",
        "old_sim_metadata.json",
        write_sim_data=write_sim_data,
        write_sim_metadata_data=write_sim_metadata_data,
    )

    assert paths == ("new_sim.json", "new_sim_metadata.json")
    assert [call[0] for call in write_calls] == [
        SIM_KEYS.RUN_TYPE_SIM_METADATA,
        SIM_KEYS.RUN_TYPE_SIM,
    ]
    assert [call[1] for call in write_calls] == [
        "old_sim_metadata.json",
        "old_sim.json",
    ]
    assert state.sim_info["sim_data_path"] == "new_sim.json"
    assert state.sim_metadata_info == {
        "sim_data_path": "new_sim.json",
        "sim_metadata_data_path": "new_sim_metadata.json",
    }

def test_read_simulation_run_separates_sim_and_metadata_documents(
    monkeypatch: pytest.MonkeyPatch,
):
    sim_document = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {SIM_KEYS.RUN_TYPE: SIM_KEYS.RUN_TYPE_SIM},
    }
    sim_metadata_document = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {SIM_KEYS.RUN_TYPE: SIM_KEYS.RUN_TYPE_SIM_METADATA},
    }
    documents = [(sim_document, "sim.json"), (sim_metadata_document, "sim_metadata.json")]
    def read_matching_run(_run_dir, criteria_fn, **kwargs):
        matches = [(document, path) for document, path in documents if criteria_fn(document)]
        assert len(matches) == 1
        return matches[0]
    criteria_fn = lambda content: content[SIM_KEYS.ARGS]["domain"] == "bank"
    monkeypatch.setattr(simulation_module, "read_run", read_matching_run)
    loaded_sim, sim_path = simulation_module.read_simulation_run(
        "runs",
        "",
        criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
    )
    loaded_sim_metadata, sim_metadata_path = simulation_module.read_simulation_run(
        "runs",
        "",
        criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
    )
    assert loaded_sim == sim_document
    assert sim_path == "sim.json"
    assert loaded_sim_metadata == sim_metadata_document
    assert sim_metadata_path == "sim_metadata.json"

def test_simulationhandler_dryrun_returns_unavailable_report_for_missing_generation(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    monkeypatch.setattr(simulation_module, "read_simulation_run", lambda *args, **kwargs: ({}, "sim.json"))
    monkeypatch.setattr(simulation_module, "read_generation_run", lambda *args, **kwargs: (None, None))
    report = asyncio.run(simulation_module.simulation_handler(make_args(), ARG_GROUPS, ArgumentParser(), {}, {}))
    assert isinstance(report, ProgressReport)
    assert report.status == "unavailable"
    assert report.summary_reason == "Cannot inspect simulation progress because generation tasks are missing."

def test_simulationhandler_dryrun_can_suppress_progress_report_display(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    printed_reports = []
    monkeypatch.setattr(simulation_module, "print_progress_report", printed_reports.append)
    monkeypatch.setattr(simulation_module, "read_simulation_run", lambda *args, **kwargs: ({}, "sim.json"))
    monkeypatch.setattr(simulation_module, "read_generation_run", lambda *args, **kwargs: (None, None))
    args = make_args()
    args.display_dry_run_report = False
    report = asyncio.run(simulation_module.simulation_handler(args, ARG_GROUPS, ArgumentParser(), {}, {}))
    assert isinstance(report, ProgressReport)
    assert printed_reports == []

@pytest.mark.parametrize(
    ("pending", "expected_status"),
    [
        (True, "pending"),
        (False, "complete"),
    ],
)
def test_simulationhandler_dryrun_returns_progress_report_without_running_or_writing(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
    pending: bool,
    expected_status: str,
):
    monkeypatch.setattr(simulation_module, "read_simulation_run", lambda *args, **kwargs: ({}, "sim.json"))
    monkeypatch.setattr(simulation_module, "read_generation_run", lambda *args, **kwargs: (make_gen_data(), "gen.json"))
    monkeypatch.setattr(
        simulation_module,
        "build_simulation_progress_plan",
        lambda *args, **kwargs: FakeSimulationPlan(pending=pending),
    )
    report = asyncio.run(simulation_module.simulation_handler(make_args(), ARG_GROUPS, ArgumentParser(), {}, {}))
    assert isinstance(report, ProgressReport)
    assert report.status == expected_status
    if pending:
        assert report.summary_counts == {"interactions": 1, "tasks": 1}

def test_simulationhandler_reads_paired_documents_and_replaces_invalidated_task(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    args = make_args()
    args.dry_run = False
    args.user_model = "human"
    args.assistant_model = "human"
    args.display_conversation = False
    args.cost_dir = "costs"
    args.cost_file = "cost.txt"
    progress_plan = FakeSimulationPlan(pending=True, invalidated_task_ids=["task-1"])
    read_run_types = []
    write_calls = []
    events = []
    replacement_states = []
    sim_document = {
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.TASK: {
                    SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {},
                    SIM_KEYS.ACTION_DEPENDENCIES: {},
                    "version": "obsolete",
                },
                SIM_KEYS.INTERACTIONS: [{}],
            }
        }
    }
    sim_metadata_document = {
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.INTERACTIONS: [{"interaction_state": "complete"}],
            }
        }
    }
    original_replace_task = simulation_module.SimulationRunState.replace_task
    def record_task_replacement(state, task_id, task):
        events.append(("replace", task_id))
        replacement_states.append(state)
        return original_replace_task(state, task_id, task)
    async def return_complete_interaction(*args, **kwargs):
        events.append(("simulate", None))
        return [], {}, [], "complete"
    def record_simulation_read(*args, **kwargs):
        run_type = kwargs.get("run_type")
        read_run_types.append(run_type)
        if run_type == SIM_KEYS.RUN_TYPE_SIM_METADATA:
            return sim_metadata_document, "sim_metadata.json"
        return sim_document, "sim.json"
    async def record_simulation_write(*args, **kwargs):
        run_type = kwargs.get("run_type")
        write_calls.append(run_type)
        return "sim_metadata.json" if run_type == SIM_KEYS.RUN_TYPE_SIM_METADATA else "sim.json"
    monkeypatch.setattr(simulation_module, "read_simulation_run", record_simulation_read)
    monkeypatch.setattr(simulation_module, "read_generation_run", lambda *args, **kwargs: (make_gen_data(), "gen.json"))
    monkeypatch.setattr(simulation_module, "build_simulation_progress_plan", lambda *args, **kwargs: progress_plan)
    monkeypatch.setattr(simulation_module.SimulationRunState, "replace_task", record_task_replacement)
    monkeypatch.setattr(simulation_module, "simulate_interaction", return_complete_interaction)
    monkeypatch.setattr(simulation_module, "write_simulation_run", record_simulation_write)
    monkeypatch.setattr(
        simulation_module,
        "calc_and_record_usage_cost",
        lambda *args, **kwargs: {"Total Cost (USD)": 0},
    )
    report = asyncio.run(simulation_module.simulation_handler(args, ARG_GROUPS, ArgumentParser(), {}, {}))
    assert report.status == "complete"
    assert progress_plan.completed_interactions == [("task-1", 0)]
    assert events == [("replace", "task-1"), ("simulate", None)]
    assert len(replacement_states) == 1
    run_state = replacement_states[0]
    assert run_state.args["domain"] == "bank"
    assert "dry_run" not in run_state.args
    assert run_state.sim_info["log_path"] is None
    assert run_state.sim_info["gen_data_path"] == "gen.json"
    assert run_state.sim_info["sim_data_path"] == "sim.json"
    assert isinstance(run_state.sim_info["start_time"], float)
    assert isinstance(run_state.sim_info["end_time"], float)
    assert run_state.sim_info["duration"] == (
        run_state.sim_info["end_time"] - run_state.sim_info["start_time"]
    )
    assert run_state.sim_info["cost"] == 0
    assert run_state.sim_metadata_info == {
        "sim_data_path": "sim.json",
        "sim_metadata_data_path": "sim_metadata.json",
    }
    interaction_record = run_state.conversations["task-1"].interactions[0]
    assert interaction_record.interaction == {
        SIM_KEYS.HISTORY: [],
        SIM_KEYS.FINAL_DATABASE: {},
    }
    assert interaction_record.metadata == {"interaction_state": "complete"}
    assert read_run_types == [SIM_KEYS.RUN_TYPE_SIM, SIM_KEYS.RUN_TYPE_SIM_METADATA]
    assert write_calls == [
        SIM_KEYS.RUN_TYPE_SIM_METADATA,
        SIM_KEYS.RUN_TYPE_SIM,
        SIM_KEYS.RUN_TYPE_SIM_METADATA,
        SIM_KEYS.RUN_TYPE_SIM,
    ]

def test_simulationhandler_persists_incomplete_interaction_for_next_run(
    monkeypatch: pytest.MonkeyPatch,
    patched_logging: FakeLogger,
):
    args = make_args()
    args.dry_run = False
    args.user_model = "human"
    args.assistant_model = "human"
    args.display_conversation = False
    args.cost_dir = "costs"
    args.cost_file = "cost.txt"
    generation_data = make_gen_data()
    tasks = generation_data[SIM_KEYS.TASKS]
    progress_plan = FakeSimulationPlan(pending=True)
    build_progress_plan = simulation_module.build_simulation_progress_plan
    interaction_history = [{"role": "assistant", "content": "partial"}]
    final_database = {"status": "partial"}
    written_documents = {
        SIM_KEYS.RUN_TYPE_SIM: [],
        SIM_KEYS.RUN_TYPE_SIM_METADATA: [],
    }
    async def return_incomplete_interaction(*args, **kwargs):
        return interaction_history, final_database, [], "incomplete"
    def read_empty_simulation(*args, **kwargs):
        if kwargs.get("run_type") == SIM_KEYS.RUN_TYPE_SIM_METADATA:
            return {}, "sim_metadata.json"
        return {}, "sim.json"
    async def record_simulation_write(data, *args, **kwargs):
        run_type = kwargs["run_type"]
        written_documents[run_type].append(copy.deepcopy(data))
        if run_type == SIM_KEYS.RUN_TYPE_SIM_METADATA:
            return "sim_metadata.json"
        return "sim.json"
    monkeypatch.setattr(simulation_module, "read_simulation_run", read_empty_simulation)
    monkeypatch.setattr(
        simulation_module,
        "read_generation_run",
        lambda *args, **kwargs: (generation_data, "gen.json"),
    )
    monkeypatch.setattr(
        simulation_module,
        "build_simulation_progress_plan",
        lambda *args, **kwargs: progress_plan,
    )
    monkeypatch.setattr(simulation_module, "simulate_interaction", return_incomplete_interaction)
    monkeypatch.setattr(simulation_module, "write_simulation_run", record_simulation_write)
    monkeypatch.setattr(
        simulation_module,
        "calc_and_record_usage_cost",
        lambda *args, **kwargs: {"Total Cost (USD)": 0},
    )

    asyncio.run(
        simulation_module.simulation_handler(
            args,
            ARG_GROUPS,
            ArgumentParser(),
            {},
            {},
        )
    )

    sim_data = written_documents[SIM_KEYS.RUN_TYPE_SIM][-1]
    sim_metadata_data = written_documents[SIM_KEYS.RUN_TYPE_SIM_METADATA][-1]
    assert sim_data[SIM_KEYS.CONVERSATIONS]["task-1"][SIM_KEYS.INTERACTIONS] == [{
        SIM_KEYS.HISTORY: interaction_history,
        SIM_KEYS.FINAL_DATABASE: final_database,
    }]
    assert sim_metadata_data[SIM_KEYS.CONVERSATIONS]["task-1"][
        SIM_KEYS.INTERACTIONS
    ] == [{SIM_KEYS.INTERACTION_STATE: "incomplete"}]
    reloaded_state = simulation_module.SimulationRunState.from_documents(
        sim_data,
        sim_metadata_data,
    )
    next_progress_plan = build_progress_plan(
        reloaded_state,
        tasks,
        ["task-1"],
        1,
        {},
        {},
        {},
        validate_interactions=False,
    )
    assert next_progress_plan.pending_interactions == {"task-1": [0]}
    assert next_progress_plan.get_interaction_reason("task-1", 0) == (
        "interaction metadata marks it incomplete"
    )
