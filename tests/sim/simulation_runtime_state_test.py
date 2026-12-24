import copy

import pytest

from env.simulation import SimulationRunState
from env.variables import SIM_KEYS


def test_simulation_run_state_builds_separate_data_and_metadata_documents():
    task = {"task_id": "task-1"}
    interaction = {
        SIM_KEYS.HISTORY: [{"role": "user", "content": "hello"}],
        SIM_KEYS.FINAL_DATABASE: {"value": 1},
    }
    incomplete_interaction = {
        SIM_KEYS.HISTORY: [{"role": "assistant", "content": "partial"}],
        SIM_KEYS.FINAL_DATABASE: None,
    }
    state = SimulationRunState(
        args={"domain": "bank"},
        sim_info={"sim_data_path": "sim.json"},
        sim_metadata_info={"sim_metadata_data_path": "sim_metadata.json"},
    )
    state.record_interaction(
        "task-1",
        0,
        task=task,
        interaction_history=interaction[SIM_KEYS.HISTORY],
        final_database=interaction[SIM_KEYS.FINAL_DATABASE],
        interaction_state="complete",
    )
    state.record_interaction(
        "task-1",
        1,
        task=task,
        interaction_history=incomplete_interaction[SIM_KEYS.HISTORY],
        final_database=incomplete_interaction[SIM_KEYS.FINAL_DATABASE],
        interaction_state="incomplete",
    )

    task["mutated"] = True
    interaction[SIM_KEYS.HISTORY].append({"role": "assistant", "content": "changed"})
    incomplete_interaction[SIM_KEYS.HISTORY].append(
        {"role": "assistant", "content": "changed"}
    )
    sim_data = state.build_sim_data()
    sim_metadata_data = state.build_sim_metadata_data()

    assert sim_data[SIM_KEYS.INFO][SIM_KEYS.RUN_TYPE] == SIM_KEYS.RUN_TYPE_SIM
    assert sim_data[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.TASK: {"task_id": "task-1"},
        SIM_KEYS.INTERACTIONS: [{
            SIM_KEYS.HISTORY: [{"role": "user", "content": "hello"}],
            SIM_KEYS.FINAL_DATABASE: {"value": 1},
        }, {
            SIM_KEYS.HISTORY: [{"role": "assistant", "content": "partial"}],
            SIM_KEYS.FINAL_DATABASE: None,
        }],
    }
    assert sim_metadata_data[SIM_KEYS.INFO][SIM_KEYS.RUN_TYPE] == SIM_KEYS.RUN_TYPE_SIM_METADATA
    assert sim_metadata_data[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.INTERACTIONS: [
            {"interaction_state": "complete"},
            {"interaction_state": "incomplete"},
        ]
    }
    assert SIM_KEYS.TASK not in sim_metadata_data[SIM_KEYS.CONVERSATIONS]["task-1"]


def test_simulation_run_state_rejects_noncontiguous_interactions_and_task_changes():
    state = SimulationRunState()
    with pytest.raises(ValueError, match="contiguous index order"):
        state.record_interaction(
            "task-1",
            1,
            task={"version": 1},
            interaction_history=[],
            final_database={},
            interaction_state="complete",
        )
    assert state.conversations == {}
    state.record_interaction(
        "task-1",
        0,
        task={"version": 1},
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )
    with pytest.raises(ValueError, match="does not match"):
        state.record_interaction(
            "task-1",
            0,
            task={"version": 2},
            interaction_history=[],
            final_database={},
            interaction_state="complete",
        )


def test_simulation_run_state_replaces_changed_task_and_restarts_at_zero():
    state = SimulationRunState()
    state.record_interaction(
        "task-1",
        0,
        task={"version": 1},
        interaction_history=[{"result": "obsolete"}],
        final_database={},
        interaction_state="complete",
    )
    state.record_interaction(
        "task-1",
        1,
        task={"version": 1},
        interaction_history=None,
        final_database=None,
        interaction_state="incomplete",
    )
    replacement_task = {"version": 2, "dependencies": ["a", "b"]}

    assert state.replace_task("task-1", replacement_task)
    replacement_task["mutated"] = True
    assert state.conversations["task-1"].task == {
        "version": 2,
        "dependencies": ["a", "b"],
    }
    assert state.conversations["task-1"].interactions == {}

    new_interaction = {
        SIM_KEYS.HISTORY: [{"result": "current"}],
        SIM_KEYS.FINAL_DATABASE: {},
    }
    state.record_interaction(
        "task-1",
        0,
        task={"version": 2, "dependencies": ["a", "b"]},
        interaction_history=new_interaction[SIM_KEYS.HISTORY],
        final_database=new_interaction[SIM_KEYS.FINAL_DATABASE],
        interaction_state="complete",
    )
    assert state.build_sim_data()[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.TASK: {"version": 2, "dependencies": ["a", "b"]},
        SIM_KEYS.INTERACTIONS: [new_interaction],
    }
    assert state.build_sim_metadata_data()[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.INTERACTIONS: [{SIM_KEYS.INTERACTION_STATE: "complete"}]
    }


def test_simulation_run_state_normalizes_tasks_when_recorded_and_replaced():
    initial_task = {
        SIM_KEYS.ACTION_DEPENDENCIES: {
            "action": ["single", {"value": [1]}],
        }
    }
    initial_task_original = copy.deepcopy(initial_task)
    state = SimulationRunState()

    state.record_interaction(
        "task-1",
        0,
        task=initial_task,
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )

    assert state.conversations["task-1"].task[SIM_KEYS.ACTION_DEPENDENCIES] == {
        "action": ("single", {"value": [1]}),
    }
    assert initial_task == initial_task_original

    replacement_task = {
        SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "action": ["single", {"value": [2]}],
        }
    }
    replacement_task_original = copy.deepcopy(replacement_task)
    assert state.replace_task("task-1", replacement_task)

    assert state.conversations["task-1"].task[
        SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL
    ] == {
        "action": ("single", {"value": [2]}),
    }
    assert replacement_task == replacement_task_original


def test_simulation_run_state_preserves_json_equivalent_task():
    state = SimulationRunState()
    state.record_interaction(
        "task-1",
        0,
        task={"dependencies": {"action": [1, {"nested": [2]}]}},
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )
    equivalent_task = {"dependencies": {"action": (1, {"nested": (2,)})}}

    assert not state.replace_task("task-1", equivalent_task)
    state.record_interaction(
        "task-1",
        1,
        task=equivalent_task,
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )
    assert list(state.conversations["task-1"].interactions) == [0, 1]


def test_simulation_run_state_rejects_canonical_result_after_missing_payload():
    state = SimulationRunState.from_documents(
        None,
        {
            SIM_KEYS.CONVERSATIONS: {
                "task-1": {
                    SIM_KEYS.INTERACTIONS: [
                        {SIM_KEYS.INTERACTION_STATE: "incomplete"}
                    ]
                }
            }
        },
        tasks={"task-1": {}},
    )
    state.record_interaction(
        "task-1",
        1,
        task={},
        interaction_history=[],
        final_database={},
        interaction_state="complete",
    )
    with pytest.raises(ValueError, match="cannot follow a missing interaction payload"):
        state.build_sim_data()


def test_simulation_run_state_initializes_from_documents():
    sim_data = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {
            SIM_KEYS.RUN_TYPE: SIM_KEYS.RUN_TYPE_SIM,
            "sim_data_path": "sim.json",
        },
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.TASK: {"task_id": "task-1"},
                SIM_KEYS.INTERACTIONS: [{
                    SIM_KEYS.HISTORY: [{"role": "user", "content": "hello"}],
                    SIM_KEYS.FINAL_DATABASE: {"value": 1},
                }, {
                    SIM_KEYS.HISTORY: [{"role": "assistant", "content": "partial"}],
                    SIM_KEYS.FINAL_DATABASE: None,
                }],
            }
        },
    }
    sim_metadata_data = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {
            SIM_KEYS.RUN_TYPE: SIM_KEYS.RUN_TYPE_SIM_METADATA,
            "sim_metadata_data_path": "sim_metadata.json",
        },
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.INTERACTIONS: [
                    {"interaction_state": "complete"},
                    {"interaction_state": "incomplete"},
                ]
            }
        },
    }

    state = SimulationRunState.from_documents(sim_data, sim_metadata_data)
    sim_data[SIM_KEYS.CONVERSATIONS]["task-1"][SIM_KEYS.TASK]["mutated"] = True
    sim_metadata_data[SIM_KEYS.CONVERSATIONS]["task-1"][SIM_KEYS.INTERACTIONS][0][
        "interaction_state"
    ] = "changed"

    assert state.build_sim_data()[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.TASK: {"task_id": "task-1"},
        SIM_KEYS.INTERACTIONS: [{
            SIM_KEYS.HISTORY: [{"role": "user", "content": "hello"}],
            SIM_KEYS.FINAL_DATABASE: {"value": 1},
        }, {
            SIM_KEYS.HISTORY: [{"role": "assistant", "content": "partial"}],
            SIM_KEYS.FINAL_DATABASE: None,
        }],
    }
    assert state.build_sim_metadata_data()[SIM_KEYS.CONVERSATIONS]["task-1"] == {
        SIM_KEYS.INTERACTIONS: [
            {"interaction_state": "complete"},
            {"interaction_state": "incomplete"},
        ]
    }


def test_simulation_run_state_normalizes_task_dependencies_without_mutating_documents():
    task = {
        SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "original-action": ("single", {"value": [1]}),
        },
        SIM_KEYS.ACTION_DEPENDENCIES: {
            "current-action": [
                "or",
                [
                    ["single", {"value": [2]}],
                    ["single", {"value": [3]}],
                ],
            ],
        },
    }
    sim_data = {
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.TASK: task,
                SIM_KEYS.INTERACTIONS: [],
            }
        }
    }
    sim_data_original = copy.deepcopy(sim_data)

    state = SimulationRunState.from_documents(sim_data, None)

    assert state.conversations["task-1"].task == {
        SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL: {
            "original-action": ("single", {"value": [1]}),
        },
        SIM_KEYS.ACTION_DEPENDENCIES: {
            "current-action": (
                "or",
                [
                    ("single", {"value": [2]}),
                    ("single", {"value": [3]}),
                ],
            ),
        },
    }
    assert sim_data == sim_data_original


def test_simulation_run_state_rejects_interaction_without_metadata():
    sim_data = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {},
        SIM_KEYS.CONVERSATIONS: {
            "task-1": {
                SIM_KEYS.TASK: {"task_id": "task-1"},
                SIM_KEYS.INTERACTIONS: [{
                    SIM_KEYS.HISTORY: [],
                    SIM_KEYS.FINAL_DATABASE: {},
                }],
            }
        },
    }

    with pytest.raises(ValueError, match="metadata must cover every interaction"):
        SimulationRunState.from_documents(sim_data, None)


def test_simulation_run_state_rejects_metadata_without_interaction_state():
    state = SimulationRunState()

    with pytest.raises(ValueError, match="interaction_state is required"):
        state.record_interaction(
            "task-1",
            0,
            task={},
            interaction_history=[],
            final_database={},
            interaction_state=None,
        )


def test_simulation_run_state_recovers_interrupted_metadata_precommit():
    sim_metadata_data = {
        SIM_KEYS.ARGS: {"domain": "bank"},
        SIM_KEYS.INFO: {SIM_KEYS.RUN_TYPE: SIM_KEYS.RUN_TYPE_SIM_METADATA},
        SIM_KEYS.CONVERSATIONS: {
            "task-2": {
                SIM_KEYS.INTERACTIONS: [{"interaction_state": "incomplete"}]
            }
        },
    }

    state = SimulationRunState.from_documents(
        None,
        sim_metadata_data,
        tasks={
            "task-2": {"task_id": "task-2"},
            "unused-task": {"task_id": "unused-task"},
        },
    )

    assert state.build_sim_data()[SIM_KEYS.CONVERSATIONS] == {
        "task-2": {
            SIM_KEYS.TASK: {"task_id": "task-2"},
            SIM_KEYS.INTERACTIONS: [],
        }
    }
    assert state.build_sim_metadata_data()[SIM_KEYS.CONVERSATIONS]["task-2"] == {
        SIM_KEYS.INTERACTIONS: [{"interaction_state": "incomplete"}]
    }


def test_simulation_run_state_rejects_mismatched_document_arguments():
    sim_data = {SIM_KEYS.ARGS: {"domain": "bank"}}
    sim_metadata_data = {SIM_KEYS.ARGS: {"domain": "retail"}}

    with pytest.raises(ValueError, match="arguments do not match"):
        SimulationRunState.from_documents(sim_data, sim_metadata_data)
