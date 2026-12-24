"""
Holds the pipeline stage runtime data structures.
"""

from env.variables import EVAL_KEYS, SIM_KEYS
from env.eval_helpers.aggregate_evaluations import (
    convert_run_data_to_json,
    convert_json_to_run_data,
)
from env.helpers.basic_operation import convert_dep_jlist_to_ptuple
from env.misc_helpers.util import json_data_equal
from llm.core import InteractionStateCode, is_interaction_state

import copy
from dataclasses import dataclass, field
from typing import Any


"""Simulation Runtime Data Structures"""

def _normalize_task_dependencies(task: dict) -> dict:
    """Build a runtime task copy with JSON dependency lists restored to tuples."""
    task_normalized = copy.deepcopy(task)
    for dependencies_key in (
        SIM_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
        SIM_KEYS.ACTION_DEPENDENCIES,
    ):
        dependencies = task_normalized.get(dependencies_key)
        if not isinstance(dependencies, dict): continue
        task_normalized[dependencies_key] = {
            action: (
                convert_dep_jlist_to_ptuple(dependency)
                if isinstance(dependency, list)
                else dependency
            )
            for action, dependency in dependencies.items()
        }
    return task_normalized

def get_interaction_state(metadata: dict) -> InteractionStateCode:
    """Return the required, validated state for one attempted interaction."""
    if not isinstance(metadata, dict):
        raise ValueError("interaction metadata must be a dictionary")
    interaction_state = metadata.get(SIM_KEYS.INTERACTION_STATE)
    if interaction_state is None: raise ValueError("interaction_state is required")
    if not is_interaction_state(interaction_state):
        raise ValueError("interaction_state must be 'complete' or 'incomplete'")
    return interaction_state

@dataclass
class SimulationInteractionRecord:
    interaction: dict | None
    metadata: dict

    def __post_init__(self) -> None:
        get_interaction_state(self.metadata)

    @property
    def interaction_state(self) -> InteractionStateCode:
        return get_interaction_state(self.metadata)

@dataclass
class SimulationTaskRecord:
    task: dict
    interactions: dict[int, SimulationInteractionRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task, dict): raise ValueError("task must be a dictionary")
        self.task = _normalize_task_dependencies(self.task)

    def record_interaction(
        self,
        interaction_index: int,
        *,
        interaction: dict | None,
        metadata: dict,
    ) -> None:
        if type(interaction_index) is not int or interaction_index < 0:
            raise ValueError("interaction_index must be a non-negative integer")
        if interaction_index not in self.interactions and interaction_index != len(self.interactions):
            raise ValueError("new interactions must be recorded in contiguous index order")
        self.interactions[interaction_index] = SimulationInteractionRecord(
            interaction=copy.deepcopy(interaction),
            metadata=copy.deepcopy(metadata),
        )

    def ordered_interactions(self) -> list[SimulationInteractionRecord]:
        expected_indices = set(range(len(self.interactions)))
        if set(self.interactions) != expected_indices:
            raise ValueError("interaction records must use contiguous indices starting at zero")
        return [self.interactions[index] for index in range(len(self.interactions))]

@dataclass
class SimulationRunState:
    args: dict = field(default_factory=dict)
    sim_info: dict = field(default_factory=dict)
    sim_metadata_info: dict = field(default_factory=dict)
    conversations: dict[str, SimulationTaskRecord] = field(default_factory=dict)

    @classmethod
    def from_documents(
        cls,
        sim_data: dict | None,
        sim_metadata_data: dict | None,
        *,
        tasks: dict[str, dict] | None = None,
    ) -> "SimulationRunState":
        """Build run state from simulation documents returned by the existing readers."""
        def get_document(document: dict | None, document_name: str) -> dict:
            if document is None:
                return {}
            if not isinstance(document, dict):
                raise ValueError(f"{document_name} must be a dictionary")
            return document
        def get_mapping(document: dict, key: str, document_name: str) -> dict:
            value = document.get(key, {})
            if not isinstance(value, dict):
                raise ValueError(f"{document_name}[{key!r}] must be a dictionary")
            return value
        sim_document = get_document(sim_data, "sim_data")
        sim_metadata_document = get_document(sim_metadata_data, "sim_metadata_data")
        fallback_tasks = {} if tasks is None else tasks
        if not isinstance(fallback_tasks, dict):
            raise ValueError("tasks must be a dictionary")
        sim_has_args = SIM_KEYS.ARGS in sim_document
        sim_metadata_has_args = SIM_KEYS.ARGS in sim_metadata_document
        sim_args = get_mapping(sim_document, SIM_KEYS.ARGS, "sim_data")
        sim_metadata_args = get_mapping(
            sim_metadata_document,
            SIM_KEYS.ARGS,
            "sim_metadata_data",
        )
        if sim_has_args and sim_metadata_has_args and sim_args != sim_metadata_args:
            raise ValueError("simulation and simulation metadata arguments do not match")
        args = sim_args if sim_has_args else sim_metadata_args
        state = cls(
            args=copy.deepcopy(args),
            sim_info=copy.deepcopy(get_mapping(sim_document, SIM_KEYS.INFO, "sim_data")),
            sim_metadata_info=copy.deepcopy(
                get_mapping(sim_metadata_document, SIM_KEYS.INFO, "sim_metadata_data")
            ),
        )
        sim_conversations = get_mapping(
            sim_document,
            SIM_KEYS.CONVERSATIONS,
            "sim_data",
        )
        sim_metadata_conversations = get_mapping(
            sim_metadata_document,
            SIM_KEYS.CONVERSATIONS,
            "sim_metadata_data",
        )
        task_ids = list(sim_conversations)
        task_ids.extend(
            task_id for task_id in sim_metadata_conversations
            if task_id not in sim_conversations
        )
        missing = object()
        for task_id in task_ids:
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("task IDs must be non-empty strings")
            sim_conversation = sim_conversations.get(task_id, {})
            sim_metadata_conversation = sim_metadata_conversations.get(task_id, {})
            if not isinstance(sim_conversation, dict):
                raise ValueError(f"simulation conversation {task_id!r} must be a dictionary")
            if not isinstance(sim_metadata_conversation, dict):
                raise ValueError(
                    f"simulation metadata conversation {task_id!r} must be a dictionary"
                )
            if SIM_KEYS.TASK in sim_metadata_conversation:
                raise ValueError("simulation metadata conversations must not contain task data")
            task = sim_conversation.get(SIM_KEYS.TASK, missing)
            if task is missing:
                task = fallback_tasks.get(task_id, missing)
            if task is missing:
                raise ValueError(f"task data is missing for {task_id!r}")
            if not isinstance(task, dict):
                raise ValueError(f"task data for {task_id!r} must be a dictionary")
            interactions = sim_conversation.get(SIM_KEYS.INTERACTIONS, [])
            metadata = sim_metadata_conversation.get(SIM_KEYS.INTERACTIONS, [])
            if not isinstance(interactions, list):
                raise ValueError(f"simulation interactions for {task_id!r} must be a list")
            if not isinstance(metadata, list):
                raise ValueError(f"simulation metadata interactions for {task_id!r} must be a list")
            if len(metadata) < len(interactions):
                raise ValueError(
                    f"simulation metadata must cover every interaction for {task_id!r}"
                )
            task_record = SimulationTaskRecord(task=task)
            state.conversations[task_id] = task_record
            for interaction_index in range(len(metadata)):
                has_interaction = interaction_index < len(interactions)
                interaction = interactions[interaction_index] if has_interaction else None
                interaction_metadata = metadata[interaction_index]
                if has_interaction and not isinstance(interaction, dict):
                    raise ValueError(
                        f"simulation interaction {task_id!r}[{interaction_index}] must be a dictionary"
                    )
                if not isinstance(interaction_metadata, dict):
                    raise ValueError(
                        f"simulation metadata interaction {task_id!r}[{interaction_index}] must be a dictionary"
                    )
                task_record.record_interaction(
                    interaction_index,
                    interaction=interaction,
                    metadata=interaction_metadata,
                )
        return state

    def replace_task(self, task_id: str, task: dict) -> bool:
        """Replace changed task data and discard all of its interaction records."""
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task, dict): raise ValueError("task must be a dictionary")
        task_record = self.conversations.get(task_id)
        if task_record is None: raise ValueError(f"task {task_id!r} is not recorded")
        if json_data_equal(task_record.task, task): return False
        self.conversations[task_id] = SimulationTaskRecord(task=task)
        return True

    def record_interaction(
        self,
        task_id: str,
        interaction_index: int,
        *,
        task: dict,
        interaction_history: list[dict] | None,
        final_database: dict | None,
        interaction_state: InteractionStateCode,
    ) -> None:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task, dict): raise ValueError("task must be a dictionary")
        task_record = self.conversations.get(task_id)
        if task_record is None:
            task_record = SimulationTaskRecord(task=task)
        elif not json_data_equal(task_record.task, task):
            raise ValueError(f"task {task_id!r} does not match its existing task data")
        interaction = {
            SIM_KEYS.HISTORY: interaction_history,
            SIM_KEYS.FINAL_DATABASE: final_database
        }
        metadata = {SIM_KEYS.INTERACTION_STATE: interaction_state}
        task_record.record_interaction(
            interaction_index,
            interaction=interaction,
            metadata=metadata,
        )
        self.conversations[task_id] = task_record

    def build_sim_data(self) -> dict:
        """Build canonical data from every available interaction payload."""
        conversations = {}
        for task_id, task_record in self.conversations.items():
            interactions = []
            missing_interaction_payload = False
            for record in task_record.ordered_interactions():
                if record.interaction is None:
                    missing_interaction_payload = True
                elif missing_interaction_payload:
                    raise ValueError(
                        "canonical interaction data cannot follow a missing interaction payload"
                    )
                else:
                    interactions.append(copy.deepcopy(record.interaction))
            conversations[task_id] = {
                SIM_KEYS.TASK: copy.deepcopy(task_record.task),
                SIM_KEYS.INTERACTIONS: interactions,
            }
        info = copy.deepcopy(self.sim_info)
        info[SIM_KEYS.RUN_TYPE] = SIM_KEYS.RUN_TYPE_SIM
        return {
            SIM_KEYS.ARGS: copy.deepcopy(self.args),
            SIM_KEYS.INFO: info,
            SIM_KEYS.CONVERSATIONS: conversations,
        }

    def build_sim_metadata_data(self) -> dict:
        conversations = {
            task_id: {
                SIM_KEYS.INTERACTIONS: [
                    copy.deepcopy(record.metadata)
                    for record in task_record.ordered_interactions()
                ]
            }
            for task_id, task_record in self.conversations.items()
        }
        info = copy.deepcopy(self.sim_metadata_info)
        info[SIM_KEYS.RUN_TYPE] = SIM_KEYS.RUN_TYPE_SIM_METADATA
        return {
            SIM_KEYS.ARGS: copy.deepcopy(self.args),
            SIM_KEYS.INFO: info,
            SIM_KEYS.CONVERSATIONS: conversations,
        }


"""Evaluation Data Filtering"""

FILTERED_KEYS = {
    EVAL_KEYS.INTERACTION_TOOL_CALL_COMPARISONS,
    EVAL_KEYS.INTERACTION_PROP_TOOL_CALL_COMPARISONS,
    EVAL_KEYS.INTERACTION_AGGR_TOOL_CALL_COMPARISONS,
    EVAL_KEYS.INTERACTION_TOOL_CALL_FINAL_DATABASE_MATCH,
    EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS,
    EVAL_KEYS.INTERACTION_PROP_USER_GOAL_COMPARISONS,
    EVAL_KEYS.INTERACTION_AGGR_USER_GOAL_COMPARISONS,
    EVAL_KEYS.INTERACTION_USER_GOAL_COMPARISONS_ORDER_KEPT,
    EVAL_KEYS.INTERACTION_RUNTIME_DATA,
}

def filter_data(
    data: dict[str, Any],
    keys: set[str] = set(),
    *,
    exact_match: bool = True,
) -> dict[str, Any]:
    """Remove matching keys recursively from a defensive copy of data."""
    if exact_match:
        keys_seen_data = keys & set(data)
        keys_seen = keys_seen_data
    else:
        keys_seen_data = set()
        keys_seen = set()
        for data_key in data:
            for key in keys:
                if key in data_key:
                    keys_seen_data.add(data_key)
                    keys_seen.add(key)
                    break
    if not keys_seen_data: return data
    keys_remaining = copy.deepcopy(keys) - keys_seen
    data = copy.deepcopy(data)
    for key in keys_seen_data: data.pop(key)
    if not keys_remaining: return data
    for key in data:
        if isinstance(data[key], dict):
            data[key] = filter_data(
                data[key],
                keys_remaining,
                exact_match=exact_match,
            )
    return data

def filter_eval_data(eval_data: dict[str, Any]) -> dict[str, Any]:
    """Build the filtered evaluation projection from full evaluation data."""
    eval_data = copy.deepcopy(eval_data)
    conversations_eval = eval_data[EVAL_KEYS.CONVERSATIONS]
    for conversation_eval in conversations_eval.values():
        for interaction in conversation_eval[EVAL_KEYS.INTERACTIONS]:
            interaction_evaluation = interaction[EVAL_KEYS.INTERACTION_EVALUATION]
            interaction[EVAL_KEYS.INTERACTION_EVALUATION] = filter_data(
                interaction_evaluation,
                FILTERED_KEYS,
            )
    run_evaluation = eval_data.get(EVAL_KEYS.RUN_EVALUATION)
    if isinstance(run_evaluation, dict):
        run_interaction_evaluation = run_evaluation.get(
            EVAL_KEYS.RUN_INTERACTION_EVALUATION
        )
        if isinstance(run_interaction_evaluation, dict):
            run_interaction_metrics = run_interaction_evaluation.get(
                EVAL_KEYS.RUN_INTERACTION_METRICS
            )
            if isinstance(run_interaction_metrics, dict):
                run_interaction_evaluation[EVAL_KEYS.RUN_INTERACTION_METRICS] = filter_data(
                    run_interaction_metrics,
                    FILTERED_KEYS,
                    exact_match=False,
                )
    return eval_data


"""Evaluation Runtime Data Structures"""

@dataclass
class EvaluationInteractionRecord:
    interaction: dict
    interaction_evaluation: dict | None

    def __post_init__(self) -> None:
        if not isinstance(self.interaction, dict):
            raise ValueError("interaction must be a dictionary")
        if (
            self.interaction_evaluation is not None
            and not isinstance(self.interaction_evaluation, dict)
        ):
            raise ValueError("interaction_evaluation must be a dictionary or None")

@dataclass
class EvaluationTaskRecord:
    task: dict
    interactions: dict[int, EvaluationInteractionRecord] = field(default_factory=dict)
    task_evaluation: dict | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task, dict): raise ValueError("task must be a dictionary")
        self.task = _normalize_task_dependencies(self.task)
        if not isinstance(self.interactions, dict):
            raise ValueError("interactions must be a dictionary")
        if self.task_evaluation is not None and not isinstance(self.task_evaluation, dict):
            raise ValueError("task_evaluation must be a dictionary or None")

    def record_interaction(
        self,
        interaction_index: int,
        *,
        interaction: dict,
        interaction_evaluation: dict,
    ) -> None:
        if type(interaction_index) is not int or interaction_index < 0:
            raise ValueError("interaction_index must be a non-negative integer")
        if interaction_index not in self.interactions and interaction_index != len(self.interactions):
            raise ValueError("new interactions must be recorded in contiguous index order")
        self.interactions[interaction_index] = EvaluationInteractionRecord(
            interaction=copy.deepcopy(interaction),
            interaction_evaluation=copy.deepcopy(interaction_evaluation),
        )
        self.task_evaluation = None

    def replace_interaction(self, interaction_index: int, interaction: dict) -> bool:
        """Replace changed interaction input and discard its stale evaluation."""
        if type(interaction_index) is not int or interaction_index < 0:
            raise ValueError("interaction_index must be a non-negative integer")
        if not isinstance(interaction, dict):
            raise ValueError("interaction must be a dictionary")
        interaction_record = self.interactions.get(interaction_index)
        if interaction_record is None:
            raise ValueError(f"interaction {interaction_index} is not recorded")
        if json_data_equal(interaction_record.interaction, interaction): return False
        self.interactions[interaction_index] = EvaluationInteractionRecord(
            interaction=copy.deepcopy(interaction),
            interaction_evaluation=None,
        )
        self.task_evaluation = None
        return True

    def ordered_interactions(self) -> list[EvaluationInteractionRecord]:
        expected_indices = set(range(len(self.interactions)))
        if set(self.interactions) != expected_indices:
            raise ValueError("interaction records must use contiguous indices starting at zero")
        return [self.interactions[index] for index in range(len(self.interactions))]

@dataclass
class EvaluationRunState:
    args: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    conversations: dict[str, EvaluationTaskRecord] = field(default_factory=dict)
    run_evaluation: dict | None = None

    @classmethod
    def from_documents(
        cls,
        eval_data: dict | None,
    ) -> "EvaluationRunState":
        """Build authoritative evaluation state from the full development document."""
        def get_document(document: dict | None, document_name: str) -> dict:
            if document is None: return {}
            if not isinstance(document, dict):
                raise ValueError(f"{document_name} must be a dictionary")
            return document
        def get_mapping(document: dict, key: str, document_name: str) -> dict:
            value = document.get(key, {})
            if not isinstance(value, dict):
                raise ValueError(f"{document_name}[{key!r}] must be a dictionary")
            return value
        eval_document = copy.deepcopy(get_document(eval_data, "eval_data"))
        missing = object()
        run_evaluation = eval_document.get(EVAL_KEYS.RUN_EVALUATION, missing)
        if run_evaluation is not missing and not isinstance(run_evaluation, dict):
            raise ValueError("run_evaluation must be a dictionary")
        conversations_eval = get_mapping(
            eval_document,
            EVAL_KEYS.CONVERSATIONS,
            "eval_data",
        )
        if (
            run_evaluation is not missing
            and EVAL_KEYS.RUN_CUSTOM_EVALUATION in run_evaluation
        ):
            conversations_eval, run_evaluation = convert_json_to_run_data(
                conversations_eval,
                run_evaluation,
            )
        state = cls(
            args=copy.deepcopy(get_mapping(eval_document, EVAL_KEYS.ARGS, "eval_data")),
            info=copy.deepcopy(get_mapping(eval_document, EVAL_KEYS.INFO, "eval_data")),
            run_evaluation=(
                None if run_evaluation is missing else copy.deepcopy(run_evaluation)
            ),
        )
        for task_id, conversation in conversations_eval.items():
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("task IDs must be non-empty strings")
            if not isinstance(conversation, dict):
                raise ValueError(f"evaluation conversation {task_id!r} must be a dictionary")
            task = conversation.get(EVAL_KEYS.TASK, missing)
            if not isinstance(task, dict):
                raise ValueError(f"task data for {task_id!r} must be a dictionary")
            interactions = conversation.get(EVAL_KEYS.INTERACTIONS, [])
            if not isinstance(interactions, list):
                raise ValueError(f"evaluation interactions for {task_id!r} must be a list")
            task_evaluation = conversation.get(EVAL_KEYS.TASK_EVALUATION, missing)
            if task_evaluation is not missing and not isinstance(task_evaluation, dict):
                raise ValueError(f"task evaluation for {task_id!r} must be a dictionary")
            task_record = EvaluationTaskRecord(task=task)
            for interaction_index, interaction_record in enumerate(interactions):
                if not isinstance(interaction_record, dict):
                    raise ValueError(
                        f"evaluation interaction {task_id!r}[{interaction_index}] must be a dictionary"
                    )
                interaction = interaction_record.get(EVAL_KEYS.INTERACTION, missing)
                interaction_evaluation = interaction_record.get(
                    EVAL_KEYS.INTERACTION_EVALUATION,
                    missing,
                )
                if not isinstance(interaction, dict):
                    raise ValueError(
                        f"source interaction {task_id!r}[{interaction_index}] must be a dictionary"
                    )
                if not isinstance(interaction_evaluation, dict):
                    raise ValueError(
                        f"interaction evaluation {task_id!r}[{interaction_index}] must be a dictionary"
                    )
                task_record.record_interaction(
                    interaction_index,
                    interaction=interaction,
                    interaction_evaluation=interaction_evaluation,
                )
            if task_evaluation is not missing:
                task_record.task_evaluation = copy.deepcopy(task_evaluation)
            state.conversations[task_id] = task_record
        return state

    def replace_task(self, task_id: str, task: dict) -> bool:
        """Replace changed task data and discard its stale evaluations."""
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task, dict): raise ValueError("task must be a dictionary")
        task_record = self.conversations.get(task_id)
        if task_record is None: raise ValueError(f"task {task_id!r} is not recorded")
        if json_data_equal(task_record.task, task): return False
        self.conversations[task_id] = EvaluationTaskRecord(task=task)
        self.run_evaluation = None
        return True

    def replace_interaction(
        self,
        task_id: str,
        interaction_index: int,
        interaction: dict,
    ) -> bool:
        """Replace changed interaction input and discard dependent evaluations."""
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        task_record = self.conversations.get(task_id)
        if task_record is None: raise ValueError(f"task {task_id!r} is not recorded")
        if not task_record.replace_interaction(interaction_index, interaction): return False
        self.run_evaluation = None
        return True

    def record_interaction(
        self,
        task_id: str,
        interaction_index: int,
        *,
        task: dict,
        interaction: dict,
        interaction_evaluation: dict,
    ) -> None:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if type(interaction_index) is not int or interaction_index < 0:
            raise ValueError("interaction_index must be a non-negative integer")
        if not isinstance(task, dict): raise ValueError("task must be a dictionary")
        if not isinstance(interaction, dict):
            raise ValueError("interaction must be a dictionary")
        task_record = self.conversations.get(task_id)
        if task_record is None:
            task_record = EvaluationTaskRecord(task=task)
        elif not json_data_equal(task_record.task, task):
            raise ValueError(f"task {task_id!r} does not match its existing task data")
        interaction_record = task_record.interactions.get(interaction_index)
        if (
            interaction_record is not None
            and not json_data_equal(interaction_record.interaction, interaction)
        ):
            raise ValueError(
                f"interaction {task_id!r}[{interaction_index}] does not match "
                "its existing interaction data"
            )
        task_record.record_interaction(
            interaction_index,
            interaction=(
                interaction
                if interaction_record is None
                else interaction_record.interaction
            ),
            interaction_evaluation=interaction_evaluation,
        )
        self.conversations[task_id] = task_record
        self.run_evaluation = None

    def record_task_evaluation(self, task_id: str, task_evaluation: dict) -> None:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(task_evaluation, dict):
            raise ValueError("task_evaluation must be a dictionary")
        task_record = self.conversations.get(task_id)
        if task_record is None: raise ValueError(f"task {task_id!r} is not recorded")
        task_record.task_evaluation = copy.deepcopy(task_evaluation)
        self.run_evaluation = None

    def record_run_evaluation(self, run_evaluation: dict) -> None:
        if not isinstance(run_evaluation, dict):
            raise ValueError("run_evaluation must be a dictionary")
        self.run_evaluation = copy.deepcopy(run_evaluation)

    def build_interactions_eval(self, task_id: str) -> list[dict]:
        """Build one task's runtime-native evaluated interactions."""
        task_record = self.conversations[task_id]
        interactions_eval = []
        for interaction_index, record in enumerate(task_record.ordered_interactions()):
            if record.interaction_evaluation is None:
                raise ValueError(
                    f"interaction evaluation {task_id!r}[{interaction_index}] is not recorded"
                )
            interactions_eval.append({
                EVAL_KEYS.INTERACTION: copy.deepcopy(record.interaction),
                EVAL_KEYS.INTERACTION_EVALUATION: copy.deepcopy(
                    record.interaction_evaluation
                ),
            })
        return interactions_eval

    def build_conversations_eval(self) -> dict:
        """Build runtime-native evaluated conversations."""
        conversations_eval = {}
        for task_id, task_record in self.conversations.items():
            conversation_eval = {
                EVAL_KEYS.TASK: copy.deepcopy(task_record.task),
                EVAL_KEYS.INTERACTIONS: self.build_interactions_eval(task_id),
            }
            if task_record.task_evaluation is not None:
                conversation_eval[EVAL_KEYS.TASK_EVALUATION] = copy.deepcopy(
                    task_record.task_evaluation
                )
            conversations_eval[task_id] = conversation_eval
        return conversations_eval

    def build_dev_data(self) -> dict:
        """Build the authoritative, JSON-writable development evaluation document."""
        conversations_eval = self.build_conversations_eval()
        run_evaluation = copy.deepcopy(self.run_evaluation)
        if (
            run_evaluation is not None
            and EVAL_KEYS.RUN_CUSTOM_EVALUATION in run_evaluation
        ):
            conversations_eval, run_evaluation = convert_run_data_to_json(
                conversations_eval,
                run_evaluation,
            )
        info = copy.deepcopy(self.info)
        info[SIM_KEYS.RUN_TYPE] = EVAL_KEYS.RUN_TYPE_DEV
        data = {
            EVAL_KEYS.ARGS: copy.deepcopy(self.args),
            EVAL_KEYS.INFO: info,
            EVAL_KEYS.CONVERSATIONS: conversations_eval,
        }
        if run_evaluation is not None:
            data[EVAL_KEYS.RUN_EVALUATION] = run_evaluation
        return data

    def build_eval_data(
        self,
        *,
        eval_data_path: str | None,
    ) -> dict:
        """Build the derived, filtered evaluation document."""
        data = self.build_dev_data()
        eval_info = copy.deepcopy(self.info)
        if eval_data_path is None:
            eval_info.pop("eval_data_path", None)
        else:
            eval_info["eval_data_path"] = eval_data_path
        eval_info[SIM_KEYS.RUN_TYPE] = EVAL_KEYS.RUN_TYPE_EVAL
        data[EVAL_KEYS.INFO] = eval_info
        return filter_eval_data(data)
