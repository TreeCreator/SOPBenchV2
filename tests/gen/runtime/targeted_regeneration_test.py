from __future__ import annotations

import asyncio
import copy
import functools
import json
import logging
import threading
import time
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal
from types import SimpleNamespace
from collections.abc import Mapping

import pytest

from env.gen_helpers.sequence_identity import build_sequence_identity
from env.variables import GEN_KEYS


ACTION = "sample_action"
BACKGROUND = "background_action"
NEGATED_DEPENDENCY = ("single", "not account_ready", {"account_id": "account_id"})
NEGATED_CONSTRAINT_KEY = (
    "single",
    "not account_ready",
    ("account_id", "account_id"),
)

_REFERENCED_GLOBAL_POLICY = {"allow": True}


class _ReferencedClassPolicy:
    state = {"allow": True}


class _VerificationPair(tuple):
    pass


def _referenced_global_verifier(_database, _dependency_parameters):
    return _REFERENCED_GLOBAL_POLICY["allow"]


def _referenced_class_verifier(_database, _dependency_parameters):
    return _ReferencedClassPolicy.state["allow"]


def _authority():
    original = {ACTION: NEGATED_DEPENDENCY, BACKGROUND: None}
    task = {
        GEN_KEYS.SEQ_SEED: 73,
        GEN_KEYS.USER_GOAL_LIST: [ACTION],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [0],
        GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST: [-1],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original,
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(original),
    }
    task_info = {
        GEN_KEYS.SEQUENCE_IDENTITY: build_sequence_identity(
            [ACTION],
            {ACTION: NEGATED_DEPENDENCY},
            [{NEGATED_CONSTRAINT_KEY: 1}],
            [0],
        )
    }
    run_args = {
        "domain": "abcd",
        "dependency_option": "full",
        "num_tasks_in_single_sequence": 1,
        "num_sequences": 10,
        "prop_succ_goals": 0.5,
        "goal_selection_exponent": 1.0,
        "goal_selection_dep_weight": 0.5,
        "repla_goal_selection": False,
        "generation_limit_task": 5,
        "generation_limit_taskseq": 5,
        "failure_mode": 0,
        "min_taskseq_gensuccprop": 0.0,
        "generation_type": "future_aware",
        "seed": 42,
        "generation_model": "model",
        "temperature": 0.7,
        "top_p": 1.0,
        "max_completion_tokens": 1000,
        "manual_task_input": False,
        "manual_task_dir": "",
        "manual_task_file": "",
        "enforce_semantic_constraint_groups": True,
        "planner_model": "planner",
        "critic_model": "critic",
        "planner_max_retries": 3,
    }
    context = SimpleNamespace(
        original_dependencies=original,
        constraint_links={},
        constraint_dependencies={},
        innate_dependencies={},
        action_parameters={ACTION: {"account_id"}, BACKGROUND: set()},
    )
    prompting_static_info = (
        "Assistant",
        "Instructions",
        {ACTION: "Do the action."},
        {ACTION: "Action result."},
        {"account_ready": "Account {account_id} is ready."},
        {"account_ready": "Account {account_id} is not ready."},
        {},
        [],
        {},
    )
    prompting_constructed_info = (
        context.action_parameters,
        {ACTION: {"account_id": "string"}},
        {},
        {},
        {"account_id": "example"},
        set(),
    )
    sequence_filter = SimpleNamespace(
        filter_task_sequence=lambda *_args: (
            True,
            ["Preserve ordinary sequence guidance."],
            None,
            [],
        )
    )
    return (
        task,
        task_info,
        run_args,
        context,
        prompting_static_info,
        prompting_constructed_info,
        sequence_filter,
    )


def _reconstruct(**overrides):
    from env.gen_helpers.targeted_regeneration import reconstruct_frozen_blueprint

    (
        task,
        task_info,
        run_args,
        context,
        prompting_static_info,
        prompting_constructed_info,
        sequence_filter,
    ) = _authority()
    task = overrides.pop("task", task)
    task_info = overrides.pop("task_info", task_info)
    kwargs: dict[str, Any] = dict(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_args=run_args,
        validation_context=context,
        sequence_filter=sequence_filter,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
    )
    kwargs.update(overrides)
    return reconstruct_frozen_blueprint(**kwargs)


def _target(*, run_args=None, sequence_id="2", display_run_label="run"):
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintTarget

    if run_args is None:
        _task, _task_info, run_args, *_rest = _authority()
    return FrozenBlueprintTarget(
        source_run_identity=build_generation_run_identity_key(run_args),
        sequence_id=sequence_id,
        display_run_label=display_run_label,
    )


def _preflight_authority(**overrides):
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintAuthority

    (
        task,
        task_info,
        run_args,
        context,
        prompting_static_info,
        prompting_constructed_info,
        sequence_filter,
    ) = _authority()
    task = overrides.pop("task", task)
    task_info = overrides.pop("task_info", task_info)
    kwargs: dict[str, Any] = dict(
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_args=run_args,
        validation_context=context,
        sequence_filter=sequence_filter,
        prompting_static_info=prompting_static_info,
        prompting_constructed_info=prompting_constructed_info,
    )
    kwargs.update(overrides)
    return FrozenBlueprintAuthority(**kwargs)


def test_reconstruct_frozen_blueprint_preserves_authoritative_structure_and_planner_inputs():
    result = _reconstruct()

    assert result.status == "READY"
    blueprint = result.blueprint
    assert blueprint is not None
    assert blueprint.sequence_id == "2"
    assert blueprint.sequence_seed == 73
    assert blueprint.actions == (ACTION,)
    assert blueprint.action_parameters[ACTION] == ("account_id",)
    assert blueprint.original_dependencies[ACTION] == NEGATED_DEPENDENCY
    assert blueprint.expanded_dependencies[ACTION] == NEGATED_DEPENDENCY
    assert blueprint.expected_successes == (False,)
    assert blueprint.constraint_action_labels == (-1,)
    # Canonical identity strips ``not`` while retaining the base truth assignment.
    assert blueprint.constraint_assignments == ((
        (("single", "account_ready", ("account_id", "account_id")), 1),
    ),)
    assert blueprint.generation_type == "future_aware"
    assert blueprint.run_args["seed"] == 42
    assert result.planner_requirements is not None
    assert result.planner_requirements.prompt_requirements == [
        "Preserve ordinary sequence guidance."
    ]
    assert result.planner_evidence is not None
    assert result.planner_evidence.domain == "abcd"
    assert result.planner_evidence.step_contexts[0].action == ACTION

    assert type(blueprint.run_args).__name__ == "mappingproxy"
    assert type(blueprint.original_dependencies).__name__ == "mappingproxy"


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda task, info, args: info.clear(),
        lambda task, info, args: task.__setitem__(GEN_KEYS.SEQ_SEED, True),
        lambda task, info, args: args.__setitem__("generation_type", "legacy"),
        lambda task, info, args: info[GEN_KEYS.SEQUENCE_IDENTITY].__setitem__(
            "key", "corrupt"
        ),
    ],
)
def test_reconstruct_frozen_blueprint_fails_closed_on_missing_or_corrupt_authority(corrupt):
    task, task_info, run_args, *_rest = _authority()
    corrupt(task, task_info, run_args)

    result = _reconstruct(task=task, task_info=task_info, run_args=run_args)

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.reason


def test_reconstruct_frozen_blueprint_fails_closed_when_sequence_filter_disagrees():
    rejecting_filter = SimpleNamespace(
        filter_task_sequence=lambda *_args: (
            False,
            [],
            None,
            ["structural disagreement"],
        )
    )

    result = _reconstruct(sequence_filter=rejecting_filter)

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "structural" in result.reason


def test_missing_sequence_in_incomplete_run_remains_ordinary_continuation():
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    result = reconstruct_target_sequence(
        sequence_id="9",
        tasks={},
        tasks_info={},
        run_complete=False,
        reconstruct=lambda _sequence_id, _task, _task_info: pytest.fail(
            "must not reconstruct"
        ),
    )

    assert result.status == "ORDINARY_CONTINUATION"


def test_target_reconstruction_rejects_callback_sequence_id_mismatch():
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    directly_mismatched = _reconstruct(sequence_id="3")
    assert directly_mismatched.status == "REGENERATION_UNAVAILABLE"
    assert "sequence ID" in directly_mismatched.reason

    task, task_info, *_rest = _authority()
    mismatched = _reconstruct()
    assert mismatched.blueprint is not None
    object.__setattr__(mismatched.blueprint, "sequence_id", "3")

    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda selected_id, selected_task, selected_info: mismatched,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "sequence ID" in result.reason


@pytest.mark.parametrize("malformation", ["empty", "length-mismatch"])
def test_target_reconstruction_rejects_malformed_frozen_blueprint(malformation):
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, *_rest = _authority()
    malformed = _reconstruct()
    assert malformed.blueprint is not None
    if malformation == "empty":
        object.__setattr__(malformed.blueprint, "actions", ())
        object.__setattr__(malformed.blueprint, "expected_successes", ())
        object.__setattr__(malformed.blueprint, "constraint_action_labels", ())
        object.__setattr__(malformed.blueprint, "constraint_assignments", ())
    else:
        object.__setattr__(malformed.blueprint, "expected_successes", ())

    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda *_args: malformed,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.reason


def test_target_reconstruction_rejects_callback_ready_from_another_source_run():
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, run_args, *_rest = _authority()
    substituted_run_args = dict(run_args)
    substituted_run_args["seed"] += 1
    substituted = _reconstruct(run_args=substituted_run_args)
    assert substituted.status == "READY"
    assert substituted.blueprint is not None
    assert (
        build_generation_run_identity_key(substituted.blueprint.run_args)
        != build_generation_run_identity_key(run_args)
    )

    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda *_args: substituted,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.planner_requirements is None
    assert result.planner_evidence is None
    assert "raw authority" in result.reason


def test_target_reconstruction_rejects_callback_ready_with_changed_dependencies():
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, *_rest = _authority()
    substituted = _reconstruct()
    assert substituted.blueprint is not None
    changed_blueprint = replace(
        substituted.blueprint,
        original_dependencies={ACTION: None, BACKGROUND: None},
        expanded_dependencies={ACTION: None, BACKGROUND: None},
    )
    object.__setattr__(substituted, "blueprint", changed_blueprint)
    assert task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][ACTION] == NEGATED_DEPENDENCY
    assert changed_blueprint.original_dependencies[ACTION] is None

    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda *_args: substituted,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.planner_requirements is None
    assert result.planner_evidence is None
    assert "raw authority" in result.reason


def test_target_reconstruction_rejects_callback_ready_with_substituted_planner():
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, *_rest = _authority()
    substituted = _reconstruct()
    object.__setattr__(
        substituted,
        "_planner_requirements_snapshot",
        {"prompt_requirements": ["Structurally valid but substituted."]},
    )
    assert substituted.planner_requirements is not None
    assert substituted.planner_requirements.prompt_requirements == [
        "Structurally valid but substituted."
    ]

    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda *_args: substituted,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.planner_requirements is None
    assert result.planner_evidence is None
    assert "raw authority" in result.reason


def test_frozen_blueprint_copies_nested_caller_mappings_before_admission():
    task, task_info, *_rest = _authority()
    caller_dependencies = _plain(task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL])
    task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL] = caller_dependencies
    task[GEN_KEYS.ACTION_DEPENDENCIES] = copy.deepcopy(caller_dependencies)

    admitted = _reconstruct(task=task, task_info=task_info)
    assert admitted.status == "READY"
    assert admitted.blueprint is not None

    caller_dependencies[ACTION][1] = "changed"

    admitted_dependency = admitted.blueprint.original_dependencies[ACTION]
    assert isinstance(admitted_dependency, tuple)
    assert len(admitted_dependency) == 3
    assert admitted_dependency[1] == "not account_ready"


def test_ready_preflight_hands_out_fresh_validated_planner_copies():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    target = _target()
    preflight = preflight_frozen_blueprints({target: _preflight_authority})
    assert preflight.status == "READY"

    requirements, evidence = preflight.planner_inputs(target)
    requirements.prompt_requirements.append("mutated")
    parameter_placeholders = evidence.step_contexts[0].parameter_placeholders
    assert parameter_placeholders is not None
    parameter_placeholders.append("mutated")
    evidence.constraint_progression[0].parameters["mutated"] = "value"
    evidence.deterministic_filter_guidance.append("mutated")

    fresh_requirements, fresh_evidence = preflight.planner_inputs(target)
    assert fresh_requirements.prompt_requirements == [
        "Preserve ordinary sequence guidance."
    ]
    assert "mutated" not in (fresh_evidence.step_contexts[0].parameter_placeholders or [])
    assert "mutated" not in fresh_evidence.constraint_progression[0].parameters
    assert "mutated" not in fresh_evidence.deterministic_filter_guidance


def test_batch_preflight_normalizes_reconstruction_exception():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    def source_failure():
        raise RuntimeError("source validation exploded")

    ready_target = _target()
    failing_target = _target(sequence_id="3")
    preflight = preflight_frozen_blueprints({
        ready_target: _preflight_authority,
        failing_target: source_failure,
    })
    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    assert preflight.results[failing_target].reason == (
        "RuntimeError: source validation exploded"
    )


@pytest.mark.parametrize(
    "process_control",
    [KeyboardInterrupt(), SystemExit(), asyncio.CancelledError()],
)
def test_batch_preflight_propagates_process_control(process_control):
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    with pytest.raises(type(process_control)):
        preflight_frozen_blueprints({
            _target(): lambda: (_ for _ in ()).throw(process_control)
        })


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda ready: None,
        lambda ready: SimpleNamespace(tasks={}, tasks_info={}),
        lambda ready: ready,
        lambda ready: _corrupt_reconstruction(ready, "blueprint", None),
    ],
    ids=[
        "none-return",
        "wrong-runtime-type",
        "assembled-ready",
        "corrupt-ready",
    ],
)
def test_batch_preflight_fails_closed_for_non_authority_callback_results(corrupt):
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    target = _target()
    preflight = preflight_frozen_blueprints({target: lambda: corrupt(_reconstruct())})

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    assert preflight.results[target].status == "REGENERATION_UNAVAILABLE"
    assert preflight.results[target].blueprint is None
    assert preflight.results[target].reason
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)


def test_batch_preflight_rejects_structurally_valid_substituted_planner_inputs():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    substituted = _reconstruct()
    object.__setattr__(
        substituted,
        "_planner_requirements_snapshot",
        {"prompt_requirements": ["Structurally valid but unrelated guidance."]},
    )
    target = _target()

    preflight = preflight_frozen_blueprints({target: lambda: substituted})

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    assert preflight.results[target].blueprint is None
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)


def test_direct_preflight_assembly_cannot_release_substituted_planner_inputs():
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintPreflight

    substituted = _reconstruct()
    assert substituted.blueprint is not None
    object.__setattr__(
        substituted,
        "_planner_requirements_snapshot",
        {"prompt_requirements": ["Structurally valid but substituted."]},
    )
    target = _target()
    preflight_constructor: Any = FrozenBlueprintPreflight

    with pytest.raises((TypeError, ValueError)):
        forged = preflight_constructor(
            status="READY",
            results={target: substituted},
            blueprints={target: substituted.blueprint},
        )
        forged.planner_inputs(target)

    forged = object.__new__(FrozenBlueprintPreflight)
    object.__setattr__(forged, "status", "READY")
    object.__setattr__(forged, "results", {target: substituted})
    object.__setattr__(
        forged, "blueprints", {target: substituted.blueprint}
    )
    with pytest.raises(ValueError, match="trusted authority aggregate"):
        forged.planner_inputs(target)


def _corrupt_reconstruction(reconstruction, field, value):
    object.__setattr__(reconstruction, field, value)
    return reconstruction


def test_ready_reconstruction_constructor_rejects_missing_or_invalid_fields():
    from env.gen_helpers.targeted_regeneration import FrozenBlueprintReconstruction

    reconstruction_constructor: Any = FrozenBlueprintReconstruction
    with pytest.raises((TypeError, ValueError)):
        reconstruction_constructor(status="READY")

    ready = _reconstruct()
    assert ready.blueprint is not None
    with pytest.raises((TypeError, ValueError)):
        reconstruction_constructor(
            status="READY",
            blueprint=ready.blueprint,
            _planner_requirements_snapshot={"prompt_requirements": [None]},
            _planner_evidence_snapshot={},
        )


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda ready: None,
        lambda ready: _corrupt_reconstruction(ready, "blueprint", None),
        lambda ready: _corrupt_reconstruction(
            ready, "_planner_requirements_snapshot", {"prompt_requirements": [None]}
        ),
        lambda ready: _corrupt_reconstruction(
            ready, "_planner_evidence_snapshot", {}
        ),
    ],
    ids=["none-return", "missing-blueprint", "invalid-requirements", "invalid-evidence"],
)
def test_target_reconstruction_cannot_return_an_invalid_ready_state(corrupt):
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, *_rest = _authority()
    result = reconstruct_target_sequence(
        sequence_id="2",
        tasks={"2": task},
        tasks_info={"2": task_info},
        run_complete=True,
        reconstruct=lambda *_args: corrupt(_reconstruct()),
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.blueprint is None
    assert result.reason


@pytest.mark.parametrize(
    "process_control",
    [KeyboardInterrupt(), SystemExit(), asyncio.CancelledError()],
)
def test_target_reconstruction_propagates_process_control(process_control):
    from env.gen_helpers.targeted_regeneration import reconstruct_target_sequence

    task, task_info, *_rest = _authority()
    with pytest.raises(type(process_control)):
        reconstruct_target_sequence(
            sequence_id="2",
            tasks={"2": task},
            tasks_info={"2": task_info},
            run_complete=True,
            reconstruct=lambda *_args: (_ for _ in ()).throw(process_control),
        )


def test_batch_preflight_releases_no_sibling_authority_when_any_target_is_unavailable():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    successful_target = _target(display_run_label="l1-n10")
    failing_target = _target(sequence_id="8", display_run_label="l3-n10")
    preflight = preflight_frozen_blueprints(
        {
            successful_target: _preflight_authority,
            failing_target: lambda: (
                _preflight_authority(task_info={})
            ),
        }
    )

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    successful_diagnostic = preflight.results[successful_target]
    assert successful_diagnostic.status == "REGENERATION_UNAVAILABLE"
    assert successful_diagnostic.blueprint is None
    assert successful_diagnostic.planner_requirements is None
    assert successful_diagnostic.planner_evidence is None
    assert "succeeded" in successful_diagnostic.reason
    with pytest.raises(ValueError, match="no validated planner inputs"):
        successful_diagnostic.planner_inputs()
    with pytest.raises(ValueError, match="did not release planner inputs"):
        preflight.planner_inputs(successful_target)
    assert preflight.results[failing_target].reason


def test_batch_preflight_rejects_blueprint_identity_mismatched_to_target_key():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    target = _target(sequence_id="3", display_run_label="l1-n10")
    preflight = preflight_frozen_blueprints({target: _preflight_authority})

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)
    mismatch = preflight.results[target]
    assert mismatch.status == "REGENERATION_UNAVAILABLE"
    assert mismatch.blueprint is None
    assert "sequence ID" in mismatch.reason


def test_batch_preflight_rejects_same_sequence_under_wrong_source_run_identity():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    _task, _task_info, wrong_run_args, *_rest = _authority()
    wrong_run_args["seed"] += 1
    target = _target(
        run_args=wrong_run_args,
        sequence_id="2",
        display_run_label="same-human-label",
    )

    preflight = preflight_frozen_blueprints({target: _preflight_authority})

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    mismatch = preflight.results[target]
    assert mismatch.status == "REGENERATION_UNAVAILABLE"
    assert mismatch.blueprint is None
    assert "source run identity" in mismatch.reason
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)


def test_batch_preflight_rejects_action_count_that_disagrees_with_run_identity():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    _task, _task_info, run_args, *_rest = _authority()
    run_args["num_tasks_in_single_sequence"] = 2
    target = _target(run_args=run_args)

    preflight = preflight_frozen_blueprints({
        target: lambda: _preflight_authority(run_args=run_args)
    })

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    mismatch = preflight.results[target]
    assert mismatch.status == "REGENERATION_UNAVAILABLE"
    assert mismatch.blueprint is None
    assert "action count" in mismatch.reason
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)


def test_batch_preflight_rejects_out_of_range_canonical_hex_sequence_id():
    from env.gen_helpers.generation_diagnostics import int_to_hex_counter
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    task, task_info, run_args, *_rest = _authority()
    canonical_ids = {
        int_to_hex_counter(index, run_args["num_sequences"])
        for index in range(run_args["num_sequences"])
    }
    assert "A" not in canonical_ids
    target = _target(run_args=run_args, sequence_id="A")

    preflight = preflight_frozen_blueprints({
        target: lambda: _preflight_authority(
            tasks={"A": task},
            tasks_info={"A": task_info},
            run_args=run_args,
        )
    })

    assert preflight.status == "REGENERATION_UNAVAILABLE"
    assert preflight.blueprints is None
    mismatch = preflight.results[target]
    assert mismatch.status == "REGENERATION_UNAVAILABLE"
    assert mismatch.blueprint is None
    assert "canonical sequence ID" in mismatch.reason
    with pytest.raises(ValueError, match="did not release"):
        preflight.planner_inputs(target)


def test_target_identity_treats_human_run_label_as_display_only():
    first = _target(display_run_label="first-label")
    second = _target(display_run_label="second-label")

    assert first == second
    assert hash(first) == hash(second)


def test_action_parameter_mapping_preserves_authoritative_dependency_order():
    from env.gen_helpers.targeted_regeneration import _freeze_action_parameters

    authoritative_dependencies = {
        "z_authoritative_first": None,
        "a_authoritative_second": None,
    }
    action_parameters = {
        "a_authoritative_second": {"second", "first"},
        "z_authoritative_first": {"only"},
    }

    frozen = _freeze_action_parameters(
        authoritative_dependencies, action_parameters
    )

    assert tuple(frozen) == (
        "z_authoritative_first",
        "a_authoritative_second",
    )
    assert frozen["a_authoritative_second"] == ("first", "second")


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(item) for item in value)
    return value


def test_fixed_negation_dependency_and_planner_oracle_is_independent_of_builders():
    result = _reconstruct()
    assert result.blueprint is not None
    requirements, evidence = result.planner_inputs()

    assert _plain(result.blueprint.original_dependencies) == {
        "sample_action": [
            "single",
            "not account_ready",
            {"account_id": "account_id"},
        ],
        "background_action": None,
    }
    assert result.blueprint.constraint_assignments == ((
        (("single", "account_ready", ("account_id", "account_id")), 1),
    ),)
    assert _plain(result.blueprint.sequence_identity) == {
        "key": '[["sample_action",["single","account_ready",["account_id","account_id"]],0,[["[\\"single\\",\\"account_ready\\",[\\"account_id\\",\\"account_id\\"]]",1]]]]',
        "step_keys": [[
            "sample_action",
            ["single", "account_ready", ["account_id", "account_id"]],
            0,
            [['["single","account_ready",["account_id","account_id"]]', 1]],
        ]],
        "constraint_results": [
            {'["single","account_ready",["account_id","account_id"]]': 1}
        ],
    }
    assert requirements.model_dump() == {
        "prompt_requirements": ["Preserve ordinary sequence guidance."]
    }
    evidence_snapshot = evidence.model_dump()
    assert evidence_snapshot["dependency_parameter_keys"] == ["account_id"]
    assert evidence_snapshot["step_contexts"] == [{
        "step_index": 0,
        "action": "sample_action",
        "expected_outcome": "failure",
        "action_description": "Do the action.",
        "action_return_description": "Action result.",
        "constraint_descriptions": [
            '1. Account account_id is ready. Consider the parameter(s) "account_id".'
        ],
        "failed_constraint_descriptions": [
            'Account account_id is ready. Consider the parameter(s) "account_id".'
        ],
        "parameter_placeholders": ["account_id"],
    }]
    assert evidence_snapshot["constraint_progression"] == [{
        "constraint_name": "account_ready",
        "description": "Account account_id is ready.",
        "parameters": {"account_id": "account_id"},
        "values": ["T"],
    }]
    assert evidence_snapshot["deterministic_filter_guidance"] == [
        "Preserve ordinary sequence guidance."
    ]


def test_preflight_reconstructs_exact_eight_abcd_future_aware_blueprints():
    from env.gen_helpers.generation_dry_run import _build_validation_context
    from env.gen_helpers.sequence_filter.abcd import ABCDTaskSequenceFilter
    from env.gen_helpers.targeted_regeneration import (
        FrozenBlueprintAuthority,
        FrozenBlueprintTarget,
        preflight_frozen_blueprints,
    )
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.planner.guidance.common import GENERIC_PLANNER_CONFIG
    from env.gen_helpers.planner.service import DOMAIN_PLANNER_ADAPTERS
    from env.gen_helpers.planning.evidence import build_planner_evidence_packet
    from env.gen_helpers.sequence_identity import (
        decode_constraint_result_vectors,
        reconstruct_paired_sequence_identity,
    )
    from env.helpers import get_action_parameters
    from env.variables import (
        domain_assistant_keys,
        domain_keys,
        gather_assistant_description_info,
        gather_generation_description_info,
    )
    from env.gen_helpers.task_generation import gather_action_parameter_types

    targets = {
        "l1-n10": ("2",),
        "l3-n10": ("8",),
        "l5-n10": ("3", "4"),
        "l10-n10": ("3", "4", "7", "8"),
    }
    reconstructions = {}
    expected = {}
    for run_label, sequence_ids in targets.items():
        sequence_length = int(run_label.removeprefix("l").split("-", 1)[0])
        task_path = Path(
            "data/gen",
            run_label,
            f"abcd_{sequence_length}_10_200001001100_tasks.json",
        )
        info_path = Path(
            "data/gen",
            run_label,
            f"abcd_{sequence_length}_10_200001001100_tasks_info.json",
        )
        index = json.loads(
            Path("data/gen", run_label, "generation_run_index.json").read_text()
        )
        index_entries = [
            entry
            for entry in index["entries"]
            if entry["tasks_filename"] == task_path.name
            and entry["tasks_info_filename"] == info_path.name
        ]
        assert len(index_entries) == 1
        index_entry = index_entries[0]
        run_args = index_entry["identity"]
        assert (
            build_generation_run_identity_key(run_args).digest
            == index_entry["identity_digest"]
        )
        tasks = json.loads(task_path.read_text())[GEN_KEYS.TASKS]
        tasks_info = json.loads(info_path.read_text())[GEN_KEYS.TASKS_INFO]
        args = Namespace(**run_args)
        context = _build_validation_context(args)
        assistant_info = gather_assistant_description_info("abcd")
        generation_info = gather_generation_description_info("abcd")
        prompting_static_info = (*assistant_info[:2], *generation_info)
        strict_system = domain_keys["abcd_strict"]()
        action_parameters = get_action_parameters(
            domain_keys["abcd"](), domain_assistant_keys["abcd"]
        )
        prompting_constructed_info = (
            action_parameters,
            gather_action_parameter_types("abcd"),
            strict_system.evaluation_get_database(),
            strict_system.evaluation_get_database_descriptions(),
            strict_system.evaluation_get_dependency_parameters(),
            {
                name
                for name in dir(strict_system.evaluation_get_state_tracker())
                if callable(
                    getattr(strict_system.evaluation_get_state_tracker(), name)
                )
                and not name.startswith("_")
            },
        )
        for sequence_id in sequence_ids:
            task = tasks[sequence_id]
            task_info = tasks_info[sequence_id]
            canonical_run_identity = build_generation_run_identity_key(run_args)
            canonical_run_args = canonical_run_identity.payload
            identity, enriched_dependencies = reconstruct_paired_sequence_identity(
                task,
                task_info,
                expected_action_keys=set(context.original_dependencies),
                constraint_links=context.constraint_links,
                constraint_dependencies=context.constraint_dependencies,
                action_innate_dependencies=context.innate_dependencies,
                action_parameters=context.action_parameters,
                prune_dep=True,
            )
            action_task_perms = decode_constraint_result_vectors(
                identity["constraint_results"]
            )
            actions = task[GEN_KEYS.USER_GOAL_LIST]
            action_results = task[GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST]
            constraint_action_results = task[
                GEN_KEYS.USER_GOAL_IS_CONSTR_RES_LIST
            ]
            valid, list_sequence_prompt, _verifier, failures = (
                ABCDTaskSequenceFilter().filter_task_sequence(
                    actions,
                    action_task_perms,
                    action_results,
                    constraint_action_results,
                )
            )
            assert valid, failures
            planner_evidence = build_planner_evidence_packet(
                domain_str="abcd",
                actions=actions,
                action_task_perms=action_task_perms,
                action_task_results=action_results,
                constr_action_results=constraint_action_results,
                list_sequence_prompt=list_sequence_prompt,
                action_dependency_trees=enriched_dependencies,
                prompting_static_info=prompting_static_info,
                prompting_constructed_info=prompting_constructed_info,
            )
            planner_requirements = DOMAIN_PLANNER_ADAPTERS.get(
                "abcd", GENERIC_PLANNER_CONFIG
            ).build_requirements(
                actions,
                action_task_perms,
                action_results,
                constraint_action_results,
                list_sequence_prompt,
            )
            assignments = tuple(
                tuple(sorted(vector.items(), key=lambda item: repr(item[0])))
                for vector in action_task_perms
            )
            target = FrozenBlueprintTarget(
                source_run_identity=canonical_run_identity,
                sequence_id=sequence_id,
                display_run_label=run_label,
            )
            expected[target] = {
                "source_run_identity": canonical_run_identity,
                "sequence_id": sequence_id,
                "sequence_seed": task[GEN_KEYS.SEQ_SEED],
                "actions": tuple(actions),
                "action_parameters": {
                    action: tuple(sorted(context.action_parameters[action]))
                    for action in task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL]
                },
                "original_dependencies": task[
                    GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL
                ],
                "expanded_dependencies": task[GEN_KEYS.ACTION_DEPENDENCIES],
                "enriched_dependencies": enriched_dependencies,
                "expected_successes": tuple(bool(value) for value in action_results),
                "constraint_action_labels": tuple(constraint_action_results),
                "constraint_assignments": assignments,
                "generation_type": canonical_run_args["generation_type"],
                "run_args": canonical_run_args,
                "sequence_identity": identity,
                "planner_requirements": planner_requirements,
                "planner_evidence": planner_evidence,
            }
            def resolve_authority(
                bound_tasks=tasks,
                bound_tasks_info=tasks_info,
                bound_run_args=run_args,
                bound_context=context,
                bound_static=prompting_static_info,
                bound_constructed=prompting_constructed_info,
            ):
                return FrozenBlueprintAuthority(
                    tasks=bound_tasks,
                    tasks_info=bound_tasks_info,
                    run_args=bound_run_args,
                    validation_context=bound_context,
                    sequence_filter=ABCDTaskSequenceFilter(),
                    prompting_static_info=bound_static,
                    prompting_constructed_info=bound_constructed,
                )
            reconstructions[target] = resolve_authority

    preflight = preflight_frozen_blueprints(reconstructions)

    assert preflight.status == "READY"
    assert preflight.blueprints is not None
    assert {
        (target.display_run_label, target.sequence_id)
        for target in preflight.results
    } == {
        ("l1-n10", "2"),
        ("l3-n10", "8"),
        ("l5-n10", "3"),
        ("l5-n10", "4"),
        ("l10-n10", "3"),
        ("l10-n10", "4"),
        ("l10-n10", "7"),
        ("l10-n10", "8"),
    }
    for target, result in preflight.results.items():
        assert result.status == "READY", result.reason
        blueprint = result.blueprint
        authority = expected[target]
        assert blueprint is not None
        assert target.source_run_identity == authority["source_run_identity"]
        assert build_generation_run_identity_key(
            blueprint.run_args
        ) == target.source_run_identity
        assert blueprint.sequence_id == authority["sequence_id"]
        assert blueprint.sequence_seed == authority["sequence_seed"]
        assert blueprint.actions == authority["actions"]
        assert _plain(blueprint.action_parameters) == _plain(
            authority["action_parameters"]
        )
        assert _plain(blueprint.original_dependencies) == _plain(
            authority["original_dependencies"]
        )
        assert _plain(blueprint.expanded_dependencies) == _plain(
            authority["expanded_dependencies"]
        )
        assert _plain(blueprint.enriched_dependencies) == _plain(
            authority["enriched_dependencies"]
        )
        assert blueprint.expected_successes == authority["expected_successes"]
        assert blueprint.constraint_action_labels == authority[
            "constraint_action_labels"
        ]
        assert blueprint.constraint_assignments == authority[
            "constraint_assignments"
        ]
        assert blueprint.generation_type == authority["generation_type"]
        assert _plain(blueprint.run_args) == _plain(authority["run_args"])
        assert _plain(blueprint.sequence_identity) == _plain(
            authority["sequence_identity"]
        )
        assert result.planner_requirements == authority["planner_requirements"]
        assert result.planner_evidence == authority["planner_evidence"]


def _fixed_blueprint_runtime(
    planner_results,
    realizations,
    *,
    validation_results=None,
    calls=None,
):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import FutureAwareRegenerationRuntime

    planner_results = list(planner_results)
    realizations = list(realizations)
    validation_results = list(validation_results or [(True, "accepted")])
    calls = calls if calls is not None else []

    async def planner(**kwargs):
        from env.gen_helpers.planner.validator import (
            validate_sequence_planning_result,
        )

        calls.append(("planner", kwargs))
        result = planner_results.pop(0)
        validation_errors = validate_sequence_planning_result(result)
        return BlueprintAdmissibilityDecision(
            admitted=result.decision != "reject" and not validation_errors,
            planning_result=result,
            validator_errors=validation_errors,
            usage_entries=[],
        )

    async def realize(request):
        calls.append(("realize", request))
        result = realizations.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def complete_validator(task, task_info):
        calls.append(("validate", (copy.deepcopy(task), copy.deepcopy(task_info))))
        return validation_results.pop(0)

    return FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=complete_validator,
    )


def _planning_result(
    decision: Literal["pass", "conditional_pass", "reject"] = "pass",
    rationale="admitted",
):
    from env.gen_helpers.planner.types import SequencePlanningResult

    payload: dict[str, Any] = {
        "decision": decision,
        "rationale": rationale,
    }
    if decision == "reject":
        payload["rejection_witness"] = {
            "inherent_contradiction": rationale,
            "repairable_by_generated_values": False,
        }
    return SequencePlanningResult(**payload)


def _canonical_test_usage(
    model="fake",
    *,
    prompt_tokens=1,
    completion_tokens=1,
    provider="test-provider",
):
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
        model=model,
        provider=provider,
    )


def _complete_realization(marker="fresh"):
    from env.generation_planned import OrdinaryGenerationCheckpoint
    from env.gen_helpers.targeted_regeneration import FixedBlueprintRealization

    realization = FixedBlueprintRealization(
        initial_databases=[{"records": {marker: {"ready": True}}}],
        dependency_parameters={"account_id": marker},
        user_knowns=[{"account_id": marker}],
        post_generation_info=[
            {
                "prompt_simulated_user": f"prompt-{marker}",
                "prompt_simulated_user_oneround": f"one-round-{marker}",
            }
        ],
        verification_results=[{NEGATED_CONSTRAINT_KEY: (1, 1)}],
        usage_entries=[_canonical_test_usage()],
        redaction_plan_info=[{"account_id": "keep"}],
        diagnostics=(),
    )
    return replace(
        realization,
        checkpoint=OrdinaryGenerationCheckpoint(
            initial_database=realization.initial_databases[0],
            dependency_parameters=realization.dependency_parameters,
            accepted_user_known_prefix=tuple(realization.user_knowns),
            database_history=tuple(_ordinary_database_history(realization)),
            verification_results=tuple(realization.verification_results),
            initial_final_seen={},
            final_seen_history=({},),
            execution_state={"accepted_prefix_length": 1},
            action_return_records=(),
            action_return_history=((),),
            next_action_index=1,
        ),
    )


def _ordinary_database_history(realization, action_count=1):
    return [
        realization.initial_databases[0],
        *[
            {"records": {f"post-action-{index}": {"ready": True}}}
            for index in range(action_count)
        ],
    ]


def _publish_complete_checkpoint(
    kwargs,
    realization,
    *,
    action_count=1,
    database_history=None,
):
    from env.generation_planned import OrdinaryGenerationCheckpoint

    history = (
        _ordinary_database_history(realization, action_count=action_count)
        if database_history is None
        else database_history
    )
    kwargs["targeted_complete_checkpoint_out"].append(
        OrdinaryGenerationCheckpoint(
            initial_database=history[0],
            dependency_parameters=realization.dependency_parameters,
            accepted_user_known_prefix=tuple(realization.user_knowns),
            database_history=tuple(history),
            verification_results=tuple(realization.verification_results),
            initial_final_seen={},
            final_seen_history=tuple({} for _ in range(action_count)),
            execution_state={"accepted_prefix_length": action_count},
            action_return_records=(),
            action_return_history=tuple(() for _ in range(action_count)),
            next_action_index=action_count,
        )
    )


def _ready_fixed_preflight():
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints

    target = _target()
    preflight = preflight_frozen_blueprints({target: _preflight_authority})
    assert preflight.status == "READY"
    return target, preflight


@pytest.mark.asyncio
async def test_fixed_blueprint_future_aware_regeneration_preserves_blueprint_and_builds_complete_candidate():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()],
        calls=calls,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    assert result.candidate_task is not None
    assert result.candidate_task_info is not None
    assert preflight.blueprints is not None
    assert result.candidate_task[GEN_KEYS.SEQ_SEED] == 73
    assert result.candidate_task[GEN_KEYS.USER_GOAL_LIST] == [ACTION]
    assert result.candidate_task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL][ACTION] == list(NEGATED_DEPENDENCY)
    assert result.candidate_task[GEN_KEYS.ACTION_DEPENDENCIES][ACTION] == list(NEGATED_DEPENDENCY)
    assert result.candidate_task[GEN_KEYS.INITIAL_DATABASE] == {"records": {"fresh": {"ready": True}}}
    assert result.candidate_task[GEN_KEYS.DEPENDENCY_PARAMETERS] == {"account_id": "fresh"}
    assert result.candidate_task[GEN_KEYS.USER_KNOWN_LIST] == [{"account_id": "fresh"}]
    assert result.candidate_task[GEN_KEYS.SIMULATED_USER_PROMPT_LIST] == ["prompt-fresh"]
    assert result.candidate_task_info[GEN_KEYS.SEQUENCE_IDENTITY] == _plain(
        preflight.blueprints[target].sequence_identity
    )
    assert result.candidate_task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST] == [
        {"account_id": "keep"}
    ]
    realize_request = next(payload for kind, payload in calls if kind == "realize")
    assert realize_request.blueprint is preflight.blueprints[target]
    assert realize_request.generation_limit_task == 5
    assert realize_request.generation_limit_taskseq == 1
    assert realize_request.sequence_attempt == 1


@pytest.mark.asyncio
async def test_fixed_blueprint_planner_reject_then_fresh_confirmation_passes():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [
            _planning_result("reject", "first independent reject"),
            _planning_result("pass", "confirmation admits"),
        ],
        [_complete_realization()],
        calls=calls,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    assert result.candidate_task is not None
    planner_calls = [payload for kind, payload in calls if kind == "planner"]
    assert len(planner_calls) == 2
    assert planner_calls[0]["confirmation"] is False
    assert planner_calls[1]["confirmation"] is True
    assert planner_calls[0]["requirements"] != planner_calls[1]["requirements"]
    assert planner_calls[0]["evidence"] == planner_calls[1]["evidence"]
    assert [attempt.disposition for attempt in result.attempts[:2]] == [
        "VALID_REJECT",
        "ADMITTED",
    ]
    assert result.attempts[0].planning_result is not None
    assert result.attempts[1].planning_result is not None
    assert result.attempts[0].planning_result["decision"] == "reject"
    assert result.attempts[1].planning_result["decision"] == "pass"


@pytest.mark.asyncio
async def test_fixed_blueprint_two_valid_planner_rejects_are_unsatisfiable():
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintPlannerAdmission,
        regenerate_fixed_blueprint,
    )

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [
            _planning_result("reject", "first reject"),
            _planning_result("reject", "second reject"),
        ],
        [],
        calls=calls,
    )
    rejection_results = iter(
        [
            _planning_result("reject", "first reject"),
            _planning_result("reject", "second reject"),
        ]
    )
    planner_call = 0

    async def planner(**kwargs):
        nonlocal planner_call
        planner_call += 1
        calls.append(("planner", kwargs))
        planning_result = next(rejection_results)
        return FixedBlueprintPlannerAdmission(
            admission=BlueprintAdmissibilityDecision(
                admitted=False,
                planning_result=planning_result,
                validator_errors=[],
                usage_entries=[],
            ),
            diagnostics=(
                {
                    "phase": "planner",
                    "call_id": f"operation:{planner_call}",
                    "disposition": "accepted",
                },
            ),
        )

    runtime = replace(runtime, planner=planner)

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "UNSATISFIABLE_BLUEPRINT"
    assert result.candidate_task is None
    assert [attempt.rationale for attempt in result.attempts] == [
        "first reject",
        "second reject",
    ]
    assert not [payload for kind, payload in calls if kind == "realize"]
    rejection_attempts = [
        attempt for attempt in result.attempts
        if attempt.disposition == "VALID_REJECT"
    ]
    assert len(rejection_attempts) == 2
    assert all(
        attempt.planning_result is not None
        and attempt.planning_result["rejection_witness"][
            "repairable_by_generated_values"
        ] is False
        for attempt in rejection_attempts
    )


@pytest.mark.asyncio
async def test_replayed_planner_rejection_cannot_count_as_independent_confirmation():
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintPlannerAdmission,
        regenerate_fixed_blueprint,
    )

    target, preflight = _ready_fixed_preflight()
    rejection = _planning_result("reject", "inherent contradiction")

    async def planner(**_kwargs):
        return FixedBlueprintPlannerAdmission(
            admission=BlueprintAdmissibilityDecision(
                admitted=False,
                planning_result=rejection.model_copy(deep=True),
                validator_errors=[],
                usage_entries=[],
            ),
            diagnostics=(
                {
                    "phase": "planner",
                    "call_id": "operation:replayed",
                    "disposition": "accepted",
                    "local_cache_hit": True,
                },
            ),
        )

    runtime = replace(
        _fixed_blueprint_runtime(
            [_planning_result()], [],
        ),
        planner=planner,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert "distinct uncached" in result.reason


@pytest.mark.asyncio
async def test_self_contradictory_reject_cannot_admit_unsatisfiable_blueprint():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    contradictory = _planning_result(
        "reject",
        "Because the sequence can be made feasible by appropriate generated "
        "values, the correct planning status is conditional rather than "
        "impossible.",
    )
    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime(
        [contradictory, contradictory.model_copy(deep=True)],
        [],
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status != "UNSATISFIABLE_BLUEPRINT"
    assert "repair" in result.reason.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("accepted", "reason", "expected_status", "expected_rationale"),
    [
        (True, None, "REGENERATED", ""),
        (False, "complete replay mismatch", "REGENERATION_EXHAUSTED", "complete replay mismatch"),
    ],
)
async def test_repository_complete_validation_decision_is_decoded_exactly(
    accepted,
    reason,
    expected_status,
    expected_rationale,
):
    from env.gen_helpers.generation_persistence import CompleteValidationDecision
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()] * 5,
        validation_results=[
            CompleteValidationDecision(accepted, {"validated": True}, reason)
            for _index in range(5)
        ],
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == expected_status
    assert result.attempts[-1].rationale == expected_rationale


@pytest.mark.asyncio
async def test_unsupported_complete_validation_decision_fails_closed():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()],
        validation_results=[
            SimpleNamespace(accepted=True, reason="duck typed")
        ],
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert result.attempts[-1].disposition == "VALIDATOR_INFRASTRUCTURE_FAILURE"


@pytest.mark.asyncio
async def test_fixed_blueprint_malformed_planner_exhaustion_is_not_unsatisfiable():
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    calls = []

    async def malformed_planner(**kwargs):
        calls.append(kwargs)
        return BlueprintAdmissibilityDecision(
            admitted=False,
            planning_result=_planning_result("conditional_pass", "malformed"),
            validator_errors=["conditional pass requires conditions"],
            usage_entries=[],
        )

    runtime = replace(
        _fixed_blueprint_runtime([_planning_result()], []),
        planner=malformed_planner,
        realize=lambda _request: pytest.fail("must not realize"),
        complete_validator=lambda *_args: pytest.fail("must not validate"),
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(calls) == 1
    assert calls[0]["planner_max_retries"] == 5
    assert result.attempts[0].disposition == "STRUCTURAL_EXHAUSTION"


@pytest.mark.asyncio
async def test_fixed_blueprint_planner_provider_exhaustion_is_not_unsatisfiable():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()

    async def exhausted_planner(**_kwargs):
        raise RuntimeError("provider retries exhausted")

    runtime = replace(
        _fixed_blueprint_runtime([_planning_result()], []),
        planner=exhausted_planner,
        realize=lambda _request: pytest.fail("must not realize"),
        complete_validator=lambda *_args: pytest.fail("must not validate"),
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert result.attempts[0].disposition == "PROVIDER_EXHAUSTION"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_label", "persisted", "expected"),
    [
        ("l1-n10", 5, 10),
        ("l3-n10", 5, 10),
        ("l5-n10", 6, 12),
        ("l10-n10", 8, 16),
    ],
)
async def test_fixed_blueprint_resolves_sequence_budget_once_without_outer_multiplier(
    run_label, persisted, expected
):
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    task, task_info, run_args, *_rest = _authority()
    run_args["generation_limit_taskseq"] = persisted
    target = _target(run_args=run_args, display_run_label=run_label)
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(run_args=run_args)}
    )
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization(str(index)) for index in range(expected)],
        validation_results=[(False, "retry same blueprint")] * expected,
        calls=calls,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert result.resolved_generation_limit_taskseq == expected
    realization_requests = [payload for kind, payload in calls if kind == "realize"]
    assert len(realization_requests) == expected
    assert {request.generation_limit_taskseq for request in realization_requests} == {1}
    assert [request.sequence_attempt for request in realization_requests] == list(
        range(1, expected + 1)
    )


@pytest.mark.asyncio
async def test_fixed_blueprint_complete_validator_retries_same_blueprint_then_accepts_one():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization("rejected"), _complete_realization("accepted")],
        validation_results=[(False, "complete validation failed"), (True, "pass")],
        calls=calls,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    assert result.candidate_task is not None
    assert result.candidate_task[GEN_KEYS.DEPENDENCY_PARAMETERS] == {
        "account_id": "accepted"
    }
    requests = [payload for kind, payload in calls if kind == "realize"]
    assert len(requests) == 2
    assert requests[0].blueprint is requests[1].blueprint
    assert len([kind for kind, _payload in calls if kind == "validate"]) == 2


@pytest.mark.asyncio
async def test_complete_validator_runs_off_event_loop():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    ticks = 0
    stop = False

    async def ticker():
        nonlocal ticks
        while not stop:
            ticks += 1
            await asyncio.sleep(0.005)

    def blocking_validator(*_args):
        time.sleep(0.12)
        return True, "accepted"

    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()],
    )
    runtime = replace(runtime, complete_validator=blocking_validator)
    ticker_task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    before = ticks
    try:
        result = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )
    finally:
        stop = True
        await ticker_task

    assert result.status == "REGENERATED"
    assert ticks - before >= 5


@pytest.mark.asyncio
async def test_complete_validator_wait_keeps_cancellation_observable():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    validator_finished = False

    def blocking_validator(*_args):
        nonlocal validator_finished
        time.sleep(0.12)
        validator_finished = True
        return True, "accepted"

    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()],
    )
    runtime = replace(runtime, complete_validator=blocking_validator)
    operation = asyncio.create_task(
        regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )
    )

    async def cancel_during_validation():
        await asyncio.sleep(0.02)
        operation.cancel()

    canceller = asyncio.create_task(cancel_during_validation())
    with pytest.raises(asyncio.CancelledError):
        await operation
    await canceller
    assert validator_finished is False
    await asyncio.sleep(0.13)
    assert validator_finished is True


@pytest.mark.asyncio
async def test_complete_validator_infrastructure_failure_is_terminal_unavailable():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    usage = _canonical_test_usage(
        "generator", prompt_tokens=17, completion_tokens=4
    )
    diagnostic = {
        "phase": "generator",
        "call_id": "operation:validator-failure",
        "disposition": "completed",
    }
    realization = replace(
        _complete_realization(),
        usage_entries=[usage],
        diagnostics=(diagnostic,),
    )
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [realization] * 5,
        calls=calls,
    )

    def broken_validator(*_args):
        raise RuntimeError("validator infrastructure failed")

    runtime = replace(runtime, complete_validator=broken_validator)
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert len([kind for kind, _payload in calls if kind == "realize"]) == 1
    attempt = result.attempts[-1]
    assert attempt.disposition == "VALIDATOR_INFRASTRUCTURE_FAILURE"
    assert attempt.usage_entries == (usage,)
    assert attempt.diagnostics == (diagnostic,)
    assert "validator infrastructure failed" in result.reason


@pytest.mark.asyncio
async def test_candidate_payload_construction_failure_is_terminal_unavailable(
    monkeypatch,
):
    from env.gen_helpers import targeted_regeneration

    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [_complete_realization()] * 5,
        calls=calls,
    )

    def broken_payload(*_args):
        raise RuntimeError("payload construction failed")

    monkeypatch.setattr(
        targeted_regeneration,
        "_complete_realization_payloads",
        broken_payload,
    )
    target, preflight = _ready_fixed_preflight()

    result = await targeted_regeneration.regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert len([kind for kind, _payload in calls if kind == "realize"]) == 1
    assert result.attempts[-1].disposition == "PAYLOAD_CONSTRUCTION_FAILURE"
    assert "payload construction failed" in result.reason


@pytest.mark.asyncio
async def test_fixed_blueprint_retains_partial_usage_from_failed_realization():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()

    class PartialUsageFailure(RuntimeError):
        def __init__(self):
            super().__init__("realization failed")
            self.partial_usage = [
                _canonical_test_usage(
                    "fake", prompt_tokens=3, completion_tokens=2
                )
            ]

    failed = PartialUsageFailure()
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [failed, _complete_realization("accepted")],
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    failed_attempt = next(
        attempt
        for attempt in result.attempts
        if attempt.disposition == "REALIZATION_RETRY"
    )
    assert len(failed_attempt.usage_entries) == 1
    retained_usage = failed_attempt.usage_entries[0]
    assert retained_usage.model == "fake"
    assert retained_usage.prompt_tokens == 3
    assert retained_usage.completion_tokens == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("generation_type", ["legacy", "interactive"])
async def test_fixed_blueprint_unsupported_generation_types_fail_before_runtime_factory(generation_type):
    from env.gen_helpers.targeted_regeneration import (
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    _task, _task_info, run_args, *_rest = _authority()
    run_args["generation_type"] = generation_type
    target = _target(run_args=run_args)
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(run_args=run_args)}
    )
    constructed = 0

    def runtime_factory():
        nonlocal constructed
        constructed += 1
        return pytest.fail("unsupported capability must not construct runtime")

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert constructed == 0


@pytest.mark.asyncio
async def test_fixed_blueprint_unavailable_preflight_fails_before_runtime_factory():
    from env.gen_helpers.targeted_regeneration import (
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    target = _target()
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(task_info={})}
    )
    constructed = 0

    def runtime_factory():
        nonlocal constructed
        constructed += 1
        return pytest.fail("failed preflight must not construct runtime")

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert constructed == 0


@pytest.mark.asyncio
async def test_fixed_blueprint_filter_assertion_fails_before_runtime_factory():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    constructed = 0
    rejecting_filter = SimpleNamespace(
        filter_task_sequence=lambda *_args: (
            False,
            [],
            None,
            ["deterministic assertion rejected"],
        )
    )

    target = _target()
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(sequence_filter=rejecting_filter)}
    )

    def runtime_factory():
        nonlocal constructed
        constructed += 1
        return pytest.fail("filter assertion failure must not construct runtime")

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "deterministic assertion rejected" in result.reason
    assert constructed == 0


@pytest.mark.asyncio
async def test_fixed_blueprint_filter_guidance_drift_fails_before_runtime_factory():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    constructed = 0
    filter_calls = 0

    def filter_with_drifting_guidance(*_args):
        nonlocal filter_calls
        filter_calls += 1
        guidance = (
            ["Preserve ordinary sequence guidance."]
            if filter_calls == 1
            else ["changed guidance"]
        )
        return True, guidance, None, []

    drifting_filter = SimpleNamespace(
        filter_task_sequence=filter_with_drifting_guidance
    )

    target = _target()
    from env.gen_helpers.targeted_regeneration import preflight_frozen_blueprints
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(sequence_filter=drifting_filter)}
    )

    def runtime_factory():
        nonlocal constructed
        constructed += 1
        return pytest.fail("filter guidance drift must not construct runtime")

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "guidance" in result.reason
    assert constructed == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "process_control",
    [KeyboardInterrupt(), SystemExit(), asyncio.CancelledError()],
)
async def test_fixed_blueprint_process_control_from_runtime_propagates(process_control):
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [process_control],
    )

    with pytest.raises(type(process_control)):
        await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("ordinary_history_kind", ["complete", "incomplete"])
async def test_future_aware_runtime_adapter_reuses_ordinary_planner_and_generator(
    monkeypatch,
    ordinary_history_kind,
):
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
        build_future_aware_regeneration_runtime,
    )

    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    blueprint = preflight.blueprints[target]
    requirements, evidence = preflight.planner_inputs(target)
    observed = {}

    async def ordinary_planner(**kwargs):
        observed["planner"] = kwargs
        kwargs["_usage_entries_out"].append(
            _canonical_test_usage(
                model="planner",
                prompt_tokens=2,
                completion_tokens=1,
            )
        )
        return _planning_result("pass", "ordinary planner admitted")

    async def ordinary_generator(*args, **kwargs):
        observed["generator_args"] = args
        observed["generator_kwargs"] = kwargs
        realization = _complete_realization()
        initial_database = realization.initial_databases[0]
        ordinary_database_history = [initial_database]
        if ordinary_history_kind == "complete":
            ordinary_database_history.append(
                {"records": {"post-action": {"ready": True}}}
            )
            _publish_complete_checkpoint(
                kwargs,
                realization,
                database_history=ordinary_database_history,
            )
        observed["ordinary_database_history"] = ordinary_database_history
        return (
            ordinary_database_history,
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        "env.gen_helpers.planner.service.async_generate_sequence_planning_result",
        ordinary_planner,
    )
    monkeypatch.setattr(
        "env.generation_planned.async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )
    admission = await runtime.planner(
        requirements=requirements,
        evidence=evidence,
        confirmation=False,
        planner_max_retries=5,
    )
    assert admission.planning_result is not None
    request = FixedBlueprintGenerationRequest(
        blueprint=blueprint,
        planning_result=admission.planning_result,
        planner_evidence=evidence,
        list_sequence_prompt=("Preserve ordinary sequence guidance.",),
        sequence_filter_verifier=None,
        operation_sequence_filter=_authority()[-1],
        generation_limit_task=5,
        generation_limit_taskseq=1,
        sequence_attempt=1,
    )
    if ordinary_history_kind == "incomplete":
        with pytest.raises(RegenerationAdapterFailure, match="database history"):
            await runtime.realize(request)
        return

    realization = await runtime.realize(request)

    from env.gen_helpers.targeted_regeneration import FixedBlueprintRealization

    assert type(realization) is FixedBlueprintRealization
    assert admission.admitted is True
    assert observed["planner"]["requirements"] == requirements
    assert observed["planner"]["evidence"] == evidence
    assert observed["planner"]["planner_max_retries"] == 5
    assert observed["generator_kwargs"]["generation_limit_task"] == 5
    assert observed["generator_kwargs"]["generation_limit_taskseq"] == 1
    assert observed["generator_kwargs"]["seq_seed"] == blueprint.sequence_seed
    assert observed["generator_args"] == ()
    assert realization.initial_databases == [
        observed["ordinary_database_history"][0]
    ]


@pytest.mark.asyncio
async def test_future_aware_runtime_planner_uses_five_structural_repairs_and_fresh_confirmation(monkeypatch):
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
    )

    target, preflight = _ready_fixed_preflight()
    requirements, evidence = preflight.planner_inputs(target)
    malformed = _planning_result("conditional_pass", "missing conditions")
    responses = [malformed] * 5 + [_planning_result("reject", "valid reject")]
    message_counts = []
    prompts = []

    async def fake_call_llm(messages, *_args, **_kwargs):
        message_counts.append(len(messages))
        prompts.append(messages[-1]["content"])
        return responses.pop(0), _canonical_test_usage(
            "planner",
            prompt_tokens=1,
            completion_tokens=1,
        )

    monkeypatch.setattr(
        "env.gen_helpers.planner.service.async_call_llm", fake_call_llm
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )

    first = await runtime.planner(
        requirements=requirements,
        evidence=evidence,
        confirmation=False,
        planner_max_retries=5,
    )
    responses.append(_planning_result("pass", "fresh confirmation"))
    confirmation = await runtime.planner(
        requirements=requirements,
        evidence=evidence,
        confirmation=True,
        planner_max_retries=5,
    )

    assert first.planning_result is not None
    assert first.planning_result.decision == "reject"
    assert confirmation.admitted is True
    assert message_counts == [2, 4, 6, 8, 10, 12, 2]
    assert all("independent contradiction review" not in prompt for prompt in prompts[:-1])
    assert "independent contradiction review" in prompts[-1]


@pytest.mark.asyncio
async def test_targeted_semantic_attempts_bypass_only_local_response_replay(
    monkeypatch,
):
    from env import generation_planned
    from env.gen_helpers.planner import service as planner_service
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        build_future_aware_regeneration_runtime,
    )
    from llm.helpers import memory_cache

    observed: list[tuple[str, bool]] = []

    async def planner_call(**_kwargs):
        observed.append(
            ("planner", memory_cache.local_response_cache_bypassed())
        )
        return _planning_result()

    async def ordinary_call(**kwargs):
        observed.append(
            ("realization", memory_cache.local_response_cache_bypassed())
        )
        realization = _complete_realization()
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        planner_service,
        "async_generate_sequence_planning_result",
        planner_call,
    )
    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_call,
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    requirements, evidence = preflight.planner_inputs(target)
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: (True, "accepted")
    )

    await runtime.planner(
        requirements=requirements,
        evidence=evidence,
        confirmation=False,
        planner_max_retries=0,
    )
    await runtime.realize(
        FixedBlueprintGenerationRequest(
            blueprint=preflight.blueprints[target],
            planning_result=_planning_result(),
            planner_evidence=evidence,
            list_sequence_prompt=tuple(
                evidence.deterministic_filter_guidance
            ),
            sequence_filter_verifier=None,
            operation_sequence_filter=SimpleNamespace(
                filter_task_sequence=lambda *_args: (True, [], None, [])
            ),
            generation_limit_task=1,
            generation_limit_taskseq=1,
            sequence_attempt=1,
        )
    )

    assert observed == [("planner", True), ("realization", True)]


@pytest.mark.asyncio
async def test_fixed_blueprint_candidate_has_canonical_current_replay_evidence_handoff():
    from env.gen_helpers.generation_dry_run import (
        _canonical_versioned_replay_evidence,
    )
    from env.gen_helpers.generation_repair import (
        GenerationRunRepairResult,
        RepairClassification,
        validate_scenario_regeneration_result,
    )
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint
    from env.variables import REPLAY_EVIDENCE_SCHEMA_VERSION

    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()]
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )
    assert result.candidate_task is not None
    assert result.candidate_task_info is not None
    candidate_task = dict(result.candidate_task)
    candidate_task_info = dict(result.candidate_task_info)

    assert (
        candidate_task_info[GEN_KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION]
        == REPLAY_EVIDENCE_SCHEMA_VERSION
    )
    termination, actuals = _canonical_versioned_replay_evidence(
        candidate_task, candidate_task_info
    )
    assert termination is None
    assert actuals == (
        {("single", "account_ready", ("account_id", "account_id")): 1},
    )
    validate_scenario_regeneration_result(
        source_tasks={"2": {"old": "task"}},
        source_tasks_info={"2": {"old": "task-info"}},
        source_issue_codes={"2": "SEMANTIC_REPLAY_MISMATCH"},
        sequence_ids=frozenset({"2"}),
        result=GenerationRunRepairResult(
                tasks={"2": candidate_task},
                tasks_info={"2": candidate_task_info},
            classifications={"2": RepairClassification.REPAIRED},
            post_repair_issues={},
        ),
    )

    malformed_info = copy.deepcopy(candidate_task_info)
    malformed_info[GEN_KEYS.VERIFICATION_RESULTS_LIST] = ["no issue"]
    with pytest.raises(ValueError, match="diagnostic|replay evidence"):
        _canonical_versioned_replay_evidence(
            candidate_task, malformed_info
        )


@pytest.mark.asyncio
async def test_fixed_blueprint_planner_late_failure_retains_usage_and_structural_diagnostic(monkeypatch):
    from env.gen_helpers.planner import service
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )

    target, preflight = _ready_fixed_preflight()
    responses = [
        (
            _planning_result("conditional_pass", "malformed without conditions"),
            _canonical_test_usage(
                "planner",
                prompt_tokens=7,
                completion_tokens=3,
            ),
        )
    ]

    async def late_failure(*_args, **_kwargs):
        if responses:
            return responses.pop(0)
        raise RuntimeError("provider failed after malformed planner response")

    monkeypatch.setattr(service, "async_call_llm", late_failure)
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(result.attempts[0].usage_entries) == 1
    assert result.attempts[0].usage_entries[0].prompt_tokens == 7
    assert result.attempts[0].diagnostics[0]["decision"] == "conditional_pass"
    assert result.attempts[0].diagnostics[0]["validation_errors"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_phase", ["generator", "critic"])
async def test_fixed_blueprint_realization_late_failure_retains_usage_and_diagnostics_without_duplicates(
    monkeypatch, failed_phase
):
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )

    target, preflight = _ready_fixed_preflight()
    usage = _canonical_test_usage(
        failed_phase,
        prompt_tokens=11,
        completion_tokens=4,
    )

    class LateFailure(RuntimeError):
        def __init__(self):
            super().__init__(f"{failed_phase} failed late")
            self.partial_usage = [usage]
            self.partial_diagnostics = [
                {
                    "phase": failed_phase,
                    "decision": "retry" if failed_phase == "critic" else "response",
                    "retry_guidance": ["preserve this diagnostic"],
                }
            ]

    async def ordinary_generator(**kwargs):
        kwargs["usage_collector"].append(usage)
        kwargs["attempt_evidence_collector"].append(
            {
                "phase": failed_phase,
                "decision": "retry" if failed_phase == "critic" else "response",
                "retry_guidance": ["preserve this diagnostic"],
            }
        )
        raise LateFailure()

    monkeypatch.setattr(
        "env.generation_planned.async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    first_realization = next(
        attempt for attempt in result.attempts if attempt.phase == "realization"
    )
    assert first_realization.usage_entries == (usage,)
    assert first_realization.diagnostics == (
        {
            "phase": failed_phase,
            "decision": "retry" if failed_phase == "critic" else "response",
            "retry_guidance": ("preserve this diagnostic",),
        },
    )


@pytest.mark.asyncio
async def test_fixed_blueprint_uses_only_preflight_filter_authority_for_assertion_and_runtime():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()], calls=calls
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    assert not hasattr(preflight, "sequence_filter")
    request = next(payload for kind, payload in calls if kind == "realize")
    expected_verifier = _authority()[-1].filter_task_sequence(
        [ACTION], [{NEGATED_CONSTRAINT_KEY: 1}], [0], [-1]
    )[2]
    assert request.sequence_filter_verifier is expected_verifier
    assert request.operation_sequence_filter is not _authority()[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "admission",
    [
        None,
        {},
        pytest.param(
            "inconsistent-reject",
            id="inconsistent-admitted-reject",
        ),
        pytest.param(
            "inconsistent-errors",
            id="inconsistent-admitted-errors",
        ),
        pytest.param("malformed-nested", id="malformed-nested-result"),
        pytest.param("malformed-usage", id="malformed-usage"),
    ],
)
async def test_fixed_blueprint_malformed_planner_admission_fails_closed(admission):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    if admission == "inconsistent-reject":
        admission = BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=_planning_result("reject", "reject"),
            validator_errors=[],
            usage_entries=[],
        )
    elif admission == "inconsistent-errors":
        admission = BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=_planning_result("pass", "pass"),
            validator_errors=["structural error"],
            usage_entries=[],
        )
    elif admission == "malformed-nested":
        admission = BlueprintAdmissibilityDecision.model_construct(
            admitted=True,
            planning_result={"decision": "pass", "rationale": "pass"},
            validator_errors=[],
            usage_entries=[],
        )
    elif admission == "malformed-usage":
        admission = BlueprintAdmissibilityDecision.model_construct(
            admitted=True,
            planning_result=_planning_result("pass", "pass"),
            validator_errors=[],
            usage_entries=["not usage"],
        )
    target, preflight = _ready_fixed_preflight()
    calls = []

    async def malformed(**_kwargs):
        calls.append("planner")
        return admission

    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()], calls=[]
    )
    runtime = replace(
        runtime,
        planner=malformed,
        realize=lambda _request: calls.append("realize"),
        complete_validator=lambda *_args: calls.append("validate"),
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATION_EXHAUSTED"
    assert result.attempts[0].disposition == "STRUCTURAL_EXHAUSTION"
    assert calls == ["planner"]


@pytest.mark.asyncio
async def test_malformed_planner_admission_preserves_mixed_usage_and_diagnostic_peers():
    from env.gen_helpers.planner.types import (
        BlueprintAdmissibilityDecision,
    )
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintPlannerAdmission,
        regenerate_fixed_blueprint,
    )

    first_usage = _canonical_test_usage(
        model="planner-one", prompt_tokens=3, completion_tokens=1
    )
    second_usage = _canonical_test_usage(
        model="planner-two", prompt_tokens=5, completion_tokens=2
    )
    mixed_diagnostics: Any = (
        {
            "phase": "provider",
            "call_id": "operation:1",
            "disposition": "parsed",
        },
        "bad diagnostic",
        {"phase": "planner", "disposition": "completed"},
    )
    raw_admission = FixedBlueprintPlannerAdmission(
        admission=BlueprintAdmissibilityDecision.model_construct(
            admitted=True,
            planning_result=_planning_result("reject", "inconsistent reject"),
            validator_errors=[],
            usage_entries=[first_usage, object(), second_usage],
        ),
        diagnostics=mixed_diagnostics,
    )
    target, preflight = _ready_fixed_preflight()

    async def malformed(**_kwargs):
        return raw_admission

    runtime = replace(
        _fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ),
        planner=malformed,
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    attempt = result.attempts[0]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert attempt.disposition == "STRUCTURAL_EXHAUSTION"
    assert attempt.usage_entries == (first_usage, second_usage)
    assert [diagnostic["phase"] for diagnostic in attempt.diagnostics[:2]] == [
        "provider",
        "planner",
    ]
    validation_diagnostics = [
        diagnostic
        for diagnostic in attempt.diagnostics
        if diagnostic["phase"] == "evidence_validation"
    ]
    assert len(validation_diagnostics) == 1
    assert validation_diagnostics[0]["disposition"] == "malformed_diagnostics"
    assert "usage[1]" in validation_diagnostics[0]["error"]
    assert "diagnostics[1]" in validation_diagnostics[0]["error"]
    assert attempt.validation_errors


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raising_field", ["planning_result", "usage_entries", "diagnostics"]
)
async def test_malformed_exact_planner_admission_accessor_failures_are_total(
    monkeypatch, raising_field
):
    from env.gen_helpers.planner.types import (
        BlueprintAdmissibilityDecision,
    )
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintPlannerAdmission,
        regenerate_fixed_blueprint,
    )

    usage = _canonical_test_usage(
        model="planner", prompt_tokens=3, completion_tokens=1
    )
    diagnostic = {
        "phase": "provider",
        "call_id": "operation:1",
        "disposition": "parsed",
    }
    raw_admission = FixedBlueprintPlannerAdmission(
        admission=BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=_planning_result("reject", "inconsistent reject"),
            validator_errors=[],
            usage_entries=[usage],
        ),
        diagnostics=(diagnostic,),
    )

    def explode(_self):
        raise RuntimeError(f"{raising_field} accessor exploded")

    monkeypatch.setattr(
        FixedBlueprintPlannerAdmission,
        raising_field,
        property(explode),
        raising=False,
    )
    target, preflight = _ready_fixed_preflight()

    async def malformed(**_kwargs):
        return raw_admission

    runtime = replace(
        _fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ),
        planner=malformed,
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    attempt = result.attempts[0]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert attempt.disposition == "STRUCTURAL_EXHAUSTION"
    assert attempt.usage_entries == (() if raising_field == "usage_entries" else (usage,))
    assert [
        item["call_id"] for item in attempt.diagnostics if "call_id" in item
    ] == ([] if raising_field == "diagnostics" else ["operation:1"])
    validation_diagnostics = [
        item
        for item in attempt.diagnostics
        if item["phase"] == "evidence_validation"
    ]
    assert len(validation_diagnostics) == 1
    assert f"{raising_field} accessor exploded" in validation_diagnostics[0]["error"]
    assert attempt.diagnostics[-1]["phase"] == "planner"
    assert attempt.validation_errors


class _CompletedProviderSequence:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.model_name = "provider-matrix-model"
        self.provider = "provider-matrix"

    async def complete_result(self, **_kwargs):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return SimpleNamespace(
            text=response["text"],
            usage={
                "prompt_tokens": response["prompt_tokens"],
                "completion_tokens": response["completion_tokens"],
                "total_tokens": (
                    response["prompt_tokens"]
                    + response["completion_tokens"]
                ),
            },
            model=self.model_name,
            provider=self.provider,
            prompt_tokens=response["prompt_tokens"],
            completion_tokens=response["completion_tokens"],
            total_tokens=(
                response["prompt_tokens"] + response["completion_tokens"]
            ),
            finish_reason="stop",
        )


def _provider_response(text, prompt_tokens, completion_tokens):
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


class _ProviderMatrixLogger(logging.Logger):
    def __init__(self) -> None:
        super().__init__("targeted-regeneration-provider-matrix")


class _RawUsageResult:
    def __init__(
        self,
        *,
        usage: Any,
        model: Any = "usage-model",
        provider: Any = "usage-provider",
        prompt_tokens: Any = None,
        completion_tokens: Any = None,
        total_tokens: Any = None,
        usage_error: Exception | None = None,
    ):
        self.text = "ok"
        self._usage = usage
        self._usage_error = usage_error
        self.model = model
        self.provider = provider
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.finish_reason = "stop"

    @property
    def usage(self):
        if self._usage_error is not None:
            raise self._usage_error
        return self._usage


class _RawUsageProvider:
    def __init__(
        self,
        result: Any,
        *,
        model_name: Any = "usage-model",
        provider: Any = "usage-provider",
    ):
        self.result = result
        self.model_name = model_name
        self.provider = provider
        self.calls = 0

    async def complete_result(self, **_kwargs):
        self.calls += 1
        return self.result


@pytest.mark.asyncio
async def test_provider_evidence_context_isolated_across_concurrent_operations():
    from env.gen_helpers.task_generation import (
        _ProviderCallEvidenceCollector,
        _provider_evidence_phase,
        _provider_evidence_scope,
        async_call_llm,
    )

    async def run_operation(operation_id):
        collector = _ProviderCallEvidenceCollector(operation_id=operation_id)
        provider = _RawUsageProvider(
            _RawUsageResult(
                usage={
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
                prompt_tokens=1,
                completion_tokens=1,
            )
        )
        with _provider_evidence_scope(collector), _provider_evidence_phase(
            operation_id
        ):
            await async_call_llm(
                [{"role": "user", "content": operation_id}],
                None,
                provider,
                {"model": "usage-model"},
                1,
            )
        return collector

    collector_a, collector_b = await asyncio.gather(
        run_operation("a"), run_operation("b")
    )

    assert [item["call_id"] for item in collector_a.diagnostics] == ["a:1"]
    assert [item["phase"] for item in collector_a.diagnostics] == ["a"]
    assert [item["call_id"] for item in collector_b.diagnostics] == ["b:1"]
    assert [item["phase"] for item in collector_b.diagnostics] == ["b"]


@pytest.mark.asyncio
async def test_provider_evidence_context_resets_after_nested_base_exception():
    from env.gen_helpers.task_generation import (
        _LAST_COMPLETED_PROVIDER_CALL,
        _PROVIDER_EVIDENCE_COLLECTOR,
        _PROVIDER_EVIDENCE_PHASE,
        _ProviderCallEvidenceCollector,
        _provider_evidence_phase,
        _provider_evidence_scope,
        async_call_llm,
    )

    class ProcessControl(BaseException):
        pass

    outer = _ProviderCallEvidenceCollector(operation_id="outer")
    nested = _ProviderCallEvidenceCollector(operation_id="nested")
    provider = _RawUsageProvider(
        _RawUsageResult(
            usage={
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            },
            prompt_tokens=1,
            completion_tokens=1,
        )
    )
    with _provider_evidence_scope(outer), _provider_evidence_phase("outer-phase"):
        await async_call_llm(
            [{"role": "user", "content": "outer"}],
            None,
            provider,
            {"model": "usage-model"},
            1,
        )
        assert _LAST_COMPLETED_PROVIDER_CALL.get() == "outer:1"
        try:
            with _provider_evidence_scope(nested), _provider_evidence_phase(
                "nested-phase"
            ):
                raise ProcessControl()
        except ProcessControl:
            pass
        assert _PROVIDER_EVIDENCE_COLLECTOR.get() is outer
        assert _PROVIDER_EVIDENCE_PHASE.get() == "outer-phase"
        assert _LAST_COMPLETED_PROVIDER_CALL.get() == "outer:1"

    assert _PROVIDER_EVIDENCE_COLLECTOR.get() is None
    assert _PROVIDER_EVIDENCE_PHASE.get() == "provider"
    assert _LAST_COMPLETED_PROVIDER_CALL.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase",
    ["planner", "initial_state_generator", "critic", "user_known_suffix"],
)
async def test_real_provider_malformed_retry_records_every_completed_call(
    monkeypatch, phase
):
    from env import generation_planned
    from env.gen_helpers.planner import service
    from env.gen_helpers.planner.types import PlannerCondition, SequencePlanningResult
    from env.gen_helpers.task_generation import (
        _ProviderCallEvidenceCollector,
        _provider_evidence_scope,
    )

    monkeypatch.setattr(
        generation_planned, "get_logger", lambda: _ProviderMatrixLogger()
    )
    valid_payloads = {
        "planner": json.dumps(
            {"decision": "pass", "rationale": "valid planner response"}
        ),
        "initial_state_generator": json.dumps(
            {
                "initial_database_str": json.dumps({"records": {}}),
                "dependency_parameters_str": json.dumps({"account_id": "a-1"}),
            }
        ),
        "critic": json.dumps(
            {"decision": "pass", "rationale": "valid critic response"}
        ),
        "user_known_suffix": json.dumps(
            {
                "user_known_list_str": json.dumps([{"account_id": "a-1"}]),
                "generation_reasoning_str": "valid suffix response",
            }
        ),
    }
    provider = _CompletedProviderSequence(
        [
            _provider_response("{malformed", 7, 3),
            _provider_response(valid_payloads[phase], 11, 5),
        ]
    )
    collector = _ProviderCallEvidenceCollector(operation_id=f"matrix-{phase}")
    target, preflight = _ready_fixed_preflight()
    requirements, evidence = preflight.planner_inputs(target)

    with _provider_evidence_scope(collector):
        if phase == "planner":
            await service.async_generate_sequence_planning_result(
                domain_str="abcd",
                actions=[],
                action_task_results=[],
                constr_action_results=[],
                requirements=requirements,
                evidence=evidence,
                client=provider,
                planner_chatgpt_kwargs={"model": "planner"},
                generation_limit=2,
                planner_max_retries=0,
            )
        elif phase == "initial_state_generator":
            await generation_planned.async_generate_initial_state_from_planning_result(
                planning_result=_planning_result(),
                planner_evidence=evidence,
                actions=[ACTION],
                list_sequence_prompt=evidence.deterministic_filter_guidance,
                prompting_constructed_info=_authority()[5],
                client=provider,
                chatgpt_kwargs={"model": "generator"},
                generation_limit=2,
                indent_amount=2,
            )
        elif phase == "critic":
            await generation_planned.async_critique_initial_state(
                domain_str="abcd",
                planning_result=SequencePlanningResult(
                    decision="conditional_pass",
                    rationale="critic required",
                    database_conditions=[
                        PlannerCondition(
                            condition="record exists", rationale="required"
                        )
                    ],
                ),
                initial_database={"records": {}},
                dependency_parameters={"account_id": "a-1"},
                deterministic_verifier_guidance=[],
                client=provider,
                critic_chatgpt_kwargs={"model": "critic"},
                generation_limit=2,
            )
        else:
            await generation_planned.async_generate_user_known_suffix_from_planning_result(
                start_index=0,
                actions=[ACTION],
                current_database={"records": {}},
                dep_params={"account_id": "a-1"},
                accepted_user_known_prefix=[],
                step_user_known_contracts=[
                    {
                        "action": ACTION,
                        "exact_keys": ["account_id"],
                        "parameters": [
                            {
                                "name": "account_id",
                                "types": ["string"],
                                "description": "Account identifier.",
                            }
                        ],
                    }
                ],
                planning_result=_planning_result(),
                planner_evidence=evidence,
                client=provider,
                chatgpt_kwargs={"model": "generator"},
                generation_limit=2,
                indent_amount=2,
            )

    assert provider.calls == 2
    assert [
        (entry.prompt_tokens, entry.completion_tokens)
        for entry in collector.usage_entries
    ] == [(7, 3), (11, 5)]
    assert [entry["call_id"] for entry in collector.diagnostics] == [
        f"matrix-{phase}:1",
        f"matrix-{phase}:2",
    ]
    assert [entry["phase"] for entry in collector.diagnostics] == [phase, phase]
    assert collector.diagnostics[0]["disposition"] == "parse_error"
    assert collector.diagnostics[1]["disposition"] in {"parsed", "accepted"}


@pytest.mark.asyncio
async def test_real_post_generation_verifier_retry_records_identical_billable_calls():
    from env.gen_helpers.post_generation import async_generate_prompt_simulated_user
    from env.gen_helpers.task_generation import (
        _ProviderCallEvidenceCollector,
        _provider_evidence_phase,
        _provider_evidence_scope,
    )

    provider = _CompletedProviderSequence(
        [
            _provider_response("goal", 7, 3),
            _provider_response("missing placeholder", 7, 3),
            _provider_response("redacted0", 11, 5),
        ]
    )
    collector = _ProviderCallEvidenceCollector(operation_id="matrix-post")
    with _provider_evidence_scope(collector), _provider_evidence_phase(
        "post_generation"
    ):
        await async_generate_prompt_simulated_user(
            "Assistant",
            "Do the action.",
            "Account identifier.",
            {"account_id": "a-1"},
            provider,
            {"model": "generator"},
            2,
            _ProviderMatrixLogger(),
        )

    assert provider.calls == 3
    assert [
        (entry.prompt_tokens, entry.completion_tokens)
        for entry in collector.usage_entries
    ] == [(7, 3), (7, 3), (11, 5)]
    assert [entry["call_id"] for entry in collector.diagnostics] == [
        "matrix-post:1",
        "matrix-post:2",
        "matrix-post:3",
    ]
    assert collector.diagnostics[1]["disposition"] == "verifier_retry"


@pytest.mark.asyncio
async def test_real_provider_exhaustion_and_late_failure_keep_completed_evidence():
    from env.gen_helpers.post_generation import async_generate_prompt_simulated_user
    from env.gen_helpers.task_generation import (
        GenerationFailureException,
        _ProviderCallEvidenceCollector,
        _provider_evidence_phase,
        _provider_evidence_scope,
        async_call_llm,
    )

    exhausted_provider = _CompletedProviderSequence(
        [
            _provider_response("{bad one", 7, 3),
            _provider_response("{bad two", 7, 3),
        ]
    )
    exhausted = _ProviderCallEvidenceCollector(operation_id="matrix-exhausted")
    with pytest.raises(GenerationFailureException), _provider_evidence_scope(
        exhausted
    ), _provider_evidence_phase("planner"):
        await async_call_llm(
            [{"role": "user", "content": "Return planning JSON"}],
            __import__(
                "env.gen_helpers.planner.types", fromlist=["SequencePlanningResult"]
            ).SequencePlanningResult,
            exhausted_provider,
            {"model": "planner"},
            2,
        )
    assert len(exhausted.usage_entries) == 2
    assert [entry["disposition"] for entry in exhausted.diagnostics] == [
        "parse_error",
        "parse_error",
    ]

    late_provider = _CompletedProviderSequence(
        [
            _provider_response("goal", 13, 2),
            RuntimeError("late post-generation failure"),
        ]
    )
    late = _ProviderCallEvidenceCollector(operation_id="matrix-late")
    with pytest.raises(RuntimeError, match="late post-generation"), _provider_evidence_scope(
        late
    ), _provider_evidence_phase("post_generation"):
        await async_generate_prompt_simulated_user(
            "Assistant",
            "Do the action.",
            "Account identifier.",
            {"account_id": "a-1"},
            late_provider,
            {"model": "generator"},
            1,
            _ProviderMatrixLogger(),
        )
    assert [
        (entry.prompt_tokens, entry.completion_tokens)
        for entry in late.usage_entries
    ] == [(13, 2)]
    assert late.diagnostics[0]["disposition"] == "accepted"


@pytest.mark.asyncio
async def test_runtime_adapter_attaches_real_provider_scope_on_exhaustion(monkeypatch):
    from env import generation_planned
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
        build_future_aware_regeneration_runtime,
    )
    from env.gen_helpers.task_generation import async_call_llm

    provider = _CompletedProviderSequence(
        [
            _provider_response("{bad one", 7, 3),
            _provider_response("{bad two", 7, 3),
            _provider_response("{bad three", 7, 3),
        ]
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    requirements, evidence = preflight.planner_inputs(target)
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=provider,
        planner_client=provider,
        critic_client=provider,
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )

    with pytest.raises(RegenerationAdapterFailure) as planner_failure:
        await runtime.planner(
            requirements=requirements,
            evidence=evidence,
            confirmation=False,
            planner_max_retries=0,
        )
    assert len(planner_failure.value.partial_usage) == 3
    assert [
        diagnostic["disposition"]
        for diagnostic in planner_failure.value.partial_diagnostics
    ] == ["parse_error", "parse_error", "parse_error"]

    realization_provider = _CompletedProviderSequence(
        [
            _provider_response("{bad", 9, 4),
            _provider_response(
                json.dumps(
                    {"decision": "pass", "rationale": "completed response"}
                ),
                9,
                4,
            ),
        ]
    )

    async def ordinary_generator(**kwargs):
        await async_call_llm(
            [{"role": "user", "content": "Generate"}],
            SequencePlanningResult,
            realization_provider,
            {"model": "generator"},
            2,
        )
        raise RuntimeError("late realization failure")

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    request = FixedBlueprintGenerationRequest(
        blueprint=preflight.blueprints[target],
        planning_result=_planning_result(),
        planner_evidence=evidence,
        list_sequence_prompt=tuple(evidence.deterministic_filter_guidance),
        sequence_filter_verifier=None,
        operation_sequence_filter=_authority()[-1],
        generation_limit_task=5,
        generation_limit_taskseq=1,
        sequence_attempt=1,
    )
    with pytest.raises(RegenerationAdapterFailure) as realization_failure:
        await runtime.realize(request)
    assert [
        (usage.prompt_tokens, usage.completion_tokens)
        for usage in realization_failure.value.partial_usage
    ] == [(9, 4), (9, 4)]
    assert [
        diagnostic["call_id"]
        for diagnostic in realization_failure.value.partial_diagnostics
    ] == ["operation:4", "operation:5"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "internal_suffix_retry",
        "expected_retry_offset",
        "expected_suffix_starts",
    ),
    [
        (False, 1, [0]),
        (True, 2, [0, 0]),
    ],
)
async def test_post_generation_failure_retries_from_complete_checkpoint(
    monkeypatch,
    internal_suffix_retry,
    expected_retry_offset,
    expected_suffix_starts,
):
    from env import generation_planned
    from env.gen_helpers import generation_postprocess
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )
    from env.gen_helpers.task_generation import async_call_llm

    initial_calls = 0
    suffix_starts: list[int] = []
    verification_indices: list[int] = []
    post_generation_calls = 0
    planned_requests = []
    provider = _CompletedProviderSequence(
        [
            _provider_response(
                json.dumps({"decision": "pass", "rationale": "first"}),
                13,
                2,
            ),
            _provider_response(
                json.dumps({"decision": "pass", "rationale": "second"}),
                17,
                3,
            ),
        ]
    )
    original_generator = generation_planned.async_generate_task_sequence_planned

    monkeypatch.setattr(
        generation_planned,
        "get_logger",
        lambda: _ProviderMatrixLogger(),
    )
    monkeypatch.setattr(
        generation_planned,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [],
    )

    async def initial_state(**_kwargs):
        nonlocal initial_calls
        initial_calls += 1
        return (
            {"records": {"initial": {"ready": True}}},
            {"account_id": "account-1"},
            None,
        )

    async def critic(**_kwargs):
        return SimpleNamespace(
            decision="pass",
            rationale="accepted",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )

    async def suffix(**kwargs):
        suffix_starts.append(kwargs["start_index"])
        if internal_suffix_retry and len(suffix_starts) == 1:
            return ([{"account_id": "invalid"}], [])
        return ([{"account_id": "account-1"}], [])

    async def verify(**kwargs):
        verification_indices.append(kwargs["task_index"])
        if internal_suffix_retry and len(verification_indices) == 1:
            return (
                False,
                None,
                {"reason": "retry the suffix once before post-generation"},
                None,
                None,
                [],
            )
        return (
            True,
            {"records": {"after": {"ready": True}}},
            {NEGATED_CONSTRAINT_KEY: (1, 1)},
            copy.deepcopy(kwargs["user_known"]),
            {},
            [],
        )

    async def post_generation(**_kwargs):
        nonlocal post_generation_calls
        post_generation_calls += 1
        await async_call_llm(
            [{"role": "user", "content": "Generate post-generation prompts"}],
            SequencePlanningResult,
            provider,
            {"model": "generator"},
            1,
        )
        if post_generation_calls == 1:
            raise RuntimeError("post-generation provider failure")
        return (
            [
                {
                    "prompt_simulated_user": "prompt",
                    "prompt_simulated_user_oneround": "one-round",
                }
            ],
            [],
            [{"account_id": "keep"}],
        )

    async def capture_planned_request(**kwargs):
        planned_requests.append(
            (
                kwargs["retry_attempt_offset"],
                kwargs["targeted_realization_checkpoint"],
            )
        )
        if internal_suffix_retry and len(planned_requests) == 1:
            kwargs = {**kwargs, "generation_limit_taskseq": 2}
        return await original_generator(**kwargs)

    monkeypatch.setattr(
        generation_planned,
        "async_generate_initial_state_from_planning_result",
        initial_state,
    )
    monkeypatch.setattr(generation_planned, "async_critique_initial_state", critic)
    monkeypatch.setattr(
        generation_planned,
        "async_generate_user_known_suffix_from_planning_result",
        suffix,
    )
    monkeypatch.setattr(
        generation_planned.future_step_verifier,
        "async_verify_future_aware_step",
        verify,
    )
    monkeypatch.setattr(
        generation_planned,
        "compute_user_known_generation_span_end",
        lambda **kwargs: len(kwargs["actions"]),
    )
    monkeypatch.setattr(
        generation_planned,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["account_id"]}
            for action in kwargs["actions"][kwargs["start_index"] :]
        ],
    )
    monkeypatch.setattr(
        generation_planned,
        "build_progressive_suffix_check",
        lambda *_args, **_kwargs: ([], None),
    )
    monkeypatch.setattr(
        generation_postprocess,
        "async_generate_and_emit_post_generation_info",
        post_generation,
    )
    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        capture_planned_request,
    )

    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=provider,
        planner_client=provider,
        critic_client=provider,
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "accepted"),
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATED", result.reason
    assert initial_calls == 1
    assert suffix_starts == expected_suffix_starts
    assert verification_indices == expected_suffix_starts
    assert post_generation_calls == 2
    assert planned_requests[0] == (0, None)
    retry_offset, retry_checkpoint = planned_requests[1]
    assert retry_offset == expected_retry_offset
    assert retry_checkpoint is not None
    assert retry_checkpoint.next_action_index == 1
    realization_attempts = [
        attempt for attempt in result.attempts if attempt.phase == "realization"
    ]
    assert [attempt.disposition for attempt in realization_attempts] == [
        "REALIZATION_RETRY",
        "ACCEPTED",
    ]
    assert [
        (usage.prompt_tokens, usage.completion_tokens)
        for usage in realization_attempts[0].usage_entries
    ] == [(13, 2)]
    assert [
        diagnostic["call_id"]
        for diagnostic in realization_attempts[0].diagnostics
        if "call_id" in diagnostic
    ] == ["operation:1"]


@pytest.mark.asyncio
async def test_runtime_adapter_uses_one_operation_counter_and_surfaces_success_evidence(
    monkeypatch,
):
    from env import generation_planned
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )
    from env.gen_helpers.task_generation import async_call_llm

    provider = _CompletedProviderSequence(
        [
            *[
                _provider_response(
                    json.dumps(
                        {
                            "decision": "conditional_pass",
                            "rationale": "missing conditions",
                        }
                    ),
                    1,
                    1,
                )
                for _index in range(5)
            ],
            _provider_response(
                json.dumps(
                    {
                        "decision": "reject",
                        "rationale": "first reject",
                        "rejection_witness": {
                            "inherent_contradiction": "first reject",
                            "repairable_by_generated_values": False,
                        },
                    }
                ),
                2,
                1,
            ),
            _provider_response(
                json.dumps({"decision": "pass", "rationale": "confirmation"}),
                3,
                1,
            ),
            _provider_response(
                json.dumps({"decision": "pass", "rationale": "attempt one"}),
                5,
                2,
            ),
            _provider_response(
                json.dumps({"decision": "pass", "rationale": "attempt two"}),
                7,
                3,
            ),
        ]
    )
    realization_calls = 0

    async def ordinary_generator(**kwargs):
        nonlocal realization_calls
        realization_calls += 1
        await async_call_llm(
            [{"role": "user", "content": "Realize"}],
            SequencePlanningResult,
            provider,
            {"model": "generator"},
            1,
        )
        realization = _complete_realization(f"attempt-{realization_calls}")
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    validation_results = iter([(False, "retry"), (True, "accepted")])
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=provider,
        planner_client=provider,
        critic_client=provider,
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: next(validation_results),
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    assert [attempt.disposition for attempt in result.attempts] == [
        "VALID_REJECT",
        "ADMITTED",
        "COMPLETE_VALIDATOR_RETRY",
        "ACCEPTED",
    ]
    call_ids = [
        diagnostic["call_id"]
        for attempt in result.attempts
        for diagnostic in attempt.diagnostics
        if "call_id" in diagnostic
    ]
    assert call_ids == [f"operation:{index}" for index in range(1, 10)]
    assert len(call_ids) == len(set(call_ids))
    assert [
        diagnostic["attempt"]
        for attempt in result.attempts[:2]
        for diagnostic in attempt.diagnostics
        if diagnostic["phase"] == "planner" and "call_id" not in diagnostic
    ] == [1, 2, 3, 4, 5, 6, 1]


@pytest.mark.asyncio
async def test_production_adapter_carries_complete_rejection_feedback_and_attempt_state(
    monkeypatch,
):
    from env import generation_planned
    import env.gen_helpers.targeted_regeneration as targeted_module
    from env.generation_planned import OrdinaryGenerationCheckpoint
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan
    from env.gen_helpers.generation_persistence import CompleteValidationDecision
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )

    ordinary_calls = []
    decision_logs = []

    class DecisionLogger:
        def info(self, message, *args):
            decision_logs.append(message % args if args else message)

    monkeypatch.setattr(
        targeted_module,
        "get_logger",
        lambda: DecisionLogger(),
    )

    async def ordinary_generator(**kwargs):
        ordinary_calls.append(
            {
                "retry_guidance": kwargs.get("targeted_retry_guidance_prompts"),
                "attempt_offset": kwargs.get("retry_attempt_offset"),
                "generation_limit_taskseq": kwargs["generation_limit_taskseq"],
                "seq_seed": kwargs["seq_seed"],
                "checkpoint": kwargs["targeted_realization_checkpoint"],
            }
        )
        realization = _complete_realization(f"attempt-{len(ordinary_calls)}")
        database_history = _ordinary_database_history(realization)
        kwargs["targeted_complete_checkpoint_out"].append(
            OrdinaryGenerationCheckpoint(
                initial_database=database_history[0],
                dependency_parameters=realization.dependency_parameters,
                accepted_user_known_prefix=tuple(realization.user_knowns),
                database_history=tuple(database_history),
                verification_results=tuple(realization.verification_results),
                initial_final_seen={},
                final_seen_history=({},),
                execution_state={"accepted_prefix_length": 1},
                action_return_records=(),
                action_return_history=((),),
                next_action_index=1,
            )
        )
        return (
            database_history,
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    rejected_plan = GenerationValidationPlan()
    rejected_plan.sequence_diagnostics[_target().sequence_id] = {
        "code": "SEMANTIC_REPLAY_MISMATCH",
        "explanation": "replay disagrees",
        "context": {"step_index": 0},
    }
    rejected_plan.sequence_errors[_target().sequence_id] = (
        "VerifierError: ordinary candidate replay failed exactly"
    )
    validation_results = iter(
        [
            CompleteValidationDecision(
                False,
                rejected_plan,
                "Step 0 replay evidence disagrees with the complete run.",
            ),
            CompleteValidationDecision(
                True,
                GenerationValidationPlan(),
                "accepted",
            ),
        ]
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: next(validation_results),
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
    )

    assert result.status == "REGENERATED"
    combined_decision_log = "\n".join(decision_logs)
    assert "phase: complete_validation" in combined_decision_log
    assert "SEMANTIC_REPLAY_MISMATCH" in combined_decision_log
    assert '"step_index": 0' in combined_decision_log
    assert "replay disagrees" in combined_decision_log
    assert "VerifierError: ordinary candidate replay failed exactly" in (
        combined_decision_log
    )
    assert ordinary_calls == [
        {
            "retry_guidance": (),
            "attempt_offset": 0,
            "generation_limit_taskseq": 1,
            "seq_seed": 73,
            "checkpoint": None,
        },
        {
            "retry_guidance": (
                "Step 0 replay evidence disagrees with the complete run.",
            ),
            "attempt_offset": 1,
            "generation_limit_taskseq": 1,
            "seq_seed": 73,
            "checkpoint": ordinary_calls[1]["checkpoint"],
        },
    ]
    resumed_checkpoint = ordinary_calls[1]["checkpoint"]
    assert type(resumed_checkpoint) is OrdinaryGenerationCheckpoint
    assert resumed_checkpoint.next_action_index == 0
    assert resumed_checkpoint.initial_database == {
        "records": {"attempt-1": {"ready": True}}
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure_stage", "guidance"),
    [
        (
            "initial_state",
            ("Initial database must satisfy the sealed sequence conditions.",),
        ),
        (
            "user_known_suffix",
            ("Regenerate the failed suffix with a valid account binding.",),
        ),
    ],
)
async def test_production_adapter_carries_ordinary_failure_retry_state(
    monkeypatch, failure_stage, guidance
):
    from env import generation_planned
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
    )
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )

    ordinary_calls = []
    checkpoint = OrdinaryGenerationCheckpoint(
        initial_database={"state": "fixed"},
        dependency_parameters={},
        accepted_user_known_prefix=(),
        database_history=({"state": "fixed"},),
        verification_results=(),
        initial_final_seen={},
        final_seen_history=(),
        execution_state={"accepted_prefix_length": 0},
        action_return_records=(),
        action_return_history=(),
        next_action_index=0,
    )

    async def ordinary_generator(**kwargs):
        ordinary_calls.append(
            {
                "retry_guidance": kwargs["targeted_retry_guidance_prompts"],
                "attempt_offset": kwargs["retry_attempt_offset"],
                "generation_limit_taskseq": kwargs["generation_limit_taskseq"],
                "seq_seed": kwargs["seq_seed"],
                "checkpoint": kwargs["targeted_realization_checkpoint"],
            }
        )
        if len(ordinary_calls) == 1:
            kwargs["targeted_retry_outcome_out"].append(
                OrdinaryGenerationRetryOutcome(
                    directive=OrdinaryGenerationRetryDirective(
                        stage=failure_stage,
                        guidance_prompts=guidance,
                        next_attempt_offset=1,
                    ),
                    checkpoint=(
                        checkpoint
                        if failure_stage == "user_known_suffix"
                        else None
                    ),
                    failed_index=(
                        0 if failure_stage == "user_known_suffix" else None
                    ),
                )
            )
            if failure_stage == "user_known_suffix":
                return [{"state": "fixed"}], {}, [], [], [], [], []
            return [], {}, [], [], [], [], []
        realization = _complete_realization("ordinary-retry")
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "accepted"),
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATED"
    assert ordinary_calls == [
        {
            "retry_guidance": (),
            "attempt_offset": 0,
            "generation_limit_taskseq": 1,
            "seq_seed": 73,
            "checkpoint": None,
        },
        {
            "retry_guidance": guidance,
            "attempt_offset": 1,
            "generation_limit_taskseq": 1,
            "seq_seed": 73,
            "checkpoint": (
                checkpoint
                if failure_stage == "user_known_suffix"
                else None
            ),
        },
    ]
    realization_attempts = [
        attempt for attempt in result.attempts if attempt.phase == "realization"
    ]
    assert [attempt.disposition for attempt in realization_attempts] == [
        "PARTIAL_REALIZATION_RETRY",
        "ACCEPTED",
    ]


@pytest.mark.asyncio
async def test_controller_advances_ordinary_offset_after_malformed_return():
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        regenerate_fixed_blueprint,
    )

    ordinary_offsets = []

    async def realize(request):
        ordinary_offsets.append(request.ordinary_attempt_offset)
        if len(ordinary_offsets) == 1:
            return replace(_complete_realization(), initial_databases=[])
        return _complete_realization("offset-retry")

    runtime = FutureAwareRegenerationRuntime(
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
        realize=realize,
        complete_validator=lambda *_args: (True, "accepted"),
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATED"
    assert ordinary_offsets == [0, 1]


@pytest.mark.asyncio
async def test_inconsistent_partial_checkpoint_fails_closed_as_partial_evidence(
    monkeypatch,
):
    from env import generation_planned
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
    )
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
    )

    checkpoint = OrdinaryGenerationCheckpoint(
        initial_database={"state": "fixed"},
        dependency_parameters={"binding": "fixed"},
        accepted_user_known_prefix=(),
        database_history=({"state": "fixed"},),
        verification_results=(),
        initial_final_seen={},
        final_seen_history=(),
        execution_state={"accepted_prefix_length": 0},
        action_return_records=(),
        action_return_history=(),
        next_action_index=0,
    )

    async def ordinary_generator(**kwargs):
        kwargs["targeted_retry_outcome_out"].append(
            OrdinaryGenerationRetryOutcome(
                directive=OrdinaryGenerationRetryDirective(
                    stage="user_known_suffix",
                    guidance_prompts=("Repair only the failed suffix.",),
                    next_attempt_offset=1,
                ),
                checkpoint=checkpoint,
                failed_index=0,
            )
        )
        return [
            {"state": "different"}
        ], {"binding": "fixed"}, [], [], [], [], []

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    _requirements, evidence = preflight.planner_inputs(target)
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: pytest.fail("must not validate")
    )

    with pytest.raises(
        RegenerationAdapterFailure,
        match="inconsistent partial checkpoint",
    ):
        await runtime.realize(
            FixedBlueprintGenerationRequest(
                blueprint=preflight.blueprints[target],
                planning_result=_planning_result(),
                planner_evidence=evidence,
                list_sequence_prompt=tuple(
                    evidence.deterministic_filter_guidance
                ),
                sequence_filter_verifier=None,
                operation_sequence_filter=SimpleNamespace(
                    filter_task_sequence=lambda *_args: (True, [], None, [])
                ),
                generation_limit_task=1,
                generation_limit_taskseq=1,
                sequence_attempt=1,
            )
        )


@pytest.mark.asyncio
async def test_explicit_initial_state_escalation_is_justified_distinct_and_budgeted():
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        OrdinaryGenerationRetryDirective,
        OrdinaryInitialStateEscalationEvidence,
    )
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        RetryablePartialRealization,
        regenerate_fixed_blueprint,
    )

    checkpoint = OrdinaryGenerationCheckpoint(
        initial_database={"state": "fixed"},
        dependency_parameters={},
        accepted_user_known_prefix=(),
        database_history=({"state": "fixed"},),
        verification_results=(),
        initial_final_seen={},
        final_seen_history=(),
        execution_state={"accepted_prefix_length": 0},
        action_return_records=(),
        action_return_history=(),
        next_action_index=0,
    )
    requests = []

    async def realize(request):
        requests.append(request)
        if len(requests) == 1:
            directive = OrdinaryGenerationRetryDirective(
                stage="initial_state",
                guidance_prompts=("Regenerate the initial purchase state.",),
                next_attempt_offset=1,
            )
            escalation_evidence = OrdinaryInitialStateEscalationEvidence(
                failure_category="state_only_constraint_mismatch",
                action_index=0,
                action="update_refund",
                reason=(
                    "Validated suffix evidence proves the frozen order is "
                    "absent from the initial state."
                ),
            )
            return RetryablePartialRealization(
                checkpoint=checkpoint,
                failed_index=0,
                directive=directive,
                initial_state_escalation_evidence=escalation_evidence,
            )
        return _complete_realization("escalated")

    runtime = FutureAwareRegenerationRuntime(
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
        realize=realize,
        complete_validator=lambda *_args: (True, "accepted"),
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATED"
    realization_attempts = [
        attempt for attempt in result.attempts
        if attempt.phase == "realization"
    ]
    assert [attempt.attempt for attempt in realization_attempts] == [1, 2]
    assert realization_attempts[0].disposition == (
        "INITIAL_STATE_ESCALATION_RETRY"
    )
    assert realization_attempts[0].diagnostics[-1] == {
        "phase": "realization_control",
        "disposition": "initial_state_escalation",
        "reason": (
            "Validated suffix evidence proves the frozen order is absent "
            "from the initial state."
        ),
    }
    assert requests[1].realization_checkpoint is None
    assert requests[1].ordinary_attempt_offset == 1


@pytest.mark.asyncio
async def test_controller_retry_outcome_accessor_is_total_and_fail_closed():
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        regenerate_fixed_blueprint,
    )

    class ExplodingRetryOutcomeFailure(RuntimeError):
        malformed_evidence = False
        partial_usage = ()
        partial_diagnostics = ()

        @property
        def retry_outcome(self):
            raise RuntimeError("retry_outcome accessor exploded")

    async def realize(_request):
        raise ExplodingRetryOutcomeFailure("ordinary realization failed")

    runtime = FutureAwareRegenerationRuntime(
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
        realize=realize,
        complete_validator=lambda *_args: pytest.fail("must not validate"),
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == "realization"]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(attempts) == 5
    assert all(item.disposition == "MALFORMED_REALIZATION_RETRY" for item in attempts)
    assert all(
        len(item.diagnostics) == 1
        and item.diagnostics[0]["phase"] == "evidence_validation"
        and "retry_outcome" in item.diagnostics[0]["error"]
        for item in attempts
    )


@pytest.mark.asyncio
async def test_adapter_malformed_retry_outcome_cannot_escape_failure_construction(
    monkeypatch,
):
    from env import generation_planned
    from env.generation_planned import (
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
    )
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
    )

    async def ordinary_generator(**kwargs):
        for offset in (1, 2):
            kwargs["targeted_retry_outcome_out"].append(
                OrdinaryGenerationRetryOutcome(
                    directive=OrdinaryGenerationRetryDirective(
                        stage="initial_state",
                        guidance_prompts=("Repair the initial state.",),
                        next_attempt_offset=offset,
                    ),
                )
            )
        raise RuntimeError("ordinary generator failed")

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    _requirements, evidence = preflight.planner_inputs(target)
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: pytest.fail("must not validate")
    )
    request = FixedBlueprintGenerationRequest(
        blueprint=preflight.blueprints[target],
        planning_result=_planning_result(),
        planner_evidence=evidence,
        list_sequence_prompt=tuple(evidence.deterministic_filter_guidance),
        sequence_filter_verifier=None,
        operation_sequence_filter=SimpleNamespace(
            filter_task_sequence=lambda *_args: (True, [], None, [])
        ),
        generation_limit_task=5,
        generation_limit_taskseq=1,
        sequence_attempt=1,
    )

    with pytest.raises(RegenerationAdapterFailure) as failure:
        await runtime.realize(request)

    assert failure.value.retry_outcome is None
    assert failure.value.malformed_evidence is True
    evidence_diagnostics = [
        item
        for item in failure.value.partial_diagnostics
        if item["phase"] == "evidence_validation"
    ]
    assert len(evidence_diagnostics) == 1
    assert "retry outcome" in evidence_diagnostics[0]["error"]


@pytest.mark.asyncio
async def test_three_step_production_adapter_retries_late_malformation_and_validates_complete_payload(
    monkeypatch,
):
    from env import generation_planned
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRealization,
        FrozenSequenceBlueprint,
        _new_preflight,
        _ready_reconstruction,
        _sequence_filter_assertion,
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )
    from env.helpers.types import Dep

    actions = ("first_action", "middle_action", "final_action")
    dependencies: dict[str, Dep] = {action: None for action in actions}
    run_args = copy.deepcopy(_authority()[2])
    run_args["num_tasks_in_single_sequence"] = 3
    sequence_identity = build_sequence_identity(
        list(actions), dependencies, [{}, {}, {}], [1, 1, 1]
    )
    blueprint = FrozenSequenceBlueprint(
        sequence_id="2",
        sequence_seed=73,
        actions=actions,
        action_parameters={action: () for action in actions},
        original_dependencies=dependencies,
        expanded_dependencies=dependencies,
        enriched_dependencies=dependencies,
        expected_successes=(True, True, True),
        constraint_action_labels=(-1, -1, -1),
        constraint_assignments=((), (), ()),
        generation_type="future_aware",
        run_args=run_args,
        sequence_identity=sequence_identity,
    )
    _base_target, base_preflight = _ready_fixed_preflight()
    requirements, evidence = base_preflight.planner_inputs(_base_target)
    target = _target(run_args=run_args)
    class ThreeStepFilter:
        def filter_task_sequence(self, *_args):
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                None,
                [],
            )

    sequence_filter = ThreeStepFilter()
    assert evidence.deterministic_filter_guidance == [
        "Preserve ordinary sequence guidance."
    ]
    sequence_filter_template = copy.deepcopy(sequence_filter)
    _guidance, _verifier, fingerprint = _sequence_filter_assertion(
        sequence_filter_template, blueprint
    )
    reconstruction = _ready_reconstruction(
        blueprint=blueprint,
        planner_requirements=requirements,
        planner_evidence=evidence,
    )
    released_blueprint = reconstruction.blueprint
    assert released_blueprint is not None
    preflight = _new_preflight(
        status="READY",
        results={target: reconstruction},
        blueprints={target: released_blueprint},
        sequence_filter_templates={target: sequence_filter_template},
        sequence_filter_fingerprints={target: fingerprint},
    )
    ordinary_calls = []

    def three_step_realization(*, malformed_final_step):
        post_generation_info = [
            {
                "prompt_simulated_user": f"prompt-{index}",
                "prompt_simulated_user_oneround": f"one-round-{index}",
            }
            for index in range(3)
        ]
        if malformed_final_step:
            post_generation_info[2].pop("prompt_simulated_user_oneround")
        return FixedBlueprintRealization(
            initial_databases=[{"records": {"ready": True}}],
            dependency_parameters={},
            user_knowns=[
                {"step": "first"},
                {"step": "middle"},
                {"step": "final"},
            ],
            post_generation_info=post_generation_info,
            verification_results=[True, True, True],
            usage_entries=[],
            redaction_plan_info=[
                {"step": "keep-first"},
                {"step": "keep-middle"},
                {"step": "keep-final"},
            ],
        )

    async def ordinary_generator(**kwargs):
        ordinary_calls.append(kwargs)
        realization = three_step_realization(
            malformed_final_step=len(ordinary_calls) == 1
        )
        database_history = _ordinary_database_history(
            realization, action_count=3
        )
        _publish_complete_checkpoint(
            kwargs,
            realization,
            action_count=3,
            database_history=database_history,
        )
        return (
            database_history,
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    validated_payloads = []

    def complete_validator(task, task_info):
        validated_payloads.append((task, task_info))
        assert task[GEN_KEYS.USER_GOAL_LIST] == list(actions)
        assert task[GEN_KEYS.USER_KNOWN_LIST][2] == {"step": "final"}
        assert task[GEN_KEYS.SIMULATED_USER_PROMPT_LIST][2] == "prompt-2"
        assert task_info[GEN_KEYS.USER_KNOWN_REDACTION_PLAN_LIST][2] == {
            "step": "keep-final"
        }
        assert len(task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST]) == 3
        return True, "accepted"

    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=complete_validator,
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATED"
    assert len(ordinary_calls) == 2
    assert [
        call["retry_attempt_offset"] for call in ordinary_calls
    ] == [0, 1]
    assert [
        call["generation_limit_taskseq"] for call in ordinary_calls
    ] == [1, 1]
    assert [call["seq_seed"] for call in ordinary_calls] == [73, 73]
    assert [
        attempt.disposition
        for attempt in result.attempts
        if attempt.phase == "realization"
    ] == ["REALIZATION_RETRY", "ACCEPTED"]
    assert len(validated_payloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("overlap", [False, True], ids=["sequential", "concurrent"])
async def test_same_production_runtime_reuse_has_operation_local_provider_evidence(
    monkeypatch, overlap
):
    from env import generation_planned
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )
    from env.gen_helpers.task_generation import async_call_llm

    class ReusedRuntimeProvider:
        def __init__(self):
            self.calls = 0
            self.model_name = "reuse-model"
            self.provider = "reuse-provider"
            self.planner_arrivals = 0
            self.release_planners = asyncio.Event()

        async def complete_result(self, **_kwargs):
            self.calls += 1
            call_number = self.calls
            if overlap and call_number <= 2:
                self.planner_arrivals += 1
                if self.planner_arrivals == 2:
                    self.release_planners.set()
                await self.release_planners.wait()
            return SimpleNamespace(
                text=json.dumps(
                    {"decision": "pass", "rationale": f"call {call_number}"}
                ),
                usage={
                    "prompt_tokens": call_number,
                    "completion_tokens": 1,
                    "total_tokens": call_number + 1,
                },
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=call_number,
                completion_tokens=1,
                total_tokens=call_number + 1,
                finish_reason="stop",
            )

    provider = ReusedRuntimeProvider()

    async def ordinary_generator(**kwargs):
        await async_call_llm(
            [{"role": "user", "content": "Realize"}],
            SequencePlanningResult,
            provider,
            {"model": "generator"},
            1,
        )
        realization = _complete_realization()
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=provider,
        planner_client=provider,
        critic_client=provider,
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "accepted"),
    )

    async def run_operation():
        target, preflight = _ready_fixed_preflight()
        return await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )

    if overlap:
        results = await asyncio.gather(run_operation(), run_operation())
    else:
        results = [await run_operation(), await run_operation()]

    assert [result.status for result in results] == ["REGENERATED", "REGENERATED"]
    operation_tokens = []
    for result in results:
        call_ids = [
            diagnostic["call_id"]
            for attempt in result.attempts
            for diagnostic in attempt.diagnostics
            if "call_id" in diagnostic
        ]
        assert call_ids == ["operation:1", "operation:2"]
        tokens = [
            usage.prompt_tokens
            for attempt in result.attempts
            for usage in attempt.usage_entries
            if hasattr(usage, "prompt_tokens")
        ]
        assert len(tokens) == 2
        operation_tokens.append(set(tokens))
    assert operation_tokens[0].isdisjoint(operation_tokens[1])
    assert operation_tokens[0] | operation_tokens[1] == {1, 2, 3, 4}


@pytest.mark.asyncio
async def test_same_production_runtime_cancellation_does_not_leak_provider_evidence(
    monkeypatch,
):
    from env import generation_planned
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
        regenerate_fixed_blueprint,
    )
    from env.gen_helpers.task_generation import async_call_llm

    class CancellationProvider:
        def __init__(self):
            self.calls = 0
            self.model_name = "cancel-model"
            self.provider = "cancel-provider"
            self.first_started = asyncio.Event()

        async def complete_result(self, **_kwargs):
            self.calls += 1
            call_number = self.calls
            if call_number == 1:
                self.first_started.set()
                await asyncio.Event().wait()
            return SimpleNamespace(
                text=json.dumps(
                    {"decision": "pass", "rationale": f"call {call_number}"}
                ),
                usage={
                    "prompt_tokens": call_number,
                    "completion_tokens": 1,
                    "total_tokens": call_number + 1,
                },
                model=self.model_name,
                provider=self.provider,
                prompt_tokens=call_number,
                completion_tokens=1,
                total_tokens=call_number + 1,
                finish_reason="stop",
            )

    provider = CancellationProvider()

    async def ordinary_generator(**kwargs):
        await async_call_llm(
            [{"role": "user", "content": "Realize"}],
            SequencePlanningResult,
            provider,
            {"model": "generator"},
            1,
        )
        realization = _complete_realization()
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=provider,
        planner_client=provider,
        critic_client=provider,
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "accepted"),
    )

    async def run_operation():
        target, preflight = _ready_fixed_preflight()
        return await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )

    cancelled_operation = asyncio.create_task(run_operation())
    await provider.first_started.wait()
    surviving_result = await run_operation()
    cancelled_operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_operation

    assert surviving_result.status == "REGENERATED"
    surviving_call_ids = [
        diagnostic["call_id"]
        for attempt in surviving_result.attempts
        for diagnostic in attempt.diagnostics
        if "call_id" in diagnostic
    ]
    assert surviving_call_ids == ["operation:1", "operation:2"]
    surviving_tokens = [
        usage.prompt_tokens
        for attempt in surviving_result.attempts
        for usage in attempt.usage_entries
        if hasattr(usage, "prompt_tokens")
    ]
    assert surviving_tokens == [2, 3]


@pytest.mark.asyncio
async def test_controller_capture_cancellation_returns_canonical_attempt_evidence():
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintPlannerAdmission,
        regenerate_fixed_blueprint,
    )

    target, preflight = _ready_fixed_preflight()
    planner_usage = _canonical_test_usage(
        "planner", prompt_tokens=19, completion_tokens=3
    )
    started = asyncio.Event()

    async def blocked_realize(_request):
        started.set()
        await asyncio.Event().wait()

    async def planner(**_kwargs):
        planning_result = _planning_result()
        return FixedBlueprintPlannerAdmission(
            admission=BlueprintAdmissibilityDecision(
                admitted=True,
                planning_result=planning_result,
                validator_errors=[],
                usage_entries=[planner_usage],
            )
        )

    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [],
    )
    runtime = replace(runtime, planner=planner, realize=blocked_realize)
    operation = asyncio.create_task(
        regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
            capture_cancellation=True,
        )
    )
    await started.wait()

    operation.cancel()
    result = await operation

    assert result.status == "CANCELLED"
    assert [attempt.phase for attempt in result.attempts] == [
        "planner",
        "realization",
    ]
    assert result.attempts[0].usage_entries == (planner_usage,)
    assert result.attempts[1].disposition == "CANCELLED"


@pytest.mark.asyncio
async def test_complete_validator_cancellation_drains_thread_and_preserves_realization_evidence():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    target, preflight = _ready_fixed_preflight()
    usage = _canonical_test_usage(
        "validator-cancel", prompt_tokens=23, completion_tokens=5
    )
    realization = replace(_complete_realization(), usage_entries=[usage])
    started = threading.Event()
    release = threading.Event()

    def blocking_complete_validator(_task, _task_info):
        started.set()
        assert release.wait(timeout=2)
        return True, "accepted"

    runtime = replace(
        _fixed_blueprint_runtime([_planning_result()], [realization]),
        complete_validator=blocking_complete_validator,
    )
    operation = asyncio.create_task(
        regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
            capture_cancellation=True,
        )
    )
    assert await asyncio.to_thread(started.wait, 1)

    operation.cancel()
    await asyncio.sleep(0)
    assert operation.done() is False
    release.set()
    result = await operation

    assert result.status == "CANCELLED"
    realization_attempt = result.attempts[-1]
    assert realization_attempt.phase == "realization"
    assert realization_attempt.disposition == "CANCELLED"
    assert realization_attempt.usage_entries == (usage,)


@pytest.mark.asyncio
async def test_cumulative_acceptance_cancellation_drains_mutation_and_preserves_evidence(
    tmp_path,
):
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        regenerate_fixed_blueprint,
    )

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    started = threading.Event()
    release = threading.Event()

    def blocking_plan_builder(view):
        started.set()
        assert release.wait(timeout=2)
        return plan_builder(view)

    acceptance = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=blocking_plan_builder,
    )
    usage = _canonical_test_usage(
        "acceptance-cancel", prompt_tokens=29, completion_tokens=7
    )
    realization = replace(
        _complete_realization("cancelled-acceptance"), usage_entries=[usage]
    )
    runtime = _fixed_blueprint_runtime(
        [_planning_result()],
        [realization],
        validation_results=[(True, "accepted")],
    )
    operation = asyncio.create_task(
        regenerate_fixed_blueprint(
            preflight=preflight,
            target=targets["2"],
            runtime_factory=lambda: runtime,
            regeneration_limit_taskseq_multiplier=1,
            run_acceptance=acceptance,
            capture_cancellation=True,
        )
    )
    assert await asyncio.to_thread(started.wait, 1)

    operation.cancel()
    await asyncio.sleep(0)
    assert operation.done() is False
    release.set()
    result = await operation
    accepted_at_return = acceptance.accepted_candidates
    await asyncio.sleep(0.01)

    assert result.status == "CANCELLED"
    assert result.attempts[-1].disposition == "CANCELLED"
    assert result.attempts[-1].usage_entries == (usage,)
    assert accepted_at_return == acceptance.accepted_candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("process_control", ["cancelled", "base_exception"])
async def test_production_controller_child_process_control_drains_peer_before_real_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    process_control: str,
):
    import env.generation as generation
    import env.gen_helpers.targeted_regeneration as targeted
    import run_generation

    class PipelineStop(BaseException):
        pass

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    acceptance = targeted.CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    args, parser, arg_groups, _sensitive = run_generation.parse_generation_args(
        [
            "--generation_type",
            "future_aware",
            "--diagnostics_dir",
            str(tmp_path),
            "--disable_display_dry_run_report",
        ]
    )
    source = generation._TargetedRegenerationSource(
        args=args,
        parser=parser,
        arg_groups=arg_groups,
        directory_handles=None,
        source_snapshot=snapshot,
        source_plan=source_plan,
        sequence_ids=("2", "3"),
        targets=(targets["2"], targets["3"]),
        context=generation._TargetedRuntimeContext(
            authority=object(),
            database_filter=None,
            prompting_static_info=("Assistant",),
            prompting_constructed_info=(),
            verification_static_info=(),
        ),
        acceptance=acceptance,
    )
    constructors_ready = asyncio.Event()
    peer_started = asyncio.Event()
    peer_finished = asyncio.Event()
    close_calls: list[str] = []
    constructor_count = 0

    class Handler:
        def __init__(self, label: str):
            self.label = label

        async def close(self):
            close_calls.append(self.label)

    async def build_handlers(_args):
        nonlocal constructor_count
        index = constructor_count
        constructor_count += 1
        if constructor_count == 2:
            constructors_ready.set()
        await constructors_ready.wait()
        if index == 0:
            await peer_started.wait()
            if process_control == "cancelled":
                raise asyncio.CancelledError()
            raise PipelineStop("child process control")
        return (
            Handler("peer-primary"),
            Handler("peer-planner"),
            Handler("peer-critic"),
        )

    async def blocked_planner(**_kwargs):
        peer_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            peer_finished.set()

    async def unreachable_realize(_request):
        raise AssertionError("realization must not start while planner is blocked")

    runtime = targeted.FutureAwareRegenerationRuntime(
        planner=blocked_planner,
        realize=unreachable_realize,
        complete_validator=lambda *_args: (True, "accepted"),
    )
    monkeypatch.setattr(
        generation, "_build_targeted_regeneration_handlers", build_handlers
    )
    monkeypatch.setattr(
        targeted,
        "build_future_aware_regeneration_runtime",
        lambda **_kwargs: runtime,
    )
    monkeypatch.setattr(
        generation,
        "_discover_targeted_regeneration_source_sync",
        lambda _row: source,
    )
    monkeypatch.setattr(
        generation,
        "_prepare_targeted_regeneration_source_sync",
        lambda discovered: discovered,
    )
    monkeypatch.setattr(
        generation,
        "_aggregate_targeted_regeneration_preflight_sync",
        lambda _sources: preflight,
    )
    expected = asyncio.CancelledError if process_control == "cancelled" else PipelineStop
    operation_id = f"child-control-{process_control}"

    with pytest.raises(expected):
        await generation.run_generation_targeted_regeneration_batch(
            [(args, parser, arg_groups)],
            max_concurrent=2,
            operation_id=operation_id,
        )

    assert peer_finished.is_set()
    assert close_calls == ["peer-primary", "peer-planner", "peer-critic"]
    diagnostic_files = list(
        (
            tmp_path
            / "targeted_regeneration"
            / "diagnostics"
            / operation_id
        ).glob("*.json")
    )
    assert len(diagnostic_files) == 1
    assert (
        tmp_path
        / "targeted_regeneration"
        / "costs"
        / "records"
        / f"{operation_id}.json"
    ).exists()


@pytest.mark.asyncio
async def test_preflight_filter_is_opaque_and_factory_mutation_cannot_change_runtime_semantics():
    from env.gen_helpers.targeted_regeneration import (
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    original_verifier = SimpleNamespace(label="original")
    substitute_verifier = SimpleNamespace(label="substitute")

    class MutableFilter:
        def __init__(self):
            self.mode = "original"

        def filter_task_sequence(self, *_args):
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                (
                    original_verifier
                    if self.mode == "original"
                    else substitute_verifier
                ),
                [],
            )

    source_filter = MutableFilter()
    target = _target()
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(sequence_filter=source_filter)}
    )
    calls = []
    factory_arguments = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()], calls=calls
    )

    def runtime_factory(*args):
        factory_arguments.append(args)
        source_filter.mode = "substitute"
        if args:
            args[0].mode = "substitute"
        return runtime

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATED"
    assert factory_arguments == [()]
    assert not hasattr(preflight, "sequence_filter")
    request = next(payload for kind, payload in calls if kind == "realize")
    assert request.sequence_filter_verifier.label == "original"
    runtime_filter = request.operation_sequence_filter
    assert runtime_filter is not source_filter
    assert runtime_filter.filter_task_sequence(
        [ACTION], [{NEGATED_CONSTRAINT_KEY: 1}], [0], [-1]
    )[2].label == "original"


@pytest.mark.asyncio
async def test_runtime_boundary_revalidation_rejects_global_filter_semantic_mutation(
    monkeypatch,
):
    from env.gen_helpers.targeted_regeneration import (
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    class RevalidatedFilter:
        def filter_task_sequence(self, *_args):
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                None,
                [],
            )

    source_filter = RevalidatedFilter()
    target = _target()
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(sequence_filter=source_filter)}
    )
    calls = []
    factory_arguments = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()], calls=calls
    )

    def runtime_factory(*args):
        factory_arguments.append(args)
        monkeypatch.setattr(
            RevalidatedFilter,
            "filter_task_sequence",
            lambda self, *_values: (
                True,
                ["Preserve ordinary sequence guidance."],
                object(),
                [],
            ),
        )
        return runtime

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=runtime_factory,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert factory_arguments == [()]
    assert "fingerprint" in result.reason
    assert not [kind for kind, _payload in calls if kind in {"planner", "realize"}]


@pytest.mark.asyncio
async def test_runtime_boundary_revalidation_binds_partial_verifier_arguments():
    from env.gen_helpers.sequence_filter.base import (
        SequenceFilterVerifier,
        SequenceFilterVerifierSpec,
    )
    from env.gen_helpers.targeted_regeneration import (
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    def threshold_verifier(_database, _dep_params, *, threshold):
        return threshold == 1

    class PartialFilter:
        threshold = 1

        def filter_task_sequence(self, *_args):
            verifier = SequenceFilterVerifier(
                [
                    SequenceFilterVerifierSpec(
                        "PartialFilter.filter_task_sequence",
                        "Preserve ordinary sequence guidance.",
                        [
                            functools.partial(
                                threshold_verifier,
                                threshold=PartialFilter.threshold,
                            )
                        ],
                    )
                ]
            )
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                verifier,
                [],
            )

    target = _target()
    preflight = preflight_frozen_blueprints(
        {target: lambda: _preflight_authority(sequence_filter=PartialFilter())}
    )
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [_complete_realization()], calls=calls
    )

    def runtime_factory():
        PartialFilter.threshold = 2
        return runtime

    try:
        result = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=runtime_factory,
        )
    finally:
        PartialFilter.threshold = 1

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "fingerprint" in result.reason
    assert not [kind for kind, _payload in calls if kind in {"planner", "realize"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_kind", ["global", "class"])
async def test_runtime_revalidation_rejects_referenced_state_mutated_by_planner(
    policy_kind,
):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    verifier = (
        _referenced_global_verifier
        if policy_kind == "global"
        else _referenced_class_verifier
    )

    class ReferencedStateFilter:
        def filter_task_sequence(self, *_args):
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                verifier,
                [],
            )

    target = _target()
    preflight = preflight_frozen_blueprints(
        {
            target: lambda: _preflight_authority(
                sequence_filter=ReferencedStateFilter()
            )
        }
    )
    calls = []

    async def planner(**_kwargs):
        calls.append("planner")
        if policy_kind == "global":
            _REFERENCED_GLOBAL_POLICY["allow"] = False
        else:
            _ReferencedClassPolicy.state["allow"] = False
        planning_result = _planning_result()
        return BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=planning_result,
            validator_errors=[],
            usage_entries=[],
        )

    async def realize(_request):
        calls.append("realize")
        return _complete_realization()

    runtime = FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=lambda *_args: True,
    )
    try:
        result = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
        )
    finally:
        _REFERENCED_GLOBAL_POLICY["allow"] = True
        _ReferencedClassPolicy.state["allow"] = True

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert "fingerprint" in result.reason
    assert calls == ["planner"]


@pytest.mark.asyncio
async def test_realization_guard_rejects_referenced_verifier_state_mutated_mid_attempt():
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    class ReferencedVerifierFilter:
        def filter_task_sequence(self, *_args):
            return (
                True,
                ["Preserve ordinary sequence guidance."],
                _referenced_global_verifier,
                [],
            )

    target = _target()
    preflight = preflight_frozen_blueprints(
        {
            target: lambda: _preflight_authority(
                sequence_filter=ReferencedVerifierFilter()
            )
        }
    )
    calls = []

    async def planner(**_kwargs):
        planning_result = _planning_result()
        return BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=planning_result,
            validator_errors=[],
            usage_entries=[],
        )

    async def realize(request):
        calls.append("realize")
        _REFERENCED_GLOBAL_POLICY["allow"] = False
        assert request.sequence_filter_verifier is not None
        request.sequence_filter_verifier(None, {})
        return _complete_realization()

    def complete_validator(*_args):
        calls.append("validate")
        return True

    runtime = FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=complete_validator,
    )
    try:
        result = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
            regeneration_limit_taskseq_multiplier=1,
        )
    finally:
        _REFERENCED_GLOBAL_POLICY["allow"] = True

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert calls == ["realize"]
    assert result.attempts[-1].disposition == "REALIZATION_RETRY"


@pytest.mark.asyncio
async def test_real_base_dispatch_guard_rejects_mid_realization_class_callable_replacement(
    monkeypatch,
):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )
    from env.gen_helpers.verification.progressive_suffix import (
        build_progressive_suffix_check,
    )

    def verifier_true(database, dep_params):
        del database, dep_params
        return True

    def verifier_false(database, dep_params):
        del database, dep_params
        return False

    class BaseDispatchFilter(TaskSequenceFilter):
        @property
        def list_filter_sequence(self):
            return [self.policy]

        @property
        def list_filter_single(self):
            return []

        def policy(self, **_kwargs):
            return (
                True,
                "Preserve ordinary sequence guidance.",
                verifier_true,
            )

    target = _target()
    preflight = preflight_frozen_blueprints(
        {
            target: lambda: _preflight_authority(
                sequence_filter=BaseDispatchFilter()
            )
        }
    )
    calls = []

    async def planner(**_kwargs):
        planning_result = _planning_result()
        return BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=planning_result,
            validator_errors=[],
            usage_entries=[],
        )

    async def realize(request):
        calls.append("realize")

        def replacement_policy(self, **_kwargs):
            return (
                True,
                "Preserve ordinary sequence guidance.",
                verifier_false,
            )

        monkeypatch.setattr(BaseDispatchFilter, "policy", replacement_policy)
        from env.gen_helpers.targeted_regeneration import _semantic_fingerprint

        assert (
            _semantic_fingerprint(
                request.operation_sequence_filter._delegate.filter_task_sequence
            )
            == request.operation_sequence_filter._method_fingerprint
        )
        _prompts, verifier = build_progressive_suffix_check(
            request.operation_sequence_filter,
            [ACTION],
            [{NEGATED_CONSTRAINT_KEY: 1}],
            [0],
            [-1],
            next_action_index=0,
        )
        assert verifier is not None
        calls.append(verifier(None, {}))
        return _complete_realization()

    def complete_validator(*_args):
        calls.append("validate")
        return True

    runtime = FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=complete_validator,
    )
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert calls == ["realize"]
    assert result.attempts[-1].disposition == "REALIZATION_RETRY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation_kind",
    [
        "method_after_realize",
        "list_filter_after_realize",
        "global_after_realize",
        "class_after_realize",
        "method_in_validator",
    ],
)
async def test_late_filter_authority_drift_fails_unavailable_with_attempt_evidence(
    monkeypatch, mutation_kind
):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        preflight_frozen_blueprints,
        regenerate_fixed_blueprint,
    )

    def verifier_true(database, dep_params):
        del database, dep_params
        return True

    def verifier_false(database, dep_params):
        del database, dep_params
        return False

    selected_verifier = (
        _referenced_global_verifier
        if mutation_kind == "global_after_realize"
        else (
            _referenced_class_verifier
            if mutation_kind == "class_after_realize"
            else verifier_true
        )
    )

    class LateDispatchFilter(TaskSequenceFilter):
        @property
        def list_filter_sequence(self):
            return [self.policy]

        @property
        def list_filter_single(self):
            return []

        def policy(self, **_kwargs):
            return (
                True,
                "Preserve ordinary sequence guidance.",
                selected_verifier,
            )

        def alternate_policy(self, **_kwargs):
            return (
                True,
                "Preserve ordinary sequence guidance.",
                verifier_false,
            )

    def mutate_authority():
        if mutation_kind in {"method_after_realize", "method_in_validator"}:
            monkeypatch.setattr(
                LateDispatchFilter,
                "policy",
                LateDispatchFilter.alternate_policy,
            )
        elif mutation_kind == "list_filter_after_realize":
            monkeypatch.setattr(
                LateDispatchFilter,
                "list_filter_sequence",
                property(lambda self: [self.alternate_policy]),
            )
        elif mutation_kind == "global_after_realize":
            _REFERENCED_GLOBAL_POLICY["allow"] = False
        elif mutation_kind == "class_after_realize":
            _ReferencedClassPolicy.state["allow"] = False

    target = _target()
    preflight = preflight_frozen_blueprints(
        {
            target: lambda: _preflight_authority(
                sequence_filter=LateDispatchFilter()
            )
        }
    )
    planner_result = _planning_result()

    async def planner(**_kwargs):
        return BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=planner_result,
            validator_errors=[],
            usage_entries=[],
        )

    usage = _canonical_test_usage(
        "generator", prompt_tokens=9, completion_tokens=4
    )
    diagnostic = {
        "phase": "generator",
        "call_id": "operation:late",
        "disposition": "accepted",
    }
    realization = replace(
        _complete_realization(),
        usage_entries=[usage],
        diagnostics=(diagnostic,),
    )
    validator_calls = []

    async def realize(_request):
        if mutation_kind != "method_in_validator":
            mutate_authority()
        return realization

    def complete_validator(*_args):
        validator_calls.append("validate")
        if mutation_kind == "method_in_validator":
            mutate_authority()
        return True, "accepted"

    runtime = FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=complete_validator,
    )
    try:
        result = await regenerate_fixed_blueprint(
            preflight=preflight,
            target=target,
            runtime_factory=lambda: runtime,
            regeneration_limit_taskseq_multiplier=1,
        )
    finally:
        _REFERENCED_GLOBAL_POLICY["allow"] = True
        _ReferencedClassPolicy.state["allow"] = True

    assert result.status == "REGENERATION_UNAVAILABLE"
    assert validator_calls == (
        ["validate"] if mutation_kind == "method_in_validator" else []
    )
    realization_attempt = result.attempts[-1]
    assert realization_attempt.phase == "realization"
    assert realization_attempt.usage_entries == (usage,)
    assert realization_attempt.diagnostics[0]["call_id"] == "operation:late"
    assert result.candidate_task is None


def test_semantic_guard_supports_actual_domain_progressive_filter_shapes():
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.targeted_regeneration import _SemanticSequenceFilterGuard
    from env.gen_helpers.verification.progressive_suffix import (
        build_progressive_suffix_check,
    )

    for filter_type in domain_sequence_filter_keys.values():
        raw_prompts, raw_verifier = build_progressive_suffix_check(
            filter_type(), ["__unknown__"], [{}], [1], [1], next_action_index=0
        )
        guarded_prompts, guarded_verifier = build_progressive_suffix_check(
            _SemanticSequenceFilterGuard(filter_type()),
            ["__unknown__"],
            [{}],
            [1],
            [1],
            next_action_index=0,
        )
        assert guarded_prompts == raw_prompts
        assert (guarded_verifier is None) is (raw_verifier is None)


def test_semantic_callable_guard_allows_documented_verifier_failure_state_updates():
    from env.gen_helpers.sequence_filter.base import (
        SequenceFilterVerifier,
        SequenceFilterVerifierSpec,
    )
    from env.gen_helpers.targeted_regeneration import _SemanticCallableGuard

    verifier = SequenceFilterVerifier(
        [
            SequenceFilterVerifierSpec(
                source_filter="failure-state-control",
                prompt="Expected failure.",
                verifiers=[lambda **_kwargs: False],
            )
        ]
    )
    guarded = _SemanticCallableGuard(verifier)

    assert guarded(None, {}) is False
    assert guarded.last_failed_prompts == ["Expected failure."]
    assert guarded(None, {}) is False


@pytest.mark.parametrize(
    "mutation_kind",
    [
        "nested_callable_state_first_call",
        "verifier_specs_first_call",
        "global_policy_first_call",
        "class_policy_first_call",
        "callable_code_first_call",
        "nested_callable_state_second_call",
        "verifier_specs_second_call",
    ],
)
def test_semantic_callable_guard_rejects_undocumented_semantic_mutation(
    mutation_kind,
):
    from env.gen_helpers.sequence_filter.base import (
        SequenceFilterVerifier,
        SequenceFilterVerifierSpec,
    )
    from env.gen_helpers.targeted_regeneration import _SemanticCallableGuard

    class MutableVerifier:
        def __init__(self, *, mutate_during_call):
            self.allow = True
            self.mutate_during_call = mutate_during_call

        def __call__(self, **_kwargs):
            if self.mutate_during_call:
                self.allow = False
            return self.allow

    nested_verifier = MutableVerifier(
        mutate_during_call=mutation_kind == "nested_callable_state_first_call"
    )
    verifier = None

    def mutate_specs(**_kwargs):
        assert verifier is not None
        verifier.verifier_specs.clear()
        return True

    def mutate_global_policy(**_kwargs):
        _REFERENCED_GLOBAL_POLICY["allow"] = False
        return True

    def mutate_class_policy(**_kwargs):
        _ReferencedClassPolicy.state["allow"] = False
        return True

    def mutable_code(**_kwargs):
        return True

    def replacement_code(**_kwargs):
        return False

    def mutate_callable_code(**_kwargs):
        mutable_code.__code__ = replacement_code.__code__
        return True

    first_call_verifier = {
        "nested_callable_state_first_call": nested_verifier,
        "verifier_specs_first_call": mutate_specs,
        "global_policy_first_call": mutate_global_policy,
        "class_policy_first_call": mutate_class_policy,
        "callable_code_first_call": mutate_callable_code,
    }.get(mutation_kind, nested_verifier)
    nested_verifiers = [first_call_verifier]
    if mutation_kind == "callable_code_first_call":
        nested_verifiers.append(mutable_code)
    verifier = SequenceFilterVerifier(
        [
            SequenceFilterVerifierSpec(
                source_filter="semantic-mutation",
                prompt="Semantic authority must remain stable.",
                verifiers=nested_verifiers,
            )
        ]
    )
    guarded = _SemanticCallableGuard(verifier)

    try:
        if mutation_kind.endswith("second_call"):
            assert guarded(None, {}) is True
            if mutation_kind == "nested_callable_state_second_call":
                nested_verifier.allow = False
            else:
                verifier.verifier_specs.clear()
        with pytest.raises(ValueError, match="semantics changed"):
            guarded(None, {})
    finally:
        _REFERENCED_GLOBAL_POLICY["allow"] = True
        _ReferencedClassPolicy.state["allow"] = True


def test_callable_fingerprint_accepts_equivalent_copies_of_all_domain_filters():
    from env.gen_helpers.sequence_filter import domain_sequence_filter_keys
    from env.gen_helpers.targeted_regeneration import _semantic_fingerprint

    for filter_type in domain_sequence_filter_keys.values():
        original = filter_type()
        copied = copy.deepcopy(original)
        assert copied is not original
        assert _semantic_fingerprint(
            original.filter_task_sequence
        ) == _semantic_fingerprint(copied.filter_task_sequence)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformation",
    [
        "untrusted_object",
        "zero_initial_databases",
        "two_initial_databases",
        "initial_database_not_mapping",
        "dependency_parameters_not_dict",
        "user_knowns_not_list",
        "user_known_count",
        "user_known_not_dict",
        "post_generation_count",
        "post_generation_not_dict",
        "post_generation_missing_prompt",
        "redaction_count",
        "redaction_not_dict",
        "verification_not_list",
        "verification_count",
        "verification_bad_value",
        "usage_string",
        "usage_bad_entry",
        "usage_bad_tokens",
        "diagnostic_not_mapping",
        "diagnostic_missing_phase",
        "diagnostic_bad_nested_value",
    ],
)
async def test_malformed_realization_values_fail_closed_with_typed_retry(
    malformation,
):
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    realization = _complete_realization()
    replacements = {
        "zero_initial_databases": {"initial_databases": []},
        "two_initial_databases": {
            "initial_databases": [
                {"records": {"first": {}}},
                {"records": {"second": {}}},
            ]
        },
        "initial_database_not_mapping": {"initial_databases": ["database"]},
        "dependency_parameters_not_dict": {"dependency_parameters": []},
        "user_knowns_not_list": {"user_knowns": ({"account_id": "a"},)},
        "user_known_count": {"user_knowns": []},
        "user_known_not_dict": {"user_knowns": ["known"]},
        "post_generation_count": {"post_generation_info": []},
        "post_generation_not_dict": {"post_generation_info": ["post"]},
        "post_generation_missing_prompt": {
            "post_generation_info": [
                {"prompt_simulated_user": "prompt-only"}
            ]
        },
        "redaction_count": {"redaction_plan_info": []},
        "redaction_not_dict": {"redaction_plan_info": ["redaction"]},
        "verification_not_list": {"verification_results": ()},
        "verification_count": {"verification_results": []},
        "verification_bad_value": {
            "verification_results": [
                {NEGATED_CONSTRAINT_KEY: (1, "actual")}
            ]
        },
        "usage_string": {"usage_entries": "not-usage-entries"},
        "usage_bad_entry": {"usage_entries": [object()]},
        "usage_bad_tokens": {
            "usage_entries": [
                {
                    "model": "fake",
                    "prompt_tokens": True,
                    "completion_tokens": 1,
                }
            ]
        },
        "diagnostic_not_mapping": {"diagnostics": ({"phase": "generator"}, "bad")},
        "diagnostic_missing_phase": {"diagnostics": ({"decision": "retry"},)},
        "diagnostic_bad_nested_value": {
            "diagnostics": ({"phase": "generator", "payload": object()},)
        },
    }
    if malformation == "untrusted_object":
        realization = SimpleNamespace(**realization.__dict__)
    else:
        realization = replace(realization, **replacements[malformation])

    target, preflight = _ready_fixed_preflight()
    calls = []
    runtime = _fixed_blueprint_runtime(
        [_planning_result()], [], calls=calls
    )

    async def return_malformed(_request):
        calls.append(("realize_malformed", malformation))
        return realization

    runtime = replace(runtime, realize=return_malformed)
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    realization_attempts = [
        attempt for attempt in result.attempts if attempt.phase == "realization"
    ]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(realization_attempts) == 5
    assert {
        attempt.disposition for attempt in realization_attempts
    } == {"MALFORMED_REALIZATION_RETRY"}
    assert not [kind for kind, _payload in calls if kind == "validate"]


@pytest.mark.asyncio
async def test_direct_malformed_realization_preserves_valid_usage_and_diagnostic_peers():
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    first_usage = _canonical_test_usage(
        "first", prompt_tokens=2, completion_tokens=1
    )
    second_usage = _canonical_test_usage(
        "second", prompt_tokens=3, completion_tokens=1
    )
    first_diagnostic = {"phase": "generator", "disposition": "first"}
    second_diagnostic = {"phase": "critic", "disposition": "second"}
    malformed = replace(
        _complete_realization(),
        usage_entries=[first_usage, object(), second_usage],
        diagnostics=(first_diagnostic, "bad diagnostic", second_diagnostic),
    )
    target, preflight = _ready_fixed_preflight()
    runtime = _fixed_blueprint_runtime([_planning_result()], [])
    runtime = replace(runtime, realize=lambda _request: None)

    async def return_malformed(_request):
        return malformed

    runtime = replace(runtime, realize=return_malformed)
    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == "realization"]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert all(
        item.usage_entries == (first_usage, second_usage) for item in attempts
    )
    assert all(
        [diagnostic["phase"] for diagnostic in item.diagnostics]
        == ["generator", "critic", "evidence_validation"]
        for item in attempts
    )
    assert all(
        item.diagnostics[-1]["disposition"] == "malformed_diagnostics"
        for item in attempts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["planner", "realization"])
@pytest.mark.parametrize(
    "raising_field",
    ["malformed_evidence", "partial_usage", "partial_diagnostics"],
)
async def test_controller_exception_metadata_accessors_are_total_and_independent(
    failure_phase, raising_field
):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.targeted_regeneration import (
        FutureAwareRegenerationRuntime,
        regenerate_fixed_blueprint,
    )

    usage = _canonical_test_usage(
        "provider", prompt_tokens=7, completion_tokens=2
    )
    diagnostic = {"phase": failure_phase, "disposition": "completed"}

    class ExplodingMetadataFailure(RuntimeError):
        @property
        def malformed_evidence(self):
            if raising_field == "malformed_evidence":
                raise RuntimeError("malformed_evidence accessor exploded")
            return False

        @property
        def partial_usage(self):
            if raising_field == "partial_usage":
                raise RuntimeError("partial_usage accessor exploded")
            return (usage,)

        @property
        def partial_diagnostics(self):
            if raising_field == "partial_diagnostics":
                raise RuntimeError("partial_diagnostics accessor exploded")
            return (diagnostic,)

    async def planner(**_kwargs):
        if failure_phase == "planner":
            raise ExplodingMetadataFailure("planner failed")
        planning_result = _planning_result()
        return BlueprintAdmissibilityDecision(
            admitted=True,
            planning_result=planning_result,
            validator_errors=[],
            usage_entries=[],
        )

    async def realize(_request):
        raise ExplodingMetadataFailure("realization failed")

    runtime = FutureAwareRegenerationRuntime(
        planner=planner,
        realize=realize,
        complete_validator=lambda *_args: pytest.fail("must not validate"),
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == failure_phase]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(attempts) == (1 if failure_phase == "planner" else 5)
    assert all(
        item.disposition
        == (
            "STRUCTURAL_EXHAUSTION"
            if failure_phase == "planner"
            else "MALFORMED_REALIZATION_RETRY"
        )
        for item in attempts
    )
    assert all(
        item.usage_entries == (() if raising_field == "partial_usage" else (usage,))
        for item in attempts
    )
    for item in attempts:
        evidence_diagnostics = [
            entry
            for entry in item.diagnostics
            if entry["phase"] == "evidence_validation"
        ]
        assert len(evidence_diagnostics) == 1
        assert raising_field in evidence_diagnostics[0]["error"]
        assert [
            entry
            for entry in item.diagnostics
            if entry["phase"] == failure_phase
        ] == ([] if raising_field == "partial_diagnostics" else [diagnostic])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter_result",
    [
        (),
        ([], {}, [], [], [], [], []),
        [[], {}, [], [], [], [], []],
        ([], {}, [], [], [], [], [], "extra"),
    ],
)
async def test_runtime_adapter_rejects_malformed_ordinary_result_shape(
    monkeypatch, adapter_result
):
    from env import generation_planned
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
        build_future_aware_regeneration_runtime,
    )

    async def malformed_adapter(**_kwargs):
        return adapter_result

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        malformed_adapter,
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    requirements, evidence = preflight.planner_inputs(target)
    del requirements
    runtime = build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=lambda *_args: (True, "pass"),
    )
    request = FixedBlueprintGenerationRequest(
        blueprint=preflight.blueprints[target],
        planning_result=_planning_result(),
        planner_evidence=evidence,
        list_sequence_prompt=tuple(evidence.deterministic_filter_guidance),
        sequence_filter_verifier=None,
        operation_sequence_filter=SimpleNamespace(
            filter_task_sequence=lambda *_args: (True, [], None, [])
        ),
        generation_limit_task=5,
        generation_limit_taskseq=1,
        sequence_attempt=1,
    )

    with pytest.raises(RegenerationAdapterFailure, match="malformed ordinary"):
        await runtime.realize(request)


def _ordinary_adapter_runtime(*, complete_validator):
    from env.gen_helpers.targeted_regeneration import (
        build_future_aware_regeneration_runtime,
    )

    return build_future_aware_regeneration_runtime(
        database_filter=None,
        client=object(),
        planner_client=object(),
        critic_client=object(),
        chatgpt_kwargs={"model": "generator"},
        planner_chatgpt_kwargs={"model": "planner"},
        critic_chatgpt_kwargs={"model": "critic"},
        prompting_static_info=_authority()[4],
        prompting_constructed_info=_authority()[5],
        verification_static_info=(None, "abcd", None, None, None),
        indent_amount=2,
        assist_name="Assistant",
        global_seed=42,
        complete_validator=complete_validator,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("verification_pair", "expected_status"),
    [((-1, 0), "REGENERATION_EXHAUSTED"), ((-1, 1), "REGENERATED")],
)
async def test_production_adapter_accepts_exact_ordinary_verification_dispositions(
    monkeypatch,
    verification_pair,
    expected_status,
):
    from env import generation_planned
    from env.gen_helpers.generation_persistence import CompleteValidationDecision
    from env.gen_helpers.generation_dry_run import GenerationValidationPlan
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    validator_pairs = []

    async def ordinary_generator(**kwargs):
        realization = replace(
            _complete_realization(),
            verification_results=[{NEGATED_CONSTRAINT_KEY: verification_pair}],
        )
        _publish_complete_checkpoint(kwargs, realization)
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            realization.usage_entries,
            realization.redaction_plan_info,
        )

    def complete_validator(_task, task_info):
        validator_pairs.append(
            task_info[GEN_KEYS.VERIFICATION_RESULTS_LIST][0][0][0]
        )
        return CompleteValidationDecision(
            verification_pair[1] == 1,
            GenerationValidationPlan(),
            (
                "accepted"
                if verification_pair[1] == 1
                else "semantic mismatch"
            ),
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = _ordinary_adapter_runtime(complete_validator=complete_validator)
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    assert result.status == expected_status, result
    assert validator_pairs
    assert set(validator_pairs) == {
        f"expected 1 actual {verification_pair[1]}"
    }


@pytest.mark.parametrize(
    "verification_pair",
    [(0, 0), (0, 1), (1, 0), (1, 1)],
)
def test_production_adapter_accepts_exact_binary_verification_dispositions(
    verification_pair,
):
    from env.gen_helpers.targeted_regeneration import _validated_realization

    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    realization = replace(
        _complete_realization(),
        verification_results=[{NEGATED_CONSTRAINT_KEY: verification_pair}],
        checkpoint=None,
    )
    checkpoint_out = []
    _publish_complete_checkpoint(
        {"targeted_complete_checkpoint_out": checkpoint_out},
        realization,
    )
    realization = replace(realization, checkpoint=checkpoint_out[0])

    validated = _validated_realization(
        realization,
        preflight.blueprints[target],
    )

    assert validated.verification_results == [
        {NEGATED_CONSTRAINT_KEY: verification_pair}
    ]


def test_production_adapter_accepts_complete_five_step_sentinel_realization():
    from env.gen_helpers.targeted_regeneration import _validated_realization
    from env.helpers.types import Dep

    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    base_blueprint = preflight.blueprints[target]
    actions = tuple(f"step_{index}" for index in range(5))
    dependencies: dict[str, Dep] = {action: None for action in actions}
    run_args = copy.deepcopy(_plain(base_blueprint.run_args))
    run_args["num_tasks_in_single_sequence"] = 5
    blueprint = replace(
        base_blueprint,
        actions=actions,
        action_parameters={action: () for action in actions},
        original_dependencies=dependencies,
        expanded_dependencies=dependencies,
        enriched_dependencies=dependencies,
        expected_successes=(True,) * 5,
        constraint_action_labels=(-1,) * 5,
        constraint_assignments=((),) * 5,
        run_args=run_args,
        sequence_identity=build_sequence_identity(
            list(actions), dependencies, [{} for _index in actions], [1] * 5
        ),
    )
    realization = replace(
        _complete_realization(),
        user_knowns=[{"step": index} for index in range(5)],
        post_generation_info=[
            {
                "prompt_simulated_user": f"prompt-{index}",
                "prompt_simulated_user_oneround": f"one-round-{index}",
            }
            for index in range(5)
        ],
        verification_results=[
            {NEGATED_CONSTRAINT_KEY: (-1, index % 2)}
            for index in range(5)
        ],
        redaction_plan_info=[{"step": "keep"} for _index in range(5)],
        checkpoint=None,
    )
    checkpoint_out = []
    _publish_complete_checkpoint(
        {"targeted_complete_checkpoint_out": checkpoint_out},
        realization,
        action_count=5,
    )
    realization = replace(realization, checkpoint=checkpoint_out[0])

    validated = _validated_realization(realization, blueprint)

    realization.verification_results[0][NEGATED_CONSTRAINT_KEY] = (9, 9)
    assert len(validated.verification_results) == 5
    assert validated.verification_results[0][NEGATED_CONSTRAINT_KEY] == (-1, 0)


@pytest.mark.parametrize(
    "verification_pair",
    [
        (True, 1),
        (1, False),
        (-1, -1),
        (-2, 0),
        (2, 1),
        (0, 2),
        (-1,),
        (-1, 0, 1),
        [-1, 0],
        _VerificationPair((-1, 0)),
    ],
)
def test_production_adapter_rejects_nonordinary_verification_dispositions(
    verification_pair,
):
    from env.gen_helpers.targeted_regeneration import _validated_realization

    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    realization = replace(
        _complete_realization(),
        verification_results=[{NEGATED_CONSTRAINT_KEY: verification_pair}],
    )

    with pytest.raises(
        ValueError,
        match="realization verification disposition is malformed",
    ):
        _validated_realization(realization, preflight.blueprints[target])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raising_field",
    ["malformed_evidence", "partial_usage", "partial_diagnostics"],
)
async def test_production_adapter_exception_metadata_accessors_are_total(
    monkeypatch, raising_field
):
    from env import generation_planned
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintGenerationRequest,
        RegenerationAdapterFailure,
    )

    usage = _canonical_test_usage(
        "generator", prompt_tokens=11, completion_tokens=3
    )
    diagnostic = {"phase": "generator", "disposition": "completed"}

    class ExplodingMetadataFailure(RuntimeError):
        @property
        def malformed_evidence(self):
            if raising_field == "malformed_evidence":
                raise RuntimeError("malformed_evidence accessor exploded")
            return False

        @property
        def partial_usage(self):
            if raising_field == "partial_usage":
                raise RuntimeError("partial_usage accessor exploded")
            return (usage,)

        @property
        def partial_diagnostics(self):
            if raising_field == "partial_diagnostics":
                raise RuntimeError("partial_diagnostics accessor exploded")
            return (diagnostic,)

    async def ordinary_generator(**_kwargs):
        raise ExplodingMetadataFailure("ordinary generator failed")

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    target, preflight = _ready_fixed_preflight()
    assert preflight.blueprints is not None
    _requirements, evidence = preflight.planner_inputs(target)
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: pytest.fail("must not validate")
    )
    request = FixedBlueprintGenerationRequest(
        blueprint=preflight.blueprints[target],
        planning_result=_planning_result(),
        planner_evidence=evidence,
        list_sequence_prompt=tuple(evidence.deterministic_filter_guidance),
        sequence_filter_verifier=None,
        operation_sequence_filter=SimpleNamespace(
            filter_task_sequence=lambda *_args: (True, [], None, [])
        ),
        generation_limit_task=5,
        generation_limit_taskseq=1,
        sequence_attempt=1,
    )

    with pytest.raises(RegenerationAdapterFailure) as failure:
        await runtime.realize(request)

    assert failure.value.malformed_evidence is True
    assert failure.value.partial_usage == (
        () if raising_field == "partial_usage" else (usage,)
    )
    evidence_diagnostics = [
        entry
        for entry in failure.value.partial_diagnostics
        if entry["phase"] == "evidence_validation"
    ]
    assert len(evidence_diagnostics) == 1
    assert raising_field in evidence_diagnostics[0]["error"]
    assert [
        entry
        for entry in failure.value.partial_diagnostics
        if entry["phase"] == "generator"
    ] == ([] if raising_field == "partial_diagnostics" else [diagnostic])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_diagnostic",
    [
        "not-a-mapping",
        {"decision": "retry"},
        {"phase": ""},
        {"phase": "generator", "call_id": ""},
        {"phase": "generator", "disposition": object()},
        {"phase": "generator", 1: "bad-key"},
        {"phase": "generator", "payload": {"bad": object()}},
    ],
    ids=[
        "non-mapping",
        "missing-phase",
        "empty-phase",
        "empty-call-id",
        "invalid-value",
        "invalid-key",
        "invalid-nested-value",
    ],
)
async def test_controller_rejects_raw_malformed_ordinary_diagnostics(
    monkeypatch, malformed_diagnostic
):
    from env import generation_planned
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    usage = _canonical_test_usage(
        "generator", prompt_tokens=7, completion_tokens=3
    )

    async def ordinary_generator(**kwargs):
        kwargs["usage_collector"].append(usage)
        kwargs["attempt_evidence_collector"].append(malformed_diagnostic)
        realization = _complete_realization()
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            [usage],
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    validator_calls = []

    def complete_validator(*_args):
        validator_calls.append("validate")
        return True, "pass"

    runtime = _ordinary_adapter_runtime(
        complete_validator=complete_validator
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == "realization"]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(attempts) == 5
    assert {item.disposition for item in attempts} == {
        "MALFORMED_REALIZATION_RETRY"
    }
    assert all(item.usage_entries == (usage,) for item in attempts)
    assert all(
        len(item.diagnostics) == 1
        and item.diagnostics[0]["phase"] == "evidence_validation"
        and item.diagnostics[0]["disposition"] == "malformed_diagnostics"
        and item.diagnostics[0]["error"]
        for item in attempts
    )
    assert validator_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "partial_diagnostics",
    [
        "not-a-sequence",
        ["not-a-mapping"],
        [{"phase": "provider", "call_id": None}],
        [{"phase": "provider", "payload": object()}],
    ],
    ids=["bad-container", "bad-entry", "bad-call-id", "bad-nested-value"],
)
async def test_controller_rejects_malformed_exception_side_diagnostics_without_losing_usage(
    monkeypatch, partial_diagnostics
):
    from env import generation_planned
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    usage = _canonical_test_usage(
        "generator", prompt_tokens=11, completion_tokens=4
    )

    class LateDiagnosticFailure(RuntimeError):
        def __init__(self):
            super().__init__("ordinary generator failed late")
            self.partial_diagnostics = partial_diagnostics

    async def ordinary_generator(**kwargs):
        kwargs["usage_collector"].append(usage)
        raise LateDiagnosticFailure()

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: pytest.fail("must not validate")
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == "realization"]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(attempts) == 5
    assert {item.disposition for item in attempts} == {
        "MALFORMED_REALIZATION_RETRY"
    }
    assert all(item.usage_entries == (usage,) for item in attempts)
    assert all(
        len(item.diagnostics) == 1
        and item.diagnostics[0]["phase"] == "evidence_validation"
        and item.diagnostics[0]["disposition"] == "malformed_diagnostics"
        for item in attempts
    )


@pytest.mark.asyncio
async def test_adapter_retains_valid_provider_diagnostic_when_peer_is_malformed(
    monkeypatch,
):
    from env import generation_planned
    from env.gen_helpers import task_generation
    from env.gen_helpers.targeted_regeneration import regenerate_fixed_blueprint

    usage = _canonical_test_usage(
        "generator", prompt_tokens=13, completion_tokens=5
    )
    realization_call = 0

    async def ordinary_generator(**kwargs):
        nonlocal realization_call
        realization_call += 1
        collector = task_generation._PROVIDER_EVIDENCE_COLLECTOR.get()
        assert collector is not None
        collector.diagnostics.append(
            {
                "phase": "provider",
                "call_id": f"operation:synthetic:{realization_call}",
                "disposition": "parsed",
            }
        )
        malformed_provider_diagnostic: Any = "malformed provider diagnostic"
        collector.diagnostics.append(malformed_provider_diagnostic)
        kwargs["usage_collector"].append(usage)
        realization = _complete_realization()
        return (
            _ordinary_database_history(realization),
            realization.dependency_parameters,
            realization.user_knowns,
            realization.post_generation_info,
            realization.verification_results,
            [usage],
            realization.redaction_plan_info,
        )

    monkeypatch.setattr(
        generation_planned,
        "async_generate_task_sequence_planned",
        ordinary_generator,
    )
    runtime = _ordinary_adapter_runtime(
        complete_validator=lambda *_args: pytest.fail("must not validate")
    )
    runtime = replace(
        runtime,
        planner=_fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization()]
        ).planner,
    )
    target, preflight = _ready_fixed_preflight()

    result = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=target,
        runtime_factory=lambda: runtime,
        regeneration_limit_taskseq_multiplier=1,
    )

    attempts = [item for item in result.attempts if item.phase == "realization"]
    assert result.status == "REGENERATION_EXHAUSTED"
    assert len(attempts) == 5
    assert all(item.disposition == "MALFORMED_REALIZATION_RETRY" for item in attempts)
    assert all(item.usage_entries == (usage,) for item in attempts)
    assert all(
        len(item.diagnostics) == 2
        and item.diagnostics[0]["call_id"].startswith("operation:synthetic:")
        and item.diagnostics[1]["phase"] == "evidence_validation"
        for item in attempts
    )


def _task3_run_authority(tmp_path):
    from env.gen_helpers.generation_dry_run import (
        GenerationRunPair,
        GenerationRunPairSnapshot,
        GenerationValidationPlan,
    )
    from env.gen_helpers.generation_run_index import build_generation_run_identity_key
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value
    from env.misc_helpers.arg_encoding import LoadedRun

    task, task_info, run_args, *_rest = _authority()
    source_tasks = canonical_persisted_json_value({
        "2": copy.deepcopy(task),
        "3": copy.deepcopy(task),
        "4": {"unrelated": "task"},
    })
    source_tasks_info = canonical_persisted_json_value({
        "2": copy.deepcopy(task_info),
        "3": copy.deepcopy(task_info),
        "4": {"unrelated": "task-info"},
    })
    task_path = tmp_path / "tasks.json"
    task_info_path = tmp_path / "tasks_info.json"
    tasks_document = {
        GEN_KEYS.ARGS: copy.deepcopy(run_args),
        GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS},
        GEN_KEYS.TASKS: copy.deepcopy(source_tasks),
    }
    tasks_info_document = {
        GEN_KEYS.ARGS: copy.deepcopy(run_args),
        GEN_KEYS.INFO: {GEN_KEYS.RUN_TYPE: GEN_KEYS.RUN_TYPE_TASKS_INFO},
        GEN_KEYS.TASKS_INFO: copy.deepcopy(source_tasks_info),
    }
    identity = build_generation_run_identity_key(run_args)
    snapshot = GenerationRunPairSnapshot(
        pair=GenerationRunPair(
            task_path=task_path,
            task_info_path=task_info_path,
            scope_id=f"scope:{identity.digest}",
        ),
        tasks_run=LoadedRun(
            path=task_path,
            document=tasks_document,
            args=copy.deepcopy(run_args),
            run_type=GEN_KEYS.RUN_TYPE_TASKS,
        ),
        tasks_info_run=LoadedRun(
            path=task_info_path,
            document=tasks_info_document,
            args=copy.deepcopy(run_args),
            run_type=GEN_KEYS.RUN_TYPE_TASKS_INFO,
        ),
    )
    source_plan = GenerationValidationPlan(
        sequence_results={
            "2": "SEMANTIC_REPLAY_MISMATCH: old two",
            "3": "SEQUENCE_STATE_FILTER_REJECTED: old three",
            "4": "PASS",
        }
    )

    from env.gen_helpers.targeted_regeneration import (
        FrozenBlueprintTarget,
        preflight_frozen_blueprints,
    )

    targets = {
        sequence_id: FrozenBlueprintTarget(
            source_run_identity=identity,
            sequence_id=sequence_id,
            display_run_label="abcd l1-n10",
        )
        for sequence_id in ("2", "3")
    }
    authorities = {
        target: functools.partial(
            _preflight_authority,
            tasks=source_tasks,
            tasks_info=source_tasks_info,
        )
        for target in targets.values()
    }
    preflight = preflight_frozen_blueprints(authorities)
    assert preflight.status == "READY"
    assert preflight.blueprints is not None

    validation_views = []

    def plan_builder(view):
        from env.gen_helpers.generation_dry_run import (
            GenerationValidationIssue,
            GenerationValidationPlan,
        )

        validation_views.append(view)
        candidate_tasks = view.tasks_run.document[GEN_KEYS.TASKS]
        candidate_info = view.tasks_info_run.document[GEN_KEYS.TASKS_INFO]
        sequence_results = copy.deepcopy(source_plan.sequence_results)
        for sequence_id in ("2", "3"):
            if (
                candidate_tasks[sequence_id] != source_tasks[sequence_id]
                or candidate_info[sequence_id] != source_tasks_info[sequence_id]
            ):
                sequence_results[sequence_id] = "PASS"
        markers = [
            candidate_tasks[sequence_id]
            .get(GEN_KEYS.DEPENDENCY_PARAMETERS, {})
            .get("account_id")
            for sequence_id in ("2", "3")
            if candidate_tasks[sequence_id] != source_tasks[sequence_id]
        ]
        run_issues = (
            [
                GenerationValidationIssue(
                    "INVALID_SEQUENCE_FIELD",
                    "cumulative canonical identity collision",
                )
            ]
            if len(markers) != len(set(markers))
            else []
        )
        return GenerationValidationPlan(
            sequence_results=sequence_results,
            run_issues=run_issues,
        )

    return (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        validation_views,
    )


@pytest.mark.asyncio
async def test_task3_accepts_candidates_cumulatively_and_retries_identity_collision(
    tmp_path,
    monkeypatch,
):
    import env.gen_helpers.targeted_regeneration as targeted_module
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        regenerate_fixed_blueprint,
    )
    decision_logs = []

    class DecisionLogger:
        def info(self, message, *args):
            decision_logs.append(message % args if args else message)

    monkeypatch.setattr(
        targeted_module,
        "get_logger",
        lambda: DecisionLogger(),
    )

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )

    first = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=targets["2"],
        runtime_factory=lambda: _fixed_blueprint_runtime(
            [_planning_result()], [_complete_realization("shared")]
        ),
        run_acceptance=run,
    )
    second = await regenerate_fixed_blueprint(
        preflight=preflight,
        target=targets["3"],
        runtime_factory=lambda: _fixed_blueprint_runtime(
            [_planning_result()],
            [_complete_realization("shared"), _complete_realization("unique")],
            validation_results=[(True, "accepted"), (True, "accepted")],
        ),
        regeneration_limit_taskseq_multiplier=1,
        run_acceptance=run,
    )

    assert first.status == "REGENERATED", first.attempts
    assert second.status == "REGENERATED", second
    assert [
        attempt.disposition
        for attempt in second.attempts
        if attempt.phase == "realization"
    ] == ["CUMULATIVE_VALIDATOR_RETRY", "ACCEPTED"]
    cumulative_log = "\n".join(decision_logs)
    assert "phase: cumulative_validation" in cumulative_log
    assert "INVALID_SEQUENCE_FIELD" in cumulative_log
    assert "cumulative canonical identity collision" in cumulative_log
    accepted = run.accepted_candidates
    assert accepted["2"][0][GEN_KEYS.DEPENDENCY_PARAMETERS] == {
        "account_id": "shared"
    }
    assert accepted["3"][0][GEN_KEYS.DEPENDENCY_PARAMETERS] == {
        "account_id": "unique"
    }
    assert len(validation_views) == 3
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value

    assert snapshot.tasks_run.document[GEN_KEYS.TASKS]["2"] == (
        canonical_persisted_json_value(_authority()[0])
    )
    assert snapshot.tasks_run.document[GEN_KEYS.TASKS]["4"] == {
        "unrelated": "task"
    }


def test_task3_rejects_frozen_field_drift_before_complete_validation(tmp_path):
    from env.gen_helpers.targeted_regeneration import CumulativeRegenerationRun

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    blueprint = blueprints[targets["2"]]
    realization = _complete_realization("candidate")
    from env.gen_helpers.targeted_regeneration import _complete_realization_payloads

    task, task_info = _complete_realization_payloads(realization, blueprint)
    task[GEN_KEYS.SEQ_SEED] = "resampled"

    decision = run.try_accept(targets["2"], task, task_info)

    assert decision.accepted is False
    assert decision.reason is not None
    assert "frozen" in decision.reason
    assert run.accepted_candidates == {}
    assert validation_views == []


def test_task3_commits_partial_success_once_and_preserves_unsuccessful_sibling(
    tmp_path, monkeypatch
):
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        FixedBlueprintRegenerationResult,
    )

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    blueprint = blueprints[targets["2"]]
    from env.gen_helpers.targeted_regeneration import _complete_realization_payloads

    task, task_info = _complete_realization_payloads(
        _complete_realization("accepted"), blueprint
    )
    acceptance = run.try_accept(targets["2"], task, task_info)
    assert acceptance.accepted is True, acceptance
    successful = FixedBlueprintRegenerationResult(
        status="REGENERATED",
        target=targets["2"],
        candidate_task=task,
        candidate_task_info=task_info,
    )
    exhausted = FixedBlueprintRegenerationResult(
        status="REGENERATION_EXHAUSTED",
        target=targets["3"],
        reason="budget exhausted",
    )
    persistence_calls = []
    directory_handles = object()

    def fake_persist(source_snapshot, tasks, tasks_info, **kwargs):
        from env.gen_helpers.generation_persistence import (
            CommittedGenerationPairPersistenceResult,
            build_repaired_generation_pair_view,
        )

        persistence_calls.append((source_snapshot, tasks, tasks_info, kwargs))
        view = build_repaired_generation_pair_view(
            source_snapshot,
            tasks,
            tasks_info,
            repair_outcome=kwargs["repair_outcome"],
        )
        decision = kwargs["complete_validator"](view)
        assert decision.accepted is True
        return CommittedGenerationPairPersistenceResult(
            artifact=decision.artifact,
            transaction_id="actual-transaction-uuid",
        )

    monkeypatch.setattr(
        "env.gen_helpers.targeted_regeneration.persist_repaired_generation_pair_snapshot_with_result",
        fake_persist,
    )

    committed = run.commit(
        {"2": successful, "3": exhausted},
        directory_handles=directory_handles,
    )

    assert committed.committed is True
    assert committed.accepted_sequence_ids == ("2",)
    assert committed.transaction_identity == "actual-transaction-uuid"
    assert len(persistence_calls) == 1
    _source, committed_tasks, committed_info, kwargs = persistence_calls[0]
    assert kwargs["directory_handles"] is directory_handles
    assert committed_tasks["2"] == task
    from env.gen_helpers.generation_persistence import canonical_persisted_json_value

    assert committed_info["2"] == canonical_persisted_json_value(task_info)
    assert committed_tasks["3"] == snapshot.tasks_run.document[GEN_KEYS.TASKS]["3"]
    assert committed_info["3"] == snapshot.tasks_info_run.document[GEN_KEYS.TASKS_INFO]["3"]
    assert committed_tasks["4"] == {"unrelated": "task"}
    assert committed.repair_result.classifications["3"].value == (
        "REGENERATION_REQUIRED"
    )


@pytest.mark.parametrize("accepted_sibling", (False, True))
def test_task3_rejects_unknown_terminal_status_before_persistence(
    tmp_path, monkeypatch, accepted_sibling
):
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        FixedBlueprintRegenerationResult,
        _complete_realization_payloads,
    )

    (
        _snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=_snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    outcomes = {
        sequence_id: FixedBlueprintRegenerationResult(
            status="REGENERATION_EXHAUSTED",
            target=target,
            reason="terminal",
        )
        for sequence_id, target in targets.items()
    }
    if accepted_sibling:
        task, task_info = _complete_realization_payloads(
            _complete_realization("accepted"), blueprints[targets["2"]]
        )
        assert run.try_accept(targets["2"], task, task_info).accepted is True
        outcomes["2"] = FixedBlueprintRegenerationResult(
            status="REGENERATED",
            target=targets["2"],
            candidate_task=task,
            candidate_task_info=task_info,
        )
    object.__setattr__(outcomes["3"], "status", "BOGUS")
    monkeypatch.setattr(
        "env.gen_helpers.targeted_regeneration.persist_repaired_generation_pair_snapshot_with_result",
        lambda *_args, **_kwargs: pytest.fail("invalid status must not persist"),
    )

    with pytest.raises(ValueError, match="status"):
        run.commit(outcomes, directory_handles=object())


def test_task3_builds_operation_diagnostics_from_every_terminal_attempt(tmp_path):
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
        build_regeneration_run_diagnostics,
    )

    (
        _snapshot,
        _source_plan,
        targets,
        preflight,
        _plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    discarded = _canonical_test_usage(
        "generator", prompt_tokens=8, completion_tokens=2
    )
    accepted = _canonical_test_usage(
        "generator", prompt_tokens=5, completion_tokens=1
    )
    outcomes = {
        "2": FixedBlueprintRegenerationResult(
            status="REGENERATED",
            target=targets["2"],
            attempts=(
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=1,
                    disposition="COMPLETE_VALIDATOR_RETRY",
                    rationale="semantic failure",
                    usage_entries=(discarded,),
                ),
                RegenerationAttemptEvidence(
                    phase="realization",
                    attempt=2,
                    disposition="ACCEPTED",
                    usage_entries=(accepted,),
                ),
            ),
            candidate_task={"candidate": "task"},
            candidate_task_info={"candidate": "task-info"},
        ),
        "3": FixedBlueprintRegenerationResult(
            status="REGENERATION_EXHAUSTED",
            target=targets["3"],
            attempts=(
                RegenerationAttemptEvidence(
                    phase="planner",
                    attempt=1,
                    disposition="PROVIDER_EXHAUSTION",
                    rationale="provider failed",
                ),
            ),
        ),
    }

    diagnostics = build_regeneration_run_diagnostics(
        operation_id="operation-task3",
        outcomes=outcomes,
        final_disposition="COMMITTED_PARTIAL_SUCCESS",
        committed_transaction_identity="actual-transaction-uuid",
    )

    assert diagnostics.target_sequence_ids == ("2", "3")
    assert diagnostics.sequence_statuses == {
        "2": "REGENERATED",
        "3": "REGENERATION_EXHAUSTED",
    }
    assert diagnostics.usage_entries == (discarded, accepted)
    assert diagnostics.committed_transaction_identity == "actual-transaction-uuid"
    assert diagnostics.sequence_attempts["2"][0]["rationale"] == (
        "semantic failure"
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    (
        ("phase", "bogus"),
        ("rationale", 1),
        ("planning_result", []),
        ("validation_errors", 1),
        ("diagnostics", "malformed"),
    ),
)
def test_task3_diagnostics_rejects_malformed_attempt_evidence(
    tmp_path,
    field_name,
    invalid_value,
):
    from env.gen_helpers.targeted_regeneration import (
        FixedBlueprintRegenerationResult,
        RegenerationAttemptEvidence,
        build_regeneration_run_diagnostics,
    )

    (
        _snapshot,
        _source_plan,
        targets,
        _preflight,
        _plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    attempt = RegenerationAttemptEvidence(
        phase="realization",
        attempt=1,
        disposition="REALIZATION_RETRY",
    )
    object.__setattr__(attempt, field_name, invalid_value)
    outcome = FixedBlueprintRegenerationResult(
        status="REGENERATION_EXHAUSTED",
        target=targets["2"],
        attempts=(attempt,),
    )

    with pytest.raises(ValueError, match="attempt"):
        build_regeneration_run_diagnostics(
            operation_id="operation-malformed-attempt",
            outcomes={"2": outcome},
            final_disposition="NO_COMMIT",
        )


@pytest.mark.parametrize(
    "status",
    [
        "REGENERATION_EXHAUSTED",
        "REGENERATION_UNAVAILABLE",
        "UNSATISFIABLE_BLUEPRINT",
        "CANCELLED",
    ],
)
def test_task3_unsuccessful_terminal_run_preserves_source_without_transaction(
    tmp_path, monkeypatch, status
):
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        FixedBlueprintRegenerationResult,
    )

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    source_documents = copy.deepcopy(
        (
            snapshot.tasks_run.document,
            snapshot.tasks_info_run.document,
        )
    )
    monkeypatch.setattr(
        "env.gen_helpers.targeted_regeneration.persist_repaired_generation_pair_snapshot_with_result",
        lambda *_args, **_kwargs: pytest.fail("unsuccessful run must not persist"),
    )
    outcomes = {
        sequence_id: FixedBlueprintRegenerationResult(
            status=status,
            target=target,
            reason="terminal",
        )
        for sequence_id, target in targets.items()
    }

    committed = run.commit(outcomes, directory_handles=object())

    assert committed.committed is False
    assert committed.accepted_sequence_ids == ()
    assert (
        snapshot.tasks_run.document,
        snapshot.tasks_info_run.document,
    ) == source_documents


def test_task3_revalidates_optimistic_source_snapshot_before_commit(
    tmp_path, monkeypatch
):
    from env.gen_helpers.targeted_regeneration import (
        CumulativeRegenerationRun,
        FixedBlueprintRegenerationResult,
        _complete_realization_payloads,
    )

    (
        snapshot,
        source_plan,
        targets,
        preflight,
        plan_builder,
        _validation_views,
    ) = _task3_run_authority(tmp_path)
    blueprints = preflight.blueprints
    assert blueprints is not None
    run = CumulativeRegenerationRun(
        source_snapshot=snapshot,
        source_plan=source_plan,
        targets=frozenset(targets.values()),
        blueprints=blueprints,
        validation_plan_builder=plan_builder,
    )
    task, task_info = _complete_realization_payloads(
        _complete_realization("accepted"), blueprints[targets["2"]]
    )
    assert run.try_accept(targets["2"], task, task_info).accepted is True
    outcomes = {
        "2": FixedBlueprintRegenerationResult(
            status="REGENERATED",
            target=targets["2"],
            candidate_task=task,
            candidate_task_info=task_info,
        ),
        "3": FixedBlueprintRegenerationResult(
            status="REGENERATION_EXHAUSTED",
            target=targets["3"],
        ),
    }
    snapshot.tasks_run.document[GEN_KEYS.TASKS]["4"] = {"changed": True}
    monkeypatch.setattr(
        "env.gen_helpers.targeted_regeneration.persist_repaired_generation_pair_snapshot_with_result",
        lambda *_args, **_kwargs: pytest.fail("drifted source must not persist"),
    )

    with pytest.raises(RuntimeError, match="source changed"):
        run.commit(outcomes, directory_handles=object())
