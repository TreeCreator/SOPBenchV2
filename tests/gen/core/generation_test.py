"""
Testing modular functionalities along the task generation and task simulation
"""

from run_generation import build_generation_parser, get_generation_arg_groups, parse_generation_args
from env.helpers.types import Dep, Node, ProGraph
from env.variables import (
    GEN_KEYS,
    domain_keys,
    domain_assistant_keys,
    gather_domain_assistant_info,
    gather_sensitive_randomization_mapping,
)
from env.helpers import (
    get_action_parameters,
    dfsprune_dep_pro,
    gather_action_default_dependencies,
    dfsins_cl_cd_aid,
    dfsgather_process_graph,
    dfsgather_process_graph_func,
    process_graph_to_process_tree,
    process_tree_to_process_graph,
    hashable_dep,
    dfsgather_domain_constr_singles,
    gather_action_default_process_graphs,
    get_dict_str,
    dfsgather_dep_tree_vis,
    dfsgather_constr_singles_dep_list,
    gather_process_graph_vis,
    get_dep_task_str,
    get_process_graph_str,
    OptionChecker,
    strip_ansi,
    convert_dep_jlist_to_ptuple,
)
from env.gen_helpers import (
    DatabaseFilter,
    num_permutations,
    get_dep_perms,
    recur_data_consistency,
    num_permutations,
    gather_dependency_original_permutations,
    ActionSequenceSelector,
    dfsgather_params_task,
    gather_verb_constrs,
    remove_constr_true_tasks,
)
from env.gen_helpers.task_permutation import gather_action_selection_units
from env.gen_helpers.sequence_filter import HotelTaskSequenceFilter, TaskSequenceFilter, UniversityTaskSequenceFilter
from env.gen_helpers.planning.evidence import (
    _gather_constraint_placeholders,
    _render_constraint_progression_description,
    build_planner_evidence_packet,
)
import env.gen_helpers.generation_postprocess as generation_postprocess_module
from env.gen_helpers.verification import future_step_verifier
from pydantic import ValidationError

import pytest
import itertools
import copy
import io
import json
import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, TypedDict, cast

from tests.gen.helpers.progressive_suffix_test_helpers import (
    build_cancel_reservation_scenario,
    build_cancel_reservation_sequence_filter,
    build_initial_task_payload,
    build_iterative_task_payload,
    deep_copy_db,
    expected_retry_prompt,
)

class _DummyMetric:
    def add(self, _value):
        return None

    def record(self, _value):
        return None


class _CapturedSuffixGenerationCall(TypedDict):
    start_index: int
    end_index_exclusive: int
    retry_requirement_prompts: list[str]


def _async_fake_result(result):
    async def _fake(*_args, **_kwargs):
        return result

    return _fake


def _async_fake_call(func):
    async def _fake(**kwargs):
        return func(**kwargs)

    return _fake


def _single_constraint_task(param_mapping: dict[str, str], value: int = 1) -> dict[tuple, int]:
    return {hashable_dep(("single", "sample_constraint", param_mapping)): value}


def test_dfsgather_params_task_canonicalizes_optional_and_skips_value_literals():
    task = _single_constraint_task(
        {
            "account": "account_id",
            "flag": "optional use_credit",
            "literal_flag": "value True",
        }
    )

    assert dfsgather_params_task(task) == {"account_id", "use_credit"}


def test_gather_constraint_placeholders_canonicalizes_optional_and_skips_value_literals():
    task = _single_constraint_task(
        {
            "account": "account_id",
            "flag": "optional use_credit",
            "literal_flag": "value True",
        }
    )

    assert _gather_constraint_placeholders(task) == ["account_id", "use_credit"]


def test_gather_verb_constrs_displays_canonical_optional_parameter_names_and_literals():
    task = _single_constraint_task(
        {
            "account": "account_id",
            "flag": "optional use_credit",
            "literal_flag": "value True",
            "literal_policy": 'value "refund"',
            "literal_quantity": "value 1",
        }
    )

    rendered = gather_verb_constrs(
        task,
        {"sample_constraint": 'Use {flag} with {account}, {literal_flag}, "{literal_policy}", and {literal_quantity}.'},
        {"sample_constraint": 'Do not use {flag} with {account}, {literal_flag}, "{literal_policy}", and {literal_quantity}.'},
        {},
        set(),
    )

    assert 'Use use_credit with account_id, True, "refund", and 1.' in rendered
    assert 'Consider the parameter(s) "account_id" and "use_credit".' in rendered
    assert "optional use_credit" not in rendered
    assert "the literal value" not in rendered


def test_render_constraint_progression_description_displays_canonical_optional_names_and_literals():
    rendered = _render_constraint_progression_description(
        "sample_constraint",
        {
            "account": "account_id",
            "flag": "optional use_credit",
            "literal_flag": "value True",
            "literal_policy": 'value "refund"',
            "literal_quantity": "value 1",
        },
        {"sample_constraint": 'Use {flag} with {account}, {literal_flag}, "{literal_policy}", and {literal_quantity}.'},
        {},
        {},
    )

    assert rendered == 'Use use_credit with account_id, True, "refund", and 1.'


def test_planner_evidence_omits_abcd_short_circuited_identity_constraint():
    from env.domains.abcd.abcd_assistant import negative_constraint_descriptions, positive_constraint_descriptions

    pull_up_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_dep = (
        "single",
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id"},
    )
    dependency_tree = ("chain", [pull_up_dep, identity_dep])
    raw_task_perm = {
        hashable_dep(pull_up_dep): 0,
        hashable_dep(identity_dep): 0,
    }
    packet = build_planner_evidence_packet(
        domain_str="abcd",
        actions=["update_account_name"],
        action_task_perms=[raw_task_perm],
        action_task_results=[0],
        constr_action_results=[-1],
        list_sequence_prompt=[],
        action_dependency_trees={"update_account_name": dependency_tree},
        prompting_static_info=(
            "ABCD",
            "",
            {"update_account_name": "Update an account name."},
            {"update_account_name": "Returns whether the account name was updated."},
            positive_constraint_descriptions,
            negative_constraint_descriptions,
            {},
            set(),
            {},
        ),
        prompting_constructed_info=(
            {"update_account_name": {"real_name", "account_id"}},
            {"real_name": "string", "account_id": "string"},
            {},
            {},
            {},
            set(),
        ),
    )

    constraints_text = "\n".join(packet.step_contexts[0].constraint_descriptions or [])
    failed_constraints_text = "\n".join(packet.step_contexts[0].failed_constraint_descriptions or [])
    progression_names = [row.constraint_name for row in packet.constraint_progression]

    assert "pull_up_account" in progression_names
    assert "verify_identity_for_account_management" not in progression_names
    assert "must not exist" in constraints_text
    assert "account management" not in constraints_text
    assert "account management" not in failed_constraints_text


class _DummyLogger:
    def info(self, *_args, **_kwargs):
        return None

    def debug(self, *_args, **_kwargs):
        return None

    def warning(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None


class _DummyProvider:
    def force_flush(self):
        return None


class _CollectingLogger:
    def __init__(self):
        self.messages: list[str] = []

    def info(self, message, *_args, **_kwargs):
        self.messages.append(str(message))

    def debug(self, message, *_args, **_kwargs):
        self.messages.append(str(message))

    def warning(self, message, *_args, **_kwargs):
        self.messages.append(str(message))

    def error(self, message, *_args, **_kwargs):
        self.messages.append(str(message))


class _FutureAwareLogTestDatabaseFilter(DatabaseFilter):
    @property
    def list_filter_database(self):
        return [self.filterdatabase_bad_initial]

    @property
    def list_filter_depparam(self):
        return [self.filterdepparam_bad_limit]

    @property
    def list_filter_userknown(self):
        return [self.filteruserknown_bad_username]

    def filterdatabase_bad_initial(self, state):
        return state.get("valid_db") is True, "initial database must set valid_db=true"

    def filterdepparam_bad_limit(self, state):
        return state.get("limit") == 5, "dependency parameter limit must equal 5"

    def filteruserknown_bad_username(self, state, action):
        return state.get("username") != "blocked", f"user-known username is blocked for {action}"


def _minimal_future_aware_kwargs(generation_module, **overrides):
    from env.gen_helpers.planner.types import SequencePlanningResult

    kwargs = {
        "actions": ["first_action"],
        "action_task_perms": [{}],
        "action_task_results": [1],
        "constr_action_results": [-1],
        "sequence_filter": None,
        "list_sequence_prompt": [],
        "sequence_filter_verifier": None,
        "database_filter": None,
        "client": cast(Any, SimpleNamespace(beta=True)),
        "chatgpt_kwargs": {},
        "critic_chatgpt_kwargs": {},
        "indent_amount": 2,
        "prompting_static_info": (
            "assistant",
            "",
            {"first_action": "First action"},
            {},
            {},
            {},
            set(),
            set(),
            {"username": "username"},
        ),
        "prompting_constructed_info": (
            {"first_action": {"username"}},
            {"username": ["str"]},
            {},
            {},
            {},
            "",
        ),
        "verification_static_info": (None, "fake", None, None, None),
        "verification_constructed_info": ({}, {}, {}),
        "assist_name": "fake",
        "generation_limit_task": 1,
        "generation_limit_taskseq": 2,
        "global_seed": 1,
        "admitted_planning_result": SequencePlanningResult(decision="pass", rationale="ok"),
    }
    kwargs.update(overrides)
    return kwargs


def _perm_value(constr_name: str, param_mapping: dict[str, str], value: int) -> dict[tuple, int]:
    return {hashable_dep(("single", constr_name, param_mapping)): value}


def _dummy_provider_client() -> Any:
    return object()


def test_verify_generation_success_post_action_filter_does_not_stop_replay(
    monkeypatch,
):
    import env.gen_helpers.database_filter as database_filter_module
    import env.gen_helpers.task_verification as task_verification_module

    strict_instances = []
    validation_calls = []

    class _ReplayDomain:
        def __init__(self, data, *_args, **_kwargs):
            self.data = data
            self.calls: list[str] = []
            self.database_reads = 0
            strict_instances.append(self)

        def evaluation_get_domain_system(self):
            return self

        def evaluation_get_state_tracker(self):
            return None

        def evaluation_get_database(self):
            self.database_reads += 1
            return self.data

        def mutate_state(self, token, **_kwargs):
            del token
            self.calls.append("mutate_state")
            self.data["valid_db"] = False
            return True

        def final_lookup(self, **_kwargs):
            self.calls.append("final_lookup")
            return True

    class _ReplayDatabaseFilter:
        def filter_state(self, state, state_option, action=None):
            validation_calls.append((state_option, action))
            if state_option == 0 and state.get("valid_db") is not True:
                return False, ["database must remain valid"], ["valid_database"]
            return True, [], []

    monkeypatch.setitem(task_verification_module.domain_keys, "replay_test", _ReplayDomain)
    monkeypatch.setitem(task_verification_module.domain_keys, "replay_test_strict", _ReplayDomain)
    monkeypatch.setitem(
        database_filter_module.domain_database_filter_keys,
        "replay_test",
        _ReplayDatabaseFilter,
    )

    prerequisite = ("single", "mutate_state", {"token": "token"})
    replay_trace = task_verification_module.SemanticReplayTrace()
    encoded, *_, action_return_log = task_verification_module.verify_generation_success(
        task_obj=task_verification_module.VerificationTaskPayload.from_dicts(
            initial_database={"valid_db": True},
            dependency_parameters={},
            user_known={"token": "value"},
        ),
        domain_str="replay_test",
        user_goal="final_lookup",
        act_innate_deps={"mutate_state": None, "final_lookup": None},
        act_def_deps={"mutate_state": None, "final_lookup": prerequisite},
        act_def_dep_perms={"mutate_state": None, "final_lookup": prerequisite},
        task_single={hashable_dep(prerequisite): 1},
        task_succ=True,
        constr_action_succ=True,
        cl={"state_mutated": ("mutate_state", {"token": "token"})},
        cd={},
        action_parameters={"mutate_state": {"token"}, "final_lookup": set()},
        replay_trace=replay_trace,
        sequence_step_index=4,
    )

    strict_domain = strict_instances[0]
    assert encoded == 7
    assert strict_domain.calls == ["mutate_state", "final_lookup"]
    assert action_return_log == [
        ("mutate_state", True),
        ("final_lookup", True),
    ]
    assert validation_calls == []
    assert [entry.step_index for entry in replay_trace.entries] == [4, 4]
    assert [entry.action for entry in replay_trace.entries] == [
        "mutate_state",
        "final_lookup",
    ]
    assert replay_trace.entries[0].parameters == {"token": "value"}
    assert replay_trace.entries[0].result is True
    assert replay_trace.entries[0].post_database == {"valid_db": False}


def _run_final_action_database_replay(
    monkeypatch,
    *,
    mutates_database: bool,
    mutation_is_net_equal: bool = False,
):
    import env.gen_helpers.database_filter as database_filter_module
    import env.gen_helpers.task_verification as task_verification_module

    strict_instances = []
    validation_calls = []

    class _ReplayDomain:
        def __init__(self, data, *_args, **_kwargs):
            self.data = data
            self.calls: list[str] = []
            self.database_reads = 0
            strict_instances.append(self)

        def evaluation_get_domain_system(self):
            return self

        def evaluation_get_state_tracker(self):
            return None

        def evaluation_get_database(self):
            self.database_reads += 1
            return self.data

        def return_item(self, **_kwargs):
            self.calls.append("return_item")
            if not mutation_is_net_equal:
                self.data["valid_db"] = False
            return True

        def internal_get_interaction_time(self, **_kwargs):
            self.calls.append("internal_get_interaction_time")
            return True

    class _ReplayDatabaseFilter:
        def filter_state(self, state, state_option, action=None):
            validation_calls.append((state_option, action))
            if state_option == 0 and state.get("valid_db") is not True:
                return False, ["database must remain valid"], ["valid_database"]
            return True, [], []

    monkeypatch.setitem(task_verification_module.domain_keys, "abcd", _ReplayDomain)
    monkeypatch.setitem(task_verification_module.domain_keys, "abcd_strict", _ReplayDomain)
    monkeypatch.setitem(
        database_filter_module.domain_database_filter_keys,
        "abcd",
        _ReplayDatabaseFilter,
    )

    action = "return_item" if mutates_database else "internal_get_interaction_time"
    encoded, *_, action_return_log = task_verification_module.verify_generation_success(
        task_obj=task_verification_module.VerificationTaskPayload.from_dicts(
            initial_database={"valid_db": True},
            dependency_parameters={},
            user_known={},
        ),
        domain_str="abcd",
        user_goal=action,
        act_innate_deps={action: None},
        act_def_deps={action: None},
        act_def_dep_perms={action: None},
        task_single={},
        task_succ=True,
        constr_action_succ=True,
        cl={},
        cd={},
        action_parameters={action: set()},
    )
    strict_domain = strict_instances[0]
    return (
        encoded,
        strict_domain.calls,
        strict_domain.database_reads,
        validation_calls,
        action_return_log,
    )


def test_verify_generation_success_post_action_filter_does_not_clear_constraint_bit(
    monkeypatch,
):
    encoded, strict_calls, database_reads, validation_calls, action_return_log = _run_final_action_database_replay(
        monkeypatch,
        mutates_database=True,
    )

    assert encoded == 7
    assert strict_calls == ["return_item"]
    assert database_reads == 1
    assert validation_calls == []
    assert action_return_log == [("return_item", True)]


def test_verify_generation_success_skips_database_validation_after_read_only_final_goal(monkeypatch):
    encoded, strict_calls, database_reads, validation_calls, action_return_log = _run_final_action_database_replay(
        monkeypatch,
        mutates_database=False,
    )

    assert encoded == 7
    assert strict_calls == ["internal_get_interaction_time"]
    assert database_reads == 1
    assert validation_calls == []
    assert action_return_log == [("internal_get_interaction_time", True)]


def test_verify_generation_success_does_not_filter_net_equal_post_action_state(
    monkeypatch,
):
    encoded, strict_calls, database_reads, validation_calls, action_return_log = _run_final_action_database_replay(
        monkeypatch,
        mutates_database=True,
        mutation_is_net_equal=True,
    )

    assert encoded == 7
    assert strict_calls == ["return_item"]
    assert database_reads == 1
    assert validation_calls == []
    assert action_return_log == [("return_item", True)]


def test_semantic_replay_rejects_persisted_completed_refund_initiation_shape():
    from env.domains.abcd.abcd import ABCD, default_data, default_dependency_parameters
    from env.gen_helpers.task_verification import VerificationTaskPayload, verify_generation_success

    aid, ard, acd, constraint_links, constraint_dependencies, _ = gather_domain_assistant_info("abcd")
    default_dependencies = gather_action_default_dependencies(
        ard,
        acd,
        constraint_dependencies,
    )
    initiation_dependency = default_dependencies["initiate_refund"]
    successful_permutations = get_dep_perms(initiation_dependency)[True]
    task_single = {
        constraint: outcomes[0]
        for constraint, outcomes in successful_permutations.items()
    }
    action_parameters = get_action_parameters(
        ABCD(copy.deepcopy(default_data)),
        domain_assistant_keys["abcd"],
    )
    completed_order = copy.deepcopy(default_data)
    completed_order["orders"]["3348917502"]["refund_status"] = "complete"
    completed_order["orders"]["3348917502"]["refund_method"] = "gift_card"
    completed_order["orders"]["3348917502"]["refunded_items"] = {"michael_kors jeans": 1}

    encoded, *_ = verify_generation_success(
        task_obj=VerificationTaskPayload.from_dicts(
            initial_database=completed_order,
            dependency_parameters=default_dependency_parameters,
            user_known={
                "real_name": "crystal minh",
                "account_id": "xjiw8ufp3b",
                "email": "cminh730@email.com",
                "username": "cminh730",
                "order_id": "3348917502",
                "items": ["michael_kors jeans"],
                "quantities": [1],
                "refund_method": "gift_card",
            },
        ),
        domain_str="abcd",
        user_goal="initiate_refund",
        act_innate_deps=aid,
        act_def_deps=default_dependencies,
        act_def_dep_perms=default_dependencies,
        task_single=task_single,
        task_succ=True,
        constr_action_succ=True,
        cl=constraint_links,
        cd=constraint_dependencies,
        action_parameters=action_parameters,
    )

    assert encoded == 4


def _dep_contains_constraint(dep: Dep, constraint_name: str) -> bool:
    return any(
        constr_name.removeprefix("not ") == constraint_name
        for _, constr_name, _ in dfsgather_constr_singles_dep_list(dep)
    )


def _hotel_semantic_group_inputs() -> tuple[
    dict[str, list[Dep]],
    dict[str, list[Dep]],
    dict[str, list[Dep]],
    dict[str, dict[str, Dep | list[Dep] | tuple[Dep, ...]]],
]:
    aid, ard, acd, _, _, _ = gather_domain_assistant_info("hotel")
    action_list_dependencies_original = gather_dependency_original_permutations(ard, acd)
    action_list_dependencies_unpruned = gather_dependency_original_permutations(ard, acd, prune_dep=False)
    action_selection_units = gather_action_selection_units(ard, acd)
    semantic_groups: dict[str, dict[str, Dep | list[Dep] | tuple[Dep, ...]]] = {
        "overlapping_booking": {
            "book_room": (
                ("single", "not has_overlapping_booking_for_booking", {
                    "guest_name": "guest_name",
                    "check_in_date": "check_in_date",
                    "check_out_date": "check_out_date",
                }),
            ),
            "modify_reservation": (
                ("single", "not has_overlapping_booking_for_modification", {
                    "guest_name": "guest_name",
                    "check_in_date": "check_in_date",
                    "check_out_date": "check_out_date",
                    "old_check_in_date": "old_check_in_date",
                    "old_check_out_date": "old_check_out_date",
                }),
            ),
        },
    }
    return {
        "book_room": action_list_dependencies_original["book_room"],
        "modify_reservation": action_list_dependencies_original["modify_reservation"],
    }, {
        "book_room": action_list_dependencies_unpruned["book_room"],
        "modify_reservation": action_list_dependencies_unpruned["modify_reservation"],
    }, {
        "book_room": action_selection_units["book_room"],
        "modify_reservation": action_selection_units["modify_reservation"],
    }, semantic_groups


def _make_fixed_action_selector(actions: list[str]):
    action_iter = iter(actions)
    return lambda: next(action_iter)


def _build_dual_handler_logger(log_path: Path) -> tuple[logging.Logger, io.StringIO]:
    logger = logging.getLogger(f"test_generation_prompt_logger_{log_path.stem}")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    stream_buffer = io.StringIO()
    stream_handler = logging.StreamHandler(stream_buffer)
    stream_handler.setLevel(logging.DEBUG)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)
    return logger, stream_buffer


def test_verify_future_aware_step_builds_verification_payload_without_crashing(monkeypatch):
    import env.gen_helpers.verification.future_step_verifier as generation_module

    captured_task_obj = {}
    current_database = {"records": [{"token": "abc"}]}
    dep_params = {"site": "library"}
    user_known = {"token": "abc"}

    def _fake_verify_correct_data_format(task_obj, *_args, **_kwargs):
        captured_task_obj["value"] = task_obj
        return 0

    monkeypatch.setattr(generation_module, "verify_correct_data_format", _fake_verify_correct_data_format)
    monkeypatch.setattr(
        generation_module,
        "verify_generation_success",
        lambda *_args, **_kwargs: (7, {"verified": True}, {"match": (1, 1)}, set(), []),
    )

    ok, final_db, veri, randomized_user_known, final_seen, action_return_log = generation_module.verify_future_aware_step(
        action="lookup",
        user_known=user_known,
        current_database=current_database,
        dep_params=dep_params,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        prompting_constructed_info=(
            {"lookup": ["token"]},
            {"token": "string"},
            {"records": [{"token": ""}]},
            {},
            {"site": ""},
            set(),
        ),
        verification_static_info=({}, "fake", {}, {}, {}),
        verification_constructed_info=({}, {}, {}),
        global_seed=17,
        final_seen={},
        task_index=0,
    )

    assert ok is True
    assert final_db == {"verified": True}
    assert veri == {
        "verification": {"match": (1, 1)},
        "ignored_constraints": [],
        "encoded": 7,
    }
    assert randomized_user_known == user_known
    assert final_seen == {}
    assert action_return_log == []
    assert json.loads(captured_task_obj["value"].initial_database_str) == current_database
    assert json.loads(captured_task_obj["value"].dependency_parameters_str) == dep_params
    assert json.loads(captured_task_obj["value"].user_known_str) == user_known


def test_verify_future_aware_step_accepts_post_action_filter_rejection_without_retry(
    monkeypatch,
):
    import env.gen_helpers.task_verification as task_verification
    import env.gen_helpers.verification.future_step_verifier as generation_module
    from env.gen_helpers.database_filter import domain_database_filter_keys

    filter_calls = []

    class _MutatingDomain:
        def __init__(self, data=None, *_args, **_kwargs):
            self.data = data or {"valid_db": True}

        def evaluation_get_domain_system(self):
            return self

        def evaluation_get_state_tracker(self):
            return None

        def evaluation_get_database(self):
            return self.data

        def mutate(self, **kwargs):
            kwargs.pop("disable_addons", None)
            self.data["valid_db"] = False
            return True

    class _InitialDatabaseFilter:
        def filter_state(self, state, state_option, action=None):
            filter_calls.append((copy.deepcopy(state), state_option, action))
            return False, [], ["initial_database_only"]

    monkeypatch.setitem(task_verification.domain_keys, "candidate_scope", _MutatingDomain)
    monkeypatch.setitem(
        task_verification.domain_keys,
        "candidate_scope_strict",
        _MutatingDomain,
    )
    monkeypatch.setitem(
        domain_database_filter_keys,
        "candidate_scope",
        _InitialDatabaseFilter,
    )

    ok, final_db, verification, *_ = generation_module.verify_future_aware_step(
        action="mutate",
        user_known={},
        current_database={"valid_db": True},
        dep_params={},
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        prompting_constructed_info=(
            {"mutate": set()},
            {},
            {"valid_db": True},
            {},
            {},
            set(),
        ),
        verification_static_info=(
            {},
            "candidate_scope",
            {"mutate": None},
            {},
            {},
        ),
        verification_constructed_info=(
            {"mutate": None},
            {"mutate": None},
            {"mutate": set()},
        ),
        global_seed=17,
        final_seen={},
        task_index=0,
    )

    assert ok is True
    assert final_db == {"valid_db": False}
    assert verification["encoded"] == 7
    assert filter_calls == []


def test_verify_future_aware_step_uses_generation_facing_short_circuit_target(monkeypatch):
    import env.gen_helpers.verification.future_step_verifier as generation_module

    pull_up_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_dep = (
        "single",
        "verify_identity_for_account_management",
        {"pin": "pin", "real_name": "real_name", "account_id": "account_id"},
    )
    dependency_tree = ("chain", [pull_up_dep, identity_dep])
    pull_up_key = hashable_dep(pull_up_dep)
    identity_key = hashable_dep(identity_dep)
    raw_task_perm = {
        pull_up_key: 0,
        identity_key: 0,
    }
    captured = {}

    def _fake_verify_correct_data_format(
        _task_obj,
        _example_database,
        _dep_params_for_prompt,
        user_params,
        _action_parameter_types,
        *_args,
        **_kwargs,
    ):
        captured["user_params"] = user_params
        return 0

    def _fake_verify_generation_success(_task_obj, *_args, **_kwargs):
        captured["task_single"] = _args[5]
        return 7, {"verified": True}, {}, set(), []

    monkeypatch.setattr(generation_module, "verify_correct_data_format", _fake_verify_correct_data_format)
    monkeypatch.setattr(generation_module, "verify_generation_success", _fake_verify_generation_success)

    ok, *_ = generation_module.verify_future_aware_step(
        action="update_account_name",
        user_known={"real_name": "Missing Person", "account_id": "missing"},
        current_database={"accounts": {}},
        dep_params={},
        action_task_perm=raw_task_perm,
        action_task_result=False,
        constr_action_result=False,
        prompting_constructed_info=(
            {"update_account_name": {"real_name", "account_id"}},
            {"real_name": "string", "account_id": "string", "pin": "string"},
            {"accounts": {}},
            {},
            {},
            set(),
        ),
        verification_static_info=({}, "abcd", {}, {}, {}),
        verification_constructed_info=(
            {"update_account_name": dependency_tree},
            {"update_account_name": dependency_tree},
            {"update_account_name": {"real_name", "account_id"}},
        ),
        global_seed=17,
        final_seen={},
        task_index=0,
    )

    assert ok is True
    assert captured["task_single"] == {pull_up_key: 0}
    assert identity_key not in captured["task_single"]
    assert "pin" not in captured["user_params"]
    assert raw_task_perm[identity_key] == 0


def test_verify_future_aware_step_rejects_extra_user_known_keys():
    import env.gen_helpers.verification.future_step_verifier as generation_module

    ok, final_db, veri, randomized_user_known, final_seen, action_return_log = generation_module.verify_future_aware_step(
        action="update_membership",
        user_known={"username": "mario", "prior_balance": 10.0},
        current_database={"accounts": {"mario": {"balance": 10.0}}},
        dep_params={"membership_monthly_fee": 5.0},
        action_task_perm={
            hashable_dep(("single", "logged_in_user", {"username": "username"})): 1,
            hashable_dep(("single", "sufficient_account_balance_for_membership", {"username": "username"})): 1,
        },
        action_task_result=True,
        constr_action_result=True,
        prompting_constructed_info=(
            {"update_membership": {"username"}},
            {"username": ["string"], "prior_balance": ["number"]},
            {"accounts": {}},
            {},
            {"membership_monthly_fee": 5.0},
            set(),
        ),
        verification_static_info=({}, "library", {}, {}, {}),
        verification_constructed_info=(
            {"update_membership": None},
            {"update_membership": None},
            {"update_membership": {"username"}},
        ),
        global_seed=19,
        final_seen={},
        task_index=0,
    )

    assert ok is False
    assert final_db is None
    assert veri == {"basic_verification_code": 2}
    assert randomized_user_known is None
    assert final_seen is None
    assert action_return_log == []


def test_dependency_parameter_schema_validation_rejects_extra_keys():
    from env.gen_helpers.planner.dependency_schema import (
        dependency_parameter_key_errors,
        render_dependency_parameter_key_retry_guidance,
    )

    allowed = ["maximum_deposit", "maximum_exchange"]
    candidate = {
        "maximum_deposit": 10000,
        "maximum_exchange": 3000,
        "new_admin_password": "bad-extra-key",
    }

    errors = dependency_parameter_key_errors(candidate, allowed)

    assert errors == [
        "Unexpected dependency parameter keys: new_admin_password.",
    ]
    retry_guidance = render_dependency_parameter_key_retry_guidance(errors, allowed)
    assert "Preserve exactly these dependency parameter keys: maximum_deposit, maximum_exchange." in retry_guidance
    assert "Remove keys that are not in the allowed list." in retry_guidance


def test_dependency_parameter_schema_validation_rejects_missing_keys():
    from env.gen_helpers.planner.dependency_schema import dependency_parameter_key_errors

    errors = dependency_parameter_key_errors({"maximum_deposit": 10000}, ["maximum_deposit", "maximum_exchange"])

    assert errors == [
        "Missing dependency parameter keys: maximum_exchange.",
    ]


def test_dependency_parameter_schema_helpers_handle_none_inputs():
    from env.gen_helpers.planner.dependency_schema import (
        dependency_parameter_key_errors,
        dependency_parameter_keys,
        render_allowed_dependency_parameter_keys,
        render_dependency_parameter_key_retry_guidance,
    )

    assert dependency_parameter_keys(None) == []
    assert dependency_parameter_key_errors(None, ["maximum_deposit"]) == [
        "Missing dependency parameter keys: maximum_deposit.",
    ]
    assert render_allowed_dependency_parameter_keys(None) == "- None."

    retry_guidance = render_dependency_parameter_key_retry_guidance([], None)

    assert "Preserve exactly these dependency parameter keys: none." in retry_guidance


def test_verify_future_aware_step_randomizes_user_known_and_final_db(monkeypatch):
    import env.gen_helpers.verification.future_step_verifier as generation_module
    from env.misc_helpers.logs_and_metrics import set_transform_logger

    captured_task_obj = {}
    transform_buffer = io.StringIO()
    transform_logger = logging.getLogger("test_future_aware_step_transform_log")
    transform_logger.setLevel(logging.INFO)
    transform_logger.handlers.clear()
    transform_logger.propagate = False
    transform_handler = logging.StreamHandler(transform_buffer)
    transform_handler.setFormatter(logging.Formatter("%(message)s"))
    transform_logger.addHandler(transform_handler)
    mapping = [
        {
            "id": "token",
            "targets": [
                {
                    "kind": "field_value_path",
                    "state": "database",
                    "path": "$.records.*.token",
                },
                {
                    "kind": "field_value_name",
                    "state": "user_known",
                    "field_names": ["token"],
                },
            ],
            "generator": {"template": "{alnum_upper:6}"},
            "random_seed": "token_{original_value}",
        }
    ]

    def _fake_verify_correct_data_format(task_obj, *_args, **_kwargs):
        captured_task_obj["value"] = task_obj
        return 0

    def _fake_verify_generation_success(task_obj, *_args, **_kwargs):
        return (
            7,
            {"records": [{"token": "server-token"}]},
            {"match": (1, 1)},
            set(),
            [],
        )

    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: mapping)
    monkeypatch.setattr(generation_module, "verify_correct_data_format", _fake_verify_correct_data_format)
    monkeypatch.setattr(generation_module, "verify_generation_success", _fake_verify_generation_success)
    set_transform_logger(transform_logger)

    try:
        ok, final_db, veri, randomized_user_known, final_seen, action_return_log = generation_module.verify_future_aware_step(
            action="lookup",
            user_known={"token": "abc"},
            current_database={"records": [{"token": "abc"}]},
            dep_params={"site": "library"},
            action_task_perm={},
            action_task_result=True,
            constr_action_result=True,
            prompting_constructed_info=(
                {"lookup": ["token"]},
                {"token": "string"},
                {"records": [{"token": ""}]},
                {},
                {"site": ""},
                set(),
            ),
            verification_static_info=({}, "fake", {}, {}, {}),
            verification_constructed_info=({}, {}, {}),
            global_seed=17,
            final_seen={},
            task_index=0,
        )
    finally:
        transform_handler.flush()
        transform_logger.handlers.clear()
        set_transform_logger(None)

    assert ok is True
    assert veri == {
        "verification": {"match": (1, 1)},
        "ignored_constraints": [],
        "encoded": 7,
    }
    assert randomized_user_known is not None
    assert final_db is not None
    assert final_seen is not None
    assert json.loads(captured_task_obj["value"].user_known_str)["token"] != "abc"
    assert randomized_user_known["token"] == json.loads(captured_task_obj["value"].user_known_str)["token"]
    assert final_db["records"][0]["token"] != "server-token"
    assert randomized_user_known["token"] in final_seen["token"]
    assert final_db["records"][0]["token"] in final_seen["token"]
    transform_log = transform_buffer.getvalue()
    assert "raw_user_known" in transform_log
    assert "randomized_user_known" in transform_log
    assert "raw_final_db" in transform_log
    assert "randomized_final_db" in transform_log
    assert "final_seen_new_entries" in transform_log


@pytest.mark.asyncio
async def test_generate_initial_state_from_planning_result_logs_prompt_to_file_only(monkeypatch, tmp_path):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.misc_helpers.logs_and_metrics import set_logger

    prompt_log_path = tmp_path / "initial_state.log"
    logger, stream_buffer = _build_dual_handler_logger(prompt_log_path)
    set_logger(logger)

    monkeypatch.setattr(
        generation_module,
        "async_call_llm",
        _async_fake_result((
            SimpleNamespace(
                initial_database_str=json.dumps({"records": [{"id": 1}]}),
                dependency_parameters_str=json.dumps({"site": "library"}),
            ),
            SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )),
    )

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The lookup sequence can be generated directly.",
    )

    try:
        initial_db, dep_params, _usage = await generation_module.async_generate_initial_state_from_planning_result(
            planning_result=planning_result,
            actions=["lookup_book"],
            list_sequence_prompt=["The library must already contain the requested book."],
            prompting_constructed_info=(
                {},
                {},
                {"records": [{"id": 0}]},
                {"records": "Existing library inventory."},
                {"site": "main"},
                set(),
            ),
            client=cast(Any, SimpleNamespace(beta=object())),
            chatgpt_kwargs={},
            generation_limit=1,
            indent_amount=2,
        )
    finally:
        set_logger(None)
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    log_text = prompt_log_path.read_text(encoding="utf-8")
    assert initial_db == {"records": [{"id": 1}]}
    assert dep_params == {"site": "library"}
    assert "INITIAL DATABASE GENERATION PROMPT:" in log_text
    assert "Prompt:" not in log_text
    assert "## Goal" in log_text
    assert "## Sequence Requirements" in log_text
    assert "## Database Field Descriptions" in log_text
    assert "Response:" in log_text
    assert '"records": [' in log_text
    assert '"site": "library"' in log_text
    assert stream_buffer.getvalue() == ""


@pytest.mark.asyncio
async def test_async_generate_initial_state_from_planning_result_uses_async_call_llm(monkeypatch):
    import asyncio
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    async def fake_async_call_llm(*_args, **_kwargs):
        return (
            SimpleNamespace(
                initial_database_str=json.dumps({"records": [{"id": 1}]}),
                dependency_parameters_str=json.dumps({"site": "library"}),
            ),
            SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(generation_module, "async_call_llm", fake_async_call_llm)

    async def scenario():
        initial_db, dep_params, _usage = await generation_module.async_generate_initial_state_from_planning_result(
            planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
            actions=["lookup_book"],
            list_sequence_prompt=[],
            prompting_constructed_info=({}, {}, {"records": []}, {}, {"site": "main"}, set()),
            client=cast(Any, SimpleNamespace(beta=object())),
            chatgpt_kwargs={},
            generation_limit=1,
            indent_amount=2,
        )
        assert initial_db == {"records": [{"id": 1}]}
        assert dep_params == {"site": "library"}

    await scenario()


def test_build_idgp_prompt_includes_initial_state_generation_guidance():
    from env.gen_helpers.planner.generation_prompts import build_idgp_prompt
    from env.gen_helpers.planner.types import PlannerCondition, SequencePlanningResult

    planning_result = SequencePlanningResult(
        decision="conditional_pass",
        rationale="The initial database must cedar opening an account.",
        database_conditions=[
            PlannerCondition(
                condition="The initial database must cedar opening an account.",
                rationale="The sequence starts from an account-opening workflow.",
            )
        ],
    )

    prompt = build_idgp_prompt(
        planning_result=planning_result,
        actions=["open_account"],
        sequence_requirements=["The initial database must cedar opening an account."],
        example_database={"accounts": {}},
        example_database_descriptions={"accounts": "Bank accounts."},
        example_dep_params={"maximum_deposit": 100},
        indent_amount=2,
        generation_guidance_prompts=[
            "Maximum deposit in the dependency parameters need to be positive",
        ],
    )

    assert "## Initial-State Generation Guidance" in prompt
    assert "Generate the initial database and dependency parameters so these requirements hold:" in prompt
    assert "- Maximum deposit in the dependency parameters need to be positive" in prompt
    assert "filterdepparam" not in prompt


def test_idgp_prompt_includes_dependency_key_schema_context():
    from env.gen_helpers.planner.generation_prompts import build_idgp_prompt
    from env.gen_helpers.planner.types import SequencePlanningResult

    prompt = build_idgp_prompt(
        planning_result=SequencePlanningResult(decision="pass", rationale="No extra conditions."),
        actions=["set_admin_password", "transfer_funds"],
        sequence_requirements=[],
        example_database={"accounts": {}},
        example_database_descriptions={"accounts": "Bank accounts."},
        example_dep_params={"maximum_deposit": 10000, "maximum_exchange": 3000},
        indent_amount=2,
        generation_guidance_prompts=[
            "Add a dependency parameter named new_admin_password."
        ],
    )

    assert "## Dependency Parameter Context" in prompt
    assert "- `maximum_deposit`" in prompt
    assert "- `maximum_exchange`" in prompt
    assert "### Allowed dependency parameter keys" in prompt
    assert "Preserve exactly the allowed dependency-parameter keys and change only their values when necessary." in prompt
    assert prompt.index("## Database Field Descriptions") < prompt.index("## Editable Database Seed")
    assert prompt.index("## Editable Database Seed") < prompt.index("## Dependency Parameter Context")
    assert prompt.index("## Dependency Parameter Context") < prompt.index("## Editable Dependency-Parameter Seed")
    assert "## Allowed Dependency Parameter Keys" not in prompt
    assert "user-known generation" not in prompt
    assert "Retry guidance cannot add, remove, or rename" not in prompt


def test_generation_prompts_render_action_constraints_from_planner_evidence():
    from env.gen_helpers.planner.generation_prompts import (
        build_idgp_prompt,
        build_it_ugp_prompt,
        build_iugp_prompt,
    )
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerStepContext, SequencePlanningResult

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The sequence can be generated.",
    )
    planner_evidence = PlannerEvidencePacket(
        domain="bank",
        implicit_rules=["Authenticated identity should generally remain coherent."],
        inherent_limitations=["The scenario reference time/date is fixed."],
        step_contexts=[
            PlannerStepContext(
                step_index=0,
                action="open_account",
                expected_outcome="success",
                constraint_descriptions=["The customer must exist before an account can be opened."],
                failed_constraint_descriptions=["The initial account number must not already be in use."],
            ),
            PlannerStepContext(
                step_index=1,
                action="deposit_check",
                expected_outcome="success",
                constraint_descriptions=["The deposit amount must be within the per-check limit."],
            ),
            PlannerStepContext(
                step_index=2,
                action="close_account",
                expected_outcome="failure",
                failed_constraint_descriptions=["The account must still have a nonzero balance."],
            ),
        ],
    )

    idgp_prompt = build_idgp_prompt(
        planning_result=planning_result,
        actions=["open_account", "deposit_check", "close_account"],
        sequence_requirements=[],
        example_database={"accounts": {}},
        example_database_descriptions={"accounts": "Bank accounts."},
        example_dep_params={"maximum_deposit": 100},
        indent_amount=2,
        planner_evidence=planner_evidence,
    )
    iugp_prompt = build_iugp_prompt(
        planning_result=planning_result,
        start_index=0,
        actions=["open_account", "deposit_check", "close_account"],
        current_database={"accounts": {}},
        dep_params={"maximum_deposit": 100},
        step_user_known_contracts=[],
        indent_amount=2,
        planner_evidence=planner_evidence,
    )
    it_ugp_prompt = build_it_ugp_prompt(
        planning_result=planning_result,
        start_index=1,
        actions=["open_account", "deposit_check", "close_account"],
        current_database={"accounts": {}},
        dep_params={"maximum_deposit": 100},
        accepted_user_known_prefix=[{"username": "alice"}],
        step_user_known_contracts=[],
        retry_requirement_prompts=[],
        indent_amount=2,
        planner_evidence=planner_evidence,
    )

    assert "## Action Constraint Requirements" in idgp_prompt
    assert "The customer must exist before an account can be opened." in idgp_prompt
    assert "The initial account number must not already be in use." in idgp_prompt
    assert "The deposit amount must be within the per-check limit." in idgp_prompt
    assert "The account must still have a nonzero balance." in idgp_prompt
    assert "## Sequence Reasoning Notes" in idgp_prompt
    assert "Authenticated identity should generally remain coherent." in idgp_prompt
    assert "The scenario reference time/date is fixed." in idgp_prompt
    assert "## Dependency Parameter Keys" not in idgp_prompt
    assert "account_open_allowed" not in idgp_prompt

    assert "The customer must exist before an account can be opened." in iugp_prompt
    assert "The deposit amount must be within the per-check limit." in iugp_prompt
    assert "The scenario reference time/date is fixed." in iugp_prompt

    assert "### Step 0: `open_account`" not in it_ugp_prompt
    assert "The customer must exist before an account can be opened." not in it_ugp_prompt
    assert "### Step 1: `deposit_check`" in it_ugp_prompt
    assert "The deposit amount must be within the per-check limit." in it_ugp_prompt
    assert "### Step 2: `close_account`" in it_ugp_prompt
    assert "The account must still have a nonzero balance." in it_ugp_prompt


def test_planner_evidence_markdown_renders_literal_parameter_values_without_explanatory_text():
    from env.gen_helpers.planner.markdown_rendering import render_planner_evidence_markdown
    from env.gen_helpers.planner.types import ConstraintProgressionRow, PlannerEvidencePacket, PlannerStepContext

    evidence = PlannerEvidencePacket(
        domain="abcd",
        step_contexts=[
            PlannerStepContext(step_index=0, action="update_refund", expected_outcome="success"),
        ],
        constraint_progression=[
            ConstraintProgressionRow(
                constraint_name="all_items_within_policy_window",
                parameters={
                    "items": "items",
                    "order_id": "order_id",
                    "policy_type": 'value "refund"',
                    "quantity": "value 1",
                },
                description='Every item in "items" must have a nonzero "refund" window and quantity 1.',
                values=["T"],
            )
        ],
    )

    markdown = render_planner_evidence_markdown(evidence)

    assert '"policy_type": "refund"' in markdown
    assert '"quantity": 1' in markdown
    assert "the literal value" not in markdown
    assert '\\"refund\\"' not in markdown


def test_user_known_generation_prompts_avoid_accept_prefix_reuse_pressure():
    from env.gen_helpers.planner.generation_prompts import build_iugp_prompt, build_it_ugp_prompt
    from env.gen_helpers.planner.types import SequencePlanningResult

    planning_result = SequencePlanningResult(decision="pass", rationale="ok")
    step_user_known_contracts = [
        {
            "action": "submit_claim",
            "exact_keys": ["username", "claim_id"],
            "parameters": [
                {
                    "name": "username",
                    "types": ["str"],
                    "description": "Authenticated username.",
                    "accepted_prefix_values": ["alice"],
                },
                {
                    "name": "claim_id",
                    "types": ["str"],
                    "description": "Claim identifier.",
                    "accepted_prefix_values": ["claim-1", "claim-2"],
                },
            ],
        }
    ]

    initial_prompt = build_iugp_prompt(
        planning_result=planning_result,
        actions=["login_user", "submit_claim"],
        start_index=1,
        current_database={"users": {"alice": {}}},
        dep_params={},
        step_user_known_contracts=step_user_known_contracts,
        indent_amount=2,
    )
    iterative_prompt = build_it_ugp_prompt(
        planning_result=planning_result,
        actions=["login_user", "submit_claim"],
        start_index=1,
        current_database={"users": {"alice": {}}},
        dep_params={},
        accepted_user_known_prefix=[{"username": "alice", "claim_id": "claim-1"}],
        step_user_known_contracts=step_user_known_contracts,
        retry_requirement_prompts=[],
        indent_amount=2,
    )

    for prompt in (initial_prompt, iterative_prompt):
        assert "Previously accepted values" not in prompt
        assert "Reuse when the step should stay consistent with the accepted prefix" not in prompt
        assert "choose a coherent value tuple from the authoritative state" in prompt
        assert "change the smallest relevant field while preserving any other required relationships" in prompt
        assert "For a step whose expected outcome is `FAILURE`, do not generate a fully successful user-known tuple" in prompt
        assert "choose a different coherent identity tuple unless planner conditions explicitly tie" in prompt
        assert "Vary non-identity user-known values across steps when constraints allow" in prompt
        assert "but keep identity fields such as usernames consistent when planner or domain constraints require one user" in prompt
        assert "Step 1: `submit_claim`" in prompt


def test_planner_prompt_shows_allowed_dependency_keys_without_values():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements

    evidence = PlannerEvidencePacket(
        domain="bank",
        dependency_parameter_keys=[
            "maximum_deposit",
            "maximum_exchange",
            "minimum_credit_score",
        ],
    )

    prompt = build_planner_prompt(
        "bank",
        PlannerRequirements(),
        evidence,
    )

    assert "## Allowed Dependency Parameter Keys" in prompt
    assert "- `maximum_deposit`" in prompt
    assert "- `maximum_exchange`" in prompt
    assert "- `minimum_credit_score`" in prompt
    assert "Use these keys only for dependency-parameter conditions." in prompt
    assert "Put action/user-known value consistency" in prompt
    assert "10000" not in prompt
    assert "3000" not in prompt


def test_planner_prompt_treats_failed_false_preconditions_as_expected_failure_reason():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements

    prompt = build_planner_prompt(
        "hotel",
        PlannerRequirements(),
        PlannerEvidencePacket(domain="hotel"),
    )

    assert "Failed actions with false preconditions are normally the intended reason for failure" in prompt
    assert "Do not reject merely because a failed step has a false hard precondition" in prompt


def test_hotel_planner_prompt_does_not_tie_reused_schema_placeholders_by_name():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements

    prompt = build_planner_prompt(
        "hotel",
        PlannerRequirements(),
        PlannerEvidencePacket(domain="hotel"),
    )

    assert "For hotel actions, repeated schema placeholder names such as `guest_name`" in prompt
    assert "`check_in_date`, `check_out_date`, `old_check_in_date`, `old_check_out_date`, `room_id`, and `order_id`" in prompt
    assert "are not same-value ties unless deterministic state-change summaries or explicit planner conditions tie them" in prompt


def test_hotel_planner_identity_tie_reject_is_coerced_to_pass():
    from env.gen_helpers.planner.service import _coerce_hotel_placeholder_identity_reject
    from env.gen_helpers.planner.types import SequencePlanningResult

    result = SequencePlanningResult(
        decision="reject",
        rationale="This is impossible because the same guest must be both a member and non-member.",
    )

    coerced = _coerce_hotel_placeholder_identity_reject("hotel", result)

    assert coerced.decision == "pass"
    assert "hotel placeholder identity tie" in coerced.rationale


def test_non_hotel_planner_identity_tie_reject_is_not_coerced():
    from env.gen_helpers.planner.service import _coerce_hotel_placeholder_identity_reject
    from env.gen_helpers.planner.types import SequencePlanningResult

    result = SequencePlanningResult(
        decision="reject",
        rationale="This is impossible because the same guest must be both a member and non-member.",
    )

    coerced = _coerce_hotel_placeholder_identity_reject("bank", result)

    assert coerced is result
    assert coerced.decision == "reject"


def test_bank_admin_password_consistency_is_prompted_as_user_known_not_new_dependency_key():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import (
        ConstraintProgressionRow,
        PlannerEvidencePacket,
        PlannerRequirements,
        PlannerStepContext,
    )

    evidence = PlannerEvidencePacket(
        domain="bank",
        dependency_parameter_keys=[
            "maximum_deposit",
            "maximum_exchange",
            "maximum_owed_balance",
            "minimum_account_balance_safety_box",
            "minimum_credit_score",
        ],
        step_contexts=[
            PlannerStepContext(
                step_index=8,
                action="set_admin_password",
                expected_outcome="success",
                action_description="Sets the admin password for their account.",
                parameter_placeholders=["username", "identification", "admin_password", "admin_password_new"],
            ),
            PlannerStepContext(
                step_index=9,
                action="transfer_funds",
                expected_outcome="success",
                action_description="Transfers funds.",
                parameter_placeholders=[
                    "username",
                    "identification",
                    "admin_password",
                    "destination_username",
                    "amount",
                    "unit",
                ],
            ),
        ],
        constraint_progression=[
            ConstraintProgressionRow(
                constraint_name="authenticate_admin_password",
                description="The user is able to authenticate the correct admin password.",
                parameters={"admin_password": "admin_password", "username": "username"},
                values=["not_applicable", "T"],
            )
        ],
        state_change_summaries=[
            "Step 8: `set_admin_password` expected `SUCCESS`.",
            "  - Replaces the account's admin password for later admin authentication.",
        ],
    )

    prompt = build_planner_prompt("bank", PlannerRequirements(), evidence)

    assert "admin_password_new" in prompt
    assert "Use these keys only for dependency-parameter conditions." in prompt
    assert "Put action/user-known value consistency" in prompt
    assert "`new_admin_password`" not in prompt


def test_initial_state_critic_prompt_constrains_retry_guidance_to_allowed_dependency_keys():
    from env.gen_helpers.planner.admission_prompts import build_initial_state_critic_prompt
    from env.gen_helpers.planner.types import PlannerCondition, SequencePlanningResult

    planning_result = SequencePlanningResult(
        decision="conditional_pass",
        rationale="A dependency parameter condition must hold.",
        dependency_parameter_conditions=[
            PlannerCondition(
                condition="maximum_deposit must be high enough.",
                rationale="A deposit step uses the configured maximum.",
            )
        ],
    )

    prompt = build_initial_state_critic_prompt(
        domain_str="bank",
        planning_result=planning_result,
        initial_database={"accounts": {}},
        dependency_parameters={"maximum_deposit": 10000},
        allowed_dependency_parameter_keys=["maximum_deposit"],
        deterministic_verifier_guidance=[],
    )

    assert "## Allowed Dependency Parameter Keys" in prompt
    assert "- `maximum_deposit`" in prompt
    assert "Retry guidance may change dependency-parameter values for allowed keys" in prompt
    assert "If the issue is action/user-known value consistency" in prompt


def test_checkpoint_spans_use_later_consumed_protected_producers():
    from env.gen_helpers.planner.checkpoints import compute_user_known_generation_span_end

    mapping = [
        {
            "id": "claim_id",
            "targets": [
                {"kind": "field_value_name", "state": "user_known", "field_names": ["claim_id"]},
            ],
            "protect": ["submit_claim"],
        }
    ]
    contracts = [
        {"action": "login_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        {"action": "submit_claim", "exact_keys": ["username", "amount"], "parameters": [{"name": "username"}, {"name": "amount"}]},
        {"action": "get_claim_details", "exact_keys": ["username", "claim_id"], "parameters": [{"name": "username"}, {"name": "claim_id"}]},
        {"action": "get_claim_history", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
    ]

    assert compute_user_known_generation_span_end(
        domain_str="healthcare",
        actions=["login_user", "submit_claim", "get_claim_details", "get_claim_history"],
        start_index=0,
        sequence_length=4,
        step_user_known_contracts=contracts,
        sensitive_randomization_mapping=mapping,
    ) == 2


def test_checkpoint_spans_include_explicit_non_sensitive_return_producers():
    from env.gen_helpers.planner.checkpoints import compute_user_known_generation_span_end

    contracts = [
        {"action": "process_guest_checkin", "exact_keys": ["guest_name"], "parameters": [{"name": "guest_name"}]},
        {"action": "place_room_service_order", "exact_keys": ["guest_name", "room_id"], "parameters": [{"name": "guest_name"}, {"name": "room_id"}]},
        {"action": "cancel_room_service_order", "exact_keys": ["guest_name", "room_id", "order_id"], "parameters": [{"name": "guest_name"}, {"name": "room_id"}, {"name": "order_id"}]},
    ]

    assert compute_user_known_generation_span_end(
        domain_str="hotel",
        actions=["process_guest_checkin", "place_room_service_order", "cancel_room_service_order"],
        start_index=0,
        sequence_length=3,
        step_user_known_contracts=contracts,
        sensitive_randomization_mapping=[],
    ) == 1


def test_healthcare_checkpoint_sequence_creates_three_checkpoints_and_four_user_known_generations():
    from env.gen_helpers.planner.checkpoints import compute_user_known_generation_span_end
    from tests.gen.helpers.checkpoint_test_helpers import (
        HEALTHCARE_CHECKPOINT_ACTIONS,
        healthcare_checkpoint_contracts,
        healthcare_sensitive_mapping,
    )

    first_end = compute_user_known_generation_span_end(
        domain_str="healthcare",
        actions=HEALTHCARE_CHECKPOINT_ACTIONS,
        start_index=0,
        sequence_length=len(HEALTHCARE_CHECKPOINT_ACTIONS),
        step_user_known_contracts=healthcare_checkpoint_contracts(0),
        sensitive_randomization_mapping=healthcare_sensitive_mapping(),
    )
    second_end = compute_user_known_generation_span_end(
        domain_str="healthcare",
        actions=HEALTHCARE_CHECKPOINT_ACTIONS,
        start_index=first_end,
        sequence_length=len(HEALTHCARE_CHECKPOINT_ACTIONS),
        step_user_known_contracts=healthcare_checkpoint_contracts(first_end),
        sensitive_randomization_mapping=healthcare_sensitive_mapping(),
    )
    third_end = compute_user_known_generation_span_end(
        domain_str="healthcare",
        actions=HEALTHCARE_CHECKPOINT_ACTIONS,
        start_index=second_end,
        sequence_length=len(HEALTHCARE_CHECKPOINT_ACTIONS),
        step_user_known_contracts=healthcare_checkpoint_contracts(second_end),
        sensitive_randomization_mapping=healthcare_sensitive_mapping(),
    )
    fourth_end = compute_user_known_generation_span_end(
        domain_str="healthcare",
        actions=HEALTHCARE_CHECKPOINT_ACTIONS,
        start_index=third_end,
        sequence_length=len(HEALTHCARE_CHECKPOINT_ACTIONS),
        step_user_known_contracts=healthcare_checkpoint_contracts(third_end),
        sensitive_randomization_mapping=healthcare_sensitive_mapping(),
    )

    assert (first_end, second_end, third_end, fourth_end) == (2, 4, 8, 10)


def test_user_known_checkpoint_prompt_omits_actions_after_span_end():
    from env.gen_helpers.planner.generation_prompts import build_iugp_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerStepContext, SequencePlanningResult

    planning_result = SequencePlanningResult(decision="pass", rationale="ok")
    evidence = PlannerEvidencePacket(
        domain="healthcare",
        step_contexts=[
            PlannerStepContext(step_index=0, action="login_user", expected_outcome="success"),
            PlannerStepContext(step_index=1, action="submit_claim", expected_outcome="success"),
            PlannerStepContext(step_index=2, action="get_claim_details", expected_outcome="success"),
        ],
    )

    prompt = build_iugp_prompt(
        planning_result=planning_result,
        planner_evidence=evidence,
        start_index=0,
        end_index_exclusive=2,
        actions=["login_user", "submit_claim", "get_claim_details"],
        current_database={"accounts": {}},
        dep_params={},
        step_user_known_contracts=[
            {"action": "login_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
            {"action": "submit_claim", "exact_keys": ["username", "amount"], "parameters": [{"name": "username"}, {"name": "amount"}]},
        ],
        indent_amount=2,
    )

    assert "Generate exactly one user-known dictionary per remaining action" in prompt
    assert "### Step 0: `login_user`" in prompt
    assert "### Step 1: `submit_claim`" in prompt
    assert "### Step 2: `get_claim_details`" not in prompt
    per_step_contract = prompt.split("## Per-Step User-Known Contract", 1)[1]
    assert "Step 0: `login_user`" in per_step_contract
    assert "Step 1: `submit_claim`" in per_step_contract
    assert "Step 2: `get_claim_details`" not in per_step_contract
    assert "Current Target Span" in prompt
    assert "Checkpoint reason" not in prompt
    assert "may use" not in prompt


@pytest.mark.asyncio
async def test_generate_user_known_suffix_from_planning_result_logs_prompt_to_file_only(monkeypatch, tmp_path):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.misc_helpers.logs_and_metrics import set_logger

    prompt_log_path = tmp_path / "suffix.log"
    logger, stream_buffer = _build_dual_handler_logger(prompt_log_path)
    set_logger(logger)

    monkeypatch.setattr(
        generation_module,
        "async_call_llm",
        _async_fake_result((
            SimpleNamespace(
                user_known_list_str=json.dumps([{"query": "Dune"}, {"reservation_id": "r-1"}]),
                generation_reasoning_str="The first step identifies the book and the second uses the reservation id.",
            ),
            SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )),
    )

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The suffix can be generated from current state.",
    )

    try:
        suffix_user_known, _usage = await generation_module.async_generate_user_known_suffix_from_planning_result(
            start_index=0,
            actions=["lookup_book", "reserve_book"],
            current_database={"records": [{"title": "Dune"}]},
            dep_params={"site": "main"},
            accepted_user_known_prefix=[],
            step_user_known_contracts=[
                {
                    "action": "lookup_book",
                    "exact_keys": ["query"],
                    "parameters": [
                        {
                            "name": "query",
                            "types": ["string"],
                            "description": "The search query for the requested book.",
                        }
                    ],
                },
                {
                    "action": "reserve_book",
                    "exact_keys": ["reservation_id"],
                    "parameters": [
                        {
                            "name": "reservation_id",
                            "types": ["string"],
                            "description": "The reservation id to use.",
                        }
                    ],
                },
            ],
            planning_result=planning_result,
            client=cast(Any, SimpleNamespace(beta=object())),
            chatgpt_kwargs={},
            generation_limit=1,
            indent_amount=2,
        )
    finally:
        set_logger(None)
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    log_text = prompt_log_path.read_text(encoding="utf-8")
    assert suffix_user_known == [{"query": "Dune"}, {"reservation_id": "r-1"}]
    assert "INITIAL USER-KNOWNS GENERATION PROMPT:" in log_text
    assert "Prompt:" not in log_text
    assert "## Goal" in log_text
    assert "## Per-Step User-Known Contract" in log_text
    assert "## Current Target Span" in log_text
    assert "## Accepted Prefix" not in log_text
    assert "Response:" in log_text
    assert '"query": "Dune"' in log_text
    assert '"reservation_id": "r-1"' in log_text
    assert stream_buffer.getvalue() == ""


@pytest.mark.asyncio
async def test_generate_user_known_suffix_from_planning_result_uses_iterative_prompt_for_regeneration(monkeypatch, tmp_path):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.misc_helpers.logs_and_metrics import set_logger

    prompt_log_path = tmp_path / "suffix_regen.log"
    logger, stream_buffer = _build_dual_handler_logger(prompt_log_path)
    set_logger(logger)

    monkeypatch.setattr(
        generation_module,
        "async_call_llm",
        _async_fake_result((
            SimpleNamespace(
                user_known_list_str=json.dumps([{"reservation_id": "r-2"}]),
                generation_reasoning_str="Keep the accepted prefix fixed and update only the remaining suffix.",
            ),
            SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )),
    )

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The remaining suffix can be regenerated from accepted prefix.",
    )

    try:
        suffix_user_known, _usage = await generation_module.async_generate_user_known_suffix_from_planning_result(
            start_index=1,
            actions=["lookup_book", "reserve_book"],
            current_database={"books": {"b1": {"title": "Dune", "count": 1}}},
            dep_params={"site": "main"},
            accepted_user_known_prefix=[{"query": "Dune"}],
            step_user_known_contracts=[
                {
                    "action": "reserve_book",
                    "exact_keys": ["reservation_id"],
                    "parameters": [
                        {
                            "name": "reservation_id",
                            "types": ["string"],
                            "description": "The reservation id to use.",
                        }
                    ],
                }
            ],
            planning_result=planning_result,
            client=cast(Any, SimpleNamespace(beta=object())),
            chatgpt_kwargs={},
            generation_limit=1,
            indent_amount=2,
            is_regeneration=True,
            retry_requirement_prompts=["Revise the remaining user-knowns so the suffix stays valid."],
        )
    finally:
        set_logger(None)
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    log_text = prompt_log_path.read_text(encoding="utf-8")
    assert suffix_user_known == [{"reservation_id": "r-2"}]
    assert "ITERATIVE USER-KNOWNS GENERATION PROMPT:" in log_text
    assert "Prompt:" not in log_text
    assert "## Accepted Prefix" in log_text
    assert "## Suffix Generation Guidance" in log_text
    assert "## Per-Step User-Known Contract" in log_text
    assert '`query` = "Dune"' in log_text
    assert "Revise the remaining user-knowns so the suffix stays valid." in log_text
    assert stream_buffer.getvalue() == ""


@pytest.mark.asyncio
async def test_generate_user_known_suffix_from_planning_result_accepts_span_end(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    captured: dict[str, object] = {}

    def fake_build_iugp_prompt(**kwargs):
        captured.update(kwargs)
        return "prompt"

    async def fake_call_llm(*_args, **_kwargs):
        return SimpleNamespace(
            user_known_list_str=json.dumps([{"username": "alice"}, {"username": "alice", "amount": 10.0}])
        ), None

    monkeypatch.setattr(generation_module, "build_iugp_prompt", fake_build_iugp_prompt)
    monkeypatch.setattr(generation_module, "async_call_llm", fake_call_llm)

    suffix_user_known, _usage = await generation_module.async_generate_user_known_suffix_from_planning_result(
        start_index=0,
        end_index_exclusive=2,
        actions=["login_user", "submit_claim", "get_claim_details"],
        current_database={},
        dep_params={},
        accepted_user_known_prefix=[],
        step_user_known_contracts=[
            {"action": "login_user"},
            {"action": "submit_claim"},
        ],
        planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        generation_limit=1,
        indent_amount=2,
    )

    assert captured["end_index_exclusive"] == 2
    assert suffix_user_known == [{"username": "alice"}, {"username": "alice", "amount": 10.0}]


class _FakeParseMessage:
    def __init__(self, parsed):
        self.parsed = parsed


class _FakeParseChoice:
    def __init__(self, msg: _FakeParseMessage):
        self.message = msg


class _FakeParseCompletion:
    def __init__(self, parsed):
        self.choices = [_FakeParseChoice(_FakeParseMessage(parsed))]
        self.usage = {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class _SequencedParseCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[list[dict]] = []

    def parse(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs["messages"]))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class _SequencedParseChat:
    def __init__(self, responses):
        self.completions = _SequencedParseCompletions(responses)


class _SequencedParseBeta:
    def __init__(self, responses):
        self.chat = _SequencedParseChat(responses)


class _SequencedParseClient:
    def __init__(self, responses):
        self.beta = _SequencedParseBeta(responses)
        self.model_name = "fake-generation-model"
        self.provider = "fake-provider"

    async def complete_result(self, **kwargs):
        self.beta.chat.completions.calls.append(copy.deepcopy(kwargs["messages"]))
        response = self.beta.chat.completions._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        parsed = response.choices[0].message.parsed
        if hasattr(parsed, "model_dump_json"):
            text = parsed.model_dump_json()
        elif hasattr(parsed, "__dict__"):
            payload = dict(vars(parsed))
            if "user_known_str" in payload and "initial_reasoning" not in payload:
                payload["initial_reasoning"] = "ok"
            text = json.dumps(payload)
        else:
            text = json.dumps(parsed)
        return SimpleNamespace(
            text=text,
            usage=response.usage,
            model=self.model_name,
            provider=self.provider,
            prompt_tokens=response.usage["prompt_tokens"],
            completion_tokens=response.usage["completion_tokens"],
            total_tokens=response.usage["total_tokens"],
            finish_reason="stop",
        )


def test_modify_prompt_sequence_constr_splits_state_and_user_known_sections():
    from env.gen_helpers.prompts.prompt_sections import modify_prompt_sequence_constr

    prompt = modify_prompt_sequence_constr(
        "BASE",
        6,
        ["The initial database must contain the requested reservation."],
        ["Username in open_account was generated with the blocked token."],
    )

    state_heading = "6. Please generate the initial database and dependency parameters given these conditions:"
    user_known_heading = "7. Please generate the user-known parameter values given these conditions:"
    assert state_heading in prompt
    assert user_known_heading in prompt
    assert prompt.index(state_heading) < prompt.index(user_known_heading)
    state_section = prompt.split(user_known_heading)[0]
    user_known_section = prompt.split(user_known_heading)[1]
    assert "* The initial database must contain the requested reservation." in state_section
    assert "Username in open_account was generated with the blocked token." not in state_section
    assert "* Username in open_account was generated with the blocked token." in user_known_section


@pytest.mark.asyncio
async def test_async_generate_task_passes_action_to_user_known_database_filter(monkeypatch):
    import env.generation_baseline as generation_module
    from env.gen_helpers.task_generation import TaskInitial

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module, "verify_correct_data_format", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: None)
    monkeypatch.setattr(
        generation_module,
        "verify_generation_success",
        lambda *_args, **_kwargs: (7, {"accounts": {}}, {}, set(), []),
    )

    class _ActionConditionedUserKnownFilter:
        def __init__(self):
            self.user_known_actions: list[str | None] = []

        def filter_state(self, state, state_option, action=None):
            if state_option != 2:
                return True, [], []
            self.user_known_actions.append(action)
            if action == "open_account" and "blocked" in state["username"]:
                return False, ["Choose a username without the blocked token."], ["userknown_blocked_username"]
            return True, [], []

    database_filter = _ActionConditionedUserKnownFilter()
    fake_client = _SequencedParseClient(
        [
            _FakeParseCompletion(
                TaskInitial(
                    initial_reasoning="bad username should be rejected",
                    initial_database_str=json.dumps({"accounts": {}}),
                    dependency_parameters_str=json.dumps({}),
                    user_known_str=json.dumps({"username": "blocked_user"}),
                )
            ),
            _FakeParseCompletion(
                TaskInitial(
                    initial_reasoning="valid username should be accepted",
                    initial_database_str=json.dumps({"accounts": {}}),
                    dependency_parameters_str=json.dumps({}),
                    user_known_str=json.dumps({"username": "valid_user"}),
                )
            ),
        ]
    )

    task_obj, final_db, iterative_info, usage, _final_seen, action_return_log = await generation_module.async_generate_task(
        action="open_account",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=fake_client,
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"open_account": "Open an account."},
            {"open_account": "Returns true."},
            {},
            {},
            {},
            set(),
            {"username": "Account username."},
        ),
        prompting_constructed_info=(
            {"open_account": {"username"}},
            {"username": ["string"]},
            {"accounts": {}},
            {"accounts": "Bank accounts."},
            {},
            set(),
        ),
        verification_static_info=({"username": ["string"]}, "bank", {}, {}, {}),
        verification_constructed_info=(
            {"open_account": None},
            {"open_account": None},
            {"open_account": {"username"}},
        ),
        generation_limit=2,
        failure_mode=1,
        list_sequence_prompt=None,
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=cast(Any, database_filter),
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
        option_checker=OptionChecker(),
    )

    assert task_obj is not None
    assert json.loads(task_obj.user_known_str) == {"username": "valid_user"}
    assert final_db == {"accounts": {}}
    assert iterative_info[1] is True
    assert action_return_log == []
    assert len(usage) == 2
    assert database_filter.user_known_actions == ["open_account", "open_account"]


@pytest.mark.asyncio
async def test_async_generate_task_uses_async_parse_client(monkeypatch):
    import asyncio
    import env.generation_baseline as generation_module
    from env.gen_helpers.task_generation import TaskInitial

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module, "verify_correct_data_format", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: None)
    monkeypatch.setattr(
        generation_module,
        "verify_generation_success",
        lambda *_args, **_kwargs: (7, {"accounts": {}}, {}, set(), []),
    )

    fake_client = _SequencedParseClient(
        [
            _FakeParseCompletion(
                TaskInitial(
                    initial_reasoning="ok",
                    initial_database_str=json.dumps({"accounts": {}}),
                    dependency_parameters_str=json.dumps({}),
                    user_known_str=json.dumps({"username": "alice"}),
                )
            )
        ]
    )

    async def scenario():
        task_obj, final_db, iterative_info, usage, _final_seen, action_return_log = await generation_module.async_generate_task(
            action="open_account",
            action_task_perm={},
            action_task_result=True,
            constr_action_result=True,
            client=fake_client,
            chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=("assistant", "instructions", {"open_account": "Open account."}, {"open_account": "Returns true."}, {}, {}, {}, set(), {"username": "Username."}),
            prompting_constructed_info=({"open_account": {"username"}}, {"username": ["string"]}, {"accounts": {}}, {"accounts": "Accounts."}, {}, set()),
            verification_static_info=({"username": ["string"]}, "bank", {}, {}, {}),
            verification_constructed_info=({"open_account": None}, {"open_account": None}, {"open_account": {"username"}}),
            generation_limit=1,
            failure_mode=1,
            list_sequence_prompt=None,
            sequence_filter_verifier=None,
            post_action_sequence_prompt=None,
            post_action_sequence_filter_verifier=None,
            database_filter=None,
            initial_database=None,
            dep_params=None,
            list_user_known=[],
            list_prev_action=[],
            future_constraint_deadlock_explanation=None,
            global_seed=1,
            final_seen={},
            task_index=0,
            option_checker=OptionChecker(),
        )
        assert task_obj is not None
        assert final_db == {"accounts": {}}
        assert iterative_info[1] is True
        assert action_return_log == []
        assert len(usage) == 1

    await scenario()


@pytest.mark.asyncio
async def test_async_generate_task_sequence_uses_async_single_filter_reasoning(monkeypatch):
    import asyncio
    import env.generation_baseline as generation_module

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: (None, None))

    async def _fake_async_generate_task(*_args, **_kwargs):
        task_obj = SimpleNamespace(
            initial_database_str=json.dumps({"accounts": {}}),
            dependency_parameters_str=json.dumps({}),
            user_known_str=json.dumps({"username": "alice"}),
        )
        return task_obj, {"accounts": {"alice": {"username": "alice"}}}, ({}, True, []), [], {}, []

    class _FailingSingleFilter:
        def filter_task_single(self, *_args, **_kwargs):
            return False, ["Initial database needs a compatible account."], ["account_exists"]

    async_reason_calls: list[tuple[Any, ...]] = []

    async def _fake_async_reason_filter_single(*args, **_kwargs):
        async_reason_calls.append(args)
        return "Use an initial database with a compatible account.", SimpleNamespace(total_tokens=1)

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_async_generate_task)
    monkeypatch.setattr(generation_module, "async_reason_filter_single", _fake_async_reason_filter_single, raising=False)

    async def scenario():
        list_initial_db, dep_param, list_user_known, list_post_info, _veri, usage, _redaction = await generation_module.async_generate_task_sequence(
            actions=["open_account", "close_account"],
            action_task_perms=[{}, {}],
            action_task_results=[1, 1],
            constr_action_results=[-1, -1],
            sequence_filter=cast(Any, _FailingSingleFilter()),
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            database_filter=None,
            client=cast(Any, object()),
            chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=(
                "assistant",
                "instructions",
                {"open_account": "Open account.", "close_account": "Close account."},
                {"open_account": "Returns true.", "close_account": "Returns true."},
                {},
                {},
                None,
                None,
                {"username": "Username."},
            ),
            prompting_constructed_info=(
                {"open_account": {"username"}, "close_account": {"username"}},
                {"username": ["string"]},
                {},
                {},
                {},
                set(),
            ),
            verification_static_info=(),
            verification_constructed_info=(),
            assist_name="assistant",
            generation_limit_task=1,
            generation_limit_taskseq=1,
            failure_mode=1,
            global_seed=1,
            option_checker=OptionChecker(3, 1),
        )
        assert list_initial_db == []
        assert dep_param == {}
        assert list_user_known == []
        assert list_post_info == []
        assert usage == [SimpleNamespace(total_tokens=1)]

    await scenario()
    assert len(async_reason_calls) == 1
    assert async_reason_calls[0][0] == "Initial database needs a compatible account."


@pytest.mark.asyncio
async def test_async_generate_task_retries_user_known_filter_with_separate_prompt_section(monkeypatch):
    import env.generation_baseline as generation_module
    from env.gen_helpers.task_generation import TaskInitial

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module, "verify_correct_data_format", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: None)
    monkeypatch.setattr(
        generation_module,
        "verify_generation_success",
        lambda *_args, **_kwargs: (7, {"accounts": {}}, {}, set(), []),
    )

    user_known_filter_prompt = "Username in open_account was generated with the blocked token."

    class _UserKnownFilter:
        def filter_state(self, state, state_option, action=None):
            if state_option != 2:
                return True, [], []
            if action == "open_account" and state["username"] == "blocked_user":
                return False, [user_known_filter_prompt], ["userknown_blocked_username"]
            return True, [], []

    fake_client = _SequencedParseClient(
        [
            _FakeParseCompletion(
                TaskInitial(
                    initial_reasoning="bad username should be rejected",
                    initial_database_str=json.dumps({"accounts": {}}),
                    dependency_parameters_str=json.dumps({}),
                    user_known_str=json.dumps({"username": "blocked_user"}),
                )
            ),
            _FakeParseCompletion(
                TaskInitial(
                    initial_reasoning="valid username should be accepted",
                    initial_database_str=json.dumps({"accounts": {}}),
                    dependency_parameters_str=json.dumps({}),
                    user_known_str=json.dumps({"username": "valid_user"}),
                )
            ),
        ]
    )

    task_obj, *_ = await generation_module.async_generate_task(
        action="open_account",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=fake_client,
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"open_account": "Open an account."},
            {"open_account": "Returns true."},
            {},
            {},
            {},
            set(),
            {"username": "Account username."},
        ),
        prompting_constructed_info=(
            {"open_account": {"username"}},
            {"username": ["string"]},
            {"accounts": {}},
            {"accounts": "Bank accounts."},
            {},
            set(),
        ),
        verification_static_info=({"username": ["string"]}, "bank", {}, {}, {}),
        verification_constructed_info=(
            {"open_account": None},
            {"open_account": None},
            {"open_account": {"username"}},
        ),
        generation_limit=2,
        failure_mode=1,
        list_sequence_prompt=None,
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=cast(Any, _UserKnownFilter()),
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
        option_checker=OptionChecker(),
    )

    assert task_obj is not None
    retry_prompt = fake_client.beta.chat.completions.calls[1][1]["content"]
    assert "Please generate the user-known parameter values given these conditions:" in retry_prompt
    assert f"* {user_known_filter_prompt}" in retry_prompt
    state_heading = "Please generate the initial database and dependency parameters given these conditions:"
    if state_heading in retry_prompt:
        state_section = retry_prompt.split("Please generate the user-known parameter values given these conditions:")[0]
        assert user_known_filter_prompt not in state_section


def _make_validation_error(model_cls, payload):
    try:
        model_cls.model_validate(payload)
    except ValidationError as exc:
        return exc
    raise AssertionError("expected model validation to fail")


@pytest.mark.asyncio
async def test_generate_user_known_suffix_from_planning_result_retries_structured_parse_failure(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.gen_helpers.task_generation import UserKnownSequenceDraft

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())

    fake_client = _SequencedParseClient(
        [
            _make_validation_error(UserKnownSequenceDraft, {"user_known_list_str": "["}),
            _FakeParseCompletion(SimpleNamespace(user_known_list_str=json.dumps([{"query": "Dune"}]))),
        ]
    )

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The suffix can be generated from current state.",
    )

    suffix_user_known, usage = await generation_module.async_generate_user_known_suffix_from_planning_result(
        start_index=0,
        actions=["lookup_book"],
        current_database={"records": [{"title": "Dune"}]},
        dep_params={"site": "main"},
        accepted_user_known_prefix=[],
        step_user_known_contracts=[
            {
                "action": "lookup_book",
                "exact_keys": ["query"],
                "parameters": [
                    {
                        "name": "query",
                        "types": ["string"],
                        "description": "The search query for the requested book.",
                    }
                ],
            }
        ],
        planning_result=planning_result,
        client=fake_client,
        chatgpt_kwargs={},
        generation_limit=2,
        indent_amount=2,
    )

    assert suffix_user_known == [{"query": "Dune"}]
    assert len(usage) == 1
    assert len(fake_client.beta.chat.completions.calls) == 2


def test_user_known_sequence_draft_accepts_optional_generation_reasoning():
    from env.gen_helpers.task_generation import UserKnownSequenceDraft

    draft = UserKnownSequenceDraft.model_validate(
        {
            "user_known_list_str": json.dumps([{"query": "Dune"}]),
            "generation_reasoning_str": "The suffix only needs the book query.",
        }
    )

    assert json.loads(draft.user_known_list_str) == [{"query": "Dune"}]
    assert draft.generation_reasoning_str == "The suffix only needs the book query."


def test_user_known_sequence_draft_rejects_arbitrary_extra_top_level_fields():
    from env.gen_helpers.task_generation import UserKnownSequenceDraft

    with pytest.raises(ValidationError):
        UserKnownSequenceDraft.model_validate(
            {
                "user_known_list_str": json.dumps([{"query": "Dune"}]),
                "extra_field": "unexpected",
            }
        )



"""setup"""

@pytest.fixture
def bank_domain_data():
    domain_str = "bank"
    da = domain_assistant_keys[domain_str]
    dss = domain_keys[domain_str+"_strict"]()
    ds = dss.evaluation_get_domain_system()
    action_parameters = get_action_parameters(ds, da)
    return {
        "da": da,
        "ds": ds,
        "action_parameters": action_parameters,
        "domain_str": domain_str
    }

@pytest.fixture
def hotel_domain_data():
    domain_str = "hotel"
    da = domain_assistant_keys[domain_str]
    dss = domain_keys[domain_str+"_strict"]()
    ds = dss.evaluation_get_domain_system()
    return {
        "da": da,
        "ds": ds,
        "domain_str": domain_str
    }


"""testing dependency and process construction and visualization"""


@pytest.mark.parametrize("domain_str, expected_rule_ids", [
    ("hotel", {"booking_id", "order_id", "loyalty_member_id"}),
    ("university", {"password"}),
])
def test_sensitive_randomization_mapping_available_for_generation(domain_str: str, expected_rule_ids: set[str]):
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(domain_str)
    mapping = gather_sensitive_randomization_mapping(domain_str)

    assert isinstance(aid, dict)
    assert isinstance(ard, dict)
    assert isinstance(acd, dict)
    assert isinstance(cl, dict)
    assert isinstance(cd, dict)
    assert isinstance(cp, dict)
    assert mapping is not None
    assert {rule["id"] for rule in mapping} == expected_rule_ids

# correct tree pruning, pruned tree should be functionally the same, with the same tasks
def expand_outcome_wildcards(t: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Generate all tuples by replacing -1 with (0, 1)."""
    positions = [i for i, v in enumerate(t) if v == -1]
    results = []
    for replacement in itertools.product([0, 1], repeat=len(positions)):
        new_tuple = list(t)
        for pos, val in zip(positions, replacement):
            new_tuple[pos] = val
        results.append(tuple(new_tuple))
    return results
def task_permutations_into_tuples(tasks:dict[bool,dict])->set:
    set_tasks = set()
    for key in tasks:
        num_tasks = num_permutations(tasks[key])
        sorted_keys = sorted(list(tasks[key].keys()))
        for i in range(num_tasks):
            task = tuple(tasks[key][hashed_constr][i] for hashed_constr in sorted_keys)
            set_tasks |= set(expand_outcome_wildcards(task))
    return set_tasks
def tasks_add_wildcards(data: dict[str, list[int]], wildcards: list[str]) -> dict[str, list[int]]:
    """
    Expand dictionary with wildcard keys (- takes values 0/1).
    Existing keys can have multiple values (treated as product space).
    """
    # Cartesian product of existing values
    existing_keys = list(data.keys())
    existing_values = list(itertools.product(*(data[k] for k in existing_keys)))
    # Cartesian product of wildcard bits
    wildcard_values = list(itertools.product([0, 1], repeat=len(wildcards)))
    # Full expansion = product of both
    full_combos = itertools.product(existing_values, wildcard_values)
    # Collect results
    expanded = {k: [] for k in existing_keys + wildcards}
    for ex_vals, wc_vals in full_combos:
        for k, v in zip(existing_keys, ex_vals): expanded[k].append(v)
        for k, v in zip(wildcards, wc_vals): expanded[k].append(v)
    return expanded
@pytest.mark.parametrize("dep", [
    ("and", [
        ("chain", [
            ("single", "internal_check_username_exist", {'username': 'username'}),
            ("single", "login_user", {'username': 'username', 'identification': 'identification'})
        ]),
        ("chain", [
            ("chain", [
                ("single", "internal_check_username_exist", {'username': 'username'}),
                ("single", "login_user", {'username': 'username', 'identification': 'identification'})
            ]),
            ("single", "authenticate_admin_password", {'username': 'username', 'admin_password': 'admin_password'})
        ])
    ]),
    ("and", [
        ("chain", [
            ("single", "a", None),
            ("single", "b", None),
        ]),
        ("and", [
            ("gate", [
                ("single", "a", None),
                ("single", "b", None),
            ]),
            ("and", [
                ("single", "c", None),
                ("single", "d", None),
            ])
        ]),
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None),
            ]),
            ("and", [
                ("single", "not b", None),
                ("single", "not a", None),
            ])
        ]),
        ("single", "c", None),
    ]),
    ("and", [
        ("chain", [
            ("single", "a", None),
            ("single", "b", None),
        ]),
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None),
            ]),
            ("and", [
                ("single", "not b", None),
                ("single", "not a", None),
            ])
        ]),
    ]),
    ("and", [
        ("single", "a", None),
        ("single", "b", None),
        ("or", [
            ("single", "a", None),
            ("single", "c", None)
        ])
    ]),
    ("or", [
        ("single", "a", None),
        ("single", "b", None),
        ("and", [
            ("single", "a", None),
            ("single", "c", None)
        ])
    ]),
    ("and", [
        ("single", "a", None),
        ("single", "b", None),
        ("chain", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ]),
    ("and", [
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ]),
    ("and", [
        ("single", "a", None),
        ("or", [
            ("single", "a", None),
            ("single", "b", None)
        ])
    ])
])
def test_prune_tree_preserves_tasks(dep):
    # obtain the task permutations
    k = -1  # consistent with original test
    tasks_original = get_dep_perms(dep, k)
    dep_pruned = dfsprune_dep_pro(dep)
    tasks_pruned = get_dep_perms(dep_pruned, k)
    # fill in the unnecessary tasks as wild cards
    tasks_original_copy = copy.deepcopy(tasks_original)
    tasks_pruned_copy = copy.deepcopy(tasks_pruned)
    for key in tasks_original_copy:
        if len(tasks_original_copy[key]) > len(tasks_pruned_copy[key]):
            missing_keys = set(tasks_original_copy[key].keys()) - set(tasks_pruned_copy[key].keys())
            tasks_pruned_copy[key] = tasks_add_wildcards(tasks_pruned_copy[key], list(missing_keys))
    # obtain the task set, filling in wild cards
    set_tasks_original = task_permutations_into_tuples(tasks_original_copy)
    set_tasks_pruned = task_permutations_into_tuples(tasks_pruned_copy)
    failed_msg = f"Dependency:\n{dfsgather_dep_tree_vis(dep)}"\
        + f"\n\nPruned Dependency:\n{dfsgather_dep_tree_vis(dep_pruned)}"\
        + "\n\nTasks don't match:"\
        + "\n\nOriginal Tasks:"\
        + f"\nsuccess\n{get_dep_task_str(tasks_original_copy[True])}"\
        + f"\nfailed\n{get_dep_task_str(tasks_original_copy[False])}"\
        + "\n\nPruned Tasks:"\
        + f"\nsuccess\n{get_dep_task_str(tasks_pruned_copy[True])}"\
        + f"\nfailed\n{get_dep_task_str(tasks_pruned_copy[False])}"
    assert set_tasks_original == set_tasks_pruned, failed_msg
    
# representing the inverse function call graph as a tree
def test_ifg_visualization(bank_domain_data):
    da = bank_domain_data["da"]
    ds = bank_domain_data["ds"]
    action = "transfer_funds"
    default_dependency_option = "full"
    # testing gathering the inverse function graph and the graph visualization
    process_graph = dfsgather_process_graph_func(ds, da, action, default_dependency_option)
    if not process_graph: return
    print(get_process_graph_str(process_graph))
    process_graph1 = ProGraph(
        nodes=[
            ("x", {}), "and", "or", ("a", {}), "or",
            ("b", {}), ("c", {}), ("d", {})
        ],
        conns=[{1}, {2, 3, 4, 5}, {5, 6}, {5}, {6, 7}, set(), set(), set()],
    )
    process_graph2 = ProGraph(
        nodes=[
            ("x", {}), "and", "or", "or", ("a", {}),
            ("b", {}), ("c", {}), "and", ("d", {}),
        ],
        conns=[{1}, {2, 3, 4, 7}, {4, 5}, {5, 6}, set(), set(), set(), {8}, set()],
    )
    vis1 = gather_process_graph_vis(process_graph1, False)
    vis2 = gather_process_graph_vis(process_graph2, True)
    vis_original = gather_process_graph_vis(process_graph, True)
    assert isinstance(vis1, str)
    assert isinstance(vis2, str)
    assert isinstance(vis_original, str)
    assert vis1 != "" and vis2 != "" and vis_original != ""
    tree_from_graph = process_graph_to_process_tree(process_graph)
    action_root = process_graph.nodes[0]
    assert not isinstance(action_root, str)
    back_to_graph = process_tree_to_process_graph(tree_from_graph, action_root)
    vis_tree = dfsgather_dep_tree_vis(tree_from_graph)
    vis_back = gather_process_graph_vis(back_to_graph, True)
    assert isinstance(vis_tree, str)
    assert isinstance(vis_back, str)
    assert len(process_graph.nodes) == len(back_to_graph.nodes)
    # testing to see if converting back and forth from graph to tree will affect the fundamental graph (it shouldn't)
    print(vis_original)
    print(dfsgather_dep_tree_vis(tree_from_graph))
    print(gather_process_graph_vis(process_tree_to_process_graph(process_graph_to_process_tree(process_graph), action_root), True))
    # testing converting a dependency into a process graph
    ard, acd, cd, cl = da.action_required_dependencies, da.action_customizable_dependencies, da.constraint_dependencies, da.constraint_links
    dd = gather_action_default_dependencies(ard, acd, cd, default_dependency_option)
    action_parameters = get_action_parameters(ds, da)
    dependency = dfsins_cl_cd_aid(dd["transfer_funds"], dd, cl, {}, {}, action_parameters)
    tree_vis = dfsgather_dep_tree_vis(dependency)
    assert isinstance(tree_vis, str) and tree_vis != ""
    dep_process_graph = process_tree_to_process_graph(
        dependency, ("transfer_funds", {ele: ele for ele in action_parameters["transfer_funds"]})
    )
    assert isinstance(gather_process_graph_vis(dep_process_graph), str)
    assert isinstance(get_process_graph_str(dep_process_graph), str)
    print(dfsgather_dep_tree_vis(dependency))
    print(gather_process_graph_vis(process_tree_to_process_graph(dependency, ("transfer_funds", {ele:ele for ele in action_parameters["transfer_funds"]}))))
    print(get_process_graph_str(process_tree_to_process_graph(dependency)))
    print(gather_process_graph_vis(process_tree_to_process_graph(dependency)))
    process_graph3 = ProGraph(nodes=[("x", {})], conns=[])
    vis = gather_process_graph_vis(process_graph3)
    assert isinstance(vis, str) and "x" in vis
    print(gather_process_graph_vis(process_graph3))


"""testing task permutation"""

def _get_perm_assignments(tasks:dict[bool, dict], outcome:bool)->set[tuple[tuple[tuple, int], ...]]:
    """Normalize a permutation dict into an order-insensitive set of assignments."""
    if not tasks[outcome]:
        return set()
    num_assignments = num_permutations(tasks[outcome])
    keys = sorted(tasks[outcome])
    return {
        tuple((key, tasks[outcome][key][i]) for key in keys)
        for i in range(num_assignments)
    }

@pytest.mark.parametrize("dep, k, num_succ, num_fail", [
    (("and", [("single", "a", None), ("single", "b", None)]), 1, 1, 2),
    (("and", [("single", "a", None), ("single", "b", None)]), -1, 1, 3),
    (("or", [("single", "a", None), ("single", "b", None)]), 1, 2, 1),
    (("or", [("single", "a", None), ("single", "b", None)]), -1, 3, 1),
    (("chain", [("single", "a", None), ("single", "b", None), ("single", "c", None)]), 1, 1, 3),
    (("chain", [("single", "a", None), ("single", "b", None), ("single", "c", None)]), -1, 1, 3),
    (("gate", [("single", "a", None), ("single", "b", None), ("single", "c", None)]), 1, 3, 1),
    (("gate", [("single", "a", None), ("single", "b", None), ("single", "c", None)]), -1, 3, 1),
])
def test_get_dep_perms(dep:Dep, k:int, num_succ:int, num_fail:int):
    tasks = get_dep_perms(dep, k)
    tasks_succ = tasks[True]
    tasks_fail = tasks[False]
    task_succ_fail_msg = "number of failed tasks don't match the expected number"\
        + f"\nDep:\n{dfsgather_dep_tree_vis(dep)}"\
        + f"\nK: {k}"\
        + f"\nExpected number: {num_succ}"\
        + f"\nTask:\n{get_dep_task_str(tasks_succ)}"
    task_fail_fail_msg = "number of failed tasks don't match the expected number"\
        + f"\nDep:\n{dfsgather_dep_tree_vis(dep)}"\
        + f"\nK: {k}"\
        + f"\nExpected number: {num_fail}"\
        + f"\nTask:\n{get_dep_task_str(tasks_fail)}"
    fail_msg = task_succ_fail_msg + '\n' + task_fail_fail_msg
    assert num_permutations(tasks_succ) == num_succ and num_permutations(tasks_fail) == num_fail, fail_msg

def test_get_dep_perms_accepts_true_empty_dep():
    assert get_dep_perms(True) == {True: {}, False: {}}

def test_get_dep_perms_chain_skip_negated_descendant_uses_false_branch():
    dep: Dep = ("chain", [
        ("single", "b", None),
        ("single", "not a", None),
    ])

    fail_assignments = _get_perm_assignments(get_dep_perms(dep, -1), False)

    assert (
        ((("single", "a", None), 1), (("single", "b", None), 0))
        in fail_assignments
    )
    assert (
        ((("single", "a", None), 0), (("single", "b", None), 0))
        not in fail_assignments
    )

def test_get_dep_perms_gate_skip_negated_descendant_uses_true_branch():
    dep: Dep = ("gate", [
        ("single", "a", None),
        ("single", "not b", None),
    ])

    succ_assignments = _get_perm_assignments(get_dep_perms(dep, -1), True)

    assert (
        ((("single", "a", None), 1), (("single", "b", None), 0))
        in succ_assignments
    )
    assert (
        ((("single", "a", None), 1), (("single", "b", None), 1))
        not in succ_assignments
    )

# permutations of difficult dependencies
def test_task_permutations():
    # dependencies to test
    dep1 = ("and", [
        ("or", [
            ("and", [
                ("single", "a", None),
                ("single", "b", None)
            ]),
            ("and", [
                ("single", "not b", None),
                ("single", "not a", None)
            ])
        ]),
        ("single", "c", None)
    ]) # xor
    dep2 = (
        "chain",
        [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None),
        ]
    ) # chain negation is gate
    dep3 = ("and", [
        ("and", [
            ("or", [
                ("and", [
                    ("single", "test_type_is_drive", {"test_type": "test_type"}),
                    ("single", "knowledge_test_passed", {"username": "username"})
                ]),
                ("and", [
                    ("single", "not test_type_is_drive", {"test_type": "test_type"}),
                    ("single", "not knowledge_test_passed", {"username": "username"})
                ]),
            ]),
            ("single", "above_minimum_age", {"username": "username"})
        ]),
        ("single", "can_schedule", {"username": "username", "test_type": "test_type"}),
        ("single", "within_attempt_limit", {"username": "username", "test_type": "test_type"})
    ]) # complex dependency from dmv
    dep4 = ("chain", [
        ("chain", [
            ("single", "logged_in_user", {"username": "username"}),
            ("single", "internal_check_test_slot_available", {"test_type": "test_type", "schedule_time":"schedule_time"})
        ]),
        ("and", [
            ("and", [
                ("or", [
                    ("and", [
                        ("single", "test_type_is_drive", {"test_type": "test_type"}),
                        ("single", "knowledge_test_passed", {"username": "username"})
                    ]),
                    ("and", [
                        ("single", "not test_type_is_drive", {"test_type": "test_type"}),
                        ("single", "not knowledge_test_passed", {"username": "username"})
                    ]),
                ]),
                ("single", "above_minimum_age", {"username": "username"})
            ]),
            ("single", "can_schedule", {"username": "username", "test_type": "test_type"}),
            ("single", "within_attempt_limit", {"username": "username", "test_type": "test_type"})
        ])
    ]) # complex dependency from dmv
    deps = [dep1, dep2, dep3, dep4]
    # printing out for visual inspection
    for dep in deps:
        print("dependency to generate tasks for")
        print(dfsgather_dep_tree_vis(dep))
        tasks = get_dep_perms(dep, k=-1)
        assert len(tasks) > 0  
        print("resulting tasks")
        print(get_dep_task_str(tasks))


@pytest.mark.asyncio
async def test_async_generate_task_sequence_console_success_includes_task_index(monkeypatch):
    import env.generation_baseline as generation_module

    console_lines: list[str] = []
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module.tqdm, "write", console_lines.append)

    async def _fake_generate_task(*_args, **_kwargs):
        task_obj = SimpleNamespace(
            initial_database_str=json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
            dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
            user_known_str=json.dumps({"username": "john_doe"}),
        )
        return task_obj, {"accounts": {"john_doe": {"username": "john_doe"}}}, ({}, True, []), [], {}, []

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_generate_task)
    async def _fake_async_post_generation_info(**kwargs):
        compact_writer = kwargs.get("compact_status_writer")
        if compact_writer is not None:
            compact_writer("lookup_book")
        return [{"prompt_simulated_user": "sim user", "prompt_simulated_user_oneround": "oneround"}], [], []

    monkeypatch.setattr(
        generation_postprocess_module,
        "async_generate_and_emit_post_generation_info",
        _fake_async_post_generation_info,
    )

    await generation_module.async_generate_task_sequence(
        actions=["set_safety_box"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=object(),
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {"set_safety_box": "desc"}, {"set_safety_box": "ret"}, {}, {}, None, None, {}),
        prompting_constructed_info=({"set_safety_box": set()}, {}, {}, {}, {}, set()),
        verification_static_info=(),
        verification_constructed_info=(),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        global_seed=1,
        option_checker=OptionChecker(3, 1),
    )

    stripped_lines = [strip_ansi(line) for line in console_lines]
    assert any("Succeeded generation:" in line and "0 set_safety_box" in line for line in stripped_lines)


@pytest.mark.asyncio
async def test_async_generate_task_sequence_post_generation_descriptions_omit_short_circuited_params(monkeypatch):
    import env.generation_baseline as generation_module

    pull_up_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_dep = (
        "single",
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id", "pin": "pin"},
    )
    dependency_tree = ("chain", [pull_up_dep, identity_dep])
    raw_task_perm = {
        hashable_dep(pull_up_dep): 0,
        hashable_dep(identity_dep): 0,
    }
    captured: dict[str, Any] = {}

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )

    async def _fake_generate_task(*_args, **_kwargs):
        task_obj = SimpleNamespace(
            initial_database_str=json.dumps({"accounts": {}}),
            dependency_parameters_str=json.dumps({}),
            user_known_str=json.dumps({"real_name": "Missing Person", "account_id": "missing"}),
        )
        return task_obj, {"accounts": {}}, ({}, True, []), [], {}, []

    async def _capture_post_generation_info(**kwargs):
        captured.update(kwargs)
        return [], [], []

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_generate_task)
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _capture_post_generation_info)

    await generation_module.async_generate_task_sequence(
        actions=["update_account_name"],
        action_task_perms=[raw_task_perm],
        action_task_results=[0],
        constr_action_results=[0],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=object(),
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"update_account_name": "Update account name."},
            {"update_account_name": "Returns true when updated."},
            {},
            {"update_account_name": "Returns false when not updated."},
            None,
            None,
            {
                "real_name": "Real name.",
                "account_id": "Account ID.",
                "pin": "PIN used only by downstream identity verification.",
            },
        ),
        prompting_constructed_info=(
            {"update_account_name": {"real_name", "account_id"}},
            {"real_name": ["string"], "account_id": ["string"], "pin": ["string"]},
            {},
            {},
            {},
            set(),
        ),
        verification_static_info=({}, "abcd", {}, {}, {}),
        verification_constructed_info=(
            {"update_account_name": dependency_tree},
            {"update_account_name": dependency_tree},
            {"update_account_name": {"real_name", "account_id"}},
        ),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        global_seed=1,
        option_checker=OptionChecker(3, 1),
    )

    descriptions = captured["list_verb_user_known_param_descs"]
    assert len(descriptions) == 1
    assert "real_name" in descriptions[0]
    assert "account_id" in descriptions[0]
    assert "pin" not in descriptions[0]
    assert raw_task_perm[hashable_dep(identity_dep)] == 0


@pytest.mark.asyncio
async def test_async_generate_task_sequence_reason_previous_valid_state_omits_short_circuited_params(monkeypatch):
    import env.generation_baseline as generation_module

    class _StopAfterReason(Exception):
        pass

    pull_up_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_dep = (
        "single",
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id", "pin": "pin"},
    )
    dependency_tree = ("chain", [pull_up_dep, identity_dep])
    raw_task_perm = {
        hashable_dep(pull_up_dep): 0,
        hashable_dep(identity_dep): 0,
    }
    captured: dict[str, Any] = {}
    generate_calls = 0

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )

    async def _fake_generate_task(*_args, **_kwargs):
        nonlocal generate_calls
        generate_calls += 1
        if generate_calls == 1:
            task_obj = SimpleNamespace(
                initial_database_str=json.dumps({"accounts": {"alice": {"username": "alice"}}}),
                dependency_parameters_str=json.dumps({"seed": 1}),
                user_known_str=json.dumps({"username": "alice"}),
            )
            return task_obj, {"accounts": {"alice": {"username": "alice"}}}, ({}, True, []), [], {}, []
        return None, None, ({}, False, [False]), [], {}, []

    async def _capture_reason_previous_valid_state(*args, **_kwargs):
        captured["verb_constrs"] = args[6]
        raise _StopAfterReason

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_generate_task)
    monkeypatch.setattr(generation_module, "async_reason_previous_valid_state", _capture_reason_previous_valid_state)

    with pytest.raises(_StopAfterReason):
        await generation_module.async_generate_task_sequence(
            actions=["lookup_account", "update_account_name"],
            action_task_perms=[{}, raw_task_perm],
            action_task_results=[1, 0],
            constr_action_results=[1, 0],
            sequence_filter=None,
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            database_filter=None,
            client=object(),
            chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=(
                "assistant",
                "instructions",
                {
                    "lookup_account": "Lookup account.",
                    "update_account_name": "Update account name.",
                },
                {
                    "lookup_account": "Returns true when looked up.",
                    "update_account_name": "Returns true when updated.",
                },
                {
                    "pull_up_account": 'The account "{account_id}" must exist.',
                    "verify_identity_for_account_management": 'Account management identity must pass using "{pin}".',
                    "update_account_name": "Returns true when updated.",
                },
                {
                    "pull_up_account": 'The account "{account_id}" must not exist.',
                    "verify_identity_for_account_management": 'Account management identity must fail using "{pin}".',
                    "update_account_name": "Returns false when not updated.",
                },
                None,
                None,
                {
                    "username": "Username.",
                    "real_name": "Real name.",
                    "account_id": "Account ID.",
                    "pin": "PIN used only by downstream identity verification.",
                },
            ),
            prompting_constructed_info=(
                {
                    "lookup_account": {"username"},
                    "update_account_name": {"real_name", "account_id"},
                },
                {
                    "username": ["string"],
                    "real_name": ["string"],
                    "account_id": ["string"],
                    "pin": ["string"],
                },
                {},
                {},
                {"seed": 1},
                set(),
            ),
            verification_static_info=({}, "abcd", {}, {}, {}),
            verification_constructed_info=(
                {"lookup_account": None, "update_account_name": dependency_tree},
                {"lookup_account": None, "update_account_name": dependency_tree},
                {
                    "lookup_account": {"username"},
                    "update_account_name": {"real_name", "account_id"},
                },
            ),
            assist_name="assistant",
            generation_limit_task=1,
            generation_limit_taskseq=2,
            failure_mode=1,
            global_seed=1,
            option_checker=OptionChecker(3, 1),
        )

    verb_constrs = captured["verb_constrs"]
    assert "must not exist" in verb_constrs
    assert "Account management identity" not in verb_constrs
    assert "pin" not in verb_constrs
    assert raw_task_perm[hashable_dep(identity_dep)] == 0


@pytest.mark.asyncio
async def test_generate_task_sequence_planned_post_generation_logs_and_prints_compact_status(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import PlannerEvidencePacket, SequencePlanningResult

    console_lines: list[str] = []
    captured_initial_kwargs: dict[str, Any] = {}
    captured_user_known_kwargs: dict[str, Any] = {}
    logger = _CollectingLogger()
    monkeypatch.setattr(generation_module, "get_logger", lambda: logger)
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_call(lambda **kwargs: (
            captured_initial_kwargs.update(kwargs) or ({"state": 0}, {}, None)
        )),
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_call(lambda **kwargs: (
            captured_user_known_kwargs.update(kwargs) or ([{"username": "alice"}], [])
        )),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_result((True, {"state": 1}, {}, {"username": "alice"}, {}, [])),
    )
    async def _fake_async_post_generation_info(**kwargs):
        compact_writer = kwargs.get("compact_status_writer")
        if compact_writer is not None:
            compact_writer("lookup_book")
        return [{"prompt_simulated_user": "sim user", "prompt_simulated_user_oneround": "oneround"}], [], []

    monkeypatch.setattr(
        generation_postprocess_module,
        "async_generate_and_emit_post_generation_info",
        _fake_async_post_generation_info,
    )

    planning_result = SequencePlanningResult(
        decision="pass",
        rationale="The sequence can be generated.",
    )
    planner_evidence = PlannerEvidencePacket(domain="library")

    _list_initial_db, _dep_param, _list_user_known, list_post_generation_info, _veri_res, _usage, _redaction_info = await generation_module.async_generate_task_sequence_planned(
        actions=["lookup_book"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=object())),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {"lookup_book": "desc"}, {"lookup_book": "ret"}, {}, {}, None, None, {}),
        prompting_constructed_info=({"lookup_book": set()}, {}, {}, {}, {}, set()),
        verification_static_info=({}, "fake", {}, {}, {}),
        verification_constructed_info=({}, {}, {}),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=1,
        admitted_planning_result=planning_result,
        planner_evidence=planner_evidence,
        compact_post_generation_writer=console_lines.append,
    )

    assert list_post_generation_info == [{"prompt_simulated_user": "sim user", "prompt_simulated_user_oneround": "oneround"}]
    assert captured_initial_kwargs["planner_evidence"] is planner_evidence
    assert captured_user_known_kwargs["planner_evidence"] is planner_evidence
    stripped_lines = [strip_ansi(line) for line in console_lines]
    assert stripped_lines == ["lookup_book"]


@pytest.mark.asyncio
async def test_async_generate_task_sequence_planned_patches_owner_verifier(monkeypatch):
    import asyncio
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])

    async def fake_initial_state(**_kwargs):
        return {"state": 0}, {}, None

    async def fake_suffix(**_kwargs):
        return [{"username": "alice"}], []

    async def fake_verify(**kwargs):
        return True, {"state": 1}, {}, kwargs["user_known"], kwargs["final_seen"], []

    async def fake_async_critique_initial_state(**_kwargs):
        return SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )

    monkeypatch.setattr(generation_module, "async_generate_initial_state_from_planning_result", fake_initial_state)
    monkeypatch.setattr(generation_module, "async_critique_initial_state", fake_async_critique_initial_state)
    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", fake_suffix)
    monkeypatch.setattr(generation_module.future_step_verifier, "async_verify_future_aware_step", fake_verify)
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    async def scenario():
        list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
            actions=["lookup"],
            action_task_perms=[{}],
            action_task_results=[1],
            constr_action_results=[-1],
            sequence_filter=None,
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            database_filter=None,
            client=cast(Any, SimpleNamespace(beta=True)),
            chatgpt_kwargs={},
            critic_chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=("assistant", "", {"lookup": "Lookup"}, {}, {}, {}, set(), set(), {"username": "username"}),
            prompting_constructed_info=({"lookup": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
            verification_static_info=(None, "fake", None, None, None),
            verification_constructed_info=({}, {}, {}),
            assist_name="fake",
            generation_limit_task=1,
            generation_limit_taskseq=1,
            global_seed=3,
            admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
        )
        assert list_initial_db == [{"state": 0}, {"state": 1}]
        assert list_user_known == [{"username": "alice"}]

    await scenario()


@pytest.mark.asyncio
async def test_targeted_retry_state_seeds_initial_and_suffix_generation(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    initial_kwargs: dict[str, Any] = {}
    suffix_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [],
    )

    async def fake_initial_state(**kwargs):
        initial_kwargs.update(kwargs)
        return {"state": 0}, {}, None

    async def fake_suffix(**kwargs):
        suffix_kwargs.update(kwargs)
        return [{"username": "alice"}], []

    async def fake_verify(**kwargs):
        return (
            True,
            {"state": 1},
            {},
            kwargs["user_known"],
            kwargs["final_seen"],
            [],
        )

    async def fake_critic(**_kwargs):
        return SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )

    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        fake_initial_state,
    )
    monkeypatch.setattr(
        generation_module, "async_critique_initial_state", fake_critic
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        fake_suffix,
    )
    monkeypatch.setattr(
        generation_module.future_step_verifier,
        "async_verify_future_aware_step",
        fake_verify,
    )
    monkeypatch.setattr(
        generation_module,
        "build_progressive_suffix_check",
        lambda *_args, **_kwargs: ([], None),
    )
    monkeypatch.setattr(
        generation_postprocess_module,
        "async_generate_and_emit_post_generation_info",
        _async_fake_result(([], [], [])),
    )
    guidance = ("Complete validation rejected the prior final step.",)

    await generation_module.async_generate_task_sequence_planned(
        actions=["lookup"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "",
            {"lookup": "Lookup"},
            {},
            {},
            {},
            set(),
            set(),
            {"username": "username"},
        ),
        prompting_constructed_info=(
            {"lookup": {"username"}},
            {"username": ["str"]},
            {},
            {},
            {},
            "",
        ),
        verification_static_info=(None, "fake", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="fake",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=3,
        admitted_planning_result=SequencePlanningResult(
            decision="pass", rationale="ok"
        ),
        targeted_retry_guidance_prompts=guidance,
        retry_attempt_offset=1,
    )

    assert initial_kwargs["generation_guidance_prompts"] == list(guidance)
    assert suffix_kwargs["retry_requirement_prompts"] == list(guidance)
    assert suffix_kwargs["is_regeneration"] is True


@pytest.mark.asyncio
async def test_planned_generation_surfaces_exhausted_initial_retry_state(monkeypatch):
    import env.generation_planned as generation_module
    from env.generation_planned import (
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
    )
    from env.gen_helpers.planner.types import SequencePlanningResult

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module, "gather_sensitive_randomization_mapping", lambda _domain: []
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"state": 0}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(
            SimpleNamespace(
                decision="retry",
                rationale="initial conditions failed",
                retry_guidance=["Repair the initial database for the admitted plan."],
                failed_database_conditions=[],
                failed_dependency_parameter_conditions=[],
            )
        ),
    )
    retry_outcomes: list[OrdinaryGenerationRetryOutcome] = []

    result = await generation_module.async_generate_task_sequence_planned(
        actions=[],
        action_task_perms=[],
        action_task_results=[],
        constr_action_results=[],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=_dummy_provider_client(),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {}),
        prompting_constructed_info=({}, {}, {}, {}, {}, ""),
        verification_static_info=(None, "fake", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="fake",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=3,
        admitted_planning_result=SequencePlanningResult(
            decision="pass", rationale="ok"
        ),
        retry_attempt_offset=0,
        targeted_retry_outcome_out=retry_outcomes,
    )

    assert result == ([], {}, [], [], [], [], [])
    assert retry_outcomes == [
        OrdinaryGenerationRetryOutcome(
            directive=OrdinaryGenerationRetryDirective(
                stage="initial_state",
                guidance_prompts=(
                    "Repair the initial database for the admitted plan.",
                ),
                next_attempt_offset=1,
            ),
        )
    ]


@pytest.mark.asyncio
async def test_planned_generation_surfaces_exhausted_suffix_retry_state(monkeypatch):
    import env.generation_planned as generation_module
    from env.generation_planned import (
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
    )
    from env.gen_helpers.planner.types import SequencePlanningResult

    class SuffixOnlyFilter(DatabaseFilter):
        @property
        def list_filter_database(self):
            return []

        @property
        def list_filter_depparam(self):
            return []

        @property
        def list_filter_userknown(self):
            return []

        def filter_state(self, _state, mode, **_kwargs):
            if mode == 2:
                return False, ["Use a valid account binding for the suffix."], ["suffix"]
            return True, [], []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module, "gather_sensitive_randomization_mapping", lambda _domain: []
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"state": 0}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(
            SimpleNamespace(
                decision="pass",
                rationale="initial conditions pass",
                retry_guidance=[],
                failed_database_conditions=[],
                failed_dependency_parameter_conditions=[],
            )
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    retry_outcomes: list[OrdinaryGenerationRetryOutcome] = []

    result = await generation_module.async_generate_task_sequence_planned(
        actions=["lookup"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=SuffixOnlyFilter(),
        client=_dummy_provider_client(),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "",
            {"lookup": "Lookup"},
            {},
            {},
            {},
            set(),
            set(),
            {"username": "username"},
        ),
        prompting_constructed_info=(
            {"lookup": {"username"}},
            {"username": ["str"]},
            {},
            {},
            {},
            "",
        ),
        verification_static_info=(None, "fake", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="fake",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=3,
        admitted_planning_result=SequencePlanningResult(
            decision="pass", rationale="ok"
        ),
        retry_attempt_offset=0,
        targeted_retry_outcome_out=retry_outcomes,
    )

    assert result[0] == [{"state": 0}]
    assert result[2] == []
    assert retry_outcomes == [
        OrdinaryGenerationRetryOutcome(
            directive=OrdinaryGenerationRetryDirective(
                stage="user_known_suffix",
                guidance_prompts=(
                    "Use a valid account binding for the suffix.",
                ),
                next_attempt_offset=1,
            ),
            checkpoint=retry_outcomes[0].checkpoint,
            failed_index=0,
        )
    ]
    assert retry_outcomes[0].checkpoint is not None


@pytest.mark.asyncio
async def test_targeted_suffix_retry_resumes_canonical_checkpoint_without_initial_regeneration(
    monkeypatch,
):
    import env.generation_planned as generation_module
    from env.generation_planned import OrdinaryGenerationRetryOutcome
    from env.gen_helpers.planner.types import SequencePlanningResult

    initial_calls = 0
    suffix_starts: list[int] = []
    accepted_prefixes: list[list[dict[str, Any]]] = []
    second_step_calls = 0
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [],
    )

    async def initial_state(**_kwargs):
        nonlocal initial_calls
        initial_calls += 1
        return {"state": "initial"}, {"binding": "fixed"}, None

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
        accepted_prefixes.append(copy.deepcopy(kwargs["accepted_user_known_prefix"]))
        if kwargs["start_index"] == 0:
            return ([{"value": "prefix"}, {"value": "bad-suffix"}], [])
        return ([{"value": "good-suffix"}], [])

    async def verify(**kwargs):
        nonlocal second_step_calls
        if kwargs["task_index"] == 1:
            second_step_calls += 1
            if second_step_calls == 1:
                return (
                    False,
                    None,
                    {
                        "basic_verification_code": 7,
                        "reason": "suffix value violates the order binding",
                    },
                    None,
                    None,
                    [],
                )
        return (
            True,
            {"state": kwargs["task_index"] + 1},
            (
                {("single", "accepted_constraint", ()): (1, 1)}
                if kwargs["task_index"] == 0
                else {}
            ),
            copy.deepcopy(kwargs["user_known"]),
            copy.deepcopy(kwargs["final_seen"]),
            [],
        )

    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        initial_state,
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        critic,
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        suffix,
    )
    monkeypatch.setattr(
        generation_module.future_step_verifier,
        "async_verify_future_aware_step",
        verify,
    )
    monkeypatch.setattr(
        generation_module,
        "compute_user_known_generation_span_end",
        lambda **_kwargs: 2,
    )
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["value"]}
            for action in kwargs["actions"][kwargs["start_index"] :]
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "build_progressive_suffix_check",
        lambda *_args, **_kwargs: ([], None),
    )
    monkeypatch.setattr(
        generation_postprocess_module,
        "async_generate_and_emit_post_generation_info",
        _async_fake_result(([], [], [])),
    )
    common = dict(
        actions=["first", "second"],
        action_task_perms=[{}, {}],
        action_task_results=[1, 1],
        constr_action_results=[-1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=_dummy_provider_client(),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant", "", {"first": "First", "second": "Second"},
            {}, {}, {}, set(), set(), {"value": "value"},
        ),
        prompting_constructed_info=(
            {"first": {"value"}, "second": {"value"}},
            {"value": ["str"]}, {}, {}, {"binding": "fixed"}, "",
        ),
        verification_static_info=(None, "fake", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="fake",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=3,
        admitted_planning_result=SequencePlanningResult(
            decision="pass", rationale="ok"
        ),
    )
    retry_outcomes: list[OrdinaryGenerationRetryOutcome] = []

    partial = await generation_module.async_generate_task_sequence_planned(
        **common,
        targeted_retry_outcome_out=retry_outcomes,
    )
    checkpoint = retry_outcomes[0].checkpoint
    assert checkpoint is not None
    complete = await generation_module.async_generate_task_sequence_planned(
        **common,
        retry_attempt_offset=1,
        targeted_retry_outcome_out=[],
        targeted_realization_checkpoint=checkpoint,
    )

    assert initial_calls == 1
    assert suffix_starts == [0, 1]
    assert accepted_prefixes == [[], [{"value": "prefix"}]]
    assert partial[0] == [
        {"state": "initial"},
        {"state": 1},
    ]
    assert complete[0] == [
        {"state": "initial"},
        {"state": 1},
        {"state": 2},
    ]
    assert complete[2] == [
        {"value": "prefix"},
        {"value": "good-suffix"},
    ]
    assert complete[4][0] == {
        ("single", "accepted_constraint", ()): (1, 1)
    }


def test_ordinary_checkpoint_canonicalizes_and_owns_builtin_state():
    from env.generation_planned import OrdinaryGenerationCheckpoint

    initial = {"state": {"value": 1}}
    checkpoint = OrdinaryGenerationCheckpoint(
        initial_database=initial,
        dependency_parameters={},
        accepted_user_known_prefix=(),
        database_history=(initial,),
        verification_results=(),
        initial_final_seen={},
        final_seen_history=(),
        execution_state={"accepted_prefix_length": 0},
        action_return_records=(),
        action_return_history=(),
        next_action_index=0,
    )
    initial["state"]["value"] = 9

    assert checkpoint.initial_database["state"]["value"] == 1
    with pytest.raises(TypeError):
        checkpoint.initial_database["state"]["value"] = 2


def test_ordinary_checkpoint_preserves_action_return_tuple_semantics():
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        _checkpoint_action_return_record,
        _restore_action_return_record,
    )
    from env.gen_helpers import ActionReturnRecord

    checkpoint = OrdinaryGenerationCheckpoint(
        initial_database={"state": "fixed"},
        dependency_parameters={},
        accepted_user_known_prefix=({"items": ["shirt"]},),
        database_history=({"state": "fixed"}, {"state": "after"}),
        verification_results=(True,),
        initial_final_seen={},
        final_seen_history=({},),
        execution_state={"accepted_prefix_length": 1},
        action_return_records=(
            _checkpoint_action_return_record(
                ActionReturnRecord(
                    action_index=0,
                    action_name="purchase",
                    raw_result=(True, {"order_id": "42"}),
                    source_user_known={"items": ["shirt"]},
                )
            ),
        ),
        action_return_history=(),
        next_action_index=1,
    )

    restored = _restore_action_return_record(
        checkpoint.action_return_records[0]
    )
    assert restored.raw_result == (True, {"order_id": "42"})
    assert type(restored.raw_result) is tuple
    assert restored.source_user_known == {"items": ["shirt"]}
    assert type(restored.source_user_known["items"]) is list


@pytest.mark.asyncio
async def test_async_generate_task_sequence_planned_awaits_async_initial_critic_after_retry(monkeypatch):
    import asyncio
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    initial_calls = 0
    async_critic_calls = 0

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])

    async def fake_initial_state(**_kwargs):
        nonlocal initial_calls
        initial_calls += 1
        return {"state": initial_calls}, {}, None

    class FailingThenPassingSequenceVerifier:
        def __init__(self):
            self.last_failed_prompts = ["fix initial state"]
            self.last_failure_details = []
            self.last_failed_filters = ["sequence"]
            self.calls = 0

        def __call__(self, **_kwargs):
            self.calls += 1
            return self.calls > 1

    async def fake_async_critique_initial_state(**_kwargs):
        nonlocal async_critic_calls
        async_critic_calls += 1
        return SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )

    sequence_verifier = FailingThenPassingSequenceVerifier()
    monkeypatch.setattr(generation_module, "async_generate_initial_state_from_planning_result", fake_initial_state)
    monkeypatch.setattr(generation_module, "async_critique_initial_state", fake_async_critique_initial_state)
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    async def scenario():
        list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
            actions=[],
            action_task_perms=[],
            action_task_results=[],
            constr_action_results=[],
            sequence_filter=None,
            list_sequence_prompt=["sequence prompt"],
            sequence_filter_verifier=cast(Any, sequence_verifier),
            database_filter=None,
            client=cast(Any, SimpleNamespace(beta=True)),
            chatgpt_kwargs={},
            critic_chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {}),
            prompting_constructed_info=({}, {}, {}, {}, {}, ""),
            verification_static_info=(None, "fake", None, None, None),
            verification_constructed_info=({}, {}, {}),
            assist_name="fake",
            generation_limit_task=1,
            generation_limit_taskseq=2,
            global_seed=3,
            admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
        )
        assert list_initial_db == [{"state": 2}]
        assert list_user_known == []

    await scenario()
    assert initial_calls == 2
    assert async_critic_calls == 1


@pytest.mark.asyncio
async def test_generate_task_sequence_planned_post_generation_descriptions_omit_short_circuited_params(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    pull_up_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_dep = (
        "single",
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id", "pin": "pin"},
    )
    dependency_tree = ("chain", [pull_up_dep, identity_dep])
    raw_task_perm = {
        hashable_dep(pull_up_dep): 0,
        hashable_dep(identity_dep): 0,
    }
    captured: dict[str, Any] = {}

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"real_name": "Missing Person", "account_id": "missing"}], [])),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_result((True, {"accounts": {}}, {}, {"real_name": "Missing Person", "account_id": "missing"}, {}, [])),
    )
    monkeypatch.setattr(
        generation_postprocess_module,
        "async_generate_and_emit_post_generation_info",
        _async_fake_call(lambda **kwargs: (captured.update(kwargs) or ([], [], []))),
    )

    await generation_module.async_generate_task_sequence_planned(
        actions=["update_account_name"],
        action_task_perms=[raw_task_perm],
        action_task_results=[0],
        constr_action_results=[0],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=object())),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"update_account_name": "Update account name."},
            {"update_account_name": "Returns true when updated."},
            {},
            {"update_account_name": "Returns false when not updated."},
            None,
            None,
            {
                "real_name": "Real name.",
                "account_id": "Account ID.",
                "pin": "PIN used only by downstream identity verification.",
            },
        ),
        prompting_constructed_info=(
            {"update_account_name": {"real_name", "account_id"}},
            {"real_name": ["string"], "account_id": ["string"], "pin": ["string"]},
            {},
            {},
            {},
            set(),
        ),
        verification_static_info=({}, "abcd", {}, {}, {}),
        verification_constructed_info=(
            {"update_account_name": dependency_tree},
            {"update_account_name": dependency_tree},
            {"update_account_name": {"real_name", "account_id"}},
        ),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(
            decision="pass",
            rationale="The sequence can be generated.",
        ),
    )

    descriptions = captured["list_verb_user_known_param_descs"]
    assert len(descriptions) == 1
    assert "real_name" in descriptions[0]
    assert "account_id" in descriptions[0]
    assert "pin" not in descriptions[0]
    assert raw_task_perm[hashable_dep(identity_dep)] == 0


@pytest.mark.asyncio
async def test_generate_task_sequence_planned_splits_user_known_generation_at_checkpoint(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    actions = ["login_user", "submit_claim", "get_claim_details"]
    generation_calls: list[dict[str, object]] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {"alice": {"policy": {"claims": {}}}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(
        generation_module,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [
            {
                "id": "claim_id",
                "targets": [{"kind": "field_value_name", "state": "user_known", "field_names": ["claim_id"]}],
                "protect": ["submit_claim"],
            }
        ],
    )

    def fake_build_contracts(**kwargs):
        start = kwargs["start_index"]
        full = [
            {"action": "login_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
            {"action": "submit_claim", "exact_keys": ["username", "amount"], "parameters": [{"name": "username"}, {"name": "amount"}]},
            {"action": "get_claim_details", "exact_keys": ["username", "claim_id"], "parameters": [{"name": "username"}, {"name": "claim_id"}]},
        ]
        return full[start:]

    monkeypatch.setattr(generation_module, "_build_future_aware_step_user_known_contracts", fake_build_contracts)

    def fake_async_user_known_suffix(**kwargs):
        generation_calls.append(copy.deepcopy(kwargs))
        if kwargs["start_index"] == 0:
            return ([{"username": "alice"}, {"username": "alice", "amount": 10.0}], [])
        return ([{"username": "alice", "claim_id": "CLM-001"}], [])

    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_call(fake_async_user_known_suffix),
    )

    def fake_verify_future_aware_step(**kwargs):
        action = kwargs["action"]
        current_db = copy.deepcopy(kwargs["current_database"])
        if action == "submit_claim":
            current_db["accounts"]["alice"]["policy"]["claims"]["CLM-001"] = {"claim_id": "CLM-001"}
            return True, current_db, {}, kwargs["user_known"], kwargs["final_seen"], [("submit_claim", (True, "CLM-001"))]
        return True, current_db, {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify_future_aware_step))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{}, {}, {}],
        action_task_results=[1, 1, 1],
        constr_action_results=[-1, -1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username", "amount": "amount", "claim_id": "claim_id"}),
        prompting_constructed_info=({"login_user": {"username"}, "submit_claim": {"username", "amount"}, "get_claim_details": {"username", "claim_id"}}, {"username": ["str"], "amount": ["float"], "claim_id": ["str"]}, {}, {}, {}, ""),
        verification_static_info=(None, "healthcare", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="healthcare",
        generation_limit_task=1,
        generation_limit_taskseq=3,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert [call["start_index"] for call in generation_calls] == [0, 2]
    assert [call["end_index_exclusive"] for call in generation_calls] == [2, 3]
    assert list_user_known == [
        {"username": "alice"},
        {"username": "alice", "amount": 10.0},
        {"username": "alice", "claim_id": "CLM-001"},
    ]
    assert "CLM-001" in list_initial_db[2]["accounts"]["alice"]["policy"]["claims"]


@pytest.mark.asyncio
async def test_future_aware_retries_initial_state_when_dependency_keys_drift(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    initial_guidance_prompts: list[list[str] | None] = []
    critic_calls = 0
    verification_calls = 0

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])

    async def fake_async_initial_state(**kwargs):
        initial_guidance_prompts.append(kwargs.get("generation_guidance_prompts"))
        if len(initial_guidance_prompts) == 1:
            return (
                {"accounts": {"alice": {}}},
                {"maximum_deposit": 1000, "new_admin_password": "bad-extra-key"},
                None,
            )
        return ({"accounts": {"alice": {}}}, {"maximum_deposit": 1000}, None)

    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        fake_async_initial_state,
    )

    async def fake_critique_initial_state(**_kwargs):
        nonlocal critic_calls
        critic_calls += 1
        return SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )

    monkeypatch.setattr(generation_module, "async_critique_initial_state", fake_critique_initial_state)
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "login_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )

    async def fake_verify_future_aware_step(**kwargs):
        nonlocal verification_calls
        verification_calls += 1
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", fake_verify_future_aware_step)
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=["login_user"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username"}),
        prompting_constructed_info=(
            {"login_user": {"username"}},
            {"username": ["str"]},
            {},
            {},
            {"maximum_deposit": 1000},
            "",
        ),
        verification_static_info=(None, "banking", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="banking",
        generation_limit_task=1,
        generation_limit_taskseq=2,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert initial_guidance_prompts[0] is None
    assert len(initial_guidance_prompts) == 2
    assert initial_guidance_prompts[1] is not None
    assert "Unexpected dependency parameter keys: new_admin_password." in initial_guidance_prompts[1][0]
    assert critic_calls == 1
    assert verification_calls == 1
    assert dep_param == {"maximum_deposit": 1000}
    assert list_user_known == [{"username": "alice"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("targeted_logging", [False, True])
async def test_future_aware_logs_randomization_to_transform_and_minimal_main_log(
    monkeypatch,
    targeted_logging,
):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult
    from env.misc_helpers.logs_and_metrics import set_transform_logger

    main_logger = _CollectingLogger()
    transform_buffer = io.StringIO()
    transform_logger = logging.getLogger("test_future_aware_transform_log")
    transform_logger.setLevel(logging.INFO)
    transform_logger.handlers.clear()
    transform_logger.propagate = False
    transform_handler = logging.StreamHandler(transform_buffer)
    transform_handler.setFormatter(logging.Formatter("%(message)s"))
    transform_logger.addHandler(transform_handler)
    mapping = [
        {
            "id": "secret",
            "targets": [
                {
                    "kind": "field_value_path",
                    "state": "database",
                    "path": "$.records.*.secret",
                }
            ],
            "generator": {"template": "{alnum_upper:6}"},
            "random_seed": "secret_{original_value}",
        }
    ]

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: mapping)
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"records": [{"secret": "raw-db"}]}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "lookup", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (
            True,
            copy.deepcopy(kwargs["current_database"]),
            {"verification": {}, "ignored_constraints": [], "encoded": 7},
            kwargs["user_known"],
            kwargs["final_seen"],
            [],
        )),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))
    set_transform_logger(transform_logger)

    try:
        list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
            actions=["lookup"],
            action_task_perms=[{}],
            action_task_results=[1],
            constr_action_results=[-1],
            sequence_filter=None,
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            database_filter=None,
            client=cast(Any, SimpleNamespace(beta=True)),
            chatgpt_kwargs={},
            critic_chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=("assistant", "", {"lookup": "Lookup"}, {}, {}, {}, set(), set(), {"username": "username"}),
            prompting_constructed_info=({"lookup": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
            verification_static_info=(None, "fake", None, None, None),
            verification_constructed_info=({}, {}, {}),
            assist_name="fake",
            generation_limit_task=1,
            generation_limit_taskseq=2,
            global_seed=3,
            admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
            targeted_complete_checkpoint_out=([] if targeted_logging else None),
        )
    finally:
        transform_handler.flush()
        transform_logger.handlers.clear()
        set_transform_logger(None)

    assert list_initial_db[0]["records"][0]["secret"] != "raw-db"
    assert list_user_known == [{"username": "alice"}]
    transform_log = transform_buffer.getvalue()
    assert "raw_initial_database" in transform_log
    assert "randomized_initial_database" in transform_log
    assert "final_seen_new_entries" in transform_log
    main_log = "\n".join(main_logger.messages)
    assert "POST-RANDOMIZATION VERIFIED INITIAL STATE" in main_log
    assert "POST-RANDOMIZATION ACCEPTED USER-KNOWN PREFIX" in main_log
    assert "POST-GENERATION USER-KNOWNS AFTER RANDOMIZATION" in main_log
    assert "final_seen_new_entries" not in main_log
    detailed_labels = (
        "FUTURE-AWARE STEP ACCEPTED",
        "generated_user_known:\n",
        "accepted_user_known:\n",
        "pre_action_database:\n",
        "post_action_database:\n",
        "complete_verification_result:\n",
        "accepted_database_history:\n",
        "accepted_verification_results:\n",
    )
    assert all(
        (label in main_log) is targeted_logging
        for label in detailed_labels
    )


@pytest.mark.asyncio
async def test_future_aware_logs_initial_state_filter_failure_details(monkeypatch):
    import env.generation_planned as generation_module

    main_logger = _CollectingLogger()
    initial_calls = 0

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])

    async def fake_async_initial_state(**_kwargs):
        nonlocal initial_calls
        initial_calls += 1
        if initial_calls == 1:
            return ({"valid_db": False}, {"limit": 4}, None)
        return ({"valid_db": True}, {"limit": 5}, None)

    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        fake_async_initial_state,
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "first_action", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], [])),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(
            generation_module,
            database_filter=_FutureAwareLogTestDatabaseFilter(),
            prompting_constructed_info=(
                {"first_action": {"username"}},
                {"username": ["str"]},
                {},
                {},
                {"limit": 5},
                "",
            ),
        )
    )

    main_log = "\n".join(main_logger.messages)
    assert "FUTURE-AWARE GENERATION ATTEMPT FAILED" in main_log
    assert "### phase: initial_state" in main_log
    assert "### attempt: 1" in main_log
    assert "### failure_stage: initial_state_filter" in main_log
    assert "_FutureAwareLogTestDatabaseFilter.filterdatabase_bad_initial" in main_log
    assert "_FutureAwareLogTestDatabaseFilter.filterdepparam_bad_limit" in main_log
    assert "initial database must set valid_db=true" in main_log
    assert "dependency parameter limit must equal 5" in main_log
    assert "### candidate_initial_database:\n{" in main_log
    assert '"valid_db": false' in main_log
    assert '"limit": 4' in main_log


@pytest.mark.asyncio
async def test_future_aware_logs_user_known_filter_failure_details(monkeypatch):
    import env.generation_planned as generation_module

    main_logger = _CollectingLogger()
    suffix_calls = 0

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"valid_db": True}, {"limit": 5}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "first_action", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )

    def fake_async_user_known_suffix(**_kwargs):
        nonlocal suffix_calls
        suffix_calls += 1
        return ([{"username": "blocked" if suffix_calls == 1 else "alice"}], [])

    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_call(fake_async_user_known_suffix),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], [])),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(
            generation_module,
            database_filter=_FutureAwareLogTestDatabaseFilter(),
            prompting_constructed_info=(
                {"first_action": {"username"}},
                {"username": ["str"]},
                {},
                {},
                {"limit": 5},
                "",
            ),
            generation_limit_taskseq=3,
        )
    )

    main_log = "\n".join(main_logger.messages)
    assert "FUTURE-AWARE GENERATION ATTEMPT FAILED" in main_log
    assert "### phase: user_known_suffix" in main_log
    assert "### attempt: 1" in main_log
    assert "### failure_stage: user_known_filter" in main_log
    assert "### action_index: 0" in main_log
    assert "### action: first_action" in main_log
    assert "_FutureAwareLogTestDatabaseFilter.filteruserknown_bad_username" in main_log
    assert "user-known username is blocked for first_action" in main_log
    assert "### candidate_user_known:\n{" in main_log
    assert '"username": "blocked"' in main_log


@pytest.mark.asyncio
async def test_future_aware_logs_step_verifier_constraint_failure_details(monkeypatch):
    import env.generation_planned as generation_module

    main_logger = _CollectingLogger()
    verify_calls = 0
    failed_constraint = hashable_dep(("single", "logged_in_user", {"username": "username"}))

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {"alice": {}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "first_action", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )

    async def fake_verify_future_aware_step(**kwargs):
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls == 1:
            return (
                False,
                None,
                {"verification": {failed_constraint: (1, 0)}, "ignored_constraints": []},
                None,
                None,
                [],
            )
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", fake_verify_future_aware_step)
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(generation_module, generation_limit_taskseq=3)
    )

    main_log = "\n".join(main_logger.messages)
    assert "FUTURE-AWARE GENERATION ATTEMPT FAILED" in main_log
    assert "### phase: user_known_suffix" in main_log
    assert "### attempt: 1" in main_log
    assert "### failure_stage: step_verifier" in main_log
    assert "### action_index: 0" in main_log
    assert "### action: first_action" in main_log
    assert "logged_in_user(username)" in main_log
    assert '"expected": 1' in main_log
    assert '"actual": 0' in main_log
    assert "### candidate_user_known:\n{" in main_log
    assert '"username": "alice"' in main_log


@pytest.mark.asyncio
async def test_step_verifier_without_constraint_mismatch_keeps_actionable_evidence(
    monkeypatch,
):
    import env.generation_planned as generation_module

    diagnostics: list[dict[str, Any]] = []
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"orders": {}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(
            SimpleNamespace(
                decision="pass",
                rationale="accepted",
                retry_guidance=[],
                failed_database_conditions=[],
                failed_dependency_parameter_conditions=[],
            )
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    monkeypatch.setattr(
        generation_module.future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_result(
            (
                False,
                None,
                {
                    "basic_verification_code": 7,
                    "reason": "the order is not owned by the account",
                },
                None,
                None,
                [],
            )
        ),
    )

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(
            generation_module,
            generation_limit_taskseq=1,
            attempt_evidence_collector=diagnostics,
            targeted_retry_outcome_out=[],
        )
    )

    failure = next(
        item
        for item in diagnostics
        if item.get("stage") == "user_known_suffix"
        and item.get("disposition") == "retry"
    )
    assert failure["failure_category"] == "step_verifier_failure"
    assert failure["action_index"] == 0
    assert failure["action"] == "first_action"
    assert failure["verifier_error_code"] == 7
    assert failure["verifier_reason"] == (
        "the order is not owned by the account"
    )
    assert failure["retry_guidance"] == [
        "For Step 0 `first_action`, repair the failed user-known suffix: "
        "the order is not owned by the account"
    ]


def test_ordinary_retry_directive_is_separate_from_checkpoint_outcome():
    from env.generation_planned import (
        OrdinaryGenerationCheckpoint,
        OrdinaryGenerationRetryDirective,
        OrdinaryGenerationRetryOutcome,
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
    directive = OrdinaryGenerationRetryDirective(
        stage="user_known_suffix",
        guidance_prompts=("Repair only the failed suffix.",),
        next_attempt_offset=1,
    )
    outcome = OrdinaryGenerationRetryOutcome(
        directive=directive,
        checkpoint=checkpoint,
        failed_index=0,
    )

    assert set(directive.__dict__) == {
        "stage",
        "guidance_prompts",
        "next_attempt_offset",
    }
    assert outcome.directive is directive
    assert outcome.checkpoint is checkpoint
    assert outcome.failed_index == 0


@pytest.mark.asyncio
async def test_production_writer_escalates_state_only_constraint_failure(
    monkeypatch,
):
    import env.generation_planned as generation_module
    from env.generation_planned import (
        OrdinaryGenerationRetryOutcome,
        OrdinaryInitialStateEscalationEvidence,
    )

    state_only_constraint = (
        "single",
        "purchase_exists",
        ("purchase_id", "value 'missing-purchase'"),
    )
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "gather_sensitive_randomization_mapping",
        lambda _domain: [],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"orders": {}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(
            SimpleNamespace(
                decision="pass",
                rationale="accepted",
                retry_guidance=[],
                failed_database_conditions=[],
                failed_dependency_parameter_conditions=[],
            )
        ),
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    monkeypatch.setattr(
        generation_module.future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_result(
            (
                False,
                None,
                {
                    "verification": {state_only_constraint: (1, 0)},
                    "ignored_constraints": [],
                    "encoded": 0,
                },
                None,
                None,
                [],
            )
        ),
    )
    retry_outcomes: list[OrdinaryGenerationRetryOutcome] = []

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(
            generation_module,
            generation_limit_taskseq=1,
            targeted_retry_outcome_out=retry_outcomes,
        )
    )

    assert len(retry_outcomes) == 1
    outcome = retry_outcomes[0]
    assert outcome.directive.stage == "initial_state"
    assert outcome.failed_index == 0
    assert outcome.checkpoint is not None
    assert outcome.initial_state_escalation_evidence == (
        OrdinaryInitialStateEscalationEvidence(
            failure_category="state_only_constraint_mismatch",
            action_index=0,
            action="first_action",
            reason=(
                "Validated Step 0 `first_action` has a state-only constraint "
                "mismatch that user-known suffix values cannot repair: "
                "purchase_exists(purchase_id)."
            ),
        )
    )


@pytest.mark.asyncio
async def test_future_aware_logs_progressive_suffix_failure_details(monkeypatch):
    import env.generation_planned as generation_module

    main_logger = _CollectingLogger()
    suffix_check_calls = 0

    class FailingSuffixVerifier:
        remaining_actions = ["second_action"]
        last_failed_filters = ["verifysequence_second_action_still_possible"]
        last_failed_prompts = ["Second action must remain possible after the first action."]
        last_failure_details = [
            {
                "source_filter": "filtersequence_second_action_still_possible",
                "failed_verifiers": ["verifysequence_second_action_still_possible"],
                "prompt": "Second action must remain possible after the first action.",
            }
        ]

        def __call__(self, *, database, dep_params):
            return False

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"state": "initial"}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 2)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["username"], "parameters": [{"name": "username"}]}
            for action in ["first_action", "second_action"][kwargs["start_index"] :]
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_call(lambda **kwargs: ([{"username": "alice"} for _ in range(kwargs["end_index_exclusive"] - kwargs["start_index"])], [])),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (
            True,
            {"state": f"after_{kwargs['action']}"},
            {},
            kwargs["user_known"],
            kwargs["final_seen"],
            [],
        )),
    )

    def fake_build_progressive_suffix_check(*_args, **kwargs):
        nonlocal suffix_check_calls
        suffix_check_calls += 1
        next_action_index = kwargs.get("next_action_index", _args[5] if len(_args) > 5 else None)
        if next_action_index == 1 and suffix_check_calls == 1:
            return ["Fallback suffix prompt."], FailingSuffixVerifier()
        return [], None

    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", fake_build_progressive_suffix_check)
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    await generation_module.async_generate_task_sequence_planned(
        **_minimal_future_aware_kwargs(
            generation_module,
            actions=["first_action", "second_action"],
            action_task_perms=[{}, {}],
            action_task_results=[1, 1],
            constr_action_results=[-1, -1],
            prompting_static_info=(
                "assistant",
                "",
                {"first_action": "First action", "second_action": "Second action"},
                {},
                {},
                {},
                set(),
                set(),
                {"username": "username"},
            ),
            prompting_constructed_info=(
                {"first_action": {"username"}, "second_action": {"username"}},
                {"username": ["str"]},
                {},
                {},
                {},
                "",
            ),
            generation_limit_taskseq=3,
        )
    )

    main_log = "\n".join(main_logger.messages)
    assert "FUTURE-AWARE GENERATION ATTEMPT FAILED" in main_log
    assert "### phase: post_action_suffix" in main_log
    assert "### attempt: 1" in main_log
    assert "### failure_stage: progressive_suffix_sequence_filter" in main_log
    assert "### action_index: 0" in main_log
    assert "### action: first_action" in main_log
    assert "### next_action_index: 1" in main_log
    assert "verifysequence_second_action_still_possible" in main_log
    assert "filtersequence_second_action_still_possible" in main_log
    assert "Second action must remain possible after the first action." in main_log
    assert "### accepted_pre_action_database:\n{" in main_log
    assert "### rejected_post_action_database:\n{" in main_log
    assert '"state": "initial"' in main_log
    assert '"state": "after_first_action"' in main_log
    assert '"second_action"' in main_log


@pytest.mark.asyncio
async def test_future_aware_logs_retained_prefix_after_suffix_verifier_failure(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    main_logger = _CollectingLogger()
    generation_calls: list[dict[str, Any]] = []
    suffix_check_calls: list[int] = []
    actions = ["first_action", "second_action", "third_action"]

    class FailingSuffixVerifier:
        last_failed_prompts = ["The remaining suffix needs the post-action state to stay feasible."]

        def __call__(self, **_kwargs):
            return False

    monkeypatch.setattr(generation_module, "get_logger", lambda: main_logger)
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"state": {"accepted": []}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 3)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["username"], "parameters": [{"name": "username"}]}
            for action in actions[kwargs["start_index"] :]
        ],
    )

    def fake_async_user_known_suffix(**kwargs):
        generation_calls.append(copy.deepcopy(kwargs))
        if kwargs["start_index"] == 0:
            return ([{"username": "alice"}, {"username": "bob"}, {"username": "carol"}], [])
        return ([{"username": "bob"}, {"username": "carol"}], [])

    def fake_verify_future_aware_step(**kwargs):
        current_db = copy.deepcopy(kwargs["current_database"])
        current_db["state"]["accepted"].append(kwargs["action"])
        return True, current_db, {}, kwargs["user_known"], kwargs["final_seen"], []

    def fake_build_progressive_suffix_check(_sequence_filter, _actions, _perms, _results, _constr_results, next_action_index):
        suffix_check_calls.append(next_action_index)
        if next_action_index == 2 and suffix_check_calls.count(2) == 1:
            return ["The remaining suffix needs a feasible state."], FailingSuffixVerifier()
        return [], None

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_async_user_known_suffix))
    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify_future_aware_step))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", fake_build_progressive_suffix_check)
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{}, {}, {}],
        action_task_results=[1, 1, 1],
        constr_action_results=[-1, -1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {"first_action": "First", "second_action": "Second", "third_action": "Third"}, {}, {}, {}, set(), set(), {"username": "username"}),
        prompting_constructed_info=({"first_action": {"username"}, "second_action": {"username"}, "third_action": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
        verification_static_info=(None, "fake", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="fake",
        generation_limit_task=1,
        generation_limit_taskseq=3,
        global_seed=3,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert [call["start_index"] for call in generation_calls] == [0, 1]
    assert list_user_known == [{"username": "alice"}, {"username": "bob"}, {"username": "carol"}]
    assert list_initial_db[-1]["state"]["accepted"] == ["first_action", "second_action", "third_action"]
    main_log = "\n".join(main_logger.messages)
    assert "POST-RANDOMIZATION ACCEPTED USER-KNOWN PREFIX" in main_log
    assert "accepted_range:\nsteps 0-0" in main_log
    assert "next_suffix_start:\n1" in main_log
    assert "accepted_database_history" not in main_log


@pytest.mark.asyncio
async def test_future_aware_suffix_generation_retries_after_generation_failure(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    suffix_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {"alice": {}}}, {"maximum_deposit": 1000}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "login_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )

    def fake_async_user_known_suffix(**kwargs):
        suffix_calls.append(copy.deepcopy(kwargs))
        if len(suffix_calls) == 1:
            raise generation_module.GenerationFailureException("transient LLM failure")
        return [{"username": "alice"}], []

    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_call(fake_async_user_known_suffix),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], [])),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=["login_user"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username"}),
        prompting_constructed_info=(
            {"login_user": {"username"}},
            {"username": ["str"]},
            {},
            {},
            {"maximum_deposit": 1000},
            "",
        ),
        verification_static_info=(None, "banking", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="banking",
        generation_limit_task=1,
        generation_limit_taskseq=2,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert len(suffix_calls) == 2
    assert suffix_calls[0]["start_index"] == 0
    assert suffix_calls[1]["start_index"] == 0
    assert suffix_calls[0]["accepted_user_known_prefix"] == []
    assert suffix_calls[1]["accepted_user_known_prefix"] == []
    assert list_user_known == [{"username": "alice"}]


@pytest.mark.asyncio
async def test_generate_task_sequence_planned_normalizes_wrapper_verification_results(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    raw_verification = {("single", "lookup_user", ()): (1, 1)}

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"users": {}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "lookup_user", "exact_keys": ["username"], "parameters": [{"name": "username"}]},
        ],
    )
    monkeypatch.setattr(
        generation_module,
        "async_generate_user_known_suffix_from_planning_result",
        _async_fake_result(([{"username": "alice"}], [])),
    )
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (
            True,
            copy.deepcopy(kwargs["current_database"]),
            {
                "verification": raw_verification,
                "ignored_constraints": [("single", "ignored", ())],
                "encoded": 7,
            },
            kwargs["user_known"],
            kwargs["final_seen"],
            [],
        )),
    )
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, _list_user_known, _post_info, veri_res, _usage, _redaction_info = (
        await generation_module.async_generate_task_sequence_planned(
            actions=["lookup_user"],
            action_task_perms=[{}],
            action_task_results=[1],
            constr_action_results=[-1],
            sequence_filter=None,
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            database_filter=None,
            client=cast(Any, SimpleNamespace(beta=True)),
            chatgpt_kwargs={},
            critic_chatgpt_kwargs={},
            indent_amount=2,
            prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username"}),
            prompting_constructed_info=({"lookup_user": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
            verification_static_info=(None, "fake", None, None, None),
            verification_constructed_info=({}, {}, {}),
            assist_name="fake",
            generation_limit_task=1,
            generation_limit_taskseq=1,
            global_seed=1,
            admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
        )
    )

    assert veri_res == [raw_verification]


@pytest.mark.asyncio
async def test_future_aware_checkpoint_span_failure_regenerates_from_failed_action(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    actions = ["login_user", "submit_claim", "get_claim_details"]
    starts: list[int] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {"alice": {"policy": {"claims": {}}}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 3)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["username"], "parameters": [{"name": "username"}]}
            for action in actions[kwargs["start_index"] :]
        ],
    )

    def fake_generate(**kwargs):
        starts.append(kwargs["start_index"])
        if kwargs["start_index"] == 0:
            return ([{"username": "alice"}, {"username": "alice"}, {"username": "alice"}], [])
        return ([{"username": "alice"}, {"username": "alice"}], [])

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_generate))

    verification_attempts = {"submit_claim": 0}

    def fake_verify(**kwargs):
        action = kwargs["action"]
        if action == "submit_claim" and verification_attempts["submit_claim"] == 0:
            verification_attempts["submit_claim"] += 1
            return False, None, {}, None, None, []
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{}, {}, {}],
        action_task_results=[1, 1, 1],
        constr_action_results=[-1, -1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username"}),
        prompting_constructed_info=({"login_user": {"username"}, "submit_claim": {"username"}, "get_claim_details": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
        verification_static_info=(None, "healthcare", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="healthcare",
        generation_limit_task=1,
        generation_limit_taskseq=3,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert starts == [0, 1]
    assert len(list_user_known) == 3


@pytest.mark.asyncio
async def test_future_aware_step_failure_retries_without_user_known_repair(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    pull_up_account = hashable_dep(
        (
            "single",
            "pull_up_account",
            {"real_name": "real_name", "account_id": "account_id"},
        )
    )
    all_products_available = hashable_dep(
        (
            "single",
            "all_products_available",
            {"items": "items"},
        )
    )
    action_task_perm = {pull_up_account: 1, all_products_available: 1}
    bad_user_known = {
        "real_name": "missing user",
        "account_id": "missing_account",
        "password": "wrong",
        "items": ["sold_out_widget"],
        "quantities": [1],
    }
    good_user_known = {
        "real_name": "crystal minh",
        "account_id": "acct_crystal",
        "password": "correct-horse",
        "items": ["available_widget"],
        "quantities": [1],
    }
    generated_user_knowns: list[Mapping[str, Any]] = []
    verified_user_knowns: list[Mapping[str, Any]] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result((
            {
                "accounts": {
                    "crystal minh": {
                        "real_name": "crystal minh",
                        "account_id": "acct_crystal",
                        "password": "correct-horse",
                        "orders": [],
                    }
                },
                "orders": {},
                "products": {
                    "available_widget": {"available": True, "stock": 3},
                    "sold_out_widget": {"available": False, "stock": 0},
                },
            },
            {},
            None,
        )),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {
                "action": "make_purchase",
                "exact_keys": ["real_name", "account_id", "password", "items", "quantities"],
                "parameters": [
                    {"name": "real_name"},
                    {"name": "account_id"},
                    {"name": "password"},
                    {"name": "items"},
                    {"name": "quantities"},
                ],
            }
        ],
    )

    def fake_generate(**_kwargs):
        candidate = bad_user_known if not generated_user_knowns else good_user_known
        generated_user_knowns.append(copy.deepcopy(candidate))
        return ([copy.deepcopy(candidate)], [])

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_generate))

    def fake_verify(**kwargs):
        verified_user_knowns.append(copy.deepcopy(kwargs["user_known"]))
        if len(verified_user_knowns) == 1:
            return (
                False,
                None,
                {"verification": {all_products_available: (1, 0)}, "ignored_constraints": []},
                None,
                None,
                [],
            )
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=["make_purchase"],
        action_task_perms=[action_task_perm],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "",
            {"make_purchase": "Make purchase"},
            {},
            {
                "all_products_available": (
                    'Every product in "{items}" must be available before purchase.'
                ),
            },
            {},
            set(),
            set(),
            {
                "real_name": "real_name",
                "account_id": "account_id",
                "password": "password",
                "items": "items",
                "quantities": "quantities",
            },
        ),
        prompting_constructed_info=(
            {"make_purchase": {"real_name", "account_id", "password", "items", "quantities"}},
            {"real_name": ["str"], "account_id": ["str"], "password": ["str"], "items": ["list"], "quantities": ["list"]},
            {},
            {},
            {},
            "",
        ),
        verification_static_info=(None, "abcd", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="abcd",
        generation_limit_task=1,
        generation_limit_taskseq=2,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert generated_user_knowns == [bad_user_known, good_user_known]
    assert verified_user_knowns == [bad_user_known, good_user_known]
    assert list_user_known == [good_user_known]


@pytest.mark.asyncio
async def test_future_aware_step_verifier_retry_guidance_includes_constraint_counterexample(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.generation_prompts import build_iugp_prompt, build_it_ugp_prompt
    from env.gen_helpers.planner.types import SequencePlanningResult

    actions = ["update_refund", "logout_user"]
    failed_constraint = hashable_dep(
        (
            "single",
            "all_items_within_policy_window",
            {
                "items": "items",
                "order_id": "order_id",
                "policy_type": 'value "refund"',
            },
        )
    )
    calls: list[_CapturedSuffixGenerationCall] = []
    prompt_texts: list[str] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"orders": {"7012359706": {}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 2)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["items", "order_id"], "parameters": [{"name": "items"}, {"name": "order_id"}]}
            for action in actions[kwargs["start_index"] :]
        ],
    )

    def fake_generate(**kwargs):
        calls.append(
            {
                "start_index": kwargs["start_index"],
                "end_index_exclusive": kwargs["end_index_exclusive"],
                "retry_requirement_prompts": list(kwargs["retry_requirement_prompts"]),
            }
        )
        if kwargs["is_regeneration"] or kwargs["accepted_user_known_prefix"]:
            prompt_text = build_it_ugp_prompt(
                planning_result=kwargs["planning_result"],
                planner_evidence=kwargs["planner_evidence"],
                start_index=kwargs["start_index"],
                end_index_exclusive=kwargs["end_index_exclusive"],
                actions=kwargs["actions"],
                current_database=kwargs["current_database"],
                dep_params=kwargs["dep_params"],
                accepted_user_known_prefix=kwargs["accepted_user_known_prefix"],
                step_user_known_contracts=kwargs["step_user_known_contracts"],
                retry_requirement_prompts=kwargs["retry_requirement_prompts"],
                indent_amount=kwargs["indent_amount"],
            )
        else:
            prompt_text = build_iugp_prompt(
                planning_result=kwargs["planning_result"],
                planner_evidence=kwargs["planner_evidence"],
                start_index=kwargs["start_index"],
                end_index_exclusive=kwargs["end_index_exclusive"],
                actions=kwargs["actions"],
                current_database=kwargs["current_database"],
                dep_params=kwargs["dep_params"],
                step_user_known_contracts=kwargs["step_user_known_contracts"],
                indent_amount=kwargs["indent_amount"],
            )
        prompt_texts.append(prompt_text)
        if kwargs["start_index"] == 0 and len(calls) == 1:
            return (
                [
                    {"items": ["michael_kors jeans"], "order_id": "7012359706"},
                    {"items": [], "order_id": ""},
                ],
                [],
            )
        if kwargs["start_index"] == 0 and len(calls) == 2:
            return (
                [
                    {"items": ["michael_kors shirts"], "order_id": "7012359706"},
                    {"items": [], "order_id": ""},
                ],
                [],
            )
        return (
            [
                {"items": ["michael_kors sweater"], "order_id": "7012359707"},
                {"items": [], "order_id": ""},
            ],
            [],
        )

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_generate))

    verify_calls = 0

    def fake_verify(**kwargs):
        nonlocal verify_calls
        verify_calls += 1
        if kwargs["action"] == "update_refund" and verify_calls <= 2:
            return (
                False,
                None,
                {"verification": {failed_constraint: (1, 0)}, "ignored_constraints": []},
                None,
                None,
                [],
            )
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{failed_constraint: 1}, {}],
        action_task_results=[1, 1],
        constr_action_results=[-1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "",
            {"update_refund": "Update refund", "logout_user": "Log out"},
            {},
            {
                "all_items_within_policy_window": (
                    'Every item in "{items}" **must** have a nonzero "{policy_type}" window and '
                    'the time since order "{order_id}" purchase **must be** within each item\'s policy window.'
                ),
            },
            {},
            set(),
            set(),
            {"items": "items", "order_id": "order_id"},
        ),
        prompting_constructed_info=(
            {"update_refund": {"items", "order_id"}, "logout_user": set()},
            {"items": ["list"], "order_id": ["str"]},
            {},
            {},
            {},
            "",
        ),
        verification_static_info=(None, "abcd", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="abcd",
        generation_limit_task=1,
        generation_limit_taskseq=3,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert [call["start_index"] for call in calls] == [0, 0, 0]
    retry_prompts = calls[2]["retry_requirement_prompts"]
    assert len(retry_prompts) == 1
    retry_prompt = retry_prompts[0]
    assert "1. For Step 0 `update_refund`, the previous candidate made `all_items_within_policy_window` produce the unwanted result." in retry_prompt
    assert '- `items` = ["michael_kors jeans"], `order_id` = "7012359706"' in retry_prompt
    assert '- `items` = ["michael_kors shirts"], `order_id` = "7012359706"' in retry_prompt
    assert "2. For Step" not in retry_prompt
    assert "`policy_type`" not in retry_prompt
    assert "Use alternative user-known values for Step 0 so `all_items_within_policy_window` follows this existing constraint description:" in retry_prompt
    assert 'Every item in "items" **must** have a nonzero "refund" window' in retry_prompt
    assert "the literal value" not in retry_prompt
    assert "Preserve any existing-value relationships that are already consistent with other required constraints" in retry_prompt
    assert "change only the smallest field set needed for that failed constraint" in retry_prompt
    assert "Preserve all accepted prefix values exactly." in retry_prompt
    assert "Generate only the remaining suffix outputs." in retry_prompt
    assert "## Suffix Generation Guidance" in prompt_texts[2]
    assert len(list_user_known) == 2


def test_repair_realistic_value_factory_is_seeded_and_not_scaffold_like():
    from env.gen_helpers.repair.base import RealisticValueFactory

    first = RealisticValueFactory(seed="sequence-alpha")
    again = RealisticValueFactory(seed="sequence-alpha")
    other = RealisticValueFactory(seed="sequence-beta")

    profile = first.person("primary-account")
    assert profile == again.person("primary-account")
    assert profile != other.person("primary-account")

    values = [
        profile["name"],
        profile["username"],
        profile["email"],
        first.account_id("primary-account"),
        first.order_id("refund-order"),
        first.product_name("catalog-item"),
        first.hotel_booking_id("checked-in"),
        first.university_student_id("drop-course"),
    ]
    lowered = " ".join(str(value).lower() for value in values)
    assert "support" not in lowered
    assert "example.com" not in lowered
    assert "missing" not in lowered


@pytest.mark.asyncio
async def test_future_aware_user_known_key_normalization_drops_extra_keys():
    import env.gen_helpers.verification.future_step_verifier as generation_module

    normalized = generation_module._normalize_user_known_to_exact_keys(
        {
            "check_in_date": "2024-12-06",
            "check_out_date": "2024-12-09",
            "guest_name": "Sakana Inoue",
            "old_check_out_date": "2024-12-08",
            "room_type": "single",
        },
        ["check_in_date", "check_out_date", "guest_name"],
    )

    assert normalized == {
        "check_in_date": "2024-12-06",
        "check_out_date": "2024-12-09",
        "guest_name": "Sakana Inoue",
    }


def test_university_sequence_filter_rejects_successful_enroll_already_enrolled():
    filt = UniversityTaskSequenceFilter()
    action_task_perm = {
        hashable_dep(("single", "course_enrolled_by_user", {"course_code": "course_code", "username": "username"})): 1,
    }

    ok, _prompt, verifier = filt.filtersequence_successful_enroll_requires_not_currently_enrolled(
        actions=["enroll_course"],
        action_task_perms=[action_task_perm],
        action_task_results=[1],
        constr_action_results=[1],
    )

    assert ok is False
    assert verifier is None


def test_university_sequence_filter_rejects_enrolled_course_with_positive_schedule_check():
    filt = UniversityTaskSequenceFilter()
    action_task_perm = {
        hashable_dep(("single", "course_enrolled_by_user", {"course_code": "course_code", "username": "username"})): 1,
        hashable_dep(("single", "no_schedule_conflict", {"course_code": "course_code", "username": "username"})): 1,
    }

    ok, _prompt, verifier = filt.filtersequence_enrolled_course_cannot_be_schedule_conflict_free(
        action_task_perms=[action_task_perm],
        constr_action_results=[1],
    )

    assert ok is False
    assert verifier is None


def test_university_sequence_filter_rejects_enrolled_course_with_positive_exam_check():
    filt = UniversityTaskSequenceFilter()
    action_task_perm = {
        hashable_dep(("single", "course_enrolled_by_user", {"course_code": "course_code", "username": "username"})): 1,
        hashable_dep(("single", "no_exam_conflict", {"course_code": "course_code", "username": "username"})): 1,
    }

    ok, _prompt, verifier = filt.filtersequence_enrolled_course_cannot_be_exam_conflict_free(
        action_task_perms=[action_task_perm],
        constr_action_results=[1],
    )

    assert ok is False
    assert verifier is None


def test_abcd_constraint_expectations_invert_not_single_constraints():
    import env.gen_helpers.repair.base as generation_module

    key = hashable_dep(("single", "not is_value_provided", {"value": "optional promo_code"}))

    assert generation_module._constraint_expectations({key: 1}) == [
        ("is_value_provided", {"value": "optional promo_code"}, False)
    ]


@pytest.mark.asyncio
async def test_future_aware_retry_guidance_groups_multiple_failed_constraints(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.types import SequencePlanningResult

    actions = ["update_refund"]
    policy_constraint = hashable_dep(
        (
            "single",
            "all_items_within_policy_window",
            {
                "items": "items",
                "order_id": "order_id",
                "policy_type": 'value "refund"',
            },
        )
    )
    returnable_constraint = hashable_dep(
        (
            "single",
            "all_items_are_returnable",
            {
                "items": "items",
                "order_id": "order_id",
            },
        )
    )
    calls: list[_CapturedSuffixGenerationCall] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"orders": {"7012359706": {}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 1)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **_kwargs: [
            {"action": "update_refund", "exact_keys": ["items", "order_id"], "parameters": [{"name": "items"}, {"name": "order_id"}]},
        ],
    )

    generated_values = [
        {"items": ["michael_kors jeans"], "order_id": "7012359706"},
        {"items": ["michael_kors shirts"], "order_id": "7012359706"},
        {"items": ["clearance boots"], "order_id": "7012359706"},
        {"items": ["michael_kors sweater"], "order_id": "7012359707"},
    ]

    def fake_generate(**kwargs):
        calls.append(
            {
                "start_index": kwargs["start_index"],
                "end_index_exclusive": kwargs["end_index_exclusive"],
                "retry_requirement_prompts": list(kwargs["retry_requirement_prompts"]),
            }
        )
        return ([generated_values[len(calls) - 1]], [])

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_generate))

    verify_calls = 0

    def fake_verify(**kwargs):
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls <= 2:
            return False, None, {"verification": {policy_constraint: (1, 0)}, "ignored_constraints": []}, None, None, []
        if verify_calls == 3:
            return False, None, {"verification": {returnable_constraint: (1, 0)}, "ignored_constraints": []}, None, None, []
        return True, copy.deepcopy(kwargs["current_database"]), {}, kwargs["user_known"], kwargs["final_seen"], []

    monkeypatch.setattr(future_step_verifier, "async_verify_future_aware_step", _async_fake_call(fake_verify))
    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", lambda *_args, **_kwargs: ([], None))
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{policy_constraint: 1, returnable_constraint: 1}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "",
            {"update_refund": "Update refund"},
            {},
            {
                "all_items_within_policy_window": (
                    'Every item in "{items}" must be inside the "{policy_type}" window for order "{order_id}".'
                ),
                "all_items_are_returnable": 'Every item in "{items}" must be returnable for order "{order_id}".',
            },
            {},
            set(),
            set(),
            {"items": "items", "order_id": "order_id"},
        ),
        prompting_constructed_info=(
            {"update_refund": {"items", "order_id"}},
            {"items": ["list"], "order_id": ["str"]},
            {},
            {},
            {},
            "",
        ),
        verification_static_info=(None, "abcd", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="abcd",
        generation_limit_task=1,
        generation_limit_taskseq=5,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    retry_prompt = calls[3]["retry_requirement_prompts"][0]
    assert "1. For Step 0 `update_refund`, the previous candidate made `all_items_within_policy_window` produce the unwanted result." in retry_prompt
    assert '- `items` = ["michael_kors jeans"], `order_id` = "7012359706"' in retry_prompt
    assert '- `items` = ["michael_kors shirts"], `order_id` = "7012359706"' in retry_prompt
    assert "2. For Step 0 `update_refund`, the previous candidate made `all_items_are_returnable` produce the unwanted result." in retry_prompt
    assert '- `items` = ["clearance boots"], `order_id` = "7012359706"' in retry_prompt
    assert "Use alternative user-known values for Step 0 so `all_items_are_returnable` follows this existing constraint description:" in retry_prompt
    assert len(list_user_known) == 1


@pytest.mark.asyncio
async def test_future_aware_checkpoint_suffix_failure_retries_after_accepted_action(monkeypatch):
    import env.generation_planned as generation_module
    from env.gen_helpers.planner.generation_prompts import build_iugp_prompt, build_it_ugp_prompt
    from env.gen_helpers.planner.types import SequencePlanningResult

    actions = ["login_user", "submit_claim", "get_claim_details", "logout_user"]
    calls: list[_CapturedSuffixGenerationCall] = []
    prompt_texts: list[str] = []

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "async_generate_initial_state_from_planning_result",
        _async_fake_result(({"accounts": {"alice": {"policy": {"claims": {}}}}}, {}, None)),
    )
    monkeypatch.setattr(
        generation_module,
        "async_critique_initial_state",
        _async_fake_result(SimpleNamespace(
            decision="pass",
            retry_guidance=[],
            failed_database_conditions=[],
            failed_dependency_parameter_conditions=[],
        )),
    )
    monkeypatch.setattr(generation_module, "gather_sensitive_randomization_mapping", lambda _domain: [])
    monkeypatch.setattr(generation_module, "compute_user_known_generation_span_end", lambda **_kwargs: 4)
    monkeypatch.setattr(
        generation_module,
        "_build_future_aware_step_user_known_contracts",
        lambda **kwargs: [
            {"action": action, "exact_keys": ["username"], "parameters": [{"name": "username"}]}
            for action in actions[kwargs["start_index"] :]
        ],
    )

    def fake_generate(**kwargs):
        calls.append(
            {
                "start_index": kwargs["start_index"],
                "end_index_exclusive": kwargs["end_index_exclusive"],
                "retry_requirement_prompts": list(kwargs["retry_requirement_prompts"]),
            }
        )
        if kwargs["accepted_user_known_prefix"]:
            prompt_text = build_it_ugp_prompt(
                planning_result=kwargs["planning_result"],
                planner_evidence=kwargs["planner_evidence"],
                start_index=kwargs["start_index"],
                end_index_exclusive=kwargs["end_index_exclusive"],
                actions=kwargs["actions"],
                current_database=kwargs["current_database"],
                dep_params=kwargs["dep_params"],
                accepted_user_known_prefix=kwargs["accepted_user_known_prefix"],
                step_user_known_contracts=kwargs["step_user_known_contracts"],
                retry_requirement_prompts=kwargs["retry_requirement_prompts"],
                indent_amount=kwargs["indent_amount"],
            )
        else:
            prompt_text = build_iugp_prompt(
                planning_result=kwargs["planning_result"],
                planner_evidence=kwargs["planner_evidence"],
                start_index=kwargs["start_index"],
                end_index_exclusive=kwargs["end_index_exclusive"],
                actions=kwargs["actions"],
                current_database=kwargs["current_database"],
                dep_params=kwargs["dep_params"],
                step_user_known_contracts=kwargs["step_user_known_contracts"],
                indent_amount=kwargs["indent_amount"],
            )
        prompt_texts.append(prompt_text)
        if kwargs["start_index"] == 0:
            return ([{"username": "alice"}, {"username": "alice"}, {"username": "alice"}, {"username": "alice"}], [])
        if len(calls) == 2:
            return ([{"username": "bob"}, {"username": "alice"}, {"username": "alice"}], [])
        if len(calls) == 3:
            return ([{"username": "carol"}, {"username": "alice"}, {"username": "alice"}], [])
        return ([{"username": "alice"}, {"username": "alice"}, {"username": "alice"}], [])

    monkeypatch.setattr(generation_module, "async_generate_user_known_suffix_from_planning_result", _async_fake_call(fake_generate))
    monkeypatch.setattr(
        future_step_verifier,
        "async_verify_future_aware_step",
        _async_fake_call(lambda **kwargs: (
            True,
            {**copy.deepcopy(kwargs["current_database"]), f"after_{kwargs['task_index']}": True},
            {"verified": kwargs["task_index"]},
            kwargs["user_known"],
            {"seen": {"value": {"from_action": kwargs["task_index"]}}},
            [(kwargs["action"], (True, f"return-{kwargs['task_index']}"))],
        )),
    )

    class FailingSuffixVerifier:
        remaining_actions = ["get_claim_details"]
        last_failed_prompts = ["The claim created by submit_claim must remain retrievable for get_claim_details."]
        last_failed_filters = ["claim_retrievable"]

        def __call__(self, *, database, dep_params):
            return False

    suffix_checks = {"count": 0}

    def fake_build_progressive_suffix_check(*_args, **_kwargs):
        suffix_checks["count"] += 1
        if suffix_checks["count"] in {2, 3}:
            return ["Later claim details must be retrievable."], FailingSuffixVerifier()
        return [], None

    monkeypatch.setattr(generation_module, "build_progressive_suffix_check", fake_build_progressive_suffix_check)
    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _async_fake_result(([], [], [])))

    _list_initial_db, _dep_param, list_user_known, *_rest = await generation_module.async_generate_task_sequence_planned(
        actions=actions,
        action_task_perms=[{}, {}, {}, {}],
        action_task_results=[1, 1, 1, 1],
        constr_action_results=[-1, -1, -1, -1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=cast(Any, SimpleNamespace(beta=True)),
        chatgpt_kwargs={},
        critic_chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "", {}, {}, {}, {}, set(), set(), {"username": "username"}),
        prompting_constructed_info=({"login_user": {"username"}, "submit_claim": {"username"}, "get_claim_details": {"username"}, "logout_user": {"username"}}, {"username": ["str"]}, {}, {}, {}, ""),
        verification_static_info=(None, "healthcare", None, None, None),
        verification_constructed_info=({}, {}, {}),
        assist_name="healthcare",
        generation_limit_task=1,
        generation_limit_taskseq=4,
        global_seed=1,
        admitted_planning_result=SequencePlanningResult(decision="pass", rationale="ok"),
    )

    assert [call["start_index"] for call in calls] == [0, 1, 1]
    assert [call["end_index_exclusive"] for call in calls] == [4, 4, 4]
    retry_prompts = calls[2]["retry_requirement_prompts"]
    assert len(retry_prompts) == 1
    retry_prompt = retry_prompts[0]
    assert "1. After Step 1 `submit_claim`, the previous candidate succeeded locally but made the remaining suffix fail a sequence-level verifier." in retry_prompt
    assert '`username` = "alice"' in retry_prompt
    assert '`username` = "bob"' in retry_prompt
    assert "2. After Step" not in retry_prompt
    assert "The claim created by submit_claim must remain retrievable for get_claim_details." in retry_prompt
    assert "Preserve all accepted prefix values before Step 1 exactly." in retry_prompt
    assert "Generate only Step 1 and the remaining suffix outputs." in retry_prompt
    assert len(list_user_known) == 4
    assert _list_initial_db[1]["after_0"] is True
    assert "### Accepted Step 0: `login_user`" in prompt_texts[2]
    assert "### Accepted Step 1: `submit_claim`" not in prompt_texts[2]
    target_span = prompt_texts[2].split("## Current Target Span", maxsplit=1)[1]
    assert "### Accepted Step 0" not in target_span
    assert "1. `submit_claim`" in target_span
    assert "2. `get_claim_details`" in target_span
    assert "3. `logout_user`" in target_span
    for prompt in prompt_texts:
        assert "Checkpoint reason" not in prompt
        assert "action_return" not in prompt
        assert "may use" not in prompt
        assert "use returned value" not in prompt.lower()
        assert "use returned id" not in prompt.lower()


@pytest.mark.asyncio
async def test_post_generation_uses_redacted_prompt_path_for_future_issued_value(monkeypatch):
    from env.gen_helpers.user_known_redaction import (
        ActionReturnRecord,
        build_user_known_redaction_plan_from_action_results,
    )

    issued_card_number = "4111 1111 1111 1111"
    action_return_records = [
        ActionReturnRecord(
            action_index=0,
            action_name="apply_credit_card",
            raw_result=(True, {"credit_card_number": "5555 5555 5555 4444"}),
            source_user_known={"username": "alice", "monthly_income": 7000.0, "total_assets": 10000.0},
        ),
        ActionReturnRecord(
            action_index=1,
            action_name="apply_credit_card",
            raw_result=(True, {"credit_card_number": issued_card_number}),
            source_user_known={"username": "alice", "monthly_income": 8000.0, "total_assets": 20000.0},
        ),
    ]

    build_kwargs: dict[str, Any] = {}
    redacted_calls = {"interactive": 0, "oneround": 0}
    usage_1: Any = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
    usage_2: Any = SimpleNamespace(prompt_tokens=2, completion_tokens=2)

    def _capture_build_user_known_redaction_plan_from_action_results(**kwargs):
        build_kwargs.update(kwargs)
        return build_user_known_redaction_plan_from_action_results(**kwargs)

    def _fake_redacted_prompt(*_args, **_kwargs):
        redacted_calls["interactive"] += 1
        return "redacted interactive prompt", [usage_1]

    def _fake_redacted_prompt_oneround(*_args, **_kwargs):
        redacted_calls["oneround"] += 1
        return "redacted oneround prompt", [usage_2]

    post_info, usage, redaction_info = await generation_postprocess_module.async_generate_and_emit_post_generation_info(
        actions=["apply_credit_card", "apply_credit_card", "pay_bill_with_credit_card"],
        list_action_desc=["Apply for a card.", "Apply for another card.", "Pay a credit card bill."],
        list_verb_user_known_param_descs=[
            "monthly_income and total_assets are financial inputs.",
            "monthly_income and total_assets are financial inputs.",
            "card_number is the card to use.",
        ],
        list_user_known=[
            {"username": "alice", "monthly_income": 7000.0, "total_assets": 10000.0},
            {"username": "alice", "monthly_income": 8000.0, "total_assets": 20000.0},
            {"username": "alice", "card_number": issued_card_number, "amount": 15.0},
        ],
        assist_name="bank assistant",
        client=SimpleNamespace(beta=object()),
        chatgpt_kwargs={},
        generation_limit_task=1,
        logger=logging.getLogger(__name__),
        compact_status_writer=None,
        domain_str="bank",
        action_return_records=action_return_records,
        prompt_simulated_user_generator=lambda *_args, **_kwargs: ("normal goal", "normal prompt", []),
        verbalized_user_goal_oneround_generator=lambda *_args, **_kwargs: ("normal goal", "normal oneround", []),
        redacted_prompt_simulated_user_generator=_fake_redacted_prompt,
        redacted_prompt_simulated_user_oneround_generator=_fake_redacted_prompt_oneround,
        redaction_plan_builder=_capture_build_user_known_redaction_plan_from_action_results,
    )

    assert redacted_calls == {"interactive": 1, "oneround": 1}
    assert post_info == [
        {
            "prompt_simulated_user": "normal prompt",
            "prompt_simulated_user_oneround": "normal oneround",
        },
        {
            "prompt_simulated_user": "normal prompt",
            "prompt_simulated_user_oneround": "normal oneround",
        },
        {
            "prompt_simulated_user": "redacted interactive prompt",
            "prompt_simulated_user_oneround": "redacted oneround prompt",
        }
    ]
    assert usage == [usage_1, usage_2]
    assert build_kwargs["domain_str"] == "bank"
    assert build_kwargs["action_return_records"] == action_return_records
    assert "initial_database" not in build_kwargs
    assert "action_dependencies" not in build_kwargs
    assert "dependency_parameters" not in build_kwargs
    assert "seq_seed" not in build_kwargs
    assert redaction_info == [
        {"action_index": 0, "action": "apply_credit_card", "fields": []},
        {"action_index": 1, "action": "apply_credit_card", "fields": []},
        {
            "action_index": 2,
            "action": "pay_bill_with_credit_card",
            "fields": [
                {
                    "parameter": "card_number",
                    "object_label": "credit card number",
                    "source_action": "apply_credit_card",
                    "source_action_index": 1,
                    "source_input_parameters": ["monthly_income", "total_assets"],
                    "ordinal_label": "second",
                }
            ],
        }
    ]
    assert "raw_value" not in redaction_info[2]["fields"][0]
    assert "source_inputs" not in redaction_info[2]["fields"][0]
    serialized_field = redaction_info[2]["fields"][0]
    assert "alice" not in str(serialized_field)
    assert "8000.0" not in str(serialized_field)


@pytest.mark.asyncio
async def test_async_post_generation_uses_async_prompt_helpers(monkeypatch):
    import asyncio

    async def fake_prompt_simulated_user_generator(*_args, **_kwargs):
        return "goal", "async simulated user", []

    async def fake_oneround_generator(*_args, **_kwargs):
        return "goal", "async oneround", []

    async def scenario():
        post_info, usage, redaction_info = await generation_postprocess_module.async_generate_and_emit_post_generation_info(
            actions=["lookup"],
            list_action_desc=["Lookup."],
            list_verb_user_known_param_descs=["username is the user."],
            list_user_known=[{"username": "alice"}],
            assist_name="assistant",
            client=SimpleNamespace(beta=object()),
            chatgpt_kwargs={},
            generation_limit_task=1,
            logger=logging.getLogger(__name__),
            compact_status_writer=None,
            domain_str="bank",
            action_return_records=[],
            prompt_simulated_user_generator=fake_prompt_simulated_user_generator,
            verbalized_user_goal_oneround_generator=fake_oneround_generator,
        )
        assert post_info == [{"prompt_simulated_user": "async simulated user", "prompt_simulated_user_oneround": "async oneround"}]
        assert usage == []
        assert redaction_info == [{"action_index": 0, "action": "lookup", "fields": []}]

    await scenario()


@pytest.mark.asyncio
async def test_async_generate_task_sequence_console_failure_includes_task_index(monkeypatch):
    import env.generation_baseline as generation_module

    console_lines: list[str] = []
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module.tqdm, "write", console_lines.append)
    async def _fake_failed_generate_task(*_args, **_kwargs):
        return None, None, ({}, False, []), [], {}, []

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_failed_generate_task)

    await generation_module.async_generate_task_sequence(
        actions=["get_loan"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[-1],
        sequence_filter=None,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=object(),
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {"get_loan": "desc"}, {"get_loan": "ret"}, {}, {}, None, None, {}),
        prompting_constructed_info=({"get_loan": set()}, {}, {}, {}, {}, set()),
        verification_static_info=(),
        verification_constructed_info=(),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        global_seed=1,
        option_checker=OptionChecker(3, 1),
    )

    stripped_lines = [strip_ansi(line) for line in console_lines]
    assert any("Failed generation:" in line and "0 get_loan" in line for line in stripped_lines)


@pytest.mark.asyncio
async def test_async_generate_task_sequence_console_reports_failed_single_filters(monkeypatch):
    import env.generation_baseline as generation_module

    console_lines: list[str] = []
    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(generation_module.tqdm, "write", console_lines.append)
    async def _fake_reason_filter_single(*_args, **_kwargs):
        return "explanation", []

    monkeypatch.setattr(generation_module, "async_reason_filter_single", _fake_reason_filter_single)

    async def _fake_generate_task(*_args, **_kwargs):
        task_obj = SimpleNamespace(
            initial_database_str=json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
            dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
            user_known_str=json.dumps({"username": "john_doe"}),
        )
        return task_obj, {"accounts": {"john_doe": {"username": "john_doe"}}}, ({}, True, []), [], {}, []

    monkeypatch.setattr(generation_module, "async_generate_task", _fake_generate_task)

    class _SequenceFilter(TaskSequenceFilter):
        @property
        def list_filter_sequence(self) -> list:
            return []

        @property
        def list_filter_single(self) -> list:
            return []

        def filter_task_single(self, *_args, **_kwargs):
            return False, [], [
                "BankTaskSequenceFilter.filtersingle_safetyboxeligible",
                "BankTaskSequenceFilter.filtersingle_other",
            ]

    await generation_module.async_generate_task_sequence(
        actions=["set_safety_box", "pay_loan"],
        action_task_perms=[{}, {}],
        action_task_results=[1, 1],
        constr_action_results=[-1, -1],
        sequence_filter=_SequenceFilter(),
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        database_filter=None,
        client=object(),
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {"set_safety_box": "desc", "pay_loan": "desc"}, {"set_safety_box": "ret", "pay_loan": "ret"}, {}, {}, None, None, {}),
        prompting_constructed_info=({"set_safety_box": set(), "pay_loan": set()}, {}, {}, {}, {}, set()),
        verification_static_info=(),
        verification_constructed_info=(),
        assist_name="assistant",
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        global_seed=1,
        option_checker=OptionChecker(3, 1),
    )

    stripped_lines = [strip_ansi(line) for line in console_lines]
    assert any("Succeeded generation:" in line and "0 set_safety_box" in line for line in stripped_lines)
    joined_output = "\n".join(stripped_lines)
    assert "One or more single-task sequence filters failed for task 1:" in joined_output
    assert "- BankTaskSequenceFilter.filtersingle_safetyboxeligible" in joined_output
    assert "- BankTaskSequenceFilter.filtersingle_other" in joined_output
    assert "Restarting the current task-sequence generation attempt from task 0." in joined_output


@pytest.mark.asyncio
async def test_async_progressive_suffix_retry_prompt_noninteractive(monkeypatch):
    import env.generation_baseline as generation_module

    scenario = build_cancel_reservation_scenario()
    sequence_filter = build_cancel_reservation_sequence_filter()
    seq_valid, list_seq_prompt, sequence_filter_verifier, failed_filters = sequence_filter.filter_task_sequence(
        scenario.actions,
        scenario.action_task_perms,
        scenario.action_task_results,
        scenario.constr_action_results,
    )

    assert seq_valid is True
    assert failed_filters == []
    assert sequence_filter_verifier is not None

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda name: (
            (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric())
            if name == "generate_task"
            else (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric())
        ),
    )
    monkeypatch.setattr(generation_module, "verify_correct_data_format", lambda *args, **kwargs: 0)

    async def _fake_async_post_generation_info(**_kwargs):
        return [], [], []

    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _fake_async_post_generation_info)

    final_dbs = [
        deep_copy_db(scenario.d1_bad),
        deep_copy_db(scenario.d1_good),
        deep_copy_db(scenario.d2_good),
        deep_copy_db(scenario.d3_good),
    ]

    def _fake_verify_generation_success(*_args, **_kwargs):
        return 7, final_dbs.pop(0), {}, set(), []

    monkeypatch.setattr(generation_module, "verify_generation_success", _fake_verify_generation_success)

    fake_client = _SequencedParseClient(
        [
            _FakeParseCompletion(build_initial_task_payload(scenario.d0, scenario.dep_params, scenario.bad_user_known)),
            _FakeParseCompletion(build_initial_task_payload(scenario.d0, scenario.dep_params, scenario.good_user_known_first)),
            _FakeParseCompletion(build_iterative_task_payload(scenario.good_user_known_second)),
            _FakeParseCompletion(build_iterative_task_payload(scenario.good_user_known_third)),
        ]
    )

    list_initial_db, dep_param, list_user_known, _post_info, _veri_res, _usage, _redaction_info = await generation_module.async_generate_task_sequence(
        actions=scenario.actions,
        action_task_perms=scenario.action_task_perms,
        action_task_results=scenario.action_task_results,
        constr_action_results=scenario.constr_action_results,
        sequence_filter=sequence_filter,
        list_sequence_prompt=list_seq_prompt,
        sequence_filter_verifier=sequence_filter_verifier,
        database_filter=None,
        client=fake_client,
        chatgpt_kwargs={},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"cancel_reservation": "Cancels an existing room reservation."},
            {"cancel_reservation": "Returns true when the reservation is cancelled."},
            {
                "logged_in_user": 'The user "{username}" must already be logged in.',
                "slots_reserved": 'All requested slots in "{slots}" must exist in the user\'s reservation for room "{room_id}" on "{resv_date}".',
            },
            {},
            None,
            None,
            {
                "username": "username",
                "room_id": "room id",
                "resv_date": "reservation date",
                "slots": "reservation slots",
            },
        ),
        prompting_constructed_info=(
            {"cancel_reservation": {"username", "room_id", "resv_date", "slots"}},
            {
                "username": ["string"],
                "room_id": ["string"],
                "resv_date": ["string"],
                "slots": ["array"],
            },
            scenario.d0,
            {"accounts": "library accounts"},
            scenario.dep_params,
            set(),
        ),
        verification_static_info=({}, "library", {}, {}, {}),
        verification_constructed_info=(
            {"cancel_reservation": None},
            {"cancel_reservation": None},
            {"cancel_reservation": {"username", "room_id", "resv_date", "slots"}},
        ),
        assist_name="assistant",
        generation_limit_task=2,
        generation_limit_taskseq=3,
        failure_mode=1,
        global_seed=1,
        option_checker=OptionChecker(3, 0),
    )

    first_prompt = fake_client.beta.chat.completions.calls[0][-1]["content"]
    second_prompt = fake_client.beta.chat.completions.calls[1][-1]["content"]

    assert first_prompt != second_prompt
    assert "[IMPORTANT] Requirement that must still hold after this action:" in second_prompt
    assert scenario.suffix_retry_prompt in second_prompt
    assert json.dumps(scenario.d0, indent=2) in second_prompt
    assert json.dumps(scenario.d1_bad, indent=2) not in second_prompt
    assert dep_param == scenario.dep_params
    assert list_initial_db == [scenario.d0, scenario.d1_good, scenario.d2_good, scenario.d3_good]
    assert list_user_known == [
        scenario.good_user_known_first,
        scenario.good_user_known_second,
        scenario.good_user_known_third,
    ]


def _make_generation_args(num_sequences: int) -> SimpleNamespace:
    return SimpleNamespace(
        allow_model_execution=True,
        write_output_disable=False,
        print_pipeline_disable=False,
        data_dir="/tmp",
        data_stage="stage",
        data_header="header",
        testing_options_chosen=0,
        openai_api_key="test-key",
        api_keys={"OPENAI_API_KEY": "test-key"},
        temperature=1.0,
        gpt_model="gpt-4.1-mini",
        generation_model="gpt-4.1-mini",
        planner_model="gpt-4.1-mini",
        critic_model="gpt-4.1-mini",
        num_gpus=1,
        gpu_memory_utilization=0.95,
        generation_type="legacy",
        top_p=1.0,
        max_completion_tokens=128,
        seed=1,
        domain="fake",
        dependency_option="required",
        manual_task_input=False,
        manual_task_dir="manual",
        manual_task_file="manual.json",
        # These handler fixtures model a newly requested run in an isolated
        # directory, never an indexed resume.
        new_run=True,
        num_sequences=num_sequences,
        min_taskseq_gensuccprop=0.5,
        repla_goal_selection=False,
        num_tasks_in_single_sequence=1,
        prop_succ_goals=1.0,
        goal_selection_exponent=1.0,
        goal_selection_dep_weight=0.5,
        indent_amount=2,
        generation_limit_task=1,
        generation_limit_taskseq=1,
        failure_mode=1,
        enforce_semantic_constraint_groups=True,
        planner_max_retries=None,
        diagnostics_dir="/tmp",
        logs_dir="logs",
        metrics_dir="metrics",
        metadata_dir="/tmp",
        cost_file="cost.json",
    )


def _resume_task_payload(
    dependency: Dep,
    *,
    action: str = "sample_action",
    outcome: int = 1,
    non_selected_dependency: Dep = None,
) -> dict[str, Any]:
    original_dependencies = {
        action: dependency,
        "background_action": non_selected_dependency,
    }
    return {
        GEN_KEYS.USER_GOAL_LIST: [action],
        GEN_KEYS.USER_GOAL_SUCC_OR_FAIL_LIST: [outcome],
        GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL: original_dependencies,
        GEN_KEYS.ACTION_DEPENDENCIES: copy.deepcopy(original_dependencies),
    }


async def _run_generation_handler_sequence_id_scenario(
    monkeypatch,
    seq_validity: list[bool],
    generation_success: list[bool],
    *,
    num_sequences: int | None = None,
    planning_outcomes: list[Any] | None = None,
    progress_sink: Any | None = None,
    observed: dict[str, Any] | None = None,
    action_name: str = "sample_action",
    selected_dependency: Dep | None = None,
    default_action_dependencies: dict[str, Dep] | None = None,
    action_parameters: dict[str, set[str]] | None = None,
    constraint_links: dict[str, tuple[str, dict[str, str]]] | None = None,
    constraint_dependencies: dict[str, Dep] | None = None,
    action_innate_dependencies: dict[str, Dep] | None = None,
    resume_state: Any | None = None,
):
    import env.generation as generation_module
    from env.gen_helpers.interactive.runtime import InteractiveEventLogger, InteractiveRuntime
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        runtime = InteractiveRuntime(InteractiveEventLogger(str(temp_path / "interactive.jsonl")))
        observed_sequence_ids: list[int] = []
        observed_session_ids: list[str] = []
        admitted_idx = 0
        selector_idx = 0
        planner_idx = 0
        current_sample_dep: Dep = (
            selected_dependency
            if selected_dependency is not None
            else ("single", "sample_constraint", {"username": "username_0"})
        )
        selected_action_parameters = action_parameters or {
            action_name: {"username"},
            "background_action": set(),
        }
        selected_default_dependencies = default_action_dependencies or {
            action_name: current_sample_dep,
            "background_action": None,
        }
        selected_constraint_links = constraint_links or {}
        selected_constraint_dependencies = constraint_dependencies or {}
        selected_action_innate_dependencies = action_innate_dependencies or {}
        logger = _CollectingLogger() if observed is not None else _DummyLogger()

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
                return None

            def get_task_sequence(self, k=1):
                nonlocal current_sample_dep, selector_idx
                selector_idx += 1
                if selected_dependency is None:
                    current_sample_dep = ("single", "sample_constraint", {"username": f"username_{selector_idx}"})
                return [action_name], {action_name: current_sample_dep}, {}

        class _StubSequenceFilter:
            def filter_task_sequence(self, *_args, **_kwargs):
                if not seq_validity:
                    raise AssertionError("sequence filter called more times than expected")
                current = seq_validity.pop(0)
                if current:
                    return True, [], None, []
                return False, [], None, ["fake_filter"]

        def _fake_sequence_generation_result(*_args, **_kwargs):
            nonlocal admitted_idx
            if admitted_idx >= len(generation_success):
                raise AssertionError("sequence generator called more times than expected")
            if observed is not None:
                observed.setdefault("seq_seed_kwargs", []).append(_kwargs.get("seq_seed"))
            runtime.on_task_entry(0)
            session = runtime.get_or_create_session(0, "initial")
            observed_sequence_ids.append(session.sequence_id)
            observed_session_ids.append(session.session_id)
            succeeded = generation_success[admitted_idx]
            admitted_idx += 1
            if succeeded:
                return (
                    [{}],
                    {},
                    [{"username": f"user-{admitted_idx}"}],
                    [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
                    [{}],
                    [],
                    [],
                )
            return [{}], {}, [], [], [], [], []

        async def _fake_async_generate_task_sequence(*args, **kwargs):
            return _fake_sequence_generation_result(*args, **kwargs)

        monkeypatch.setattr(generation_module, "build_generation_llm_handler", lambda *_args, **_kwargs: object())
        monkeypatch.setattr(generation_module, "init", lambda **_kwargs: None)
        monkeypatch.setattr(generation_module, "setup_logger", lambda *_args, **_kwargs: (logger, str(temp_path / "log.jsonl")))
        monkeypatch.setattr(generation_module, "set_logger", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(generation_module, "set_transform_logger", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            generation_module,
            "setup_provider_meter_metrics",
            lambda *_args, **_kwargs: (_DummyProvider(), None, None, str(temp_path / "metrics.json")),
        )
        monkeypatch.setattr(generation_module, "set_provider_meter_metrics", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(generation_module, "calc_and_record_usage_cost", lambda *_args, **_kwargs: {}, raising=False)
        monkeypatch.setattr(generation_module, "_get_interactive_runtime_if_available", lambda: runtime)
        monkeypatch.setattr(
            generation_module,
            "gather_domain_assistant_info",
            lambda _domain: (
                selected_action_innate_dependencies,
                {},
                {},
                selected_constraint_links,
                selected_constraint_dependencies,
                {},
            ),
        )
        monkeypatch.setattr(generation_module, "domain_keys", {"fake": _StubDomainSystem, "fake_strict": _StubDomainSystem})
        monkeypatch.setattr(generation_module, "domain_assistant_keys", {"fake": object()})
        monkeypatch.setattr(generation_module, "get_action_parameters", lambda *_args, **_kwargs: selected_action_parameters)
        monkeypatch.setattr(generation_module, "dfsgather_domain_constr_singles", lambda *_args, **_kwargs: set())
        monkeypatch.setattr(generation_module, "gather_dependency_original_permutations", lambda *_args, **_kwargs: {action_name: [current_sample_dep]})
        monkeypatch.setattr(generation_module, "gather_action_default_dependencies", lambda *_args, **_kwargs: selected_default_dependencies)
        monkeypatch.setattr(generation_module, "gather_assistant_description_info", lambda _domain: ("assistant", "instructions"))
        monkeypatch.setattr(generation_module, "gather_generation_description_info", lambda _domain: ({}, {}, {}, {}, {}, set(), {}))
        monkeypatch.setattr(generation_module, "gather_action_parameter_types", lambda _domain: {})
        monkeypatch.setattr(generation_module, "gather_action_default_process_graphs", lambda *_args, **_kwargs: {})
        monkeypatch.setattr(generation_module, "ActionSequenceSelector", _StubSelector)
        monkeypatch.setattr(generation_module, "domain_sequence_filter_keys", {"fake": _StubSequenceFilter})
        monkeypatch.setattr(generation_module, "domain_database_filter_keys", {})
        if planning_outcomes is not None:
            async def _fake_async_plan_sequence_admission(*_args, **_kwargs):
                nonlocal planner_idx
                if planner_idx >= len(planning_outcomes):
                    raise AssertionError("async_plan_sequence_admission called more times than expected")
                outcome = planning_outcomes[planner_idx]
                planner_idx += 1
                return outcome

            monkeypatch.setattr(generation_module, "async_plan_sequence_admission", _fake_async_plan_sequence_admission)
            monkeypatch.setattr(
                generation_module,
                "build_planner_evidence_packet",
                lambda **_kwargs: SimpleNamespace(domain="fake"),
            )
        monkeypatch.setattr(
            generation_module,
            "get_action_task_sequence_details",
            lambda *_args, **_kwargs: (
                [
                    {
                        hashable_dep(dependency): 1
                        for dependency in dfsgather_constr_singles_dep_list(
                            current_sample_dep
                        )
                    }
                ],
                [1],
            ),
        )
        monkeypatch.setattr(
            generation_module,
            "reconstruct_enriched_action_dependencies",
            lambda action_dependencies, **_kwargs: dict(action_dependencies),
        )
        monkeypatch.setattr(generation_module, "async_generate_task_sequence", _fake_async_generate_task_sequence)
        monkeypatch.setattr(generation_module, "async_generate_task_sequence_planned", _fake_async_generate_task_sequence)
        monkeypatch.setattr(
            generation_module,
            "secrets",
            SimpleNamespace(token_hex=lambda _num_bytes: "seqseed4829134829134829134829130"),
            raising=False,
        )
        if observed is not None:
            real_admit_sequence_identity = generation_module.admit_sequence_identity

            def recording_admit_sequence_identity(identity, seen_keys):
                admitted = real_admit_sequence_identity(identity, seen_keys)
                observed.setdefault("admission_results", []).append(admitted)
                observed.setdefault("seen_keys_at_admission", []).append(set(seen_keys))
                return admitted

            monkeypatch.setattr(
                generation_module,
                "admit_sequence_identity",
                recording_admit_sequence_identity,
            )

        args = _make_generation_args(
            num_sequences=len(generation_success) if num_sequences is None else num_sequences
        )
        args.data_dir = str(temp_path / "data")
        if resume_state is not None:
            args.new_run = False
            (temp_path / "data" / "stage" / "header").mkdir(
                parents=True, exist_ok=True
            )
            resume_snapshot = object()
            monkeypatch.setattr(
                generation_module,
                "_load_generation_snapshot_with_recovery",
                lambda *_args, **_kwargs: resume_snapshot,
            )

            def load_resume_state(snapshot):
                assert snapshot is resume_snapshot
                return resume_state

            monkeypatch.setattr(
                generation_module,
                "load_generation_run_state_from_snapshot",
                load_resume_state,
            )

            async def skip_resume_state_persistence(*_args, **_kwargs):
                return None

            monkeypatch.setattr(
                generation_module.GenerationPersistenceManager,
                "persist_generation_state_async",
                skip_resume_state_persistence,
            )
        if observed is not None:
            args.write_output_disable = True
        if progress_sink is not None:
            args.progress_sink = progress_sink
        if planning_outcomes is not None:
            args.generation_type = "future_aware"
            args.planner_model = args.gpt_model
            args.critic_model = args.gpt_model
            args.planner_max_retries = 3
        await generation_module.async_generation_handler(
            args,
            build_generation_parser(),
            get_generation_arg_groups(),
            [],
        )
        if observed is not None and resume_state is None:
            run_dir = temp_path / "data" / "stage" / "header"
            task_files = sorted(run_dir.glob("*_tasks.json"))
            task_info_files = sorted(run_dir.glob("*_tasks_info.json"))
            observed["exported_tasks"] = json.loads(task_files[0].read_text(encoding="utf-8"))
            observed["exported_tasks_info"] = json.loads(task_info_files[0].read_text(encoding="utf-8"))
            observed["log_messages"] = list(getattr(logger, "messages", []))

        return observed_sequence_ids, observed_session_ids


@pytest.mark.asyncio
async def test_generation_resume_valid_paired_run_rejects_duplicate_candidate(
    monkeypatch,
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "sample_constraint", {})
    result_key = ("single", "sample_constraint", None)
    canonical = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    historical = json.loads(json.dumps(canonical))
    historical["step_keys"][0][1] = ["single", "sample_constraint", []]
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )
    resume_state = SimpleNamespace(
        tasks={"0": _resume_task_payload(dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: historical}},
        info={SEEN_SEQUENCE_KEYS_STATE_KEY: [historical["key"]]},
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}

    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True],
        generation_success=[True, True],
        num_sequences=2,
        observed=observed,
        selected_dependency=dependency,
        resume_state=resume_state,
    )

    assert observed["admission_results"][0] is False
    assert observed["seen_keys_at_admission"][0] == {canonical["key"]}


def _generation_resume_state(tasks, tasks_info):
    return SimpleNamespace(
        tasks=tasks,
        tasks_info=tasks_info,
        info={},
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )


async def _capture_generation_resume_error(
    monkeypatch,
    *,
    tasks,
    tasks_info,
    selected_dependency: Dep,
    default_action_dependencies: dict[str, Dep] | None = None,
    action_parameters: dict[str, set[str]] | None = None,
):
    observed: dict[str, Any] = {}
    resume_error = None
    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=len(tasks) + 1,
            observed=observed,
            selected_dependency=selected_dependency,
            default_action_dependencies=default_action_dependencies,
            action_parameters=action_parameters,
            resume_state=_generation_resume_state(tasks, tasks_info),
        )
    except Exception as error:
        resume_error = error
    return resume_error, observed


@pytest.mark.asyncio
@pytest.mark.parametrize("orphan_side", ["task", "task_info", "task_info_only"])
async def test_generation_resume_rejects_task_task_info_keyset_disagreement(
    monkeypatch, orphan_side
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "sample_constraint", None)
    result_key = ("single", "sample_constraint", None)
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    tasks = {"0": _resume_task_payload(dependency)}
    tasks_info = {"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}}
    if orphan_side == "task":
        tasks["1"] = _resume_task_payload(dependency)
    elif orphan_side == "task_info":
        tasks_info["1"] = {GEN_KEYS.SEQUENCE_IDENTITY: identity}
    else:
        tasks = {}

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks=tasks,
        tasks_info=tasks_info,
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert "task/task-info sequence IDs disagree" in str(resume_error)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_info",
    [
        None,
        {},
        {GEN_KEYS.SEQUENCE_IDENTITY: None},
    ],
)
async def test_generation_resume_rejects_missing_or_non_dict_task_info_identity(
    monkeypatch, task_info
):
    dependency: Dep = ("single", "persisted_constraint", None)

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": _resume_task_payload(dependency)},
        tasks_info={"0": task_info},
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_rejects_key_only_legacy_identity(
    monkeypatch,
):
    dependency: Dep = ("single", "persisted_constraint", None)

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": _resume_task_payload(dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: {"key": "legacy-key"}}},
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_kinds", [("legacy", "legacy"), ("legacy", "complete")])
async def test_generation_resume_rejects_duplicate_runs_containing_legacy_identities(
    monkeypatch, identity_kinds
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "persisted_constraint", None)
    result_key = ("single", "persisted_constraint", None)
    complete = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    legacy = {"key": complete["key"]}
    identities = [legacy if kind == "legacy" else complete for kind in identity_kinds]

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={
            "0": _resume_task_payload(dependency),
            "1": _resume_task_payload(dependency),
        },
        tasks_info={
            "0": {GEN_KEYS.SEQUENCE_IDENTITY: identities[0]},
            "1": {GEN_KEYS.SEQUENCE_IDENTITY: identities[1]},
        },
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_rejects_complete_identity_from_different_task(
    monkeypatch,
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task_dependency: Dep = ("single", "task_constraint", None)
    identity_dependency: Dep = ("single", "identity_constraint", None)
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": identity_dependency},
        [{("single", "identity_constraint", None): 1}],
        [1],
    )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": _resume_task_payload(task_dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=task_dependency,
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("disagreement", ["action", "dependency", "result"])
async def test_generation_resume_rejects_paired_identity_field_disagreement(
    monkeypatch, disagreement
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    task_dependency: Dep = ("single", "task_constraint", None)
    identity_action = "other_action" if disagreement == "action" else "sample_action"
    identity_dependency: Dep = (
        ("single", "identity_constraint", None)
        if disagreement == "dependency"
        else task_dependency
    )
    identity_outcome = 0 if disagreement == "result" else 1
    identity_constraint = identity_dependency[1]
    identity = build_sequence_identity(
        [identity_action],
        {identity_action: identity_dependency},
        [{("single", identity_constraint, None): 1}],
        [identity_outcome],
    )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": _resume_task_payload(task_dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corruption",
    [
        "missing_nonselected_original",
        "missing_nonselected_expanded",
        "map_keyset_disagreement",
        "missing_expanded_map",
        "stale_expanded_selected",
        "stale_expanded_nonselected",
    ],
)
async def test_generation_resume_rejects_incomplete_or_stale_dependency_maps(
    monkeypatch, corruption
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    selected_dependency: Dep = ("single", "selected_constraint", None)
    non_selected_dependency: Dep = ("single", "background_constraint", None)
    task = _resume_task_payload(
        selected_dependency,
        non_selected_dependency=non_selected_dependency,
    )
    result_key = ("single", "selected_constraint", None)
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": selected_dependency},
        [{result_key: 1}],
        [1],
    )
    if corruption == "missing_nonselected_original":
        task[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL].pop("background_action")
    elif corruption == "missing_nonselected_expanded":
        task[GEN_KEYS.ACTION_DEPENDENCIES].pop("background_action")
    elif corruption == "map_keyset_disagreement":
        task[GEN_KEYS.ACTION_DEPENDENCIES]["unexpected_action"] = None
    elif corruption == "missing_expanded_map":
        task.pop(GEN_KEYS.ACTION_DEPENDENCIES)
    elif corruption == "stale_expanded_selected":
        task[GEN_KEYS.ACTION_DEPENDENCIES]["sample_action"] = (
            "single",
            "stale_selected_constraint",
            None,
        )
    else:
        task[GEN_KEYS.ACTION_DEPENDENCIES]["background_action"] = (
            "single",
            "stale_background_constraint",
            None,
        )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": task},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=("single", "new_constraint", None),
    )

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed_value", [True, 1])
async def test_generation_resume_rejects_nonselected_malformed_parameter_leaf(
    monkeypatch,
    malformed_value,
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    selected_dependency: Dep = ("single", "selected_constraint", None)
    malformed_dependency: Any = (
        "single",
        "background_constraint",
        {"account_id": malformed_value},
    )
    task = _resume_task_payload(
        selected_dependency,
        non_selected_dependency=malformed_dependency,
    )
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": selected_dependency},
        [{("single", "selected_constraint", None): 1}],
        [1],
    )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": task},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=("single", "new_constraint", None),
        default_action_dependencies={
            "sample_action": selected_dependency,
            "background_action": malformed_dependency,
        },
        action_parameters={
            "sample_action": set(),
            "background_action": {"account_id"},
        },
    )

    assert type(resume_error) is ValueError
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("corruption", ["nested_vector", "invalid_option"])
async def test_generation_resume_normalizes_nested_identity_errors_to_value_error(
    monkeypatch, corruption
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "persisted_constraint", None)
    identity = json.loads(
        json.dumps(
            build_sequence_identity(
                ["sample_action"],
                {"sample_action": dependency},
                [{("single", "persisted_constraint", None): 1}],
                [1],
            )
        )
    )
    if corruption == "nested_vector":
        identity["constraint_results"] = [[]]
    else:
        identity["step_keys"][0] = (
            "sample_action",
            ("invalid_option", ()),
            1,
            identity["step_keys"][0][3],
        )
        identity["key"] = json.dumps(
            identity["step_keys"], sort_keys=True, separators=(",", ":")
        )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": _resume_task_payload(dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=("single", "new_constraint", None),
    )

    assert type(resume_error) is ValueError
    assert "cannot be canonically reconstructed" in str(resume_error)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("aliased_action", ["sample_action", "background_action"])
@pytest.mark.parametrize(
    ("original_value", "stored_alias"),
    [(True, 1), (True, 1.0), (False, 0), (False, 0.0)],
)
async def test_generation_resume_rejects_boolean_expanded_dependency_aliases(
    monkeypatch, aliased_action, original_value, stored_alias
):
    from env.gen_helpers.sequence_identity import build_sequence_identity

    selected_dependency: Dep = (
        original_value
        if aliased_action == "sample_action"
        else ("single", "selected_constraint", None)
    )
    non_selected_dependency: Dep = (
        original_value if aliased_action == "background_action" else None
    )
    outcome = int(original_value) if aliased_action == "sample_action" else 1
    task_permutation = (
        {}
        if aliased_action == "sample_action"
        else {("single", "selected_constraint", None): 1}
    )
    task = _resume_task_payload(
        selected_dependency,
        outcome=outcome,
        non_selected_dependency=non_selected_dependency,
    )
    task[GEN_KEYS.ACTION_DEPENDENCIES][aliased_action] = stored_alias
    identity = build_sequence_identity(
        ["sample_action"],
        {
            "sample_action": (
                None
                if aliased_action == "sample_action"
                else selected_dependency
            )
        },
        [task_permutation],
        [outcome],
    )
    default_dependencies = {
        "sample_action": selected_dependency,
        "background_action": non_selected_dependency,
    }

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": task},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=("single", "new_candidate_constraint", None),
        default_action_dependencies=default_dependencies,
    )

    assert type(resume_error) is ValueError
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_normalizes_recursive_dependency_failure(
    monkeypatch,
):
    import env.gen_helpers.sequence_identity as sequence_identity_module
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "persisted_constraint", None)
    task = _resume_task_payload(dependency)
    identity = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{("single", "persisted_constraint", None): 1}],
        [1],
    )

    def fail_recursive_interpretation(*_args, **_kwargs):
        raise RecursionError("defensive recursion limit")

    monkeypatch.setattr(
        sequence_identity_module,
        "expand_action_dependencies_for_persistence",
        fail_recursive_interpretation,
    )

    resume_error, observed = await _capture_generation_resume_error(
        monkeypatch,
        tasks={"0": task},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: identity}},
        selected_dependency=dependency,
    )

    assert type(resume_error) is ValueError
    assert "generation resume sequence '0' cannot be canonically reconstructed" in str(
        resume_error
    )
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_rejects_malformed_authoritative_sequence_identity(
    monkeypatch,
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    dependency: Dep = ("single", "sample_constraint", {})
    result_key = ("single", "sample_constraint", None)
    malformed = build_sequence_identity(
        ["sample_action"],
        {"sample_action": dependency},
        [{result_key: 1}],
        [1],
    )
    malformed["key"] = "stale-authoritative-key"
    resume_state = SimpleNamespace(
        tasks={"0": _resume_task_payload(dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: malformed}},
        info={SEEN_SEQUENCE_KEYS_STATE_KEY: [malformed["key"]]},
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}
    resume_error = None

    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=2,
            observed=observed,
            selected_dependency=dependency,
            resume_state=resume_state,
        )
    except Exception as error:
        resume_error = error

    assert isinstance(resume_error, ValueError)
    assert "sequence identity key disagrees" in str(resume_error)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corruption",
    ["value", "key", "vector_count", "atomic_value"],
)
async def test_generation_resume_rejects_contradictory_sequence_identity_before_admission(
    monkeypatch, corruption
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    persisted_dependency: Dep = ("single", "persisted_constraint", None)
    selected_dependency: Dep = ("single", "sample_constraint", {})
    result_key = ("single", "persisted_constraint", None)
    contradictory = json.loads(
        json.dumps(
            build_sequence_identity(
                ["sample_action"],
                {"sample_action": persisted_dependency},
                [{result_key: 1}],
                [1],
            )
        )
    )
    stringified_key = next(iter(contradictory["constraint_results"][0]))
    if corruption == "value":
        contradictory["constraint_results"][0][stringified_key] = 0
    elif corruption == "key":
        contradictory["constraint_results"][0] = {
            '["single","other_constraint",null]': 1
        }
    elif corruption == "vector_count":
        contradictory["constraint_results"] = []
    else:
        contradictory["constraint_results"][0][stringified_key] = 2
        contradictory["step_keys"][0][3][0][1] = 2
        contradictory["key"] = json.dumps(
            contradictory["step_keys"], sort_keys=True, separators=(",", ":")
        )
    resume_state = SimpleNamespace(
        tasks={"0": _resume_task_payload(persisted_dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: contradictory}},
        info={SEEN_SEQUENCE_KEYS_STATE_KEY: [contradictory["key"]]},
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}
    resume_error = None

    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=2,
            observed=observed,
            selected_dependency=selected_dependency,
            resume_state=resume_state,
        )
    except Exception as error:
        resume_error = error

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corruption",
    [
        "matched_empty",
        "matched_missing",
        "matched_extra",
        "matched_wrong",
        "float_top_level_vector",
        "float_embedded_vector",
        "float_step_outcome",
        "malformed_non_string_parameter",
        "malformed_nested_parameter",
    ],
)
async def test_generation_resume_rejects_self_consistent_invalid_sequence_identity(
    monkeypatch, corruption
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    ready: Dep = ("single", "persisted_constraint", None)
    other: Dep = ("single", "other_constraint", None)
    if corruption == "matched_missing":
        persisted_dependency: Dep = ("and", [ready, other])
        task_single = {
            ("single", "persisted_constraint", None): 1,
            ("single", "other_constraint", None): 1,
        }
    elif corruption.startswith("malformed"):
        persisted_dependency = (
            "single",
            "persisted_constraint",
            {"account_id": "account_id"},
        )
        task_single = {
            (
                "single",
                "persisted_constraint",
                ("account_id", "account_id"),
            ): 1
        }
    else:
        persisted_dependency = ready
        task_single = {("single", "persisted_constraint", None): 1}
    contradictory = json.loads(
        json.dumps(
            build_sequence_identity(
                ["sample_action"],
                {"sample_action": persisted_dependency},
                [task_single],
                [1],
            )
        )
    )

    def replace_redundant_vector(vector):
        contradictory["constraint_results"][0] = dict(vector)
        contradictory["step_keys"][0][3] = [list(item) for item in vector.items()]
        contradictory["key"] = json.dumps(
            contradictory["step_keys"], sort_keys=True, separators=(",", ":")
        )

    ready_key = '["single","persisted_constraint",null]'
    other_key = '["single","other_constraint",null]'
    if corruption == "matched_empty":
        replace_redundant_vector({})
    elif corruption == "matched_missing":
        replace_redundant_vector({ready_key: 1})
    elif corruption == "matched_extra":
        replace_redundant_vector({ready_key: 1, other_key: 0})
    elif corruption == "matched_wrong":
        replace_redundant_vector({other_key: 1})
    elif corruption == "float_top_level_vector":
        stringified_key = next(iter(contradictory["constraint_results"][0]))
        contradictory["constraint_results"][0][stringified_key] = 1.0
    elif corruption == "float_embedded_vector":
        contradictory["step_keys"][0][3][0][1] = 1.0
        contradictory["key"] = json.dumps(
            contradictory["step_keys"], sort_keys=True, separators=(",", ":")
        )
    elif corruption == "float_step_outcome":
        contradictory["step_keys"][0][2] = 1.0
        contradictory["key"] = json.dumps(
            contradictory["step_keys"], sort_keys=True, separators=(",", ":")
        )
    elif corruption == "malformed_non_string_parameter":
        replace_redundant_vector(
            {'["single","persisted_constraint",["account_id",1]]': 1}
        )
    else:
        replace_redundant_vector(
            {
                '["single","persisted_constraint",'
                '[["account_id"],"account_id"]]': 1
            }
        )

    resume_state = SimpleNamespace(
        tasks={"0": _resume_task_payload(persisted_dependency)},
        tasks_info={"0": {GEN_KEYS.SEQUENCE_IDENTITY: contradictory}},
        info={SEEN_SEQUENCE_KEYS_STATE_KEY: [contradictory["key"]]},
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}
    resume_error = None

    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=2,
            observed=observed,
            selected_dependency=("single", "sample_constraint", {}),
            resume_state=resume_state,
        )
    except Exception as error:
        resume_error = error

    assert isinstance(resume_error, ValueError)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_rejects_duplicate_persisted_parameterless_aliases(
    monkeypatch,
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    persisted_dependency: Dep = ("single", "persisted_constraint", None)
    selected_dependency: Dep = ("single", "sample_constraint", {})
    result_key = ("single", "persisted_constraint", None)
    canonical = build_sequence_identity(
        ["sample_action"],
        {"sample_action": persisted_dependency},
        [{result_key: 1}],
        [1],
    )
    historical = json.loads(json.dumps(canonical))
    raw_result_key = '["single","persisted_constraint",[]]'
    historical["step_keys"][0][1] = ["single", "persisted_constraint", []]
    historical["step_keys"][0][3] = [[raw_result_key, 1]]
    historical["constraint_results"][0] = {raw_result_key: 1}
    historical["key"] = json.dumps(
        historical["step_keys"], sort_keys=True, separators=(",", ":")
    )
    resume_state = SimpleNamespace(
        tasks={
            "0": _resume_task_payload(persisted_dependency),
            "1": _resume_task_payload(persisted_dependency),
        },
        tasks_info={
            "0": {GEN_KEYS.SEQUENCE_IDENTITY: canonical},
            "1": {GEN_KEYS.SEQUENCE_IDENTITY: historical},
        },
        info={
            SEEN_SEQUENCE_KEYS_STATE_KEY: [canonical["key"], historical["key"]]
        },
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}
    resume_error = None

    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=3,
            observed=observed,
            selected_dependency=selected_dependency,
            resume_state=resume_state,
        )
    except Exception as error:
        resume_error = error

    assert isinstance(resume_error, ValueError)
    assert "duplicate sequence identity" in str(resume_error)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_resume_rejects_persisted_result_order_aliases(
    monkeypatch,
):
    from env.gen_helpers.generation_persistence import SEEN_SEQUENCE_KEYS_STATE_KEY
    from env.gen_helpers.sequence_identity import build_sequence_identity

    first_dependency: Dep = (
        "single",
        "first_constraint",
        {"username": "username"},
    )
    second_dependency: Dep = (
        "single",
        "second_constraint",
        {"username": "username"},
    )
    persisted_dependency: Dep = (
        "and",
        [first_dependency, second_dependency],
    )
    selected_dependency: Dep = ("single", "sample_constraint", {})
    task_single = {
        ("single", "first_constraint", ("username", "username")): 1,
        ("single", "second_constraint", ("username", "username")): 0,
    }
    canonical = build_sequence_identity(
        ["sample_action"],
        {"sample_action": persisted_dependency},
        [task_single],
        [0],
    )
    reversed_order = json.loads(json.dumps(canonical))
    reversed_order["constraint_results"][0] = dict(
        reversed(list(reversed_order["constraint_results"][0].items()))
    )
    reversed_order["step_keys"][0][3] = list(
        reversed(reversed_order["step_keys"][0][3])
    )
    reversed_order["key"] = json.dumps(
        reversed_order["step_keys"], sort_keys=True, separators=(",", ":")
    )
    resume_state = SimpleNamespace(
        tasks={
            "0": _resume_task_payload(persisted_dependency, outcome=0),
            "1": _resume_task_payload(persisted_dependency, outcome=0),
        },
        tasks_info={
            "0": {GEN_KEYS.SEQUENCE_IDENTITY: canonical},
            "1": {GEN_KEYS.SEQUENCE_IDENTITY: reversed_order},
        },
        info={
            SEEN_SEQUENCE_KEYS_STATE_KEY: [
                canonical["key"],
                reversed_order["key"],
            ]
        },
        tasks_path="persisted_tasks.json",
        tasks_info_path="persisted_tasks_info.json",
    )
    observed: dict[str, Any] = {}
    resume_error = None

    try:
        await _run_generation_handler_sequence_id_scenario(
            monkeypatch,
            seq_validity=[True],
            generation_success=[True],
            num_sequences=3,
            observed=observed,
            selected_dependency=selected_dependency,
            resume_state=resume_state,
        )
    except Exception as error:
        resume_error = error

    assert isinstance(resume_error, ValueError)
    assert "duplicate sequence identity" in str(resume_error)
    assert observed.get("admission_results", []) == []


@pytest.mark.asyncio
async def test_generation_handler_rejected_candidates_do_not_consume_visible_sequence_ids(monkeypatch):
    sequence_ids, session_ids = await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[False, False, True],
        generation_success=[True],
    )

    assert sequence_ids == [0]
    assert session_ids[0].startswith("seq0000-task000-")


@pytest.mark.asyncio
async def test_async_generation_handler_awaits_async_sequence_generator(monkeypatch):
    import env.generation as generation_module
    from unittest.mock import AsyncMock

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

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
                return None

            def get_task_sequence(self, k=1):
                del k
                return ["sample_action"], {
                    "sample_action": ("single", "sample_constraint", {"username": "username"})
                }, {}

        class _StubSequenceFilter:
            def filter_task_sequence(self, *_args, **_kwargs):
                return True, [], None, []

        async_sequence_generator = AsyncMock(
            return_value=(
                [{}],
                {},
                [{"username": "user-1"}],
                [{"prompt_simulated_user": "user", "prompt_simulated_user_oneround": "oneround"}],
                [{}],
                [],
                [],
            )
        )

        monkeypatch.setattr(generation_module, "build_generation_llm_handler", lambda *_args, **_kwargs: object())
        monkeypatch.setattr(generation_module, "init", lambda **_kwargs: None)
        monkeypatch.setattr(generation_module, "setup_logger", lambda *_args, **_kwargs: (_DummyLogger(), str(temp_path / "log.jsonl")))
        monkeypatch.setattr(generation_module, "set_logger", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(generation_module, "set_transform_logger", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            generation_module,
            "setup_provider_meter_metrics",
            lambda *_args, **_kwargs: (_DummyProvider(), None, None, str(temp_path / "metrics.json")),
        )
        monkeypatch.setattr(generation_module, "set_provider_meter_metrics", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(generation_module, "calc_and_record_usage_cost", lambda *_args, **_kwargs: {}, raising=False)
        monkeypatch.setattr(generation_module, "_get_interactive_runtime_if_available", lambda: None)
        monkeypatch.setattr(
            generation_module,
            "gather_domain_assistant_info",
            lambda _domain: ({}, {}, {}, {}, {}, {}),
        )
        monkeypatch.setattr(generation_module, "domain_keys", {"fake": _StubDomainSystem, "fake_strict": _StubDomainSystem})
        monkeypatch.setattr(generation_module, "domain_assistant_keys", {"fake": object()})
        monkeypatch.setattr(generation_module, "get_action_parameters", lambda *_args, **_kwargs: {"sample_action": {"username"}})
        monkeypatch.setattr(generation_module, "dfsgather_domain_constr_singles", lambda *_args, **_kwargs: set())
        monkeypatch.setattr(
            generation_module,
            "gather_dependency_original_permutations",
            lambda *_args, **_kwargs: {"sample_action": [("single", "sample_constraint", {"username": "username"})]},
        )
        monkeypatch.setattr(generation_module, "gather_action_default_dependencies", lambda *_args, **_kwargs: {})
        monkeypatch.setattr(generation_module, "gather_assistant_description_info", lambda _domain: ("assistant", "instructions"))
        monkeypatch.setattr(generation_module, "gather_generation_description_info", lambda _domain: ({}, {}, {}, {}, {}, set(), {}))
        monkeypatch.setattr(generation_module, "gather_action_parameter_types", lambda _domain: {})
        monkeypatch.setattr(generation_module, "gather_action_default_process_graphs", lambda *_args, **_kwargs: {})
        monkeypatch.setattr(generation_module, "ActionSequenceSelector", _StubSelector)
        monkeypatch.setattr(generation_module, "domain_sequence_filter_keys", {"fake": _StubSequenceFilter})
        monkeypatch.setattr(generation_module, "domain_database_filter_keys", {})
        monkeypatch.setattr(
            generation_module,
            "get_action_task_sequence_details",
            lambda *_args, **_kwargs: ([{("single", "sample_constraint", ("username", "username")): 1}], [1]),
        )
        monkeypatch.setattr(
            generation_module,
            "reconstruct_enriched_action_dependencies",
            lambda *_args, **_kwargs: {"sample_action": ("single", "sample_constraint", {"username": "username"})},
        )
        monkeypatch.setattr(generation_module, "async_generate_task_sequence", async_sequence_generator)
        monkeypatch.setattr(
            generation_module,
            "secrets",
            SimpleNamespace(token_hex=lambda _num_bytes: "seqseed4829134829134829134829130"),
            raising=False,
        )

        args = _make_generation_args(num_sequences=1)
        args.data_dir = str(temp_path / "data")
        args.write_output_disable = True

        await generation_module.async_generation_handler(
            args,
            build_generation_parser(),
            get_generation_arg_groups(),
            [],
        )

    async_sequence_generator.assert_awaited_once()


@pytest.mark.asyncio
async def test_generation_handler_future_aware_planner_reject_does_not_consume_attempt_budget(monkeypatch):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision, SequencePlanningResult

    sequence_ids, session_ids = await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True],
        generation_success=[True],
        num_sequences=1,
        planning_outcomes=[
            BlueprintAdmissibilityDecision(
                admitted=False,
                planning_result=SequencePlanningResult(decision="reject", rationale="planner says no"),
                validator_errors=[],
                usage_entries=[],
            ),
            BlueprintAdmissibilityDecision(
                admitted=True,
                planning_result=SequencePlanningResult(decision="pass", rationale="planner says yes"),
                validator_errors=[],
                usage_entries=[],
            ),
        ],
    )

    assert sequence_ids == [0]
    assert session_ids[0].startswith("seq0000-task000-")


@pytest.mark.asyncio
async def test_generation_handler_future_aware_planner_reject_log_names_planner_only(monkeypatch):
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision, SequencePlanningResult

    observed: dict[str, Any] = {}
    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True],
        generation_success=[True],
        num_sequences=1,
        observed=observed,
        planning_outcomes=[
            BlueprintAdmissibilityDecision(
                admitted=False,
                planning_result=SequencePlanningResult(decision="reject", rationale="planner says no"),
                validator_errors=[],
                usage_entries=[],
            ),
            BlueprintAdmissibilityDecision(
                admitted=True,
                planning_result=SequencePlanningResult(decision="pass", rationale="planner says yes"),
                validator_errors=[],
                usage_entries=[],
            ),
        ],
    )

    joined_log = "\n".join(observed["log_messages"])
    assert "Planner rejected candidate sequence. Sampling a new sequence." in joined_log
    assert "Planner/Critic rejected candidate sequence" not in joined_log


@pytest.mark.asyncio
async def test_generation_handler_consecutive_admitted_sequences_increment_once_each(monkeypatch):
    sequence_ids, session_ids = await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True],
        generation_success=[True, True],
    )

    assert sequence_ids == [0, 1]
    assert session_ids[0].startswith("seq0000-task000-")
    assert session_ids[1].startswith("seq0001-task000-")


@pytest.mark.asyncio
async def test_generation_handler_exports_sequence_seed_in_tasks_only(monkeypatch):
    observed: dict[str, Any] = {}
    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True],
        generation_success=[True],
        observed=observed,
    )

    assert observed["seq_seed_kwargs"] == ["seqseed4829134829134829134829130"]
    task_seq = observed["exported_tasks"]["tasks"]["0"]
    assert task_seq["seq_seed"] == "seqseed4829134829134829134829130"
    assert list(task_seq.keys())[:4] == [
        "user_goal_list",
        "seq_seed",
        "user_known_list",
        "user_goal_succ_or_fail_list",
    ]
    assert "seq_seed" not in observed["exported_tasks_info"]["tasks_info"]["0"]


@pytest.mark.asyncio
async def test_generation_handler_exports_persisted_dmv_constraint_link_dependencies_without_innate(monkeypatch):
    observed: dict[str, Any] = {}
    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True],
        generation_success=[True],
        observed=observed,
        action_name="set_admin_password",
        selected_dependency=("single", "authenticated_admin_password", {"username": "username"}),
        default_action_dependencies={
            "login_user": None,
            "authenticate_admin_password": ("single", "logged_in_user", {"username": "username"}),
        },
        action_parameters={
            "login_user": {"username", "identification"},
            "authenticate_admin_password": {"username", "admin_password"},
            "set_admin_password": {"username", "admin_password_new"},
        },
        constraint_links={
            "logged_in_user": ("login_user", {"username": "username"}),
            "authenticated_admin_password": ("authenticate_admin_password", {"username": "username"}),
        },
        action_innate_dependencies={
            "authenticated_admin_password": (
                "single",
                "internal_check_username_exist",
                {"username": "username"},
            ),
        },
    )

    task_seq = observed["exported_tasks"]["tasks"]["0"]
    action_dependencies = {
        action: convert_dep_jlist_to_ptuple(dep)
        for action, dep in task_seq[GEN_KEYS.ACTION_DEPENDENCIES].items()
    }
    action_dependencies_original = {
        action: convert_dep_jlist_to_ptuple(dep)
        for action, dep in task_seq[GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL].items()
    }

    assert action_dependencies["set_admin_password"] == (
        "chain",
        [
            ("single", "logged_in_user", {"username": "username"}),
            ("single", "authenticated_admin_password", {"username": "username"}),
        ],
    )
    assert action_dependencies_original["set_admin_password"] == (
        "single",
        "authenticated_admin_password",
        {"username": "username"},
    )
    assert "internal_check_username_exist" not in repr(action_dependencies["set_admin_password"])


@pytest.mark.asyncio
async def test_generation_handler_typed_progress_sink_emits_lifecycle_in_order(monkeypatch):
    class _CapturingProgressSink:
        def __init__(self):
            self.events: list[Any] = []

        async def emit(self, event):
            self.events.append(event)

    sink = _CapturingProgressSink()

    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True],
        generation_success=[True, True],
        progress_sink=sink,
    )

    assert [(event.phase, event.completed, event.total) for event in sink.events] == [
        ("start", 0, 2),
        ("update", 1, 2),
        ("update", 2, 2),
        ("close", 2, 2),
    ]


@pytest.mark.asyncio
async def test_generation_handler_typed_progress_sink_preserves_retry_total_growth(monkeypatch):
    class _CapturingProgressSink:
        def __init__(self):
            self.events: list[Any] = []

        async def emit(self, event):
            self.events.append(event)

    sink = _CapturingProgressSink()

    await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, True, True],
        generation_success=[False, True, True],
        num_sequences=2,
        progress_sink=sink,
    )

    progress_pairs = [
        (event.completed, event.total)
        for event in sink.events
    ]

    assert progress_pairs == [(0, 2), (1, 3), (2, 3), (3, 3), (3, 3)]


def test_generation_cli_semantic_group_toggle_is_encoded_only():
    parser = build_generation_parser()
    args_default = parser.parse_args([])
    args_disabled = parser.parse_args(["--no-enforce_semantic_constraint_groups"])
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = get_generation_arg_groups()

    assert args_default.enforce_semantic_constraint_groups is True
    assert args_disabled.enforce_semantic_constraint_groups is False
    assert "enforce_semantic_constraint_groups" in encoded_arg_keys
    assert "enforce_semantic_constraint_groups" not in hidden_arg_keys
    assert "enforce_semantic_constraint_groups" not in exposed_arg_keys


@pytest.mark.parametrize("enforce_value", [True, False])
@pytest.mark.asyncio
async def test_generation_handler_threads_semantic_group_toggle_to_selector(monkeypatch, enforce_value: bool):
    import env.generation as generation_module

    captured: dict[str, Any] = {}

    class _StopAfterSelectorInit(RuntimeError):
        pass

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
        def __init__(self, *_args, **kwargs):
            captured.update(kwargs)
            raise _StopAfterSelectorInit

    monkeypatch.setattr(generation_module, "build_generation_llm_handler", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(generation_module, "init", lambda **_kwargs: None)
    monkeypatch.setattr(generation_module, "setup_logger", lambda *_args, **_kwargs: (_DummyLogger(), "/tmp/log.jsonl"))
    monkeypatch.setattr(generation_module, "set_logger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generation_module, "set_transform_logger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        generation_module,
        "setup_provider_meter_metrics",
        lambda *_args, **_kwargs: (_DummyProvider(), None, None, "/tmp/metrics.json"),
    )
    monkeypatch.setattr(generation_module, "set_provider_meter_metrics", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generation_module, "gather_domain_assistant_info", lambda _domain: ({}, {}, {}, {}, {}, {}))
    monkeypatch.setattr(
        generation_module,
        "gather_semantic_constraint_groups",
        lambda _domain: {
            "overlapping_booking": {
                "book_room": (
                    ("single", "not has_overlapping_booking_for_booking", {
                        "guest_name": "guest_name",
                        "check_in_date": "check_in_date",
                        "check_out_date": "check_out_date",
                    }),
                ),
                "modify_reservation": (
                    ("single", "not has_overlapping_booking_for_modification", {
                        "guest_name": "guest_name",
                        "check_in_date": "check_in_date",
                        "check_out_date": "check_out_date",
                        "old_check_in_date": "old_check_in_date",
                        "old_check_out_date": "old_check_out_date",
                    }),
                ),
            },
        },
    )
    monkeypatch.setattr(generation_module, "domain_keys", {"fake": _StubDomainSystem, "fake_strict": _StubDomainSystem})
    monkeypatch.setattr(generation_module, "domain_assistant_keys", {"fake": object()})
    monkeypatch.setattr(generation_module, "get_action_parameters", lambda *_args, **_kwargs: {"sample_action": []})
    monkeypatch.setattr(generation_module, "dfsgather_domain_constr_singles", lambda *_args, **_kwargs: set())
    monkeypatch.setattr(generation_module, "gather_dependency_original_permutations", lambda *_args, **_kwargs: {"sample_action": [()]})
    monkeypatch.setattr(generation_module, "gather_action_default_dependencies", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(generation_module, "gather_assistant_description_info", lambda _domain: ("assistant", "instructions"))
    monkeypatch.setattr(generation_module, "gather_generation_description_info", lambda _domain: ({}, {}, {}, {}, {}, set(), {}))
    monkeypatch.setattr(generation_module, "gather_action_parameter_types", lambda _domain: {})
    monkeypatch.setattr(generation_module, "gather_action_default_process_graphs", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(generation_module, "ActionSequenceSelector", _StubSelector)
    monkeypatch.setattr(generation_module, "domain_sequence_filter_keys", {})
    monkeypatch.setattr(generation_module, "domain_database_filter_keys", {})

    args = _make_generation_args(num_sequences=1)
    args.enforce_semantic_constraint_groups = enforce_value

    with pytest.raises(_StopAfterSelectorInit):
        await generation_module.async_generation_handler(
            args,
            build_generation_parser(),
            get_generation_arg_groups(),
            [],
        )

    assert captured["semantic_constraint_groups"] == {
        "overlapping_booking": {
            "book_room": (
                ("single", "not has_overlapping_booking_for_booking", {
                    "guest_name": "guest_name",
                    "check_in_date": "check_in_date",
                    "check_out_date": "check_out_date",
                }),
            ),
            "modify_reservation": (
                ("single", "not has_overlapping_booking_for_modification", {
                    "guest_name": "guest_name",
                    "check_in_date": "check_in_date",
                    "check_out_date": "check_out_date",
                    "old_check_in_date": "old_check_in_date",
                    "old_check_out_date": "old_check_out_date",
                }),
            ),
        },
    }
    assert captured["action_selection_units"] == {}
    assert captured["semantic_group_dependency_views"] == {"sample_action": [()]}
    assert captured["enforce_semantic_constraint_groups"] is enforce_value


def test_action_sequence_selector_semantic_group_toggle_on_enforces_hotel_overlap():
    action_list_dependencies_original, action_list_dependencies_unpruned, action_selection_units, semantic_groups = _hotel_semantic_group_inputs()
    selector = ActionSequenceSelector(
        action_list_dependencies_original,
        None,
        action_selection_repla=True,
        semantic_constraint_groups=semantic_groups,
        action_selection_units=action_selection_units,
        semantic_group_dependency_views=action_list_dependencies_unpruned,
        enforce_semantic_constraint_groups=True,
    )

    observed_pairs: set[tuple[bool, bool]] = set()
    selector.select_action = _make_fixed_action_selector(["book_room", "modify_reservation"] * 25)

    for _ in range(25):
        actions, action_dependencies_part, _ = selector.get_task_sequence(k=2)
        assert actions == ["book_room", "modify_reservation"]
        book_has_overlap = _dep_contains_constraint(
            action_dependencies_part["book_room"],
            "has_overlapping_booking_for_booking",
        )
        modify_has_overlap = _dep_contains_constraint(
            action_dependencies_part["modify_reservation"],
            "has_overlapping_booking_for_modification",
        )
        observed_pairs.add((book_has_overlap, modify_has_overlap))
        assert book_has_overlap == modify_has_overlap

    assert observed_pairs


def test_action_sequence_selector_semantic_group_toggle_off_allows_hotel_overlap_mismatch():
    action_list_dependencies_original, action_list_dependencies_unpruned, action_selection_units, semantic_groups = _hotel_semantic_group_inputs()
    selector = ActionSequenceSelector(
        action_list_dependencies_original,
        None,
        action_selection_repla=True,
        semantic_constraint_groups=semantic_groups,
        action_selection_units=action_selection_units,
        semantic_group_dependency_views=action_list_dependencies_unpruned,
        enforce_semantic_constraint_groups=False,
    )

    selector.select_action = _make_fixed_action_selector(["book_room", "modify_reservation"] * 200)

    saw_matched_absent = False
    saw_mismatch = False
    for _ in range(200):
        actions, action_dependencies_part, _ = selector.get_task_sequence(k=2)
        assert actions == ["book_room", "modify_reservation"]
        book_has_overlap = _dep_contains_constraint(
            action_dependencies_part["book_room"],
            "has_overlapping_booking_for_booking",
        )
        modify_has_overlap = _dep_contains_constraint(
            action_dependencies_part["modify_reservation"],
            "has_overlapping_booking_for_modification",
        )
        if not book_has_overlap and not modify_has_overlap:
            saw_matched_absent = True
        if book_has_overlap != modify_has_overlap:
            saw_mismatch = True
        if saw_matched_absent and saw_mismatch:
            break

    assert saw_matched_absent is True
    assert saw_mismatch is True


def test_action_sequence_selector_proposes_dependency_without_global_exhaustion():
    selector = ActionSequenceSelector(
        action_list_dependencies={
            "foo": [
                ("single", "a", None),
                ("and", [("single", "a", None), ("single", "b", None)]),
            ]
        },
        action_process_graphs_full=None,
        action_selection_repla=False,
    )

    actions, deps, dep_inds = selector.get_task_sequence(k=1)

    assert actions == ["foo"]
    assert deps["foo"] in selector.action_list_dependencies["foo"]
    assert dep_inds == {}


@pytest.mark.asyncio
async def test_generation_handler_filtered_candidates_between_admitted_sequences_do_not_double_increment(monkeypatch):
    sequence_ids, session_ids = await _run_generation_handler_sequence_id_scenario(
        monkeypatch,
        seq_validity=[True, False, False, True],
        generation_success=[True, True],
    )

    assert sequence_ids == [0, 1]
    assert session_ids[0].startswith("seq0000-task000-")
    assert session_ids[1].startswith("seq0001-task000-")


def _hotel_deadline_booking_db(*, before_count: int, after_count: int):
    bookings = {}
    for i in range(before_count):
        bookings[f"B{i}"] = {
            "booking_id": f"B{i}",
            "guest": f"before_guest_{i}",
            "check_in_date": "2024-12-05",
            "check_out_date": "2024-12-06",
            "status": "confirmed",
        }
    for i in range(after_count):
        bookings[f"A{i}"] = {
            "booking_id": f"A{i}",
            "guest": f"after_guest_{i}",
            "check_in_date": "2024-12-03",
            "check_out_date": "2024-12-04",
            "status": "confirmed",
        }
    return {
        "interaction_time": "2024-12-02T10:00:00",
        "bookings": bookings,
    }


def test_hotel_deadline_filter_positive_modify_only_reuses_single_booking():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["modify_reservation"],
        action_task_results=[1],
        action_task_perms=[_perm_value("before_modification_deadline", {"check_in_date": "old_check_in_date"}, 1)],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_hotel_deadline_booking_db(before_count=1, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is True
    assert verifier(_hotel_deadline_booking_db(before_count=0, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is False


def test_hotel_deadline_filter_positive_cancel_consumes_distinct_before_bookings():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["cancel_reservation", "cancel_reservation"],
        action_task_results=[1, 1],
        action_task_perms=[
            _perm_value("before_modification_deadline", {"check_in_date": "check_in_date"}, 1),
            _perm_value("before_modification_deadline", {"check_in_date": "check_in_date"}, 1),
        ],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_hotel_deadline_booking_db(before_count=2, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is True
    assert verifier(_hotel_deadline_booking_db(before_count=1, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is False


def test_hotel_deadline_filter_mixed_success_case_counts_distinct_before_bookings():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["modify_reservation", "modify_reservation", "cancel_reservation"],
        action_task_results=[1, 1, 1],
        action_task_perms=[
            _perm_value("before_modification_deadline", {"check_in_date": "old_check_in_date"}, 1),
            _perm_value("before_modification_deadline", {"check_in_date": "old_check_in_date"}, 1),
            _perm_value("before_modification_deadline", {"check_in_date": "check_in_date"}, 1),
        ],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_hotel_deadline_booking_db(before_count=3, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is True
    assert verifier(_hotel_deadline_booking_db(before_count=2, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is False


def test_hotel_deadline_filter_negative_cedar_is_non_consumptive():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["cancel_reservation", "modify_reservation"],
        action_task_results=[0, 0],
        action_task_perms=[
            _perm_value("before_modification_deadline", {"check_in_date": "check_in_date"}, 0),
            _perm_value("before_modification_deadline", {"check_in_date": "old_check_in_date"}, 0),
        ],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_hotel_deadline_booking_db(before_count=0, after_count=1), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is True
    assert verifier(_hotel_deadline_booking_db(before_count=0, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is False


def test_hotel_deadline_filter_absent_constraint_does_not_contribute():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["cancel_reservation", "modify_reservation"],
        action_task_results=[1, 1],
        action_task_perms=[{}, {}],
    )

    assert ok is True
    assert verifier is None


def test_hotel_deadline_filter_book_room_does_not_supply_before_capacity():
    filt = HotelTaskSequenceFilter()

    ok, _prompt, verifier = filt.filtersequence_before_modification_deadline_requires_bookings(
        actions=["book_room", "modify_reservation"],
        action_task_results=[1, 1],
        action_task_perms=[
            {},
            _perm_value("before_modification_deadline", {"check_in_date": "old_check_in_date"}, 1),
        ],
    )

    assert ok is True
    assert verifier is not None
    assert verifier(_hotel_deadline_booking_db(before_count=0, after_count=0), {"check_in_time": "15:00", "modification_deadline_hours": 48}) is False


def test_reason_previous_valid_state_does_not_accumulate_prompt_sections(monkeypatch):
    import env.gen_helpers.task_generation as task_generation_module

    prompts: list[str] = []
    monkeypatch.setattr(
        task_generation_module,
        "prompt_previous_valid_state_template",
        task_generation_module.prompt_previous_valid_state_template,
    )

    def _fake_call_llm(messages, *_args, **_kwargs):
        prompts.append(messages[1]["content"])
        return SimpleNamespace(
            future_constraint_satisfaction_decision_int=0,
            future_constraint_satisfaction_explanation_str="ok",
            future_constraint_satisfaction_action_str="keep current action",
        ), None

    monkeypatch.setattr(task_generation_module, "call_llm", _fake_call_llm)

    for _ in range(2):
        task_generation_module.reason_previous_valid_state(
            list_initial_db=[
                {"accounts": {"john_doe": {"username": "john_doe"}}},
                {"accounts": {"john_doe": {"username": "john_doe"}, "jane_doe": {"username": "jane_doe"}}},
            ],
            dep_param={"minimum_credit_score": 700},
            list_action=["add_user", "add_user"],
            list_user_known=[{"username": "jane_doe"}],
            action_descriptions={"add_user": "adds a user to the database"},
            action_parameters={"add_user": ["username"]},
            verb_constrs="1. The action should remain valid.",
            future_constraint_deadlock_confidence=0.6666666666666666,
            indent_amount=2,
            client=_dummy_provider_client(),
            chatgpt_kwargs={},
            generation_limit=1,
            prev_error_explanation="The prior user_known caused a constraint violation.",
        )

    assert len(prompts) == 2
    for prompt in prompts:
        assert prompt.count("Confidence probability that at least one data structure, either database and/or dependency parameters, needs to be changed:") == 1
        assert prompt.count("Your analysis, decision, and proposed action:") == 1
        assert prompt.count("A possible previous explanation on why the constraints were violated:") == 1

# testing the different action selection methods along with the probability distributions
@pytest.mark.parametrize("domain_str,goal_selection_exponent", [
    ("bank", 1.0),
    ("dmv", 1.0),
    ("healthcare", 1.0),
    ("bank", 0.0),
    ("dmv", 0.0),
    ("healthcare", 0.0),
    ("bank", -1.0),
])
def test_actions_selections(domain_str:str, goal_selection_exponent:float):
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(domain_str)
    action_list_dependencies_original = gather_dependency_original_permutations(ard, acd)
    # testing selecting with and without replacement, default is without
    list_action_selection_repla = [False, True]
    for asr in list_action_selection_repla:
        action_sequence_selector = ActionSequenceSelector(
            action_list_dependencies_original,
            None,
            goal_selection_exponent=goal_selection_exponent,
            goal_selection_dep_weight=0.5,
            action_selection_repla=asr,
        )
        num_actions_selected = action_sequence_selector.full_bag_total if not asr else max(action_sequence_selector.full_bag_total - 1, 0)
        actions_selected = []
        for _ in range(num_actions_selected):
            acts, act_deps, act_dep_inds = action_sequence_selector.get_task_sequence()
            actions_selected.append((acts[0], act_deps[acts[0]], act_dep_inds))
        current_bag = {action: sorted(action_sequence_selector.bag[action]) for action in action_sequence_selector.bag}
        assert action_sequence_selector.full_bag == current_bag, "selector proposals should not exhaust dependency candidates"
        assert all(action_dep_inds == {} for _action, _dep, action_dep_inds in actions_selected)
        print(actions_selected)

# testing the probability of selecting the tasks
@pytest.mark.parametrize("domain_str,goal_selection_exponent", [
    ("bank", 1.0),
    ("dmv", 1.0),
    ("healthcare", 1.0),
    ("bank", 0.0),
    ("dmv", 0.0),
    ("healthcare", 0.0),
    ("bank", -1.0),
])
def test_actions_selection_probability_distributions(domain_str:str, goal_selection_exponent:float):
    aid, ard, acd, cl, cd, cp = gather_domain_assistant_info(domain_str)
    action_list_dependencies_original = gather_dependency_original_permutations(ard, acd)
    action_process_graphs_full = gather_action_default_process_graphs(domain_keys[domain_str](), domain_assistant_keys[domain_str], "full")
    # testing selecting with and without replacement, default is without
    list_action_selection_repla = [False, True]
    for asr in list_action_selection_repla:
        # create the action requence selectors
        act_seq_sel = ActionSequenceSelector(
            action_list_dependencies_original,
            action_process_graphs_full,
            goal_selection_exponent=goal_selection_exponent,
            goal_selection_dep_weight=0.5,
            action_selection_repla=asr,
        )
        act_seq_sel_without_graph = ActionSequenceSelector(
            action_list_dependencies_original,
            None,
            goal_selection_exponent=goal_selection_exponent,
            goal_selection_dep_weight=0.5,
            action_selection_repla=asr,
        )
        # compare the probability distributions
        prob_distr = {act_seq_sel.actions_sorted[i]: act_seq_sel.cumulative_weights[i] if i <= 0
            else act_seq_sel.cumulative_weights[i] - act_seq_sel.cumulative_weights[i-1]
            for i in range(len(act_seq_sel.actions_sorted))}
        prob_distr_without_graph = {act_seq_sel_without_graph.actions_sorted[i]: act_seq_sel_without_graph.cumulative_weights[i] if i <= 0
            else act_seq_sel_without_graph.cumulative_weights[i] - act_seq_sel_without_graph.cumulative_weights[i-1]
            for i in range(len(act_seq_sel_without_graph.actions_sorted))}
        prob_distr_strs = {action: f"{round(prob_distr[action], 8)} {round(prob_distr_without_graph[action], 8)}" for action in prob_distr}
        sum_prob_distr, sum_prob_distr_without_graph = sum(prob_distr.values()), sum(prob_distr_without_graph.values())
        print(f"action prob_distr prob_distr_without_graph\n{get_dict_str(prob_distr_strs)}"\
            + f"\nsums {sum_prob_distr} {sum_prob_distr_without_graph}")
        assert abs(1 - sum_prob_distr) < 0.0001, "prob_distr not a probability distribution"
        assert abs(1 - sum_prob_distr_without_graph) < 0.0001, "prob_distr_without_graph not a probability distribution"
        # check that the probability distributions maintain as probability distributions (sum = 0)
        step_size = 10
        for i in range(100):
            actions, action_dependencies_part, action_dep_inds = act_seq_sel.get_task_sequence(step_size)
            sum_cumulative_weights = act_seq_sel.cumulative_weights[-1]
            assert abs(1 - sum_cumulative_weights) < 0.0001, f"cumulative_weights not a probability distribution at step {i * step_size}"

# testing the function to remove tasks where the true dependency is false
@pytest.mark.parametrize("dep, dep_true, task_sol", [
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        ("single", "a", None),
        {
            True: {
                ("single", "a", None): [1],
                ("single", "b", None): [1]
            },
            False: {
                ("single", "a", None): [1],
                ("single", "b", None): [0]
            }
        }
    ),
    (
        ("and", [
            ("single", "a", None),
            ("single", "b", None),
            ("single", "c", None)
        ]),
        ("and", [
            ("single", "a", None),
            ("single", "b", None)
        ]),
        {
            True: {
                ("single", "a", None): [1],
                ("single", "b", None): [1],
                ("single", "c", None): [1]
            },
            False: {
                ("single", "a", None): [1],
                ("single", "b", None): [1],
                ("single", "c", None): [0]
            }
        }
    )
])
def test_remove_constr_true_tasks(dep:Dep, dep_true:Dep, task_sol:dict):
    # run the test
    task_old = get_dep_perms(dep)
    task_true = get_dep_perms(dep_true)[False]
    task_new, has_task = remove_constr_true_tasks(task_old, task_true)
    # error message
    err_msg = "Task mismatch"\
        + f"\ndep\n{dfsgather_dep_tree_vis(dep)}"\
        + f"\ndep_true\n{dfsgather_dep_tree_vis(dep_true)}"\
        + f"\ntask_old\n{get_dep_task_str(task_old)}"\
        + f"\ntask_new\n{get_dep_task_str(task_new)}"\
        + f"\ntask_sol\n{get_dep_task_str(task_sol)}"
    # assertion
    assert task_sol == task_new, err_msg


"""testing task verification"""

@pytest.mark.parametrize("d1,d2,expected", [
    # d1 vs d2: same structure
    ({"p1": {"i1": {"p1": {"p1": "i1", "p2": "i2"}}}},
     {"p1": {"i1": {"p1": {"p1": "i3", "p2": "i4"}},
             "i2": {"p1": {"p1": "i5", "p2": "i6"}}}},
     True),

    # d1 vs d3: mismatch
    ({"p1": {"i1": {"p1": {"p1": "i1", "p2": "i2"}}}},
     {"p1": {"i1": {"p1": {"p1": "i1", "p2": "i1"},
                    "p2": {"p1": "i1", "p2": "i1"}}}},
     True),

    # d3 vs d4: instance contains instances
    ({"p1": {"i1": {"p1": {"p1": "i1", "p2": "i1"},
                    "p2": {"p1": "i1", "p2": "i1"}}}},
     {"p1": {"i2": {"i1": {"p1": "i1", "p2": "i1"},
                    "i2": {"p1": "i1", "p2": "i1"}}}},
     False),

    # d5 vs d6: valid nested lists of params
    ({"i1": [[{"p1": "i1", "p2": "i1"},
              {"p1": "i2", "p2": "i2"}],
             [{"p1": "i3", "p2": "i3"}]]},
     {"i2": [[{"p1": "i1", "p2": "i1"},
              {"p1": "i2", "p2": "i2"}],
             []]},
     True),

    # d5 vs d7: param mismatch
    ({"i1": [[{"p1": "i1", "p2": "i1"},
              {"p1": "i2", "p2": "i2"}],
             [{"p1": "i3", "p2": "i3"}]]},
     {"i3": [[],
             [{"p1": "i1", "p3": "i1"}]]},
     False),

    # d4 vs d8: one is nested dict, other string
    ({"p1": {"i2": {"i1": {"p1": "i1", "p2": "i1"},
                    "i2": {"p1": "i1", "p2": "i1"}}}},
     {"p1": "password"},
     False),

    # int and float are both JSON numbers
    ({"p1": 0},
     {"p1": 0.0},
     True),

    # bool is not treated as a JSON number for compatibility
    ({"p1": False},
     {"p1": 0},
     False),
])
def test_generation_verification(d1, d2, expected):
    assert recur_data_consistency(d1, d2) is expected
    
"""testing post generation"""

# process graph construction
def test_process_graph_construction(bank_domain_data):
    # information gathering
    da = bank_domain_data["da"]
    domain_str = bank_domain_data["domain_str"]
    action_parameters = bank_domain_data["action_parameters"]
    ard = da.action_required_dependencies
    acd = da.action_customizable_dependencies
    cl = da.constraint_links
    cp = da.constraint_processes
    action_user_goal: Node = ("transfer_funds", {key: key for key in action_parameters["transfer_funds"]})
    # dependency of the action
    dep: Dep = (
        "and",
        [
            ("and",[
                ("single", "internal_check_username_exist", {"username": "username"}),
                ("single", "internal_check_username_exist", {"username": "destination_username"})
            ]),
            ("and",[
                ("single", "logged_in_user", {"username": "username"}),
                ("single", "authenticated_admin_password", {"username": "username"}),
                ("single", "sufficient_account_balance", {'username': 'username', 'amount': 'amount'})
            ])
        ]
    )
    # operations
    dd = gather_action_default_dependencies(ard, acd, None, "full") # default action dependencies without the constraint dependencies, actions handled by cp
    process_graph = dfsgather_process_graph(dep, cl, cp, dd, action_parameters, action_user_goal)
    # printing result for visual inspection
    assert isinstance(process_graph, ProGraph)
    assert len(process_graph.nodes) > 0
    assert all(isinstance(conn, set) for conn in process_graph.conns)
    print(get_process_graph_str(process_graph))


def test_generation_progress_job_id_pipe_joined():
    from env.gen_helpers.gen_pipeline_progress import generation_progress_job_id

    args = SimpleNamespace(
        domain="bank",
        data_header="l5-n20",
        generation_type="legacy",
        gpt_model="gpt-5-mini",
    )
    assert generation_progress_job_id(args) == "bank|l5-n20|legacy|gpt-5-mini"
