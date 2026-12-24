"""
Verifies the LLM generated task is valid.
"""


from env.helpers import (
    Dep,
    is_container_like,
    is_emptyconstr,
    InvalidConstraintOption,
    dict_to_tuple,
    tuple_to_dict,
    orig_dep,
    get_new_param_mapping,
    dfsgather_constr_singles_dep_set,
    dfsgather_constr_singles_dep_list,
    DependencyEvaluatorVerify,
    dfsins_cl_cd_aid,
    gather_action_deps_with_additional_info,
    dfsgather_actions_required,
)
from env.helpers.basic_operation import (
    constraint_name_is_negated,
    strip_leading_not,
)
from env.variables import domain_assistant_keys, domain_keys
from env.gen_helpers.planner.service import DOMAIN_ACTION_STATE_CHANGES
from env.gen_helpers.sequence_identity import (
    canonical_dependency_identity,
    canonicalize_constraint_result_mapping,
    propagate_short_circuit_display_results,
)

import inspect
import copy
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from collections.abc import Iterator, Mapping
from typing import Any, Protocol
from pydantic import BaseModel


class VerificationTaskLike(Protocol):
    initial_database_str: str
    dependency_parameters_str: str
    user_known_str: str


class VerificationTaskPayload(BaseModel):
    initial_database_str: str
    dependency_parameters_str: str
    user_known_str: str

    @classmethod
    def from_dicts(
        cls,
        initial_database: dict,
        dependency_parameters: dict,
        user_known: dict,
    ) -> "VerificationTaskPayload":
        return cls(
            initial_database_str=json.dumps(initial_database),
            dependency_parameters_str=json.dumps(dependency_parameters),
            user_known_str=json.dumps(user_known),
        )


ConstraintActionResult = bool | int


@dataclass(frozen=True)
class SemanticReplayTraceEntry:
    """One successful strict-domain call captured during semantic replay."""

    step_index: int
    action: str
    parameters: Mapping[str, Any]
    result: Any
    post_database: Mapping[str, Any]


class FrozenMapping(Mapping[str, Any]):
    """Recursively immutable mapping used by exposed replay evidence."""

    __slots__ = ("_values",)

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __deepcopy__(self, _memo: dict[int, Any]) -> "FrozenMapping":
        return self


def _freeze_replay_evidence(value: Any) -> Any:
    if isinstance(value, dict):
        return FrozenMapping({key: _freeze_replay_evidence(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_replay_evidence(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_replay_evidence(item) for item in value)
    return copy.deepcopy(value)


@dataclass
class SemanticReplayTrace:
    """Ordered, caller-owned trace; captured values never alias domain state."""

    entries: list[SemanticReplayTraceEntry] = field(default_factory=list)


def append_semantic_replay_trace(
    trace: SemanticReplayTrace,
    *,
    step_index: int,
    action: str,
    parameters: dict[str, Any],
    result: Any,
    database: dict[str, Any],
) -> None:
    trace.entries.append(
        SemanticReplayTraceEntry(
            step_index=step_index,
            action=action,
            parameters=_freeze_replay_evidence(parameters),
            result=_freeze_replay_evidence(result),
            post_database=_freeze_replay_evidence(database),
        )
    )


"""Basic data structure verification"""

DatabaseConsistencyRule = dict[str, Any]


def _action_may_change_database(domain_str: str, action: str) -> bool:
    action_state_changes = DOMAIN_ACTION_STATE_CHANGES.get(domain_str)
    assistant_module = domain_assistant_keys.get(domain_str)
    assistant_actions = getattr(assistant_module, "actions", None)
    if action_state_changes is None or not isinstance(assistant_actions, list):
        return True
    known_actions = {
        action_spec.get("name")
        for action_spec in assistant_actions
        if isinstance(action_spec, dict)
    }
    if action not in known_actions:
        return True
    return action in action_state_changes


def _database_path_rule_tokens(path: str) -> tuple[str, ...]:
    if not path.startswith("$"):
        raise ValueError(f"Database consistency exception path must start with '$': {path}")
    path = path[1:]
    if path.startswith("."):
        path = path[1:]
    if not path:
        return ()
    tokens: list[str] = []
    for part in path.split("."):
        if part.endswith("[*]"):
            field = part[:-3]
            if field:
                tokens.append(field)
            tokens.append("*")
        else:
            tokens.append(part)
    return tuple(tokens)


def _database_path_matches(rule_path: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if len(rule_path) != len(path):
        return False
    return all(rule_part == "*" or rule_part == path_part for rule_part, path_part in zip(rule_path, path))


def _compiled_database_rules(
    exception_rules: list[DatabaseConsistencyRule] | None,
) -> list[DatabaseConsistencyRule]:
    compiled_rules: list[DatabaseConsistencyRule] = []
    for rule in exception_rules or []:
        compiled = dict(rule)
        compiled["_path_tokens"] = _database_path_rule_tokens(str(rule["path"]))
        compiled_rules.append(compiled)
    return compiled_rules


def _rules_for_path(
    compiled_rules: list[DatabaseConsistencyRule],
    path: tuple[str, ...],
    kind: str | None = None,
) -> list[DatabaseConsistencyRule]:
    return [
        rule for rule in compiled_rules
        if (kind is None or rule.get("kind") == kind)
        and _database_path_matches(rule["_path_tokens"], path)
    ]


def _is_json_number(value: Any) -> bool:
    return (isinstance(value, int) or isinstance(value, float)) and not isinstance(value, bool)


def _matches_primitive_type(value: Any, type_name: str) -> bool:
    if value is None:
        return True
    if type_name == "number":
        return _is_json_number(value)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name in {"array", "list"}:
        return isinstance(value, list)
    if type_name == "null":
        return value is None
    return False


def _matches_rule_type(value: Any, type_spec: dict[str, Any]) -> bool:
    type_name = type_spec.get("type")
    if not isinstance(type_name, str) or not _matches_primitive_type(value, type_name):
        return False
    if value is None or type_name != "object":
        return True
    if not isinstance(value, dict):
        return False
    required_keys = type_spec.get("required_keys")
    if isinstance(required_keys, dict):
        if set(required_keys) - set(value):
            return False
        for key, expected_type in required_keys.items():
            if not _matches_primitive_type(value.get(key), str(expected_type)):
                return False
    if type_spec.get("additional_keys") is False:
        allowed_keys = set(required_keys or {})
        if set(value) != allowed_keys:
            return False
    return True


def _matches_rule_types(value: Any, rule: DatabaseConsistencyRule) -> bool:
    return any(_matches_rule_type(value, type_spec) for type_spec in rule.get("types", []))


def _value_matches_path_rules(
    value: Any,
    compiled_rules: list[DatabaseConsistencyRule],
    path: tuple[str, ...],
    kind: str,
) -> bool:
    rules = _rules_for_path(compiled_rules, path, kind)
    return bool(rules) and any(_matches_rule_types(value, rule) for rule in rules)


def _types_consistent(d1: Any, d2: Any) -> bool:
    if _is_json_number(d1) and _is_json_number(d2):
        return True
    return type(d1) is type(d2)


def recur_data_consistency(
    d1,
    d2,
    must_be_fields: bool = False,
    exception_rules: list[DatabaseConsistencyRule] | None = None,
    _path: tuple[str, ...] = (),
    _compiled_rules: list[DatabaseConsistencyRule] | None = None,
) -> bool:
    """
    Checks the consistency of the structure of the, presumably generated, database against a correctly formatted database.
    We do this by checking the data type at each level, along with their keys, if the data type is a dictionary.
    We separate the data at each level to either be a field, where it's a key to hold data, or an instance, the data itself.
    For example, if the two dictionaries have the same keys, these keys are fields.
    Fields can be infinitely nested, but instances can only be one layer deep (dict) or infinite (nested lists only).
    Same data types always. Only the primative python container classes are considered.
    """
    compiled_rules = (
        _compiled_database_rules(exception_rules)
        if _compiled_rules is None
        else _compiled_rules
    )
    if _rules_for_path(compiled_rules, _path, "any_json"):
        return True
    type_union_rules = _rules_for_path(compiled_rules, _path, "type_union")
    if type_union_rules:
        return any(_matches_rule_types(d1, rule) and _matches_rule_types(d2, rule) for rule in type_union_rules)
    # Base case
    if d1 is None or d2 is None: return True
    if not _types_consistent(d1, d2): return False # different types
    if not is_container_like(d1) and not is_container_like(d2): return True # same type and not containers
    # Recurrsive, container case
    instance_of_dict:bool = isinstance(d1, dict)
    # Dict with the same keys (fields) is checked key by key for the same structure
    if instance_of_dict and d1.keys() == d2.keys():
        for key in d1:
            if not recur_data_consistency(
                d1[key],
                d2[key],
                exception_rules=exception_rules,
                _path=(*_path, str(key)),
                _compiled_rules=compiled_rules,
            ):
                return False
    # Reference element is checked against every element of current and other instances
    else:
        if instance_of_dict and isinstance(d2, dict):
            extra_keys = (set(d1) - set(d2)) | (set(d2) - set(d1))
            if extra_keys and all(
                _value_matches_path_rules(
                    (d1 if key in d1 else d2)[key],
                    compiled_rules,
                    (*_path, str(key)),
                    "optional_type",
                )
                for key in extra_keys
            ):
                for key in set(d1) & set(d2):
                    if not recur_data_consistency(
                        d1[key],
                        d2[key],
                        exception_rules=exception_rules,
                        _path=(*_path, str(key)),
                        _compiled_rules=compiled_rules,
                    ):
                        return False
                return True
        if must_be_fields and instance_of_dict: return False # instance on instance
        must_be_fields = instance_of_dict or must_be_fields
        ref_ele = None
        # loop through current and other instance
        for d in [d1, d2]:
            for ele in d:
                if instance_of_dict: ele = d[ele]
                child_path = (*_path, "*")
                if ref_ele is None: ref_ele = ele
                elif not recur_data_consistency(
                    ref_ele,
                    ele,
                    must_be_fields,
                    exception_rules=exception_rules,
                    _path=child_path,
                    _compiled_rules=compiled_rules,
                ):
                    return False
    return True

# verifies that the formats between the initial and example database are the same, returns the new database if fitting was needed
def verify_database_format(
    initial_database: dict,
    example_database: dict,
    exception_rules: list[DatabaseConsistencyRule] | None = None,
) -> tuple[bool,dict]:
    if not recur_data_consistency(initial_database, example_database, exception_rules=exception_rules):
        example_database_copy = copy.deepcopy(example_database)
        for key in initial_database: example_database_copy[key] = copy.deepcopy(initial_database[key])
        if not recur_data_consistency(example_database_copy, example_database, exception_rules=exception_rules):
            return False, {}
        else: initial_database = example_database_copy
    return True, initial_database


def _dependency_parameter_value_format_matches(candidate: Any, example: Any) -> bool:
    if isinstance(candidate, Mapping) or isinstance(example, Mapping):
        if not isinstance(candidate, Mapping) or not isinstance(example, Mapping):
            return False
        if set(candidate) != set(example):
            return False
        return all(
            _dependency_parameter_value_format_matches(candidate[key], example[key])
            for key in example
        )
    if isinstance(candidate, list) or isinstance(example, list):
        if not isinstance(candidate, list) or not isinstance(example, list):
            return False
        if not candidate or not example:
            return True
        return all(
            any(
                _dependency_parameter_value_format_matches(candidate_item, example_item)
                for example_item in example
            )
            for candidate_item in candidate
        )
    if _is_json_number(candidate) or _is_json_number(example):
        return _is_json_number(candidate) and _is_json_number(example)
    if candidate is None or example is None:
        return candidate is None and example is None
    if isinstance(candidate, bool) or isinstance(example, bool):
        return isinstance(candidate, bool) and isinstance(example, bool)
    if isinstance(candidate, str) or isinstance(example, str):
        return isinstance(candidate, str) and isinstance(example, str)
    return False


def verify_dependency_parameters_format(
    dependency_parameters: Mapping[str, Any],
    example_dependency_parameters: Mapping[str, Any],
) -> bool:
    """Check dependency-parameter JSON structure without mutating either input."""
    if not isinstance(dependency_parameters, Mapping) or not isinstance(
        example_dependency_parameters, Mapping
    ):
        return False
    return _dependency_parameter_value_format_matches(
        dependency_parameters,
        example_dependency_parameters,
    )


# basicly verfies the format of the generated data
def verify_correct_data_format(
    task_obj:VerificationTaskLike,
    example_database:dict,
    dep_params_for_prompt:dict,
    user_params:set,
    action_parameter_types:dict,
    database_consistency_exception_rules: list[DatabaseConsistencyRule] | None = None,
)->int:
    """
    Basicly verifies the format correctness of the generated data.
    
    Error codes:
    * 0: success
    * 1: generated database did not fit the format
    * 2: generated dependency-parameter keys or recursive structure/types were invalid,
      or generated user-known keys did not match
    * 3: generated user known did not have the correct types
    """
    # verification of database format and user known keys
    database_format_match_bool, initial_database = verify_database_format(
        json.loads(task_obj.initial_database_str),
        example_database,
        exception_rules=database_consistency_exception_rules,
    )
    if not database_format_match_bool: return 1
    else: task_obj.initial_database_str = json.dumps(initial_database)
    # verification of the dependency parameter and user known keys
    dep_params = json.loads(task_obj.dependency_parameters_str)
    user_known = json.loads(task_obj.user_known_str)
    matching_keys_user_known = user_params == set(user_known.keys())
    if (
        not verify_dependency_parameters_format(dep_params, dep_params_for_prompt)
        or not matching_keys_user_known
    ):
        return 2
    # verify the the data parameter types in the user known
    openai_type_conversion = {
        "number": (float, int),
        "string": str,
        "object": dict,
        "dictionary": dict,
        "array": list,
        "boolean": bool,
        "integer": int,
        "null": type(None),
    }
    num_type_matches = 0
    for key in user_known:
        apts_key = action_parameter_types[key]
        types_to_match = openai_type_conversion[apts_key] if isinstance(apts_key, str) else\
            tuple(openai_type_conversion[apt_key] for apt_key in apts_key)
        num_type_matches += int(isinstance(user_known[key], types_to_match)) 
    if num_type_matches < len(user_known): return 3
    # passes all the checks
    return 0


"""Verify the generated task details satisfy our constraints"""

# returns a copy of a parameter dict with values from a larger dict
def configure_func_parameters(input_params:dict, func_param_names:set)->dict:
    return {param_name:input_params[param_name] for param_name in func_param_names if param_name in input_params}


_SUPPORTED_NO_PROVIDED_OPTIONAL_ACTION_PARAMS = frozenset({"address", "payment_method", "promo_code"})


def _optional_action_params_for_no_provided_branch(task_single: dict) -> set[str]:
    optional_action_params = set()
    for key, value in task_single.items():
        dep = orig_dep(key)
        if is_emptyconstr(dep) or not dep[2]:
            continue
        dep_name = re.sub(r"^not\s+", "", dep[1])
        is_no_provided = (dep_name == "is_value_provided" and value == 0) or (
            dep[1].startswith("not ") and value == 1
        )
        if not is_no_provided:
            continue
        mapped_value = dep[2].get("value")
        if not isinstance(mapped_value, str) or not mapped_value.startswith("optional "):
            continue
        action_param = mapped_value[len("optional "):]
        if action_param in _SUPPORTED_NO_PROVIDED_OPTIONAL_ACTION_PARAMS:
            optional_action_params.add(action_param)
    return optional_action_params


def _drop_no_provided_optional_action_params(
    action_params: dict,
    signature: inspect.Signature,
    no_provided_optional_params: set[str],
) -> dict:
    filtered_params = copy.deepcopy(action_params)
    for param_name, param in signature.parameters.items():
        if param_name not in no_provided_optional_params:
            continue
        if param.default is inspect.Parameter.empty:
            continue
        value = filtered_params.get(param_name)
        if value == param_name:
            filtered_params.pop(param_name)
            continue
        if value is None or (isinstance(value, str) and value.strip() == ""):
            filtered_params.pop(param_name)
    return filtered_params

def _hash_single_constraint(dep:tuple)->tuple:
    return dep[0], strip_leading_not(dep[1]), dict_to_tuple(dep[2])

def _single_dep_truth_from_base_result(dep:tuple, base_result:int)->bool:
    return (not constraint_name_is_negated(dep[1])) == bool(base_result)

# returns a set of constraints with result -1 based on the dictionary of constraint results and chain/gate relations
def gather_undetermined_constr_set_recur(dep: Dep, constr_results:dict)->tuple[set,int]:
    constr_set, dep_result = set(), -1
    if is_emptyconstr(dep): return constr_set, dep_result
    match dep[0]:
        case "single":
            constr_tuple = _hash_single_constraint(dep)
            if constr_tuple in constr_results:
                dep_result = int(_single_dep_truth_from_base_result(dep, constr_results[constr_tuple]))
        case "and" | "or":
            and_bool:bool = dep[0] == "and"
            for ele in dep[1]:
                constr_set_part, dep_result_part = gather_undetermined_constr_set_recur(ele, constr_results)
                constr_set |= constr_set_part
                # records the "and" True and "or" False once, opposite results multiple times
                if dep_result_part > -1 and (and_bool != dep_result_part or dep_result == -1): dep_result = dep_result_part
        case "chain" | "gate":
            and_bool:bool = dep[0] == "chain"
            i:int = 0
            # loop through the list
            while i < len(dep[1]):
                constr_set_part, dep_result_part = gather_undetermined_constr_set_recur(dep[1][i], constr_results)
                constr_set |= constr_set_part
                if dep_result_part > -1:
                    if and_bool != dep_result_part: break
                    dep_result = dep_result_part
                i += 1
            # check if the list is fully traversed
            if i == len(dep[1]): return constr_set, dep_result
            dep_result = not and_bool
            for j in range(i+1, len(dep[1])): constr_set |= dfsgather_constr_singles_dep_set(dep[1][j])
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return constr_set, dep_result
def gather_undetermined_constr_set(dep: Dep, constr_results:dict)->set:
    constr_set, _ = gather_undetermined_constr_set_recur(dep, constr_results)
    return constr_set

# verifies the success of the AI generation with respect to the dependency, actions required determined by constraint links
class VerifierDiscrepancy(Exception): pass
def verify_generation_success(
    task_obj:VerificationTaskLike,
    domain_str:str,
    user_goal:str,
    act_innate_deps:dict[str,Dep],
    act_def_deps:dict[str,Dep],
    act_def_dep_perms:dict[str,Dep],
    task_single:dict,
    task_succ:bool,
    constr_action_succ:ConstraintActionResult,
    cl:dict,
    cd:dict,
    action_parameters:dict,
    *,
    seq_seed: str | None = None,
    replay_trace: SemanticReplayTrace | None = None,
    sequence_step_index: int = 0,
)->tuple[int, Any, dict[tuple,tuple], set[tuple], list[tuple[str, Any]]]:
    # initialize the variables to the verifying process
    task_single = canonicalize_constraint_result_mapping(task_single)
    all_dep = copy.deepcopy(act_def_deps)
    data = json.loads(task_obj.initial_database_str)
    dep_params = json.loads(task_obj.dependency_parameters_str)
    strict_kwargs = {"seed": seq_seed} if seq_seed is not None else {}
    domain_kwargs = {"seed": seq_seed} if seq_seed is not None else {}
    domain_system_strict = domain_keys[domain_str+"_strict"](data, act_innate_deps, all_dep, dep_params, **strict_kwargs)
    domain_system = domain_system_strict.evaluation_get_domain_system()
    state_tracker = domain_system_strict.evaluation_get_state_tracker()
    user_known = json.loads(task_obj.user_known_str)
    # initialize the constraint verifier to check if the generated scenario follows the constraints
    all_dep_perm = copy.deepcopy(act_def_dep_perms)
    act_innate_dep_perms = gather_action_deps_with_additional_info(
        act_innate_deps,
        constr_links=cl,
        act_innate_deps=act_innate_deps,
        constr_deps=cd,
        action_parameters=action_parameters
    )
    domain_system_perm = domain_keys[domain_str](copy.deepcopy(data), act_innate_dep_perms, dep_params, **domain_kwargs)
    domain_dep_ver = DependencyEvaluatorVerify(
        action_deps=all_dep_perm,
        domain=domain_system_perm,
        state_tracker=copy.deepcopy(state_tracker),
        constraint_values=task_single,
        constraint_key_canonicalizer=canonical_dependency_identity,
    )
    task_succ = bool(task_succ)
    constr_action_succ = (
        task_succ
        if isinstance(constr_action_succ, int) and constr_action_succ < 0
        else bool(constr_action_succ)
    )
    # construct the actions required to satisfy the outcome of these constraints
    hashed_cl_funcs = {(cl[constr][0], dict_to_tuple({func_param: func_param for func_param in action_parameters[cl[constr][0]]})) for constr in cl}
    dep_perm = act_def_dep_perms[user_goal]
    actions_required = dfsgather_actions_required(dep_perm, hashed_cl_funcs) # derive the actions required through the constraint links
    actions_required = [(func_str, tuple_to_dict(hashed_func_params) or {}) for func_str, hashed_func_params in actions_required]
    user_goal_params = action_parameters[user_goal]
    actions_required.append((user_goal, {func_param: func_param for func_param in user_goal_params}))
    # run through the required actions, making sure the constraints in task_single are satisfied
    constr_values_fully_followed = True
    user_goal_succ_verified = not bool(actions_required)
    constr_action_succ_followed = True
    dep_action_result_match = task_succ == constr_action_succ
    dss_pass = True
    action_return_log: list[tuple[str, Any]] = []
    diagnostic_dependency_evaluator = DependencyEvaluatorVerify(
        action_deps={},
        domain=domain_system,
        state_tracker=copy.deepcopy(state_tracker),
        constraint_values=defaultdict(lambda: -1),
        constraint_key_canonicalizer=canonical_dependency_identity,
    )
    diagnostic_dependency_evaluator_before_ug = copy.deepcopy(diagnostic_dependency_evaluator)
    no_provided_optional_params = _optional_action_params_for_no_provided_branch(task_single)
    for action, action_params in actions_required:
        action_params = get_new_param_mapping(user_known, action_params)
        signature = inspect.signature(getattr(domain_system, action))
        action_params = _drop_no_provided_optional_action_params(action_params, signature, no_provided_optional_params)
        action_param_names = {k for k, v in signature.parameters.items()
            if v.default is inspect.Parameter.empty and v.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
        missing_param_names = action_param_names - set(action_params.keys())
        # check if the constraints match what we expect
        func_dep_pass, func_dep_follow_constr_values = domain_dep_ver.process(action, **user_known) # states in the state tracker are irrelevant
        ds_perm_res = False
        perm_action_params = get_new_param_mapping(user_known, {key: key for key in action_parameters[action]})
        perm_action_params = _drop_no_provided_optional_action_params(
            action_params=perm_action_params,
            signature=signature,
            no_provided_optional_params=no_provided_optional_params,
        )
        if missing_param_names: ds_perm_res = False
        elif func_dep_pass: ds_perm_res = getattr(domain_system_perm, action)(**perm_action_params)
        func_dep_pass = func_dep_pass and (ds_perm_res if isinstance(ds_perm_res, bool) else ds_perm_res[0])
        if action == user_goal:
            diagnostic_dependency_evaluator_before_ug = copy.deepcopy(diagnostic_dependency_evaluator)
        # call the domain to change the state tracker and verify
        if missing_param_names: dss_pass = False
        elif dss_pass and constr_values_fully_followed:
            action_may_change_database = _action_may_change_database(domain_str, action)
            raw_strict_action_result = getattr(domain_system_strict, action)(disable_addons=6, **action_params)
            strict_action_succeeded = (
                bool(raw_strict_action_result[0]) if isinstance(raw_strict_action_result, tuple)
                else bool(raw_strict_action_result)
            )
            if strict_action_succeeded:
                action_return_log.append((action, copy.deepcopy(raw_strict_action_result)))
            dss_pass = raw_strict_action_result
            if (
                strict_action_succeeded
                and action_may_change_database
                and replay_trace is not None
            ):
                database_after_action = domain_system_strict.evaluation_get_database()
                append_semantic_replay_trace(
                    replay_trace,
                    step_index=sequence_step_index,
                    action=action,
                    parameters=action_params,
                    result=raw_strict_action_result,
                    database=database_after_action,
                )
        if not dep_action_result_match: constr_action_succ_followed = constr_action_succ == (dss_pass[1] if isinstance(dss_pass, tuple) else dss_pass)
        if isinstance(dss_pass, tuple): dss_pass = dss_pass[0]
        # sanity and final result check
        if func_dep_pass != dss_pass and constr_values_fully_followed:
            error_str = f"func_dep_pass {func_dep_pass} dss_pass {dss_pass} constr_values_fully_followed {constr_values_fully_followed}"\
                + f"\naction {action} action_params {action_params}"
            raise VerifierDiscrepancy(f"discrepancy found between the domain system strict and the domain dependency verifier\n{error_str}")
        constr_values_fully_followed = constr_values_fully_followed and func_dep_follow_constr_values
        expected_actual_dep_perm_match = func_dep_pass == task_succ
        if not dep_action_result_match: expected_actual_dep_perm_match = func_dep_pass in (task_succ, constr_action_succ)
        if action == user_goal and expected_actual_dep_perm_match: user_goal_succ_verified = True
    # calculate the actual results, useful for diagnostics, after actions taken
    single_constrs_ordered = dfsgather_constr_singles_dep_list(act_def_dep_perms[user_goal])
    actual_results = {}
    diagnostic_user_known = copy.deepcopy(user_known)
    for param_name in no_provided_optional_params:
        diagnostic_user_known.pop(param_name, None)
    for key in single_constrs_ordered:
        hashed_key = canonical_dependency_identity(key)
        if not isinstance(hashed_key, tuple):
            raise ValueError(f"invalid single-constraint identity: {key!r}")
        if hashed_key in actual_results:
            continue
        dep_perm_single = dfsins_cl_cd_aid(orig_dep(hashed_key), act_def_deps, cl, act_innate_deps, cd, action_parameters)
        if is_emptyconstr(dep_perm_single): actual_result = 1
        else:
            diag_result = diagnostic_dependency_evaluator_before_ug._process(dep_perm_single, **diagnostic_user_known)
            actual_result = int(diag_result[0])
        actual_results[hashed_key] = actual_result
    display_results, ignored_constraints = propagate_short_circuit_display_results(act_def_dep_perms[user_goal], actual_results)
    # return the verification result and diagnostics, verification results has (target_result, actual_result) tuples as values
    verification_results = {
        hashed_key: (task_single.get(hashed_key, -1), display_results[hashed_key])
        for hashed_key in actual_results
    }
    if verification_results:
        constr_values_fully_followed = all(
            expected == actual
            for key, (expected, actual) in verification_results.items()
            if key not in ignored_constraints and expected != -1
        )
    if not dep_action_result_match:
        constr_action = tuple(("single", user_goal, dict_to_tuple({p: p for p in user_goal_params})))
        verification_results[constr_action] = (int(constr_action_succ), int(constr_action_succ == constr_action_succ_followed))
    # encoding the result and retrieving the final database, in the order from right to left
    results_encoded = (
        (int(constr_values_fully_followed) << 0) |
        (int(user_goal_succ_verified) << 1) |
        (int(constr_action_succ_followed) << 2)
    )
    final_database = domain_system_strict.evaluation_get_database()
    return results_encoded, final_database, verification_results, ignored_constraints, action_return_log
