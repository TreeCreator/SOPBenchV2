"""
Basic operations on dependencies and information gathering.
"""

from env.helpers.types import (
    EmptyConstr,
    Constr,
    HConstr,
    CombConstr,
    HCombConstr,
    Dep,
    HDep,
    C,
    D,
    DT,
    is_emptyconstr,
    is_constr,
    is_combconstr,
    is_c,
    constr,
    combconstr
)

import ast
import copy
import inspect
import json
import re
from argparse import ArgumentTypeError
from collections.abc import Callable
from functools import update_wrapper, wraps
from textwrap import dedent
from typing import Any, Literal, overload, Optional, Type, TypeAlias, TypeVar, Tuple, Union

T = TypeVar("T")
_IsInstanceArg = Union[Type[Any], Tuple[Type[Any], ...]]

R = TypeVar("R")
VALUE_PARAM_PREFIX = "value "
OPTIONAL_PARAM_PREFIX = "optional "


"""basic helper functions"""

def is_value_param_mapping(param_name: str) -> bool:
    return param_name.startswith(VALUE_PARAM_PREFIX)

def is_optional_param_mapping(param_name: str) -> bool:
    return param_name.startswith(OPTIONAL_PARAM_PREFIX)

def unwrap_optional_param_mapping(param_name: str) -> str:
    return param_name[len(OPTIONAL_PARAM_PREFIX):] if is_optional_param_mapping(param_name) else param_name

def dependency_mapping_user_param_name(param_name: str) -> str | None:
    if is_value_param_mapping(param_name): return None
    return unwrap_optional_param_mapping(param_name)

def dependency_mapping_prompt_value(param_value: Any) -> Any:
    if not isinstance(param_value, str):
        return param_value
    user_param_name = dependency_mapping_user_param_name(param_value)
    if user_param_name is not None:
        return user_param_name
    literal_text = re.sub(VALUE_PARAM_PREFIX, "", param_value, count=1).strip()
    try:
        return ast.literal_eval(literal_text)
    except (SyntaxError, ValueError):
        return literal_text

def resolve_param_mapping_value(all_input_kwargs: dict, param_name: str) -> Any:
    if is_value_param_mapping(param_name):
        return eval(re.sub(VALUE_PARAM_PREFIX, "", param_name))
    if is_optional_param_mapping(param_name):
        return all_input_kwargs.get(unwrap_optional_param_mapping(param_name))
    return all_input_kwargs[param_name]

def is_container_like(variable):
    """checks if the entered data is one of the basic container types: list, tuple, set, and dict"""
    return isinstance(variable, (list, tuple, set, dict))

def modify_prompt(prompt: str) -> str:
    """modifies a formatted prompt to strip and remove the new lines in between each line"""
    prompt = re.sub(r"\n\s\s\s\s", ' ', dedent(prompt.strip()))
    remove_nl_pos = [i for i in range(1, len(prompt)) if prompt[i] == '\n' and prompt[i-1] != '\n'] # new line positions we want to remove'
    prompt_modified = prompt[:remove_nl_pos[0]] if remove_nl_pos else prompt
    for i in range(1, len(remove_nl_pos)): prompt_modified += prompt[remove_nl_pos[i-1]+1:remove_nl_pos[i]]
    if remove_nl_pos and remove_nl_pos[-1] < len(prompt)-1: prompt_modified += prompt[remove_nl_pos[-1]+1:]
    return prompt_modified

def get_action_full_description(action_descriptions: dict, action_returns: dict, action_str: str) -> str:
    """combines the descriptions for the action and the return"""
    return f"{action_descriptions[action_str]} {action_returns[action_str]}"

def get_action_parameters(domain_system, domain_assistant) -> dict[str, set[str]]:
    """gets the action parameters for the actions of the domain"""
    list_action_name = [func for func in dir(domain_system)
        if callable(getattr(domain_system, func)) and not func.startswith("_")
            and not func.startswith("evaluation_") and not func.startswith("helper_")]
    action_parameters = {}
    for action_name in list_action_name:
        signature = inspect.signature(getattr(domain_system, action_name))
        action_params = {name for name, param in signature.parameters.items()
            if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
        if hasattr(domain_assistant, "action_params_user_not_needed")\
            and action_name in domain_assistant.action_params_user_not_needed:
            action_params -= set(domain_assistant.action_params_user_not_needed[action_name])
        action_parameters[action_name] = action_params
    return action_parameters

def call_safely(func: Callable[..., R], *args: Any, **kwargs: Any) -> R:
    """
    Call `func` with only the arguments it accepts.
    Extra kwargs will be filtered out.
    Supports positional args, keyword args, *args and **kwargs.
    """
    sig = inspect.signature(func, follow_wrapped=False)
    parameters = list(sig.parameters.values())
    # --- Handle positional args ---
    accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in parameters)
    if not accepts_varargs:
        # trim extra args if too many
        args = args[:len([p for p in parameters 
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)])]
    # --- Handle keyword args ---
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters)
    if not accepts_varkw:
        valid_keys = {p.name for p in parameters 
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
        kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
    # call the function
    return func(*args, **kwargs)

def parse_key_value_pairs(value: str) -> dict[str, str]:
    """
    Evalutes a string of key and value pairs as a dictionary. Mainly used for argument parsing.
    Exmaple: parse_key_value_pairs("a=1,b='x',c=None,d=[1,2],e={'k': 3},squig=bank,squig='bank'")
    """
    result: dict[str, str] = {}
    if not value.strip(): return result
    for pair in value.split(","):
        key, sep, val = pair.partition("=")
        if not sep: raise ArgumentTypeError(f"Invalid key=value pair: {pair!r}")
        key = key.strip()
        val = val.strip()
        if not key: raise ArgumentTypeError(f"Empty key in pair: {pair!r}")
        try:result[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError): result[key] = val
    return result


"""Pylance documentation tools"""

def copy_doc_from(source):
    def decorator(target):
        update_wrapper(
            target,
            source,
            assigned=("__doc__",),
            updated=(),
        )
        return target
    return decorator


"""basic dependency functions"""

# thrown when the domain logic should not have progressed to that point due to other constraints
class InvalidDomainState(Exception): pass

# thrown when an invalid dependency type is seen
class InvalidDependency(Exception): pass

# thrown when an invalid dependency type is seen
class InvalidConstraintOption(Exception): pass

# thrown when an unexpect type is found
class InvalidType(Exception): pass

@overload
def as_type(obj: Any, expected: Type[T]) -> T: ...
@overload
def as_type(obj: Any, expected: _IsInstanceArg) -> Any: ...
def as_type(obj: Any, expected: _IsInstanceArg) -> Any:
    """Ensure obj is an instance of `expected` (or one of the types in the tuple). Raises InvalidType if not."""
    if not isinstance(obj, expected):
        if isinstance(expected, tuple): names = ", ".join(getattr(t, "__name__", str(t)) for t in expected)
        else: names = getattr(expected, "__name__", str(expected))
        raise InvalidType(f"Expected type(s): {names}; got {type(obj).__name__}")
    return obj

def constraint_name_is_negated(constr_name: str) -> bool:
    return constr_name.startswith("not ")

def strip_leading_not(constr_name: str) -> str:
    return (
        constr_name.removeprefix("not ")
        if constraint_name_is_negated(constr_name)
        else constr_name
    )

# inverses the string of the single constraint
def inv_constr(constr_str: str) -> str:
    if constraint_name_is_negated(constr_str):
        return strip_leading_not(constr_str)
    return f"not {constr_str}"

# recursively inverses the dependency, basically DeMorgan's Law; special case "chain", where we only flip the last element
@overload
def inv_dep(dep: EmptyConstr, cl_handle: bool = False, deepcopy: bool = True) -> EmptyConstr: ...
@overload
def inv_dep(dep: Constr, cl_handle: bool = False, deepcopy: bool = True) -> Constr: ...
@overload
def inv_dep(dep: HConstr, cl_handle: bool = False, deepcopy: bool = True) -> HConstr: ...
@overload
def inv_dep(dep: CombConstr, cl_handle: bool = False, deepcopy: bool = True) -> CombConstr: ...
@overload
def inv_dep(dep: HCombConstr, cl_handle: bool = False, deepcopy: bool = True) -> HCombConstr: ...
def inv_dep(dep: D, cl_handle: bool = False, deepcopy: bool = True) -> D:
    if is_emptyconstr(dep):
        if isinstance(dep, bool): return not dep
        return dep
    if is_c(dep): return constr(inv_constr(dep[1]), copy.deepcopy(dep[2]) if deepcopy else dep[2])
    dep_type = ""
    @overload
    def get_dep_parts(dep_parts: list[Dep], cl_handle:bool) -> list[Dep]: ...
    @overload
    def get_dep_parts(dep_parts: tuple[HDep, ...], cl_handle:bool) -> tuple[HDep, ...]: ...
    def get_dep_parts(dep_parts: list[Dep] | tuple[HDep, ...], cl_handle:bool) -> list[Dep] | tuple[HDep, ...]:
        dep_parts_struct = list if isinstance(dep_parts, list) else tuple
        new_dep_parts = dep_parts_struct(inv_dep(ele, cl_handle) for ele in dep_parts) if not cl_handle\
            else dep_parts_struct(dep_parts[i] if i < len(dep_parts)-1 else inv_dep(dep_parts[i], cl_handle) for i in range(len(dep_parts)))
        return new_dep_parts
    match dep[0]:
        case "and" | "or": dep_type = "or" if dep[0] == "and" else "and"
        case "chain" | "gate": dep_type = "gate" if dep[0] == "chain" else "chain"
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    list_dep = get_dep_parts(dep[1], cl_handle)
    return combconstr(dep_type, list_dep)

def sorted_deps(deps: list[DT]) -> list[DT]:
    """Sorts deps in this order: `None`, `True`, `False`, `single`, `and`, `or`, `chain`, `gate`."""
    order: dict[object, int] = {
        None: 0,
        True: 1,
        False: 2,
        (): 3,
        "single": 4,
        "and": 5,
        "or": 6,
        "chain": 7,
        "gate": 8,
    }
    def dep_sort_key(dep: Dep | HDep) -> int:
        if is_emptyconstr(dep): return order[dep]
        return order[dep[0]]
    return sorted(deps, key=dep_sort_key)

@overload
def remove_not_from_single(single: EmptyConstr) -> EmptyConstr: ...
@overload
def remove_not_from_single(single: Constr) -> Constr: ...
@overload
def remove_not_from_single(single: HConstr) -> HConstr: ...
def remove_not_from_single(single: C | EmptyConstr) -> C | EmptyConstr:
    if is_emptyconstr(single): return single
    return constr(inv_constr(single[1]), single[2])

# replace the keys of d1 in the values of d2 with the values of d1: d2[key] = d1[d2[key]]
def get_new_param_mapping(d1:dict, d2:dict)->dict:
    d = copy.deepcopy(d2)
    for key in d:
        if is_optional_param_mapping(d[key]):
            d[key] = d1.get(unwrap_optional_param_mapping(d[key]))
        elif d[key] in d1: d[key] = d1[d[key]]
    return d

def replace_param_mapping(
    param_mapping: Optional[dict[str, str]],
    params: Optional[dict[str, str]],
) -> Optional[dict[str, str]]:
    if not param_mapping:
        return None
    if not params:
        return copy.deepcopy(param_mapping)
    params_new = copy.deepcopy(param_mapping)
    for key in params_new:
        if is_optional_param_mapping(params_new[key]):
            param_name = unwrap_optional_param_mapping(params_new[key])
            if param_name in params:
                params_new[key] = OPTIONAL_PARAM_PREFIX + params[param_name]
        elif params_new[key] in params:
            params_new[key] = params[params_new[key]]
    return params_new if params_new else None

# returns a set of single constraints, removing a leading "not"
def dfsgather_constr_singles_dep_set(dep: Dep, deepcopy: bool = True) -> set[HConstr]:
    constr_set: set[HConstr] = set()
    if is_emptyconstr(dep): return constr_set
    match dep[0]:
        case "single":
            constr_set = {
                (
                    dep[0],
                    strip_leading_not(dep[1]),
                    dict_to_tuple(
                        copy.deepcopy(dep[2]) if deepcopy else dep[2]
                    ),
                )
            }
        case "and" | "or" | "chain" | "gate":
            for ele in dep[1]: constr_set = constr_set | dfsgather_constr_singles_dep_set(ele)
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return constr_set

# returns a list of single constraints, preserving order and leading-negation identity
def dfsgather_constr_singles_dep_list_recur(dep: Dep, deepcopy: bool = True) -> tuple[list[Constr], set[HConstr]]:
    constr_list: list[Constr] = []
    constr_set: set[HConstr] = set()
    if is_emptyconstr(dep): return constr_list, constr_set
    match dep[0]:
        case "single":
            constr_name = strip_leading_not(dep[1])
            constr_args = copy.deepcopy(dep[2]) if deepcopy else dep[2]
            constr_list = [(dep[0], constr_name, constr_args)]
            constr_set = {(dep[0], constr_name, dict_to_tuple(constr_args))}
        case "and" | "or" | "chain" | "gate":
            for ele in dep[1]:
                constr_list_part, constr_set_part = dfsgather_constr_singles_dep_list_recur(ele, deepcopy)
                constr_set_part_new = constr_set_part - constr_set
                constr_list = constr_list + [elem for elem in constr_list_part if hashable_dep(elem) in constr_set_part_new]
                constr_set |= constr_set_part_new
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return constr_list, constr_set
@wraps(dfsgather_constr_singles_dep_list_recur)
def dfsgather_constr_singles_dep_list(dep: Dep, deepcopy: bool = True) -> list[Constr]:
    constr_list, _ = dfsgather_constr_singles_dep_list_recur(dep, deepcopy)
    return constr_list

# dfs gather the parameter values in a dependency
def dfsgather_param_names_dep(dep: Dep) -> set[str]:
    params_set = set()
    if is_emptyconstr(dep): return params_set
    match dep[0]:
        case "single":
            if dep[2]:
                params_set = set(
                    unwrap_optional_param_mapping(ele)
                    for ele in dep[2].values()
                    if not is_value_param_mapping(ele)
                )
        case "and" | "or" | "chain" | "gate":
            for ele in dep[1]: params_set = params_set | dfsgather_param_names_dep(ele)
        case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
    return params_set

# gather the constraint singles of the entire domain
def dfsgather_domain_constr_singles(aid:dict, ard:dict, acd:dict)->set[tuple]:
    domain_constr_set = set()
    for action in aid:
        temp_set = dfsgather_constr_singles_dep_set(aid[action])
        if temp_set: domain_constr_set |= temp_set
    for action in ard:
        temp_set = dfsgather_constr_singles_dep_set(ard[action])
        if temp_set: domain_constr_set |= temp_set
    for action in acd:
        if not acd[action]: continue
        elif isinstance(acd[action], tuple):
            domain_constr_set |= dfsgather_constr_singles_dep_set(acd[action])
            continue
        for dep in acd[action]: domain_constr_set |= dfsgather_constr_singles_dep_set(dep)
    return domain_constr_set


"""hashing values"""

@overload
def dict_to_tuple(dic: None, deepcopy: bool = True) -> None: ...
@overload
def dict_to_tuple(dic: dict, deepcopy: bool = True) -> tuple: ...
def dict_to_tuple(dic: dict | None, deepcopy: bool = True) -> tuple | None:
    """Turns a dict into a hashable tuple."""
    if dic is None: return None
    if not dic: return ()
    if deepcopy: dic = copy.deepcopy(dic)
    sorted_items = sorted(dic.items(), key=lambda item: repr(item[0]))
    dep_params_list = []
    for dict_item in sorted_items: dep_params_list.extend(dict_item)
    return tuple(dep_params_list) if dep_params_list else None

def tuple_to_dict(tup: tuple | None, deepcopy: bool = True) -> dict | None:
    """Turns a hashed tuple into a dict."""
    if tup is None: return None
    if not tup: return {}
    return {tup[i]: tup[i+1] if not deepcopy else copy.deepcopy(tup[i+1]) for i in range(0, len(tup)-1, 2)}

FrozenValueType: TypeAlias = Literal["dict", "list", "tuple", "set", "value"]
FrozenValue: TypeAlias = tuple[FrozenValueType, Any]

def freeze_value(value: Any) -> FrozenValue:
    """Converts argument values into hashable tagged values for grouping. Assuming `value` is a basic type, does not hash objects."""
    if isinstance(value, dict):
        # done in this format: FrozenDictValue: TypeAlias = tuple[tuple[Any, "FrozenValue"], ...]
        return "dict", tuple((key, freeze_value(val)) for key, val in sorted(value.items(), key=lambda item: repr(item[0])))
    if isinstance(value, list) or isinstance(value, tuple):
        value_type: FrozenValueType = "list" if isinstance(value, list) else "tuple"
        return value_type, tuple(freeze_value(ele) for ele in value)
    if isinstance(value, set):
        return "set", tuple(sorted((freeze_value(ele) for ele in value), key=repr))
    return "value", value

def unfreeze_value(frozen_value: FrozenValue) -> Any:
    """Converts frozen tagged values back into regular basic Python values."""
    value_type, value = frozen_value
    if value_type == "dict": return {key: unfreeze_value(val) for key, val in value}
    if value_type == "list": return [unfreeze_value(ele) for ele in value]
    if value_type == "tuple": return tuple(unfreeze_value(ele) for ele in value)
    if value_type == "set": return {unfreeze_value(ele) for ele in value}
    if value_type == "value": return value
    raise ValueError(f"Unknown frozen value type: {value_type}")


"""conversion of dep to hashable dep, and vice versa"""

# turns a constraint into a hashable tuple
@overload
def hashable_dep(dep: EmptyConstr, deepcopy: bool = True) -> EmptyConstr: ...
@overload
def hashable_dep(dep: Constr, deepcopy: bool = True) -> HConstr: ...
@overload
def hashable_dep(dep: CombConstr, deepcopy: bool = True) -> HCombConstr: ...
def hashable_dep(dep: Dep, deepcopy: bool = True) -> HDep:
    if is_emptyconstr(dep): return dep
    if deepcopy: dep = copy.deepcopy(dep)
    if is_constr(dep): return ("single", dep[1], dict_to_tuple(dep[2]))
    if not is_combconstr(dep): raise InvalidDependency(f"invalid dependency: {dep}")
    dep_list: list[HDep] = []
    for ele_dep in dep[1]:
        hashed_ele_dep = hashable_dep(ele_dep)
        if not is_emptyconstr(hashed_ele_dep): dep_list.append(hashed_ele_dep)
    if dep[0] in ["and", "or"]: dep_list = sorted_deps(dep_list)
    return (dep[0], tuple(dep_list))

# turns a hashable constraint into its original state
@overload
def orig_dep(dep: EmptyConstr, deepcopy: bool = True) -> EmptyConstr: ...
@overload
def orig_dep(dep: HConstr, deepcopy: bool = True) -> Constr: ...
@overload
def orig_dep(dep: HCombConstr, deepcopy: bool = True) -> CombConstr: ...
def orig_dep(dep: HDep, deepcopy: bool = True) -> Dep:
    if is_emptyconstr(dep): return dep
    if deepcopy: dep = copy.deepcopy(dep)
    if is_constr(dep): return ("single", dep[1], tuple_to_dict(dep[2]))
    if is_combconstr(dep): return (dep[0], [orig_dep(ele_dep) for ele_dep in dep[1]])
    raise InvalidDependency(f"invalid dependency: {dep}")

# turns a node into a hashable node
@overload
def hashable_node(node: None, deepcopy: bool = True) -> None: ...
@overload
def hashable_node(node: tuple, deepcopy: bool = True) -> tuple: ...
def hashable_node(node: Optional[tuple], deepcopy: bool = True) -> Optional[tuple]:
    if not node: return None
    if deepcopy: node = copy.deepcopy(node)
    return (node[0], dict_to_tuple(node[1]))

# turns a hashable node into its original state
@overload
def orig_node(node: None | tuple[()], deepcopy: bool = True) -> None: ...
@overload
def orig_node(node: tuple, deepcopy: bool = True) -> tuple: ...
def orig_node(node: Optional[tuple], deepcopy: bool = True) -> Optional[tuple]:
    if not node: return None
    if deepcopy: node = copy.deepcopy(node)
    return (node[0], tuple_to_dict(node[1]))

# recursively goes into the json list dep to convert it into a python tuple dep
def convert_dep_jlist_to_ptuple(dep: Optional[list]) -> Optional[tuple]:
    # basic case
    if not dep: return None
    if dep[0] == "single": return tuple(dep)
    # recursive case
    for i in range(len(dep[1])): dep[1][i] = convert_dep_jlist_to_ptuple(dep[1][i])
    return tuple(dep)

# converts the json string dictionary keys into python tuple dictionary keys
def convert_task_jkstr_to_pktuple(task: dict[str, int]) -> dict[tuple, int]:
    task_converted = {}
    for key in task:
        # extract the constraint parameters
        tuple_key = eval(key)
        tuple_key_params = tuple_key[2]
        # sort the parameters
        pairs = list(zip(tuple_key_params[0::2], tuple_key_params[1::2]))   # [(a1,b1), (a2,b2), ...]
        pairs.sort(key=lambda p: p[0])                                      # sort by first element of each pair
        tuple_key_params_sorted = tuple(x for pair in pairs for x in pair)  # assemble the params as a tuple
        # reassumble the constraint
        tuple_key_new = (*tuple_key[:2], tuple_key_params_sorted)
        task_converted[tuple_key_new] = task[key]
    return task_converted


"""converting hashed dependencies into string keys"""

TUPLE_KEY_PREFIX = "__tuple_key__:"

def encode_json_safe_value(value: Any) -> Any:
    """
    Encode values into JSON-safe structures.

    This handles nested tuples, lists, dictionaries, and sets.
    Tuple values are encoded with type metadata so they can be restored later.
    """
    if isinstance(value, tuple):
        return {
            "__type__": "tuple",
            "items": [encode_json_safe_value(item) for item in value],
        }
    if isinstance(value, list):
        return [encode_json_safe_value(item) for item in value]
    if isinstance(value, dict):
        return encode_tuple_keys(value)
    if isinstance(value, set):
        return {
            "__type__": "set",
            "items": [encode_json_safe_value(item) for item in value],
        }
    return value

def encode_key(key: Any) -> Any:
    """
    Encode dictionary keys.

    Tuple keys are converted into tagged strings.
    Non-tuple keys are left unchanged.
    """
    if isinstance(key, tuple):
        encoded_key = encode_json_safe_value(key)
        return TUPLE_KEY_PREFIX + json.dumps(
            encoded_key,
            separators=(",", ":"),
            sort_keys=True,
        )
    return key

def encode_tuple_keys(obj: Any) -> Any:
    """
    Recursively encode tuple dictionary keys into JSON-safe strings.

    Also handles nested tuples inside tuple keys.
    """
    if isinstance(obj, dict):
        return {
            encode_key(key): encode_json_safe_value(value)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [encode_json_safe_value(item) for item in obj]
    if isinstance(obj, tuple):
        return encode_json_safe_value(obj)
    if isinstance(obj, set):
        return encode_json_safe_value(obj)
    return obj

def decode_json_safe_value(value: Any) -> Any:
    """
    Decode values that were encoded by encode_json_safe_value.
    """
    if isinstance(value, dict):
        if value.get("__type__") == "tuple":
            return tuple(decode_json_safe_value(item) for item in value["items"])
        if value.get("__type__") == "set":
            return set(decode_json_safe_value(item) for item in value["items"])
        return decode_tuple_keys(value)
    if isinstance(value, list):
        return [decode_json_safe_value(item) for item in value]
    return value

def decode_key(key: Any) -> Any:
    """
    Decode tagged tuple keys back into tuples.
    """
    if not isinstance(key, str):
        return key
    if not key.startswith(TUPLE_KEY_PREFIX):
        return key
    raw = key.removeprefix(TUPLE_KEY_PREFIX)
    encoded_key = json.loads(raw)
    return decode_json_safe_value(encoded_key)

def decode_tuple_keys(obj: Any) -> Any:
    """
    Recursively decode encoded tuple dictionary keys.
    """
    if isinstance(obj, dict):
        return {
            decode_key(key): decode_json_safe_value(value)
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [decode_json_safe_value(item) for item in obj]
    return obj


"""option selection"""

def check_options(options: int, bit_pos_from_right: int) -> bool:
    """check if the bit at bit_position from the right (0-indexed) is set"""
    return bool((options >> bit_pos_from_right) & 1)

def store_options(options: int, bit_pos_from_right: int, value: int) -> int:
    """store the bit at bit_position from the right (0-indexed)"""
    if value not in (0, 1): raise ValueError("value must be 0 or 1")
    mask = 1 << bit_pos_from_right
    return (options | mask) if value else (options & ~mask)

class OptionChecker:
    """
    Acts as a options menu for selecting various choices and features.
    Primarily returns true if certain features are turned on or off.
    Tracks the options in a bitwise fashion from the leftmost bit to the rightmost bit.
    Option 0 means none of the options or features was chosen.
    """
    def __init__(self, max_value:int=1, options_chosen:int=0):
        self.max_value = max_value
        self.bit_width = abs(max_value).bit_length()
        self.options_chosen = options_chosen
    # helper functions
    def _check_least_significant_bit(self, bit_pos_from_right:int)->bool:
        """check if the bit at bit_position from the right (0-indexed) is set"""
        return bool((self.options_chosen >> bit_pos_from_right) & 1)
    def _bits_included(self, a:int, b:int)->bool:
        """Return True if all bits set in `a` are also set in `b`. & is a bitwise AND."""
        return (a & b) == a
    # option selection operations
    def set_options_chosen(self, options_chosen:int=0): self.options_chosen = options_chosen
    def check_option(self, option:int)->bool:
        """Checks if a specific option was selected. "option" is bit position from the left."""
        pos_from_right = self.bit_width - option - 1
        return self._check_least_significant_bit(pos_from_right)
    def check_options(self, options_intvalue:int)->bool:
        """
        Checks if a set of options were chosen.
        options_value is the sum of the integer values the each option bit, least significant bit is the rightmost bit.
        """
        return self._bits_included(options_intvalue, self.options_chosen)
    def check_only_option(self, option:int)->bool:
        """Checks if only this integer option is selected."""
        return option == self.options_chosen
    def get_options_chosen(self)->int: return self.options_chosen
