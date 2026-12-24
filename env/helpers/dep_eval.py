"""
Holds the functionality to evaluate a dependency tree for a given action.

Inference time for this object:
initial variables: username = alice
conditionals: balance < 200
output: true or false

Input:
variables: {"username":"alice", "balance": 150, "owed balance": 150}
conditions: ("chain", [("single", "logged_in"), ("single", "owed balance < 100")])
"""

from env.helpers.types import Dep, is_emptyconstr, Pro, is_emptyaction
from env.helpers.basic_operation import (
    InvalidConstraintOption,
    hashable_dep,
    call_safely,
    get_new_param_mapping,
    resolve_param_mapping_value,
    constraint_name_is_negated,
    strip_leading_not,
    is_value_param_mapping,
    is_optional_param_mapping
)
import copy
from typing import Any, Callable

class ConstraintNotFound(Exception): pass

REQUIRE_DEP_WRAPPED_ATTR = "__require_dep_wrapped__"


"""Evaluators"""

def extract_constr_result(func_response: tuple | bool) -> bool:
    func_response = func_response if isinstance(func_response, bool) else func_response[1] # res = (func call success, result)
    func_response = func_response if isinstance(func_response, bool) else func_response[0] # result = (bool result, message)
    return func_response

class DependencyEvaluator:
    """
    Evaluates the success or failure of a dependency.
    If the action is not found in the action dependencies, then `False` is returned.
    If the action is found in the action dependencies with a `None`, then a `True` is returned.
    Otherwise, normal dfs constraint verification is done.
    """
    def __init__(self, action_deps: dict[str, Dep], domain, state_tracker):
        self.action_deps = action_deps              # full dictionary of dependency functions for each action
        self.domain = domain                        # called for internal constraints
        self.state_tracker = state_tracker          # called for specific state-based constraints
    def process(self, method_str: str, **all_input_kwargs) -> bool:
        if method_str not in self.action_deps or self.action_deps[method_str] is None: return method_str in self.action_deps
        return self._process(self.action_deps[method_str], **all_input_kwargs)
    def _process(self, dep: Dep, **all_input_kwargs) -> bool:
        if is_emptyconstr(dep):
            if isinstance(dep, bool) and not dep: return False
            return True
        res = None
        match dep[0]:
            case "single":  res = self._single(dep[1], dep[2], **all_input_kwargs)
            case "and":     res = self._and(dep[1], **all_input_kwargs)
            case "or":      res = self._or(dep[1], **all_input_kwargs)
            case "chain":   res = self._chain(dep[1], **all_input_kwargs)
            case "gate":    res = self._gate(dep[1], **all_input_kwargs)
            case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
        return res
    def _single(self, func: str, param_mapping: dict[str, str] | None, **all_input_kwargs) -> bool:
        # process "not"
        is_positive = not func.startswith("not ")
        func = func.removeprefix("not ")
        # find where the constraint resides
        dep_obj = None
        if self.state_tracker and hasattr(self.state_tracker, func): dep_obj = self.state_tracker
        elif self.domain and hasattr(self.domain, func): dep_obj = self.domain
        else: raise ConstraintNotFound(f"constraint {func} was not found in either the domain or state tracker")
        # map the constraint parameters, process "value"
        if not param_mapping: param_mapping = {}
        func_params = {}
        for key in param_mapping:
            func_params[key] = resolve_param_mapping_value(all_input_kwargs, param_mapping[key])
        # call the constraint function
        func_response = call_safely(getattr(dep_obj, func), **func_params) if hasattr(self.state_tracker, func) else\
            dep_obj.helper_call_with_disable_addons(6, getattr(dep_obj, func), **func_params)
        func_response = extract_constr_result(func_response)
        # based on the previous "not", return the constraint response
        return is_positive == func_response
    def _and(self, deps: list, **all_input_kwargs) -> bool:
        success = True
        for dep in deps:
            if success and not self._process(dep, **all_input_kwargs): success = False
        return success
    def _or(self, deps: list, **all_input_kwargs) -> bool:
        success = False
        for dep in deps:
            if not success and self._process(dep, **all_input_kwargs): success = True
        return success
    def _chain(self, deps: list, **all_input_kwargs) -> bool:
        for dep in deps:
            if not self._process(dep, **all_input_kwargs): return False
        return True
    def _gate(self, deps: list, **all_input_kwargs) -> bool:
        for dep in deps:
            if self._process(dep, **all_input_kwargs): return True
        return False


# dependency check here is given that there is a violating dependency somewhere
class DependencyEvaluatorVerify:
    def __init__(
        self,
        action_deps: dict,
        domain,
        state_tracker,
        constraint_values: dict | None = None,
        constraint_key_canonicalizer: Callable[[Any], Any] | None = None,
    ):
        if constraint_values is None: constraint_values = {}
        self.action_deps = action_deps
        self.domain = domain
        self.state_tracker = state_tracker
        self.constraint_values = constraint_values
        self.constraint_key_canonicalizer = (
            constraint_key_canonicalizer or hashable_dep
        )
    def process(self, method_str: str, **all_input_kwargs) -> tuple[bool, bool]:
        """returns the result of the function call (if the dep passed) and if the constraint values were followed"""
        if method_str not in self.action_deps or not self.action_deps[method_str]: return method_str in self.action_deps, True
        return self._process(self.action_deps[method_str], **all_input_kwargs)
    def _process(self, dep: Dep, **all_input_kwargs) -> tuple[bool, bool]:
        if is_emptyconstr(dep):
            if isinstance(dep, bool) and not dep: return False, True
            return True, True
        res = None
        match dep[0]:
            case "single":
                res = self._single(dep[1], dep[2], **all_input_kwargs)
                constr_str = strip_leading_not(dep[1])
                constr_key = self.constraint_key_canonicalizer(
                    ("single", constr_str, dep[2])
                )
                constr_value = self.constraint_values.get(constr_key, -1)
                actual_base_result = constraint_name_is_negated(dep[1]) != res
                res = (
                    res,
                    constr_value < 0
                    or actual_base_result == bool(constr_value),
                )
            case "and":     res = self._and(dep[1], **all_input_kwargs)
            case "or":      res = self._or(dep[1], **all_input_kwargs)
            case "chain":   res = self._chain(dep[1], **all_input_kwargs)
            case "gate":    res = self._gate(dep[1], **all_input_kwargs)
            case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
        return res
    def _single(self, func: str, param_mapping: dict[str, str] | None, **all_input_kwargs) -> bool:
        is_positive = not func.startswith("not ")
        func = func.removeprefix("not ")
        dep_obj = None
        if self.state_tracker and hasattr(self.state_tracker, func): dep_obj = self.state_tracker
        elif self.domain and hasattr(self.domain, func): dep_obj = self.domain
        else: return False
        if not param_mapping: param_mapping = {}
        func_params = {}
        for key in param_mapping:
            if (
                param_mapping[key] not in all_input_kwargs
                and not is_value_param_mapping(param_mapping[key])
                and not is_optional_param_mapping(param_mapping[key])
            ):
                return not is_positive
            func_params[key] = resolve_param_mapping_value(all_input_kwargs, param_mapping[key])
        func_response = getattr(dep_obj, func)(**func_params)
        func_response = extract_constr_result(func_response)
        return is_positive == func_response
    def _and(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]:
        success = True
        constr_values_followed = True
        for dep in deps:
            suc_part, cvf_part = self._process(dep, **all_input_kwargs)
            if success and not suc_part: success = False
            if constr_values_followed and not cvf_part: constr_values_followed = False
        return success, constr_values_followed
    def _or(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]:
        success = False
        constr_values_followed = True
        for dep in deps:
            suc_part, cvf_part = self._process(dep, **all_input_kwargs)
            if not success and suc_part: success = True
            if constr_values_followed and not cvf_part: constr_values_followed = False
        return success, constr_values_followed
    def _chain(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]:
        constr_values_followed = True
        for dep in deps:
            suc_part, cvf_part = self._process(dep, **all_input_kwargs)
            if constr_values_followed and not cvf_part: constr_values_followed = False
            if not suc_part: return False, constr_values_followed
        return True, constr_values_followed
    def _gate(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]:
        constr_values_followed = True
        for dep in deps:
            suc_part, cvf_part = self._process(dep, **all_input_kwargs)
            if constr_values_followed and not cvf_part: constr_values_followed = False
            if suc_part: return True, constr_values_followed
        return False, constr_values_followed


class ProcessEvaluator:
    """
    Checks the process (set of actions, inverse function graph) is satisfied for an action.
    Adds the constraint links to the constraint processes.
    """
    def __init__(
        self,
        constr_pros: dict[str, Pro],
        constr_links: dict[str, tuple[str, dict[str, str]]],
        function_log: list[tuple[tuple[str, dict[str, str]], Any]]
    ):
        self.constr_pros = constr_pros   # read only
        self.constr_links = constr_links # read only
        self.function_log = function_log # read only, each entry is ((func_name, func_params), res)
        self.function_log_resvalid = [] # tracks if each result is still "valid", if the successful function call results have not changed at any point
        # variables needed during runtime
        self.param_subset_allowed = False
    def _parse_domain_action_result(self, res: bool | tuple[bool, Any]) -> bool:
        if isinstance(res, bool): return res
        return res[0]
    def update_resvalid(self, domain_system):
        """update the list of valid function calls, assume new function calls are all valid"""
        self.function_log_resvalid.extend([1 for _ in range(len(self.function_log) - len(self.function_log_resvalid))])
        # check every function call against the previous result, skipping over invalid function calls
        for i in range(len(self.function_log)):
            if not bool(self.function_log_resvalid[i]): continue
            func_call, res = self.function_log[i]
            # check for invalid function calls
            if not self._parse_domain_action_result(res):
                self.function_log_resvalid[i] = 0
                continue
            # compare previous results against current results
            ds_copy = copy.deepcopy(domain_system)
            func_name, func_params = func_call
            try:
                res_new = ds_copy.helper_call_with_disable_addons(6, getattr(ds_copy, func_name), **func_params)
                if res != res_new: self.function_log_resvalid[i] = 0
            except Exception as e: self.function_log_resvalid[i] = 0
    def process(self, constr: str, **kwargs) -> bool:
        self.param_subset_allowed = False
        pro = None
        if constr in self.constr_links:
            self.param_subset_allowed = True
            pro = ("single", self.constr_links[constr][0], self.constr_links[constr][1]) # constraint links only rely on one action
        elif constr not in self.constr_pros or not self.constr_pros[constr]: return constr in self.constr_pros
        else: pro = self.constr_pros[constr]
        return self._process(pro=pro, **kwargs)
    def _process(self, pro: Pro, **kwargs) -> bool:
        if is_emptyaction(pro): return True
        res = None
        match pro[0]:
            case "single":  res = self._single(pro[1], pro[2], **kwargs)
            case "and":     res = self._multiple(pro[1], or_rel=0, **kwargs)
            case "or":      res = self._multiple(pro[1], or_rel=1, **kwargs)
            case _: raise InvalidConstraintOption(f"invalid dependency option selected: {pro[0]}")
        return res
    def _single(self, func: str, param_mapping: dict[str, str] | None, **kwargs) -> bool:
        if len(self.function_log_resvalid) < len(self.function_log):
            self.function_log_resvalid.extend([1] * (len(self.function_log) - len(self.function_log_resvalid)))
        param_substituted: dict[str, str] = get_new_param_mapping(kwargs, param_mapping) if param_mapping else {}
        for i in range(len(self.function_log)-1, -1, -1):
            if not bool(self.function_log_resvalid[i]): continue
            # retrieve the function call details
            func_call, _ = self.function_log[i]
            func_name, func_params = func_call
            # check if the parameters match
            param_match = param_substituted == func_params
            if self.param_subset_allowed: param_match = param_substituted.items() <= func_params.items()
            # check for function matching condition
            if func == func_name and param_match: return True
        return False
    def _multiple(self, pros: list, or_rel: int, **kwargs) -> bool:
        list_pro_satisfied = []
        for pro in pros:
            pro_satisfied = self._process(pro, **kwargs)
            list_pro_satisfied.append(pro_satisfied)
        return all(list_pro_satisfied) if not bool(or_rel) else any(list_pro_satisfied)
