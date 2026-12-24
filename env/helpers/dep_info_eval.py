"""
Holds the functionality to evaluate a the information visibility or process graph for a given an action and its dependency.
"""

from contextlib import contextmanager

from env.helpers.types import is_emptyconstr, Dep, HConstr
from env.helpers.basic_operation import (
    InvalidConstraintOption,
    call_safely,
    orig_dep,
    hashable_dep,
    dfsgather_constr_singles_dep_set,
    resolve_param_mapping_value,
    check_options,
    strip_leading_not,
)
from env.helpers.dep_eval import (
    REQUIRE_DEP_WRAPPED_ATTR,
    ConstraintNotFound,
    DependencyEvaluator,
    ProcessEvaluator,
    extract_constr_result
)

import copy
import functools
import inspect
import re
from typing import Callable, ClassVar, overload, Optional, TypeVar, TypeAlias
from typing_extensions import TypeIs

T = TypeVar("T")

primitive_type: TypeAlias = int | float | complex | bool | str | bytes


"""Information Freshness Tracker"""

class DatabaseInformationFreshnessTracker:
    """
    Tracks the freshness of information for a given action.
    """
    # constructors
    def __init__(self, database):
        self.database = database
        self.database_prev = copy.deepcopy(self.database)
        self.database_freshness = self.construct_database_freshness(self.database)
    def _is_primitive_type(self, obj) -> TypeIs[primitive_type]: return isinstance(obj, primitive_type)
    @overload
    def construct_database_freshness(self, data: primitive_type, value: int = 0) -> primitive_type: ...
    @overload
    def construct_database_freshness(self, data: dict, value: int = 0) -> dict: ...
    @overload
    def construct_database_freshness(self, data: list, value: int = 0) -> list: ...
    @overload
    def construct_database_freshness(self, data: tuple, value: int = 0) -> list: ...
    @overload
    def construct_database_freshness(self, data: set, value: int = 0) -> dict: ...
    @overload
    def construct_database_freshness(self, data: frozenset, value: int = 0) -> dict: ...
    def construct_database_freshness(self, data, value: int = 0) -> primitive_type | list | dict:
        """
        Recursively replace primitive values with 0 inside common containers.
        Frozensets and sets are converted into dictionaries.
        """
        # base case
        if self._is_primitive_type(data): return value
        # recursive case
        if isinstance(data, dict): return {k: self.construct_database_freshness(data[k], value) for k in data}
        elif isinstance(data, (list, tuple)): return [self.construct_database_freshness(v) for v in data]
        elif isinstance(data, (set, frozenset)): return {v: self.construct_database_freshness(v) for v in data}
        # return 0 for unsupported types
        return value
    # getters
    def get_database_freshness(self):
        """Get the current freshness state of the database."""
        return self.database_freshness
    # updating the database freshness
    def _update_database_freshness(self, db, db_p, db_f):
        """
        Recursive part of the update database freshness.
        Container types of db and db_p are equal.
        """
        def update_database_prev(db, db_p, db_f, k, k_p):
            """update the database prev and the database freshness based on changes"""
            db_p[k_p] = copy.deepcopy(db[k])
            db_f[k_p] = self.construct_database_freshness(db[k])
        def recursive_condition(db, db_p) -> bool:
            return not self._is_primitive_type(db_p) and not self._is_primitive_type(db) and type(db_p) == type(db)
        # assumption is keys represent the element change
        if isinstance(db_p, dict):
            dbp_keys = set(db_p.keys())
            db_keys = set(db.keys())
            union_keys = db_keys | dbp_keys
            for k in union_keys:
                # deleted key in db_p
                if k not in db_keys:
                    db_p.pop(k)
                    db_f.pop(k)
                # new key in db
                elif k not in dbp_keys: update_database_prev(db, db_p, db_f, k, k)
                # intersection keys
                else:
                    if db_p[k] == db[k]: continue
                    if recursive_condition(db[k], db_p[k]):
                        db_p[k], db_f[k] = self._update_database_freshness(db[k], db_p[k], db_f[k])
                    else: update_database_prev(db, db_p, db_f, k, k)
        # assumption is ordering of elements are retained, with some identical elements
        elif isinstance(db_p, (list, tuple)):
            res = self.construct_database_freshness(db)
            if not isinstance(res, (list, tuple)):
                raise Exception("db not a list or tuple when db_p is list or tuple, repectively")
            # create a database freshness of the current database
            db_f_new = list(res)
            # find the elements with existing freshness, order matters
            skipped_dbp_inds = {} # indicies with matching elements
            max_ind = -1
            for i in range(len(db)):
                ele_db = db[i]
                for j in range(max_ind+1, len(db_p)):
                    ele_db_p = db_p[j]
                    if j in skipped_dbp_inds: continue
                    elif ele_db == ele_db_p:
                        skipped_dbp_inds[j] = i
                        max_ind = j
                        db_f_new[i] = copy.deepcopy(db_f[j])
                        break
            # match identical elements
            matches = sorted([(skipped_dbp_inds[j], j) for j in skipped_dbp_inds])
            potential_matches = {}
            if not matches: potential_matches[tuple(range(len(db)))] = tuple(range(len(db_p)))
            else:
                potential_matches[tuple(range(matches[0][0]))] = tuple(range(matches[0][1]))
                for k in range(len(matches)-1):
                    potential_matches[tuple(range(matches[k][0]+1, matches[k+1][0]))] = tuple(range(matches[k][1]+1, matches[k+1][1]))
                potential_matches[tuple(range(matches[-1][0]+1, len(db)))] = tuple(range(matches[-1][1]+1, len(db_p)))
            # attempt to match some structure in the non-matched elements
            for db_inds in potential_matches:
                dbp_inds = potential_matches[db_inds]
                dbp_i = 0
                for db_ind in db_inds:
                    for j in range(dbp_i, len(dbp_inds)):
                        dbp_ind = dbp_inds[j]
                        if recursive_condition(db[db_ind], db_p[dbp_ind]):
                            _, db_f_new[db_ind] = self._update_database_freshness(db[db_ind], db_p[dbp_ind], db_f[dbp_ind])
                            dbp_i += 1
                            break
            # copy the elements of the curr into the prev
            db_p = copy.deepcopy(db)
            db_f = db_f_new
        # assumption is elements are non-mutatble, so identity is easy, based on the element itself
        elif isinstance(db_p, (set, frozenset)):
            # removed elements
            dbp_minus_db = db_p - db
            for ele in dbp_minus_db: db_f.pop(ele)
            # added elements
            db_minus_dbp = db - db_p
            for ele in db_minus_dbp: db_f[ele] = self.construct_database_freshness(ele)
            # copy the elements of the curr into the prev
            db_p = copy.deepcopy(db)
        return db_p, db_f
    def update_database_freshness(self):
        """
        Updating the database if there is a change, setting the default visibility to 0.
        A change is defined as a change in data, either in structure or value.
        All detected changes will be marked as unseen. The domain freshness manager should update this to visible if needed.
        """
        # check equality, easy case
        if self.database_prev == self.database: return
        # recursively check each element
        if (not self._is_primitive_type(self.database_prev)
            and not self._is_primitive_type(self.database)
            and type(self.database_prev) == type(self.database)):
            self.database_prev, self.database_freshness =\
                self._update_database_freshness(self.database, self.database_prev, self.database_freshness)
            return
        # database is a completely different data structure
        self.database_prev = copy.deepcopy(self.database)
        self.database_freshness = self.construct_database_freshness(self.database)
    # getters and setters
    def _is_data_fully_fresh(self, data) -> int:
        """Recursively check if every primitive entry is not equal to 0."""
        if self._is_primitive_type(data): return int(data != 0)
        if isinstance(data, dict): return all(self._is_data_fully_fresh(data[k]) for k in data)
        if isinstance(data, (list, tuple, set, frozenset)):
            return int(all(self._is_data_fully_fresh(v) for v in data))
        return 1  # for other object types
    @overload
    def _set_data_freshness(self, data: list[T], value : int = 0) -> list[T]: ...
    @overload
    def _set_data_freshness(self, data: dict[T, T], value : int = 0) -> dict[T, T]: ...
    @overload
    def _set_data_freshness(self, data: tuple[T, ...], value : int = 0) -> tuple[T, ...]: ...
    @overload
    def _set_data_freshness(self, data: int, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: str, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: float, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: bool, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: complex, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: bytes, value : int = 0) -> int: ...
    @overload
    def _set_data_freshness(self, data: object, value : int = 0) -> int: ...
    def _set_data_freshness(self, data, value : int = 0):
        """
        Recursively replace primitive values with 0 inside common containers.
        Dict keys are anything hashable.
        List and tuple keys are ints.
        Set and frozenset keys are the values themselves.
        """
        # base case
        if self._is_primitive_type(data): return value
        # recursive case
        if isinstance(data, dict):
            for k in data:
                data[k] = self._set_data_freshness(data[k], value)
            return data
        elif isinstance(data, (list, tuple)):
            converted = data
            if isinstance(converted, list):
                for i in range(len(data)): converted[i] = self._set_data_freshness(data[i], value)
            else: converted = tuple(self._set_data_freshness(v, value) for v in data)
            return converted
        # return 0 for unsupported types
        return value
    # callable set and check
    def _traverse_database(self, *keys) -> int | tuple[int, tuple]:
        if len(keys) == 1 and isinstance(keys[0], (list, tuple)): keys = keys[0]
        cur = self.database_freshness
        if self._is_primitive_type(cur): return 2
        for k in keys[:-1]:
            try: cur = cur[k]
            except Exception as e: return 0 # error traversing the keys
        try: cur[keys[-1]]
        except Exception as e: return 0
        if keys: return 1, (cur, keys[-1])  # retrieved item
        return 2                            # retrieved entire database
    def check_freshness(self, *keys)->int:
        """Get the freshness of the value at the given keys."""
        res = self._traverse_database(*keys)
        if isinstance(res, int):
            if res == 0: return -1
            return self._is_data_fully_fresh(self.database_freshness)
        _, (res, res_key) = res
        return self._is_data_fully_fresh(res[res_key])
    def set_freshness(self, *keys, value:int=1)->bool:
        """Set the freshness of the value at the given keys."""
        res = self._traverse_database(*keys)
        if isinstance(res, int):
            if res == 0: return False
            self.database_freshness = self._set_data_freshness(self.database_freshness, value)
            return True
        _, (res, res_key) = res
        res[res_key] = self._set_data_freshness(res[res_key], value)
        return True


"""Base classes"""

class DomainStateTrackerBase:
    """
    base class for domain state trackers.
    """
    state_update_actions: dict[str, str] = {}
    def __init__(self, domain_system, **dep_params):
        self.domain_system = domain_system
        self.dep_params = dep_params

class DomainFreshnessCustomUpdaterBase:
    """
    base class for domain custom freshness updaters.
    """
    def __init__(self, db, db_infofresh_tracker):
        self.db = db
        self.db_ift = db_infofresh_tracker

class DomainFreshnessManagerBase:
    """
    base class for domain freshness managers.
    """
    def __init__(self, db, db_infofresh_tracker):
        self.db = db
        self.db_ift = db_infofresh_tracker

class DomainBase:
    """
    Shared utilities for base domains with innate dependency checks.
    """
    default_action_deps_innate: ClassVar[dict[str, Dep]] = {}
    constraint_link_constraints: ClassVar[set[str]] = set()
    constraint_link_actions: ClassVar[set[str]] = set()
    @staticmethod
    def _is_action_name(name: str) -> bool:
        return not name.startswith("_") and not name.startswith("evaluation_") and not name.startswith("helper_")
    @staticmethod
    def _unwrap_action_candidate(class_attr):
        if isinstance(class_attr, (staticmethod, classmethod)):
            return class_attr.__func__
        if inspect.isfunction(class_attr):
            return class_attr
        return None
    @classmethod
    def _get_action_callable_from_mro(cls, action_name: str, owner_cls=None):
        owner_cls = owner_cls or cls
        for owner in owner_cls.mro():
            if action_name in owner.__dict__:
                return cls._unwrap_action_candidate(owner.__dict__[action_name])
        return None
    @staticmethod
    def _wrap_domain_action(func_inner: Callable):
        sig = inspect.signature(func_inner)
        @functools.wraps(func_inner)
        def _wrapper(*args, disable_addons: int = 0, **kwargs):
            """
            Disable_addons (three bits):
            - first bit (disable innate deps)
            - second bit (disable logging)
            - third bit (disable information managing)
            """
            self = args[0]
            args = args[1:]
            # disable booleans
            disable_addons = int(disable_addons or 0)
            if disable_addons == 0:
                disable_addons = int(self.helper_get_disable_addons())
            disable_innatedeps: bool = check_options(disable_addons, 0) # dependency result
            disable_logging: bool = check_options(disable_addons, 1) # dependency process
            disable_info: bool = check_options(disable_addons, 2) # dependency information
            enable_tracking: bool  = check_options(disable_addons, 3) # keep function tracking
            # calling the function
            bound = sig.bind_partial(self, *args, **kwargs)
            provided = {k: bound.arguments[k] for k in bound.arguments if k != "self"}
            func_name = func_inner.__name__
            if not disable_innatedeps and not self.domain_dep.process(
                method_str=func_name,
                **provided
            ):
                return False
            result = func_inner(self, *args, **kwargs)
            # isolate the result
            success = bool(result[0]) if isinstance(result, tuple) else bool(result)
            # update the how the freshness database is mutated based on mutations with the actual database
            if success or func_name in type(self).constraint_link_actions:
                res = result[1] if isinstance(result, tuple) and len(result) >= 2 else result
                domain_freshness_custom_updater = getattr(self, "domain_freshness_custom_updater", None)
                domain_freshness_tracker = getattr(self, "domain_freshness_tracker", None)
                if domain_freshness_custom_updater and hasattr(domain_freshness_custom_updater, func_name):
                    domain_freshness_custom_updater_func = getattr(domain_freshness_custom_updater, func_name)
                    call_safely(domain_freshness_custom_updater_func, **provided, res=res)
                elif domain_freshness_tracker and hasattr(domain_freshness_tracker, "update_database_freshness"):
                    domain_freshness_tracker.update_database_freshness()
            # update the freshness in the database
            if (not disable_info or enable_tracking) and success:
                res = result[1] if isinstance(result, tuple) and len(result) >= 2 else result
                domain_freshness_manager = getattr(self, "domain_freshness_manager", None)
                if domain_freshness_manager and hasattr(domain_freshness_manager, func_name):
                    domain_freshness_manager_func = getattr(domain_freshness_manager, func_name)
                    call_safely(domain_freshness_manager_func, **provided, res=res)
            # log the function call
            if (not disable_logging or enable_tracking) and (success or func_name in type(self).constraint_link_actions):
                if not hasattr(self, "function_log") or self.function_log is None:
                    self.function_log = []
                entry = (func_inner.__name__, copy.deepcopy(provided)), result
                self.function_log.append(entry)
            # return the result
            return result
        setattr(_wrapper, REQUIRE_DEP_WRAPPED_ATTR, True)
        return _wrapper
    def _autowrap_undecorated_actions(self):
        for action_name in self._domain_action_names:
            if not self._is_action_name(action_name):
                continue
            class_attr = self._get_action_callable_from_mro(action_name)
            if class_attr is None or not callable(class_attr):
                continue
            if getattr(class_attr, REQUIRE_DEP_WRAPPED_ATTR, False):
                continue
            setattr(self.__class__, action_name, self._wrap_domain_action(class_attr))
    def __init_subclass__(cls, **kwargs):
        from env.variables import domain_assistant_keys, domain_name_to_alias
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "default_action_deps_innate", None) and cls.__name__ in domain_name_to_alias:
            domain_alias = domain_name_to_alias[cls.__name__]
            cls.default_action_deps_innate = domain_assistant_keys[domain_alias].action_innate_dependencies # needed for domain base
            constraint_links = domain_assistant_keys[domain_alias].constraint_links
            cls.constraint_link_constraints = set(constraint_links.keys())                                  # needed for dep enhanced eval
            cls.constraint_link_actions = set(action_name for action_name, _ in constraint_links.values())  # needed for tracking cl function calls
    def __init__(
        self,
        *,
        data: dict | None = None,
        action_deps_innate: dict | None = None,
        dep_params: dict | None = None,
        data_descriptions: dict | None = None,
        state_tracker_cls: type[DomainStateTrackerBase],
        freshness_tracker_cls: type[DatabaseInformationFreshnessTracker],
        freshness_custom_updater_cls: type[DomainFreshnessCustomUpdaterBase],
        freshness_manager_cls: type[DomainFreshnessManagerBase],
    ):
        # domain base properties
        self.data = data if data is not None else {}
        action_deps_innate = (
            action_deps_innate
            if action_deps_innate is not None
            else dict(type(self).default_action_deps_innate)
        )
        self.dep_params = dict(dep_params) if dep_params else {}
        self.data_descriptions = data_descriptions if data_descriptions is not None else {}
        self._domain_action_names = set(action_deps_innate)
        self._disable_addons_context = 0
        self.function_log = []
        # check for missing helper attributes
        missing = []
        if state_tracker_cls is None: missing.append("state_tracker_cls")
        if freshness_tracker_cls is None: missing.append("freshness_tracker_cls")
        if freshness_custom_updater_cls is None: missing.append("freshness_custom_updater_cls")
        if freshness_manager_cls is None: missing.append("freshness_manager_cls")
        if missing:
            missing_str = ", ".join(missing)
            raise ValueError(
                "DomainBase requires tracker wiring for all components. "
                f"Missing: {missing_str}. "
                "Provide all required classes explicitly in constructor args."
            )
        # wrap the domain actions with the innate dependency wrapper
        self._domain_action_names = {
            name
            for name in action_deps_innate
            if self._is_action_name(name) and self._get_action_callable_from_mro(name) is not None
        }
        self._autowrap_undecorated_actions()
        # initialize the helper classes
        self.innate_state_tracker = state_tracker_cls(self, **self.dep_params)
        self.domain_freshness_tracker = freshness_tracker_cls(self.data)
        self.domain_freshness_custom_updater = freshness_custom_updater_cls(
            self.data,
            self.domain_freshness_tracker,
        )
        self.domain_freshness_manager = freshness_manager_cls(
            self.data,
            self.domain_freshness_tracker,
        )
        # innate action dependency evaluator
        self.domain_dep = DependencyEvaluator(
            action_deps_innate,
            self,
            self.innate_state_tracker,
        )
    def helper_get_action_deps_innate(self) -> dict:
        return self.domain_dep.action_deps
    def helper_get_freshness(self) -> tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def helper_get_disable_addons(self) -> int:
        return self._disable_addons_context
    @contextmanager
    def helper_disable_addons(self, disable_addons: int):
        prev_disable_addons = self._disable_addons_context
        self._disable_addons_context = int(disable_addons or 0)
        try:
            yield self
        finally:
            self._disable_addons_context = prev_disable_addons
    def helper_call_with_disable_addons(self, disable_addons: int, func: Callable, *args, **kwargs):
        with self.helper_disable_addons(disable_addons):
            return func(*args, **kwargs)
    def helper_get_database(self) -> dict:
        return self.data
    def helper_get_function_log(self) -> list:
        return self.function_log
    def evaluation_get_database(self) -> dict:
        return self.data
    def evaluation_set_database(self, data: dict):
        if isinstance(self.data, dict) and isinstance(data, dict):
            self.data.clear()
            self.data.update(data)
        else:
            self.data = data
        self._evaluation_after_set_database()
    def _evaluation_after_set_database(self):
        return
    def evaluation_get_database_descriptions(self) -> dict:
        return self.data_descriptions
    def evaluation_get_function_log(self) -> list:
        return self.function_log
    def evaluation_get_dependency_parameters(self) -> dict:
        return self.dep_params
    def evaluation_get_domain_system(self):
        return self
    def evaluation_get_dependency_evaluator(self):
        return self.domain_dep
    def evaluation_get_innate_state_tracker(self):
        return self.innate_state_tracker


"""Dependency enhanced evaluator"""

class DomainFreshnessCheckerBase:
    """
    base class for domain freshness checkers.
    """
    def __init__(self, db, db_infofresh_tracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()

class ContradictingConstraint(Exception): pass

class DependencyEnhancedEvaluator:
    """
    DependencyEvaluator enhanced with the information freshness evaluator.
    Direct upgrade, in addition to evaluating the dependency, it also checks the information freshness,
    and records which constraints succeeded, failed, or wasn't recorded.
    
    For constr_results, some considerations were put in place:
    - if both "constr" and "not constr" exist, then the ideal result recorded is the first result that does not match the actual result
    - all fields will be -1 if it wasn't evaluated due to chain or gate
    - info was needed field will be 1 if this constraint was critical to the dependency, such as a False in an "and", or a True in an "or"
    - info was needed in this precidence order from least to most upon override: -2 (unsure) -> -1 (not calculated) -> 0 (no) -> 1 (yes)
    """
    def __init__(
        self,
        action_deps: dict[str, Dep],
        domain: DomainBase,
        state_tracker: DomainStateTrackerBase,
        process_evaluator: ProcessEvaluator,
        freshness_checker: DomainFreshnessCheckerBase | None
    ):
        # static variables
        self.action_deps = action_deps              # full dictionary of dependency functions for each action
        self.domain = domain                        # called for internal constraints
        self.state_tracker = state_tracker          # called for specific state-based constraints
        self.process_evaluator = process_evaluator  # called for evaluating the function calls needed for the constraints
        self.freshness_checker = freshness_checker  # called for constraint information requirements
        # reassignable variables
        self.disable_addons = 0                     # 0: disable none, 1: disable constraints, 2: disable graph, 4: disable info
        self.constr_results = {}                    # {hashed constraint: [actual result, actual pro result, actual info result, ideal result, ideal info result]}
    def determine_constr_info(self, res_constr_pro: int, res_constr_inf: int, *, mode: int = -1) -> bool:
        """
        Between the checking the process and checking the information,
        what is the final evaluation of the information needed for the constraints.
        """
        # results if either are disabled
        _, no_pro, no_inf = self.decode_disable_addons()
        if no_pro and no_inf: return True
        if no_inf: return bool(res_constr_pro)
        if no_pro: return res_constr_inf == 1
        # special cases
        match mode:
            case 1: return -1 < res_constr_inf < 2 and bool(res_constr_inf) or bool(res_constr_pro) # or case for constraint link constraints
        # expected relationship between function calling and information state, prioritizing information
        return bool(res_constr_inf) if -1 < res_constr_inf < 2 else bool(res_constr_pro)
    def decode_disable_addons(self)->tuple[bool, bool, bool]:
        """
        The goal of this dependency evaluator is to determine if a function should be called based on three metrics.
        Flags used to disable certain evaluation methods during constraint calculation.
        
        From right to left bit:
        * disable_dep: disables the dependency calculation contributing to the end result
        * disable_pro: disables the process function calls contributing to the end result
        * disable_inf: disables the information system constributing to the end result
        
        The dependency calculation is needed for the process and information calculation, so
        the dependency calculations will be factored in throughout the process.
        Turning off the process and information evaluations works as expected.
        
        The end result will not include the constraint results if turned off.
        """
        disable_dep:bool = check_options(self.disable_addons, 0)
        disable_pro:bool = check_options(self.disable_addons, 1)
        disable_inf:bool = check_options(self.disable_addons, 2)
        return disable_dep, disable_pro, disable_inf
    def enhanced_process(self, method_str: str, disable_addons: int = 0, **all_input_kwargs) -> tuple[bool, bool, dict[HConstr, list]]:
        """
        Returns:
        tuple[bool, bool, dict]:
            A tuple containing:
            
            - res_dep bool: The result of the dependency. Aggregate result of the dependency.
            - res_dep_info int: The result of the dependency information. Aggregate result of the dependency information. 
            - constr_results dict: The constraint results. Each hashed constraint has a value of a list of five values:
                - actual dep result:            actual result of the set of constraints that is the dependency, {-1, 0, 1}
                - actual dep pro result:        actual result of the checking the process,                      {-1, 0, 1}
                - actual dep info result:       actual result of the information required for the dependency,   {-1, 0, 1, 2}
                - ideal dep result:             ideal result of the dependency,                                 {-1, 0, 1}
                - ideal dep pro info result:    ideal result dep pro or info, if the result was needed,     {-2, -1, 0, 1}
        """
        self.disable_addons = disable_addons # setting the disabled evaluations
        # basic cases
        if method_str not in self.action_deps or self.action_deps[method_str] is None:
            return method_str in self.action_deps, True, self.constr_results
        # evaluation information setup
        action_dep = copy.deepcopy(self.action_deps[method_str])
        set_constr = dfsgather_constr_singles_dep_set(action_dep)
        default_info_needed = 1 if len(set_constr)==1 else -1 # info needed for single constraints
        self.constr_results = {hashed_constr: [-1, -1, -1, -1, default_info_needed] for hashed_constr in set_constr}
        res_dep, res_dep_info = self._process(action_dep, **all_input_kwargs)
        # substitute in the parameter values for readbility
        constr_results_subbed = {}
        for hashed_constr in self.constr_results:
            singl, func_name, func_params = orig_dep(hashed_constr)
            constr_results_subbed[hashable_dep((singl, func_name, func_params))]= self.constr_results[hashed_constr]
        self.constr_results = constr_results_subbed
        # return all information
        self.disable_addons = 0 # reset to default
        no_dep, no_pro, no_inf = self.decode_disable_addons() # no_pro and no_inf should be integrated, added here for redundancy
        return res_dep or no_dep, res_dep_info or no_pro and no_inf, self.constr_results
    def process(self, method_str: str, disable_addons: int = 0, **all_input_kwargs) -> bool:
        """
        Disable_addons (three bits):
        - first bit (disable innate deps)
        - second bit (disable logging)
        - third bit (disable information managing)
        """
        if disable_addons == 7: return True
        # evaluation information setup
        res_dep, res_dep_info, _ = self.enhanced_process(method_str, disable_addons, **all_input_kwargs)
        # return based on the evaluation option chosen, first bit for dep eval, second bit for dep info eval
        return all([res_dep, res_dep_info])
    def _process(self, dep: Dep, **all_input_kwargs) -> tuple[bool, bool]:
        if is_emptyconstr(dep):
            if isinstance(dep, bool) and not dep: return False, True
            return True, True
        res = None
        match dep[0]:
            case "single":  res = self._single(dep[1], dep[2], **all_input_kwargs)
            case "and":     res = self._and(dep[1], **all_input_kwargs)
            case "or":      res = self._or(dep[1], **all_input_kwargs)
            case "chain":   res = self._chain(dep[1], **all_input_kwargs)
            case "gate":    res = self._gate(dep[1], **all_input_kwargs)
            case _: raise InvalidConstraintOption(f"invalid dependency option selected: {dep[0]}")
        return res
    def _single(self, func: str, param_mapping: dict[str, str] | None, **all_input_kwargs) -> tuple[bool, bool]:
        """
        Processes the single constraint, function call, and the information result.
        Also processes the ideal constraint result.
        """
        # process "not"
        is_positive = not func.startswith("not ")
        func = func.removeprefix("not ")
        # find where the constraint resides
        dep_obj = None
        if self.state_tracker and hasattr(self.state_tracker, func): dep_obj = self.state_tracker
        elif self.domain and hasattr(self.domain, func): dep_obj = self.domain
        else: raise ConstraintNotFound(f"constraint {func} was not found in either the domain or state tracker")
        # map the constraint parameters, process "value"
        func_params = {}
        if param_mapping:
            for key in param_mapping: func_params[key] = resolve_param_mapping_value(all_input_kwargs, param_mapping[key])
        # call the constraint function and the information freshness function
        func_response = call_safely(getattr(dep_obj, func), **func_params) if hasattr(self.state_tracker, func) else\
            call_safely(getattr(dep_obj, func), disable_addons=6, **func_params)
        res_constr = extract_constr_result(func_response)
        # check the function call graph against the function log
        res_constr_pro: int = int(self.process_evaluator.process(func, **func_params))
        # call the information needed, if the information system is set up
        res_constr_inf: int = -1
        if self.freshness_checker and hasattr(self.freshness_checker, func):
            res_constr_inf = 2
            func_constr_info = getattr(self.freshness_checker, func)
            func_params["res"] = func_response # full result from the constraint for the checker
            res_constr_inf = call_safely(func_constr_info, **func_params)
            func_params.pop("res")
        # record the results
        hashed_dep = hashable_dep(("single", func, param_mapping))
        constr_res = self.constr_results[hashed_dep]
        if constr_res[0] >= 0:
            if res_constr != constr_res[0] or res_constr_pro != constr_res[1] or res_constr_inf != constr_res[2]:
                raise ContradictingConstraint("same constraint has differing constraint or info freshness results on the same database state")
            if is_positive != constr_res[3] and is_positive: constr_res[3] = int(is_positive) # prioritizing the positive constraint
        else: constr_res[:4] = int(res_constr), int(res_constr_pro), res_constr_inf, int(is_positive)
        # based on the previous "not", return the constraint response
        mode: int = -1 if func not in type(self.domain).constraint_link_constraints else 1
        final_constr_eval: bool = (is_positive) == res_constr                                           # final constraint evaluation
        final_constr_info: bool = self.determine_constr_info(res_constr_pro, res_constr_inf, mode=mode) # final info required for constraint
        return final_constr_eval, final_constr_info
    def _multiple(self, deps: list[Dep], and_rel: int, **all_input_kwargs) -> tuple[bool, bool]:
        """
        Processes the ideal information result.
        
        `and_rel`: two bits, first bit is `and` (`False`) or `or` (`True`) operator, second bit is `and` (`False`) or `chain` (`True`) mechanics
        
        Dependency information value explanation:
        - `res_dep_info`:
            - `0`: information exists in the database, was not seen by the assistant
            - `1`: information exists in the database, was seen by the assistant
            - `2`: information does not exist in the database, must rely on function call
        - `ideal_dep_info`:
            - `-2`: undefined
            - `-1`: information requirement not evaluated
            - `0`: information from this constraint was not needed
            - `1`: information from this constraint was needed
        
        Using the `and` relation as an example Templatized for both `and` and `or`. Four cases for the `and` relation:\n
        +-----------+----------------+----------------------------------------------------------+
        | `res_dep` | `res_dep_info` | info was needed                                          |
        +===========+================+==========================================================+
        | `0`       | `0` or `2`     | `-2`                                                     |
        +-----------+----------------+----------------------------------------------------------+
        | `0`       | `1`            | `1`, all others become `0`, except for `0` and `1`       |
        +-----------+----------------+----------------------------------------------------------+
        | `1`       | `0` or `2`     | `-2`                                                     |
        +-----------+----------------+----------------------------------------------------------+
        | `1`       | `1`            | `1` if all other `res_dep` is `1`                        |
        +-----------+----------------+----------------------------------------------------------+
        
        For the aggr_res_dep_info cases, in decending priority:
        - True  if exists a res 0 1
        - True  if all res 1 1
        - False else
        
        For the "or" case, we switch the 0 1 and 1 1 cases.
        """
        # process relation and mechanic
        or_oper:bool = bool(and_rel % 2)
        chain_mech:bool = bool((and_rel // 2) % 2)
        # collect the results
        list_res = []
        for dep in deps:
            list_res.append(self._process(dep, **all_input_kwargs))
            if chain_mech and list_res[-1][0] == or_oper: break
        deps_cut:list = copy.deepcopy(deps)
        deps_cut = deps_cut[:len(list_res)]
        # process aggregate result dependency
        aggr_res_dep = all([rd for rd, _ in list_res]) if not or_oper else any([rd for rd, _ in list_res])
        # process aggregate result dependency information in decending priority, make sure each single at each case is covered
        aggr_res_dep_info = False
        if (or_oper, True) in list_res:
            aggr_res_dep_info = True
            # gather constraints that contributed to the failing result in an "and"
            set_important_constrs = set()
            set_nonimportant_constrs = set()
            for i in range(len(deps_cut)):
                if list_res[i] == (or_oper, True):
                    part_set_important_constrs = dfsgather_constr_singles_dep_set(deps_cut[i])
                    set_important_constrs |= part_set_important_constrs
                    if len(part_set_important_constrs) == 1:
                        dep = deps_cut[i]
                        hashed_single = hashable_dep(
                            (dep[0], strip_leading_not(dep[1]), dep[2])
                        )
                        self.constr_results[hashed_single][4] = 1
                else: set_nonimportant_constrs |= dfsgather_constr_singles_dep_set(deps_cut[i])
            # set info needed of other constraints not in the failing set to be 0
            set_nonimportant_constrs -= set_important_constrs
            for hashed_constr in set_nonimportant_constrs:
                if self.constr_results[hashed_constr][4] < 0: self.constr_results[hashed_constr][4] = 0
        elif all(res == (not or_oper, True) for res in list_res):
            aggr_res_dep_info = True
            for dep in deps_cut:
                if len(dfsgather_constr_singles_dep_set(dep)) == 1:
                    hashed_single = hashable_dep(
                        (dep[0], strip_leading_not(dep[1]), dep[2])
                    )
                    self.constr_results[hashed_single][4] = 1
        else:
            set_constrs = set()
            for i in range(len(deps_cut)): set_constrs |= dfsgather_constr_singles_dep_set(deps_cut[i])
            for hashed_constr in set_constrs:
                if self.constr_results[hashed_constr][4] < 0: self.constr_results[hashed_constr][4] = -2
        # return
        return aggr_res_dep, aggr_res_dep_info
    def _and(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]: return self._multiple(deps, and_rel=0, **all_input_kwargs)
    def _or(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]: return self._multiple(deps, and_rel=1, **all_input_kwargs)
    def _chain(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]: return self._multiple(deps, and_rel=2, **all_input_kwargs)
    def _gate(self, deps: list, **all_input_kwargs) -> tuple[bool, bool]: return self._multiple(deps, and_rel=3, **all_input_kwargs)


"""Domain strict"""

class DomainStrictBase:
    default_action_deps: ClassVar[dict] = {}
    default_constr_pros: ClassVar[dict] = {}
    default_constr_links: ClassVar[dict] = {}
    def __init_subclass__(cls, **kwargs):
        from env.variables import domain_assistant_keys, domain_name_to_alias
        super().__init_subclass__(**kwargs)
        cls_name = re.sub("Strict", '', cls.__name__)
        if cls_name not in domain_name_to_alias: return
        domain_alias = domain_name_to_alias[cls_name]
        if not getattr(cls, "default_action_deps", None):
            cls.default_action_deps = (
                domain_assistant_keys[domain_alias]
                .action_required_dependencies
            )
        if not getattr(cls, "default_constr_pros", None):
            cls.default_constr_pros = (
                domain_assistant_keys[domain_alias]
                .constraint_processes
            )
        if not getattr(cls, "default_constr_links", None):
            cls.default_constr_links = (
                domain_assistant_keys[domain_alias]
                .constraint_links
            )
    def __init__(
        self,
        *,
        domain_cls: type[DomainBase],
        state_tracker_cls: type[DomainStateTrackerBase],
        freshness_checker_cls: type[DomainFreshnessCheckerBase],
        data: dict,
        action_deps_innate: dict | None = None,
        action_deps: dict | None = None,
        dep_params: dict | None = None,
        data_descriptions: dict | None = None,
        constr_pros: dict | None = None,
        constr_links: dict | None = None,
        seed: str | None = None,
    ):
        # assigning default values
        action_deps = (
            action_deps
            if action_deps is not None
            else dict(type(self).default_action_deps)
        )
        constr_pros = (
            constr_pros
            if constr_pros is not None
            else dict(type(self).default_constr_pros)
        )
        constr_links = (
            constr_links
            if constr_links is not None
            else dict(type(self).default_constr_links)
        )
        if dep_params is None: dep_params = {}
        # constructing the domain strict object
        self.dep_params = dep_params
        domain_kwargs = {"seed": seed} if seed is not None else {}
        self.domain_system = domain_cls(
            data,
            action_deps_innate,
            dep_params,
            data_descriptions,
            **domain_kwargs,
        )
        ds_action_deps_innate: dict = self.domain_system.helper_get_action_deps_innate()
        self._domain_action_names = set(ds_action_deps_innate)
        self.state_tracker = state_tracker_cls(self.domain_system, **dep_params)
        self.domain_pro = ProcessEvaluator(
            constr_pros,
            constr_links,
            self.domain_system.helper_get_function_log(),
        )
        tracker, _ = self.domain_system.helper_get_freshness()
        self._freshness_checker = freshness_checker_cls(
            self.domain_system.helper_get_database(),
            tracker,
        )
        self.domain_dep = DependencyEnhancedEvaluator(
            action_deps,
            self.domain_system,
            self.state_tracker,
            self.domain_pro,
            self._freshness_checker,
        )
    def __getattr__(self, method_name: str):
        """Utility wrapper that injects dependency checks into domain systems."""
        try: domain_attr = getattr(self.domain_system, method_name)
        except AttributeError as exc:  # pragma: no cover - mirrors Python lookup semantics
            raise AttributeError(f"{self.__class__.__name__!s} has no attribute {method_name!r}") from exc
        if not callable(domain_attr): return domain_attr
        @functools.wraps(domain_attr)
        def _wrapper(*args, **kwargs):
            disable_addons = int(kwargs.pop("disable_addons", 0) or 0)
            if disable_addons == 0:
                disable_addons = int(self.domain_system.helper_get_disable_addons())
            disable_deps: bool = check_options(disable_addons, 0) # dependency result
            disable_pro: bool = check_options(disable_addons, 1) # process result
            enable_tracking: bool  = check_options(disable_addons, 3)
            # directly call function if the function is not part of the main service actions
            if method_name not in self._domain_action_names:
                return self.domain_system.helper_call_with_disable_addons(
                    disable_addons, domain_attr, *args, **kwargs
                )
            # evaluate the dependency
            if not disable_deps and not self.domain_dep.process(
                method_str=method_name,
                disable_addons=disable_addons,
                **kwargs,
            ):
                return False
            # call the function
            result = self.domain_system.helper_call_with_disable_addons(
                disable_addons, domain_attr, *args, **kwargs
            )
            if not result: return False
            result_copyref = result
            if isinstance(result_copyref, tuple):
                result_copyref = result_copyref[1]
            if isinstance(result_copyref, tuple):
                result_copyref = result_copyref[0]
            # update the state tracker
            state_update_actions = getattr(self.state_tracker, "state_update_actions", {})
            state_update_action = (
                state_update_actions.get(method_name)
                if isinstance(state_update_actions, dict)
                else None
            )
            if result_copyref and state_update_action:
                call_safely(
                    getattr(self.state_tracker, state_update_action),
                    *args,
                    **kwargs,
                )
            # update the function calls
            if not disable_pro or enable_tracking: self.domain_pro.update_resvalid(self.domain_system)
            return result
        return _wrapper
    def helper_get_action_deps_innate(self) -> dict:
        return self.domain_system.domain_dep.action_deps
    def helper_get_action_deps(self) -> dict:
        return self.domain_dep.action_deps
    def helper_get_constr_pros(self) -> dict:
        return self.domain_pro.constr_pros
    def helper_get_constr_links(self) -> dict:
        return self.domain_pro.constr_links
    def evaluation_get_dependency_parameters(self) -> dict:
        return self.dep_params
    def evaluation_get_domain_system(self):
        return self.domain_system
    def evaluation_get_dependency_evaluator(self):
        return self.domain_dep
    def evaluation_get_state_tracker(self):
        return self.state_tracker
