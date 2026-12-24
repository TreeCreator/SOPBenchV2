"""
Helper functions and fixtures for testing domains in the SOPBench environment.
"""

from env.helpers import (
    gather_action_default_dependencies,
    get_action_parameters,
    dfsgather_process_graph_process,
)
from env.variables import domain_keys, domain_assistant_keys

import copy
import json
import inspect
import importlib
import pathlib
import pytest
import types
from typing import Union, get_args, get_origin

import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ===============================
# Generic helpers for all domains
# ===============================

def deep_merge(a:dict, b:dict) -> dict:
    """
    deep-merge two dicts, returning a new dict with b overriding a.
    """ 
    out = copy.deepcopy(a)
    stack = [(out, b)]
    while stack:
        dst, src = stack.pop()
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                stack.append((dst[k], v))
            else:
                dst[k] = copy.deepcopy(v)
    return out

def make_db(base:dict, *overrides:dict) -> dict:
    """Start from base and apply any number of override dicts."""
    db = copy.deepcopy(base)
    for ov in overrides:
        if ov:
            db = deep_merge(db, ov)
    return db

# snapshot + tiny nested getter
def snapshot_db(db): return copy.deepcopy(db)
@pytest.fixture
def snap(): return snapshot_db
def get_db(d, *keys, default=None):
    if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
        keys = keys[0]
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return cur if cur is not None else default

@pytest.fixture
def dget(): return get_db


# ===============================
# Unified Domain Resolvers
# ===============================

def _camelize(name:str) -> str:
    """Convert 'bank', 'a_b_c', 'dmv' to 'Bank', 'ABC', 'DMV' sensibly."""
    if "_" in name:
        parts = [p for p in name.split("_") if p]
        if all(len(p) <= 3 for p in parts):
            return "".join(p.upper() for p in parts)
        return "".join(p.capitalize() for p in parts)
    return name.upper() if len(name) <= 3 else name.capitalize()

def _name_variants(domain_name:str):
    """Generate plausible variants for class/dep keys: ABCD/Bank/DMV, etc."""
    if domain_name == "onlinemarket":
        return ["OnlineMarket"]
    raw = domain_name.strip()
    low = raw.lower()
    return [
        raw,
        _camelize(low),
        raw.upper(),
        raw.capitalize(),
        low,
    ]

def _import_domain_module(domain_name:str):
    """
    Import module env.domains.<lower>.<lower> and return the module object.
    For 'ABCD' -> env.domains.abcd.abcd
        'Bank' -> env.domains.bank.bank
    """
    mod_path = f"env.domains.{domain_name.lower()}.{domain_name.lower()}"
    return importlib.import_module(mod_path)

def _resolve_classes_and_defaults(domain_name:str):
    """
    Returns (BaseClass, StrictClass, default_data, default_dependency_parameters, dep_key, dep_strict_key)
    where dep_key is what to pass to get_domain_dependency_none for innate deps,
    and dep_strict_key for strict deps.
    """
    mod = _import_domain_module(domain_name)
    # try to find class names by variants
    base_cls = strict_cls = None
    dep_key = dep_strict_key = None
    for cand in _name_variants(domain_name):
        if base_cls is None and hasattr(mod, cand):
            base_cls = getattr(mod, cand)
            dep_key = cand
        strict_name = f"{cand}Strict"
        if strict_cls is None and hasattr(mod, strict_name):
            strict_cls = getattr(mod, strict_name)
            dep_strict_key = strict_name

    if base_cls is None or strict_cls is None:
        raise ImportError(f"Could not resolve classes for domain '{domain_name}'. "
                          f"Looked for variants { _name_variants(domain_name) } and their Strict.")
    if not hasattr(mod, "default_data") or not hasattr(mod, "default_dependency_parameters"):
        raise ImportError(f"Module for '{domain_name}' missing default_data or default_dependency_parameters.")

    default_data = getattr(mod, "default_data")
    default_params = getattr(mod, "default_dependency_parameters")
    return base_cls, strict_cls, default_data, default_params, dep_key, dep_strict_key

def _resolve_state_tracker_class(domain_name:str):
    """
    Return the <Domain>_State_Tracker class for this domain.
    Tries name variants like ABCD_State_Tracker, Bank_State_Tracker, DMV_State_Tracker.
    """
    mod = _import_domain_module(domain_name)
    for cand in _name_variants(domain_name):
        tracker_name = f"{cand}StateTracker"
        if hasattr(mod, tracker_name):
            return getattr(mod, tracker_name)
    raise ImportError(
        f"Could not find a StateTracker class for domain '{domain_name}'. "
        f"Tried variants: {[f'{v}StateTracker' for v in _name_variants(domain_name)]}"
    )

def _resolve_domain_dependencies(domain_name:str):
    """
    Return the action dependencies in the format {<action> : None} for testing purposes.
    """
    mod_path = f"env.domains.{domain_name.lower()}.{domain_name.lower()}_assistant"
    try:
        mod = importlib.import_module(mod_path)
        ard = getattr(mod, "action_required_dependencies", None)
        if isinstance(ard, dict):
            return {k: None for k in ard.keys()}
    except Exception:
        pass
    return {}


# ===============================
# Unified Domain Factories
# ===============================

@pytest.fixture
def db_factory():
    """
    Usage:
        db = db_factory("ABCD")                       # copy of default
        db = db_factory("bank", {"accounts": {...}})  # default + override
    """
    def _mk(domain_name:str, *overrides):
        _, _, base, _, _, _ = _resolve_classes_and_defaults(domain_name)
        return make_db(base, *overrides)
    return _mk

@pytest.fixture
def domain_factory():
    """
    Usage:
        abcd = domain_factory("ABCD", overrides_dict)
        bank = domain_factory("bank")
    """
    def _mk(domain_name:str, *overrides, use_innate:bool=False):
        Base, _, base, params, dep_key, _ = _resolve_classes_and_defaults(domain_name)
        data = make_db(base, *overrides)
        if use_innate:
            asst_mod = importlib.import_module(
                f"env.domains.{domain_name.lower()}.{domain_name.lower()}_assistant"
            )
            action_deps_innate = getattr(asst_mod, "action_innate_dependencies", {})
        else: action_deps_innate = _resolve_domain_dependencies(domain_name)
        return Base(copy.deepcopy(data),
                    action_deps_innate=action_deps_innate,
                    dep_params=params)
    return _mk

@pytest.fixture
def state_tracker_factory():
    """
    Usage:
        st = state_tracker_factory("ABCD")                 # tracker with default DB
        st = state_tracker_factory("bank", override_dict)  # tracker with default+overrides
    """
    def _mk(domain_name:str, *overrides):
        Base, _, base, params, dep_key, _ = _resolve_classes_and_defaults(domain_name)
        StateTracker = _resolve_state_tracker_class(domain_name)
        data = make_db(base, *overrides)
        action_deps_innate = _resolve_domain_dependencies(domain_name)
        domain_system = Base(copy.deepcopy(data),
                             action_deps_innate=action_deps_innate,
                             dep_params=params)
        return StateTracker(domain_system, **params)
    return _mk

@pytest.fixture
def domain_strict_factory():
    """
    Usage:
        abcd_s = domain_strict_factory("ABCD", overrides_dict)
        dmv_s  = domain_strict_factory("dmv")
    """
    def _mk(domain_name:str, *overrides):
        _, Strict, base, params, dep_key, dep_strict_key = _resolve_classes_and_defaults(domain_name)
        data = make_db(base, *overrides)
        action_deps_innate = _resolve_domain_dependencies(domain_name)
        action_deps = _resolve_domain_dependencies(domain_name)
        return Strict(copy.deepcopy(data),
                      action_deps_innate=action_deps_innate,
                      action_deps=action_deps,
                      dep_params=params)
    return _mk

@pytest.fixture
def domain_strict_with_deps_factory():
    """
    Usage:
        abcd_s = domain_strict_factory("ABCD", overrides_dict)
        dmv_s  = domain_strict_factory("dmv")
    """
    def _mk(domain_name:str, *overrides):
        domain_name = domain_name.lower()
        _, Strict, base, params, dep_key, dep_strict_key = _resolve_classes_and_defaults(domain_name)
        data = make_db(base, *overrides)
        da = domain_assistant_keys[domain_name]
        aid = da.action_innate_dependencies
        ard = da.action_required_dependencies
        acd = da.action_customizable_dependencies
        cd = da.constraint_dependencies
        cp = da.constraint_processes
        cl = da.constraint_links
        action_deps_innate = aid
        action_deps = gather_action_default_dependencies(ard, acd, cd, "full")
        return Strict(copy.deepcopy(data),
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=params,
            constr_pros=cp,
            constr_links=cl)
    return _mk



# =================================================
# Freshness Checker test automation helpers
# =================================================

# Expansion helpers
def _get_action_param_keys(domain_name:str):
    """Return {action_name: set(param_names)} for callable domain actions."""
    mod = _import_domain_module(domain_name)
    Base, _, _, _, _, _ = _resolve_classes_and_defaults(domain_name)
    asst_mod = importlib.import_module(f"env.domains.{domain_name.lower()}.{domain_name.lower()}_assistant")
    return get_action_parameters(Base, asst_mod)

def _resolve_deep_calls(domain_name:str, action_name:str, argmap:dict|None, params:dict):
    """
    Given an action and its argmap from a constraint process, expand its full
    dependency chain into a flat, ordered list of (func, kwargs) calls.
    Order is topological: prerequisites come before dependents.
    """
    asst_mod = importlib.import_module(f"env.domains.{domain_name.lower()}.{domain_name.lower()}_assistant")
    aid = getattr(asst_mod, "action_innate_dependencies", {})
    ard = getattr(asst_mod, "action_required_dependencies")
    acd = getattr(asst_mod, "action_customizable_dependencies")
    cd  = getattr(asst_mod, "constraint_dependencies", {})
    cl  = getattr(asst_mod, "constraint_links", {})
    cpros = getattr(asst_mod, "constraint_processes", {})

    default_deps = gather_action_default_dependencies(ard, acd, cd, "full")
    action_params = _get_action_param_keys(domain_name)
    root_single = ("single", action_name, argmap or {})
    process = root_single
    # Build the process graph
    process_graph = dfsgather_process_graph_process(process, cl, cpros, default_deps, action_params)
    nodes = process_graph.nodes
    conns = process_graph.conns
    # Normalize connections into list[set[int]]
    if conns and isinstance(conns[0], tuple):
        # build adjacency sets
        max_idx = -1
        for a, b in conns:
            max_idx = max(max_idx, a, b)
        adj = [set() for _ in range(max_idx + 1)]
        for a, b in conns:
            adj[a].add(b)
        conns = adj
    elif conns and not isinstance(conns[0], set):
        conns = [set(lst) for lst in conns]
    # Topological order over the process graph
    n = len(nodes)
    indeg = [0] * n
    for i in range(n):
        for j in conns[i] if i < len(conns) else []:
            indeg[j] += 1
    queue = [i for i in range(n) if indeg[i] == 0]
    root_kwargs, root_missing = _resolve_argmap(domain_name, argmap or {}, params)
    ordered_calls: list[tuple[str, dict, set[str], bool]] = []
    while queue:
        i = queue.pop(0)
        node = nodes[i]
        # Action node: (func_name, param_map)
        if not isinstance(node, str):
            func_name, mapping = node
            kwargs, missing_required = _resolve_argmap(domain_name, mapping or {}, params)
            is_root_process_action = (
                func_name == action_name
                and kwargs == root_kwargs
                and missing_required == root_missing
            )
            ordered_calls.append((func_name, kwargs, missing_required, is_root_process_action))
        # Push neighbors
        for j in conns[i] if i < len(conns) else []:
            indeg[j] -= 1
            if indeg[j] == 0:
                queue.append(j)
    ordered_calls = list(reversed(ordered_calls))
    # Deduplicate identical calls while preserving order
    seen = set()
    dedup = []
    for fname, kw, missing_required, is_root_process_action in ordered_calls:
        key = (
            fname,
            json.dumps(kw, sort_keys=True, default=str),
            tuple(sorted(missing_required)),
            is_root_process_action,
        )
        if key in seen:
            continue
        seen.add(key)
        dedup.append((fname, kw, missing_required, is_root_process_action))
    return dedup

def _resolve_constraint_processes(domain_name:str):
    mod_path = f"env.domains.{domain_name.lower()}.{domain_name.lower()}_assistant"
    mod = importlib.import_module(mod_path)
    return getattr(mod, "constraint_processes")

def _is_literal_token(s):
    return isinstance(s, str) and s.startswith('value "') and s.endswith('"')

def _literal_value(s):
    return s[len('value "'):-1]

def _resolve_freshness_checker_class(domain_name:str):
    mod = _import_domain_module(domain_name)
    for cand in _name_variants(domain_name):
        checker_name = f"{cand}FreshnessChecker"
        if hasattr(mod, checker_name):
            return getattr(mod, checker_name)
    raise ImportError(
        f"Could not find a FreshnessChecker class for domain '{domain_name}'. "
        f"Tried variants: {[f'{v}FreshnessChecker' for v in _name_variants(domain_name)]}"
    )

def _resolve_argmap(domain_name:str, argmap:dict|None, params:dict) -> tuple[dict, set[str]]:
    if not argmap:
        return {}, set()
    out = {}
    missing_required = set()
    for k, v in argmap.items():
        if k == 'self':
            continue  # never a real argument
        if _is_literal_token(v):
            out[k] = _literal_value(v)
            continue
        if isinstance(v, str):
            if v.startswith("optional "):
                source_name = v[len("optional "):]
                if source_name in params:
                    out[k] = params[source_name]
                continue
            if v in params:
                out[k] = params[v]
                continue
            missing_required.add(k)
            continue
        out[k] = v
    return out, missing_required

def _resolve_kwargs(domain_name:str, argmap:dict|None, params:dict) -> dict:
    resolved, _ = _resolve_argmap(domain_name, argmap, params)
    return resolved

def _annotation_allows_none(annotation) -> bool:
    if annotation is inspect._empty:
        return False
    if annotation is None or annotation is type(None):
        return True
    origin = get_origin(annotation)
    union_type = getattr(types, "UnionType", None)
    if origin is Union or origin is union_type:
        return type(None) in get_args(annotation)
    return False

def _missing_required_for_call(fn, missing_required:set[str]) -> set[str]:
    if not missing_required:
        return set()
    sig = inspect.signature(fn)
    missing = set()
    for name in missing_required:
        param = sig.parameters.get(name)
        if param is None:
            continue
        missing.add(name)
    return missing

def _missing_signature_kwargs(fn, call_kwargs:dict) -> set[str]:
    sig = inspect.signature(fn)
    missing = set()
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is not inspect._empty:
            continue
        if _annotation_allows_none(param.annotation):
            continue
        if name not in call_kwargs:
            missing.add(name)
    return missing

def _call_kwargs_for_signature(fn, params:dict) -> dict:
    sig = inspect.signature(fn)
    kwargs = {}
    for name, param in sig.parameters.items():
        if name in ("self", "res"):
            continue
        if name in params:
            kwargs[name] = params[name]
        elif param.default is not inspect._empty:
            continue
        elif _annotation_allows_none(param.annotation):
            kwargs[name] = None
    return kwargs

def _expand_process(proc_spec, params, ctx_domain_name:str):
    """Return a list of sequences; each sequence is a list of (action_name, kwargs)."""
    if proc_spec is None:
        return []
    kind = proc_spec[0]
    if kind == "single":
        _, name, argmap = proc_spec
        return [[(name, argmap or {})]]
    if kind == "and":
        _, subs = proc_spec
        sequences = [[]]
        for sub in subs:
            sub_seqs = _expand_process(sub, params, ctx_domain_name)
            sequences = [seq + s for seq in sequences for s in sub_seqs]
        return sequences
    if kind == "or":
        _, subs = proc_spec
        out = []
        for sub in subs:
            out.extend(_expand_process(sub, params, ctx_domain_name))
        return out
    raise ValueError(f"Unknown process kind: {kind}")

def _build_checker_call(domain_name:str, constraint_name:str, checker_obj, params:dict, dom):
    """Return (fn, kwargs) to call the freshness checker method."""
    fn = getattr(checker_obj, constraint_name)
    sig = inspect.signature(fn)
    kwargs = {}
    for name, param in sig.parameters.items():
        if name in ("self", "res"):
            continue
        if name in params:
            kwargs[name] = params[name]
        elif param.default is inspect._empty:
            raise KeyError(f"Missing '{name}' ...")

    if "res" in sig.parameters:
        computed_res = None
        try:
            action_params_map = _get_action_param_keys(domain_name)
        except Exception:
            action_params_map = {}
        target = getattr(dom, constraint_name, None)
        if callable(target):
            needed = list(action_params_map.get(constraint_name, []))
            call_kwargs = {}
            if needed:
                for p in needed:
                    if p in ("self", "disable_addons"):
                        continue
                    if p in params:
                        call_kwargs[p] = params[p]
            else:
                # fallback: overlap with kwargs we already prepared for the checker
                for k in kwargs:
                    call_kwargs[k] = params.get(k)
            try:
                computed_res = target(disable_addons=6, **call_kwargs)
            except TypeError:
                computed_res = target(**call_kwargs)
        else:
            st = None
            if hasattr(dom, "evaluation_get_state_tracker"):
                try:
                    st = dom.evaluation_get_state_tracker()
                except Exception:
                    st = None
            if st is not None and hasattr(st, constraint_name):
                st_target = getattr(st, constraint_name)
                if callable(st_target):
                    call_kwargs = _call_kwargs_for_signature(st_target, params)
                    computed_res = st_target(**call_kwargs)
        kwargs["res"] = computed_res

    return fn, kwargs

@pytest.fixture
def info_check_runner(domain_factory):
    """
    Usage:
        info_check_runner(domain_name, constraint_name, params, full=True|False, overrides=None, expected=True)
    
    If `overrides` is providede as a list of action names, the runner
    calls exactly those actions in order using `params` to supply their arguments, and skips graph expansion.
    
    Otherwise, it expands the mapped process for constraint_name, runs its processes on a
    fresh domain instance, and asserts the corresponding freshness checker
    returns the expected value.
    If full=True, the entire expanded action graph for each action is executed;
    otherwise, only the actions explicitly listed in the constraint process is called.
    """
    def _run(domain_name:str, constraint_name:str, params:dict, full:bool=True, overrides:list[str]|None=None, expected:int=1):
        note = "overridden" if overrides else "full" if full else "naive"
        print(f"\n---------- {constraint_name} ({note}) ----------")
        constraint_processes = _resolve_constraint_processes(domain_name)
        proc_spec = constraint_processes.get(constraint_name)
        CheckerCls = _resolve_freshness_checker_class(domain_name)
        sequences = _expand_process(proc_spec, params, domain_name) if proc_spec is not None else [[]]
        action_params_map = _get_action_param_keys(domain_name)
        if overrides:
            # Build a single branch consisting of the override actions with kwargs
            sequences = [[]]
            override_calls = []
            for action_name in overrides:
                if action_name not in action_params_map:
                    raise KeyError(f"Unknown action '{action_name}' for domain '{domain_name}'")
                needed = action_params_map[action_name]
                kwargs = {}
                for p in needed:
                    if p == 'self':
                        continue
                    if p not in params:
                        raise KeyError(f"Missing parameter '{p}' for override action '{action_name}'")
                    kwargs[p] = params[p]
                override_calls.append((action_name, kwargs, set(), True))
            sequences[0] = override_calls
            # When overrides are supplied, force full=False
            full = False
        assert sequences, f"No sequences expanded for '{constraint_name}'"
        multi_branch = len(sequences) > 1
        passed = 0
        total = len(sequences)
        for idx, seq in enumerate(sequences, start=1):
            expanded_calls = []
            if full:
                # Expand each action to include its full prerequisite graph
                for action_name, argmap in seq:
                    expanded_calls.extend(_resolve_deep_calls(domain_name, action_name, argmap, params))
                label_actions = ", ".join(fn for fn, _, _, _ in expanded_calls) if expanded_calls else "<no actions>"
            else:
                # Only call the actions directly specified by the constraint process
                for process_call in seq:
                    if len(process_call) == 4:
                        expanded_calls.append(process_call)
                        continue
                    action_name, argmap = process_call
                    resolved, missing_required = _resolve_argmap(domain_name, argmap, params)
                    expanded_calls.append((action_name, resolved, missing_required, True))
                label_actions = ", ".join(fn for fn, _, _, _ in expanded_calls) if expanded_calls else "<no actions>"
            if multi_branch:
                print(f"[INFO] actions: branch {idx}/{total}: [{label_actions}]")
            else:
                print(f"[INFO] actions: [{label_actions}]")
            dom = domain_factory(domain_name, use_innate=full)
            # NOTE: tmp fix
            branch_unavailable_reasons = []
            for fname, fkwargs, missing_required, is_root_process_action in expanded_calls:
                fn = getattr(dom, fname)
                missing_for_call = _missing_required_for_call(fn, missing_required)
                if missing_for_call:
                    message = f"{fname} missing required mapped params {sorted(missing_for_call)}"
                    if is_root_process_action:
                        branch_unavailable_reasons.append(message)
                        break
                    print(f"[INFO] skipping prerequisite {message}")
                    continue
                sig = inspect.signature(fn)
                allowed = {p.name for p in sig.parameters.values() if p.name not in ("self",)}
                call_kwargs = {}
                for k, v in fkwargs.items():
                    if k in allowed:
                        call_kwargs[k] = v
                # common cross-domain arg mismatch: map identification -> password when needed
                if "password" in allowed and "password" not in call_kwargs and "identification" in fkwargs:
                    call_kwargs["password"] = fkwargs["identification"]
                missing_signature_kwargs = _missing_signature_kwargs(fn, call_kwargs)
                if missing_signature_kwargs:
                    message = f"{fname} missing required signature params {sorted(missing_signature_kwargs)}"
                    if is_root_process_action:
                        branch_unavailable_reasons.append(message)
                        break
                    print(f"[INFO] skipping prerequisite {message}")
                    continue
                print(f"[DEBUG] invoking {fname} with kwargs={call_kwargs}")
                fn(**call_kwargs)
            if branch_unavailable_reasons:
                print(f"[INFO] branch {idx}/{total} unavailable: {'; '.join(branch_unavailable_reasons)}")
                continue
            tracker, _ = dom.helper_get_freshness()
            checker = CheckerCls(dom.helper_get_database(), tracker)
            fn, call_kwargs = _build_checker_call(domain_name, constraint_name, checker, params, dom)
            result = fn(**call_kwargs)
            status = "PASS" if result == expected else "FAIL"
            exp_txt = f"got={result}, expected={expected}"
            print(f"[INFO]   → result: {status} ({exp_txt})")
            assert result == expected
            passed += 1
        assert passed > 0, (
            f"No runnable process branches for '{constraint_name}'. "
            "Required mapped parameters were missing from params."
        )
        if multi_branch:
            print(f"[INFO] {constraint_name}: runnable branches passed ({passed}/{total}).")
    return _run

# hide progress dots so INFO logs align
def pytest_report_teststatus(report, config):
    """
    Remove the single-character progress indicator (e.g., '.') for passed tests.
    This keeps terminal output aligned with our custom [INFO] prints.
    """
    if report.when == "call" and report.passed:
        # return (shortrepr) as empty string so pytest prints nothing instead of '.'
        return report.outcome, "", report.outcome
