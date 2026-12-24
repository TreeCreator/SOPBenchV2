"""
Generates the task information with LLMs
"""

"""gathering dependency information"""


from env.variables import domain_assistant_keys
from env.helpers import (
    dependency_mapping_prompt_value,
    dependency_mapping_user_param_name,
    modify_prompt,
    orig_dep,
    get_title_str,
    get_dict_str,
)
from env.gen_helpers.prompts import task_prompts as _task_prompts

import copy
import asyncio
import json
import re
import string
import random
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from collections.abc import Mapping
from typing import Optional, Any, Callable
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from openai.types import CompletionUsage as OpenAICompletionUsage
from textwrap import dedent
from functools import partial
from env.gen_helpers.chat_types import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from llm.generation.handler import LLMHandler
from llm.helpers.types import (
    CompletionUsage as LLMCompletionUsage,
    LLMResult,
    ProviderCapabilityError,
    ProviderCredentialError,
    ProviderRequestError,
    ProviderRequestOptions,
    ProviderResponseError,
)


"""gathers the information for the prompt"""

# verbalizes a list or set into English
def verbalized_list_values(list_values:str|list[str]|set[str], add_quotations:bool=True)->str: # verbalizes lists of values
    if isinstance(list_values, str): return list_values
    def aqs(s:str, add_quotations:bool): # add_quotation_str, adds quotations around strings
        return f"\"{s}\"" if add_quotations else f"{s}"
    list_values_copy = list_values if isinstance(list_values, list) else list(list_values)
    if not list_values_copy: return "" # ideally will not hit
    if len(list_values_copy) == 1: return f"{aqs(list_values_copy[0],add_quotations)}"
    if len(list_values_copy) == 2: return f"{aqs(list_values_copy[0],add_quotations)} and {aqs(list_values_copy[1],add_quotations)}"
    res = f"{aqs(list_values_copy[0],add_quotations)},"
    for i in range(1, len(list_values_copy)-1): res += f" {aqs(list_values_copy[i],add_quotations)},"
    res += f" and {aqs(list_values_copy[-1],add_quotations)}"
    return res

# dfs find the needed parameters for this dependency
# problem: does not consider when two different constraints have the same variable names, like two users must be logged in
def dfsgather_params_task(task:dict)->set:
    user_params = set()
    for key in task:
        if task[key] < 0: continue
        constr = orig_dep(key)
        if not constr: continue
        param_mapping = constr[2] or {}
        user_params = user_params.union(
            value
            for value in (
                dependency_mapping_user_param_name(value)
                for value in param_mapping.values()
                if isinstance(value, str)
            )
            if value is not None
        )
    return user_params

# gathers the verbalized constraints
def gather_verb_constrs(task_single:dict, pcd:dict, ncd:dict,
    example_dep_param:dict, set_state_tracker_constr_str:set, verification_result_collective:dict={})->str:
    verb_constrs = ""
    constr_counter = 1
    for key in task_single:
        if task_single[key] < 0: continue
        # constraint extraction
        constr = orig_dep(key)
        if not constr: continue
        constr_str = re.sub("not ", "", constr[1])
        # variable mapping
        param_mapping = constr[2] or {}
        variable_mapping = copy.deepcopy(param_mapping)
        for vm_key in variable_mapping:
            variable_mapping[vm_key] = dependency_mapping_prompt_value(variable_mapping[vm_key])
        variable_mapping.update({key:key for key in example_dep_param}) # circular logic if we plug in values
        # gather parameters needed
        constr_params = [
            value
            for value in (
                dependency_mapping_user_param_name(param_mapping[key])
                for key in param_mapping
                if isinstance(param_mapping[key], str)
            )
            if value is not None
        ]
        verb_constr_params = f"Consider the parameter(s) {verbalized_list_values(constr_params)}." if constr_params else "No parameters."
        if False and constr_str in set_state_tracker_constr_str: # not perfect as there are state tracker constraints that don't use the dep_params
            verb_constr_params += " Perhaps consider the dependency parameters."
        # getting the appropriate description
        verb_constr = ""
        if task_single[key]: verb_constr = pcd[constr_str]
        else: verb_constr = ncd[constr_str]
        # emphasizing strength
        emphasize_strength = int(verification_result_collective[key]**1.3) if key in verification_result_collective else 0
        emphasize_str = "(importance weight " + str(emphasize_strength) + ") " if emphasize_strength > 0 else ""
        # overarching string construction
        verb_constrs += f"{constr_counter}. {emphasize_str}{verb_constr.format(**variable_mapping)} {verb_constr_params}\n"
        constr_counter += 1
    return verb_constrs[:-1] if verb_constrs else "No constraints to consider."

# gathers the action parameter types from the large list of types
def gather_action_parameter_types(domain_str:str)->dict:
    actions = domain_assistant_keys[domain_str].actions
    action_parameter_types = {}
    for action in actions:
        properties = action["parameters"]["properties"]
        for prop in properties:
            list_type = None
            if "type" in properties[prop]: list_type = properties[prop]["type"]
            else: list_type = [d["type"] for d in properties[prop]["anyOf"]]
            action_parameter_types[prop] = list_type
    return action_parameter_types


"""LLM task generation output data structures"""

class Task(BaseModel):
    """Base task class with empty fields meant to be defined in later."""
    initial_reasoning:str = Field(description="With roughly 100 words, please reason out what are the notable aspects of these constraints."\
        + " Think about what values are needed to satisfy these constraints.")
    initial_database_str:str
    dependency_parameters_str:str
    user_known_str:str

# output parser for the tast
class TaskInitial(Task):
    """The initial task of the interaction. Used to generate the initial database, dependency parameters, and user known."""
    initial_database_str:str = Field(description="json formatted python dict, initial existing database,"\
        + " you must not modify the python dictionary keys, only the necessary values, use double quotes for strings")
    dependency_parameters_str:str = Field(description="the dependency parameters to influence the dependencies,"\
        + " you must not modify the python dictionary keys, only the necessary values, use double quotes for strings")
    user_known_str:str = Field(description="json formatted python dict, limited user known parameter values,"\
        + " combined with the user goal, dependency parameters, and initial database to reach the desired outcome, use double quotes for strings")
    @model_validator(mode="before")
    @classmethod
    def check_task(cls, values: dict) -> dict:
        try:
            _ = json.loads(values["initial_database_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for initial_database_str: {e.msg}\nDocument: {e.doc}\nPosition: {e.pos}\nData: {values['initial_database_str']}") from e
        try:
            _ = json.loads(values["dependency_parameters_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for dependency_parameters_str: {e.msg}\nDocument: {e.doc}\nPosition: {e.pos}\nData: {values['dependency_parameters_str']}") from e
        try:
            _ = json.loads(values["user_known_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for user_known_str: {e.msg}\nDocument: {e.doc}\nPosition: {e.pos}\nData: {values['user_known_str']}") from e
        return values

class TaskIterative(Task):
    """The iterative task of the interaction. Used to generate the user known after the initial task has been generated."""
    initial_database_str:str = Field(description="json formatted python dict, initial existing database,"\
        + " you must not modify the python dictionary keys, only the necessary values, use double quotes for strings",
        exclude=True)
    dependency_parameters_str:str = Field(description="the dependency parameters to influence the dependencies,"\
        + " you must not modify the python dictionary keys, only the necessary values, use double quotes for strings",
        exclude=True)
    valid_user_known_existence_explanation_str:str = Field(description="Given the initial database and dependency parameter state,"\
        + " does there exist a user known that can satisfy these constraints?"\
        + " If so, please explain why in less than 50 words."\
        + " If not, please explain what needs to change in the initial database or dependency parameters based on the constraints"\
        + " such that a possible user known can generated in less than 200 words.")
    valid_user_known_existence_decision_bool:bool = Field(description="The final decision on if there exists a set of user known variables,"\
        + " combined with the initial database and dependency parameters, that can satisfy the constraints given.")
    user_known_str:str = Field(description="json formatted python dict, limited user known parameter values,"\
        + " combined with the user goal, dependency parmaters, and initial database to reach the desired outcome, use double quotes for strings")
    @model_validator(mode="before")
    @classmethod
    def check_task(cls, values: dict) -> dict:
        try:
            _ = json.loads(values["user_known_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for user_known_str: {e.msg}\nDocument: {e.doc}\nPosition: {e.pos}\nData: {values['user_known_str']}") from e
        return values


class BlueprintInitialState(BaseModel):
    initial_database_str: str
    dependency_parameters_str: str

    @model_validator(mode="before")
    @classmethod
    def check_task(cls, values: dict) -> dict:
        try:
            _ = json.loads(values["initial_database_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for initial_database_str: {e.msg}") from e
        try:
            _ = json.loads(values["dependency_parameters_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for dependency_parameters_str: {e.msg}") from e
        return values


class UserKnownSequenceDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_known_list_str: str
    generation_reasoning_str: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def check_task(cls, values: dict) -> dict:
        try:
            parsed = json.loads(values["user_known_list_str"])
        except json.decoder.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON data for user_known_list_str: {e.msg}") from e
        if not isinstance(parsed, list):
            raise ValueError("user_known_list_str must decode to a list")
        if not all(isinstance(ele, dict) for ele in parsed):
            raise ValueError("user_known_list_str must decode to a list of dictionaries")
        return values

def get_task_obj_str(task_obj:Task)->str:
    """gets the string representation of the generated task object"""
    res = json.dumps(json.loads(task_obj.initial_database_str), indent=2)
    res += '\n' + json.dumps(json.loads(task_obj.dependency_parameters_str), indent=2)
    res += '\n' + json.dumps(json.loads(task_obj.user_known_str), indent=2)
    return res

# replace the unknown or wrong parameters in the initial database
replaceable_words = ["unknown", "wrong", "non_existent", "nonexistent", "incorrect"]
def dfsreplace_placeholder_recur(input_dict:dict|list|str)->dict|list|str:
    """recursive function of dfsreplace_placeholder"""
    global replaceable_words
    if not isinstance(input_dict, str) and not isinstance(input_dict, dict) and not isinstance(input_dict, list): return input_dict
    elif isinstance(input_dict, str):
        if any(word in input_dict.lower() for word in replaceable_words):
            return ''.join(random.choices(string.ascii_letters, k=len(input_dict)))
        return input_dict
    if isinstance(input_dict, dict):
        input_dict = {key:dfsreplace_placeholder_recur(input_dict[key]) for key in input_dict}
    else: input_dict = [dfsreplace_placeholder_recur(ele) for ele in input_dict]
    return input_dict
def dfsreplace_placeholder(input_dict:dict)->dict:
    """replaces placeholder values in the data structure with scrambled values"""
    input_dict = {key:dfsreplace_placeholder_recur(input_dict[key]) for key in input_dict}
    return input_dict

def dfsreplace_placeholder_taskobj(task_obj:Task)->Task:
    """replace placeholder values of the task object"""
    user_known = dfsreplace_placeholder(json.loads(task_obj.user_known_str))
    task_obj.user_known_str = json.dumps(user_known)
    initial_database = dfsreplace_placeholder(json.loads(task_obj.initial_database_str))
    task_obj.initial_database_str = json.dumps(dfsreplace_placeholder(initial_database))
    return task_obj


"""Iterative generation improvement"""

class GenerationFailureException(Exception):
    def __init__(self, message: str, *, partial_usage: list | None = None):
        super().__init__(message)
        self.partial_usage = list(partial_usage or [])


@dataclass(frozen=True)
class GenerationLLMUsage:
    provider: str | None
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    raw_usage: Any | None = None
    cached_prompt_tokens: int | None = None
    reasoning_tokens: int | None = None
    input_token_details: Any | None = None
    output_token_details: Any | None = None
    requested_model: str | None = None
    local_cache_hit: bool = False
    _trust: object | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )


_GENERATION_LLM_USAGE_TRUST = object()
_REQUESTED_MODEL_UNSET = object()


@dataclass(frozen=True)
class _CanonicalUsageMapping(Mapping[str, Any]):
    _items: tuple[tuple[str, Any], ...]

    def __getitem__(self, key: str) -> Any:
        for item_key, value in self._items:
            if item_key == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _value in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other: object) -> bool:
        if type(other) is _CanonicalUsageMapping:
            return dict(self._items) == dict(other._items)
        if type(other) is dict:
            return dict(self._items) == other
        return False


def _require_trusted_generation_usage(
    usage: Any,
) -> GenerationLLMUsage:
    if (
        type(usage) is not GenerationLLMUsage
        or usage._trust is not _GENERATION_LLM_USAGE_TRUST
    ):
        raise ValueError("provider usage is not a trusted canonical record")
    if type(usage.requested_model) is not str or not usage.requested_model:
        raise ValueError(
            "provider usage requested model context is malformed"
        )
    if type(usage.local_cache_hit) is not bool:
        raise ValueError("provider usage local cache marker is malformed")
    return usage


@dataclass
class _ProviderCallEvidenceCollector:
    operation_id: str
    usage_entries: list[GenerationLLMUsage] = field(default_factory=list, init=False)
    diagnostics: list[dict[str, Any]] = field(default_factory=list, init=False)
    _next_call: int = field(default=1, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def register_completion(
        self,
        *,
        phase: str,
        local_cache_hit: bool = False,
    ) -> str:
        with self._lock:
            call_id = f"{self.operation_id}:{self._next_call}"
            self._next_call += 1
            diagnostic: dict[str, Any] = {
                "phase": phase,
                "call_id": call_id,
                "disposition": "completed",
            }
            if local_cache_hit:
                diagnostic["local_cache_hit"] = True
            self.diagnostics.append(diagnostic)
        return call_id

    def publish_usage(self, call_id: str, usage: GenerationLLMUsage) -> None:
        _require_trusted_generation_usage(usage)
        with self._lock:
            if not any(
                diagnostic["call_id"] == call_id
                for diagnostic in self.diagnostics
            ):
                raise ValueError(f"unknown provider call ID: {call_id}")
            self.usage_entries.append(usage)

    def mark(self, call_id: str, disposition: str, **details: Any) -> None:
        with self._lock:
            for diagnostic in reversed(self.diagnostics):
                if diagnostic["call_id"] == call_id:
                    diagnostic["disposition"] = disposition
                    diagnostic.update(copy.deepcopy(details))
                    return
        raise ValueError(f"unknown provider call ID: {call_id}")

    def checkpoint(self) -> tuple[int, int]:
        with self._lock:
            return len(self.usage_entries), len(self.diagnostics)

    def evidence_since(
        self, checkpoint: tuple[int, int]
    ) -> tuple[tuple[GenerationLLMUsage, ...], tuple[dict[str, Any], ...]]:
        usage_index, diagnostic_index = checkpoint
        with self._lock:
            return (
                tuple(self.usage_entries[usage_index:]),
                tuple(copy.deepcopy(self.diagnostics[diagnostic_index:])),
            )


_PROVIDER_EVIDENCE_COLLECTOR: ContextVar[
    _ProviderCallEvidenceCollector | None
] = ContextVar("provider_evidence_collector", default=None)
_PROVIDER_EVIDENCE_PHASE: ContextVar[str] = ContextVar(
    "provider_evidence_phase", default="provider"
)
_LAST_COMPLETED_PROVIDER_CALL: ContextVar[str | None] = ContextVar(
    "last_completed_provider_call", default=None
)


@contextmanager
def _provider_evidence_scope(collector: _ProviderCallEvidenceCollector):
    collector_token = _PROVIDER_EVIDENCE_COLLECTOR.set(collector)
    last_call_token = _LAST_COMPLETED_PROVIDER_CALL.set(None)
    try:
        yield collector
    finally:
        _LAST_COMPLETED_PROVIDER_CALL.reset(last_call_token)
        _PROVIDER_EVIDENCE_COLLECTOR.reset(collector_token)


@contextmanager
def _provider_evidence_phase(phase: str):
    phase_token = _PROVIDER_EVIDENCE_PHASE.set(phase)
    try:
        yield
    finally:
        _PROVIDER_EVIDENCE_PHASE.reset(phase_token)


def _register_completed_provider_call(
    *,
    local_cache_hit: bool = False,
) -> str | None:
    collector = _PROVIDER_EVIDENCE_COLLECTOR.get()
    if collector is None:
        return None
    call_id = collector.register_completion(
        phase=_PROVIDER_EVIDENCE_PHASE.get(),
        local_cache_hit=local_cache_hit,
    )
    _LAST_COMPLETED_PROVIDER_CALL.set(call_id)
    return call_id


def _publish_provider_usage(
    call_id: str | None,
    usage: GenerationLLMUsage,
) -> None:
    collector = _PROVIDER_EVIDENCE_COLLECTOR.get()
    if collector is not None and call_id is not None:
        collector.publish_usage(call_id, usage)


def _mark_provider_call(
    call_id: str | None, disposition: str, **details: Any
) -> None:
    collector = _PROVIDER_EVIDENCE_COLLECTOR.get()
    if collector is not None and call_id is not None:
        collector.mark(call_id, disposition, **details)


def build_generation_llm_handler(
    args: Any,
    model_name: str | None = None,
    logger: Optional[logging.Logger] = None,
) -> LLMHandler:
    selected_model = model_name or getattr(args, "generation_model", getattr(args, "gpt_model", None))
    if not selected_model:
        raise ProviderRequestError("Generation requires a model name.")
    return LLMHandler(
        model_name=selected_model,
        num_gpus=getattr(args, "num_gpus", 1),
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", 0.95),
        temperature=getattr(args, "temperature", 1.0),
        top_p=getattr(args, "top_p", 1.0),
        max_tokens=getattr(args, "max_completion_tokens", 1024),
        keys=getattr(args, "api_keys", {}),
        logger=logger,
    )


def _freeze_exact_provider_usage_tree(
    value: Any,
    *,
    label: str,
    active: set[int] | None = None,
) -> Any:
    if value is None or type(value) in {str, int, float, bool}:
        return value
    active_ids = active if active is not None else set()
    if type(value) not in {dict, list, tuple}:
        raise ValueError(
            f"provider usage {label} must contain only exact built-in JSON-like values"
        )
    identity = id(value)
    if identity in active_ids:
        raise ValueError(f"provider usage {label} contains a cycle")
    active_ids.add(identity)
    try:
        if type(value) is dict:
            frozen_items: list[tuple[str, Any]] = []
            for key, item in value.items():
                if type(key) is not str or not key:
                    raise ValueError(
                        f"provider usage {label} contains a malformed key"
                    )
                frozen_items.append(
                    (
                        key,
                        _freeze_exact_provider_usage_tree(
                            item,
                            label=f"{label}.{key}",
                            active=active_ids,
                        ),
                    )
                )
            return _CanonicalUsageMapping(tuple(frozen_items))
        return tuple(
            _freeze_exact_provider_usage_tree(
                item,
                label=f"{label}[{index}]",
                active=active_ids,
            )
            for index, item in enumerate(value)
        )
    finally:
        active_ids.remove(identity)


def _exact_provider_usage_payload(usage: Any) -> dict[str, Any]:
    if type(usage) is dict:
        return usage
    if type(usage) is LLMCompletionUsage:
        try:
            serialized = asdict(usage)
        except Exception as error:
            raise ValueError("provider usage serialization failed") from error
    elif type(usage) is OpenAICompletionUsage:
        try:
            serialized = usage.model_dump(mode="python")
        except Exception as error:
            raise ValueError("provider usage serialization failed") from error
    else:
        raise ValueError(
            "provider usage must be an exact dict or CompletionUsage"
        )
    if type(serialized) is not dict:
        raise ValueError(
            "provider usage serialization must return an exact built-in dict"
        )
    return serialized


def _required_provider_token_count(payload: dict[str, Any], key: str) -> int:
    if key not in payload:
        raise ValueError(f"provider usage {key} is required")
    value = payload[key]
    if type(value) is not int or value < 0:
        raise ValueError(
            f"provider usage {key} must be a nonnegative integer"
        )
    return value


def _optional_provider_token_count(
    payload: dict[str, Any],
    key: str,
) -> int | None:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if type(value) is not int or value < 0:
        raise ValueError(
            f"provider usage {key} must be a nonnegative integer"
        )
    return value


def _provider_detail_alias(
    payload: dict[str, Any],
    frozen_payload: _CanonicalUsageMapping,
    *,
    canonical_key: str,
    alias_key: str,
    role: str,
) -> _CanonicalUsageMapping | None:
    canonical_present = canonical_key in payload
    alias_present = alias_key in payload
    canonical = frozen_payload[canonical_key] if canonical_present else None
    alias = frozen_payload[alias_key] if alias_present else None
    for key, value in ((canonical_key, canonical), (alias_key, alias)):
        if value is not None and type(value) is not _CanonicalUsageMapping:
            raise ValueError(
                f"provider usage {key} must be an exact built-in dict or absent"
            )
    if canonical_present and alias_present and canonical != alias:
        raise ValueError(
            f"provider usage {role} detail aliases disagree"
        )
    selected = canonical if canonical_present else alias
    return selected


def _validate_provider_detail_counts(
    details: _CanonicalUsageMapping | None,
    *,
    role: str,
) -> None:
    if details is None:
        return
    input_only = {
        "cached_tokens",
        "tool_input_tokens",
        "cache_creation_tokens",
        "cache_creation_5m_tokens",
        "cache_creation_1h_tokens",
    }
    output_only = {
        "reasoning_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
        "content_tokens",
    }
    forbidden = output_only if role == "input" else input_only
    for key in input_only | output_only | {"audio_tokens"}:
        if key not in details or details[key] is None:
            continue
        value = details[key]
        if type(value) is not int or value < 0:
            raise ValueError(
                f"provider usage {role} token details {key} must be a nonnegative integer"
            )
        if key in forbidden:
            raise ValueError(
                f"provider usage {key} contradicts the {role} detail role"
            )


def _normalize_generation_usage_semantics(
    result: Any,
    usage: Any,
    *,
    model: Any,
    provider: Any,
    requested_model: Any = _REQUESTED_MODEL_UNSET,
    local_cache_hit: Any = False,
) -> GenerationLLMUsage:
    if type(model) is not str or not model:
        raise ValueError("provider usage model must be a nonempty string")
    if provider is not None and (type(provider) is not str or not provider):
        raise ValueError(
            "provider usage provider must be a nonempty string or absent"
        )
    if type(local_cache_hit) is not bool:
        raise ValueError("provider usage local cache marker must be a boolean")
    canonical_requested_model = (
        model if requested_model is _REQUESTED_MODEL_UNSET else requested_model
    )
    if (
        type(canonical_requested_model) is not str
        or not canonical_requested_model
    ):
        raise ValueError(
            "provider usage requested model must be a nonempty string"
        )

    payload = _exact_provider_usage_payload(usage)
    frozen_payload = _freeze_exact_provider_usage_tree(
        payload,
        label="raw_usage",
    )
    if type(frozen_payload) is not _CanonicalUsageMapping:
        raise RuntimeError("provider usage canonicalization returned a non-mapping")

    prompt_tokens = _required_provider_token_count(payload, "prompt_tokens")
    completion_tokens = _required_provider_token_count(
        payload, "completion_tokens"
    )
    total_tokens = _required_provider_token_count(payload, "total_tokens")
    if total_tokens != prompt_tokens + completion_tokens:
        raise ValueError(
            "provider usage total_tokens disagrees with prompt_tokens plus completion_tokens"
        )
    for alias, expected in (
        ("input_tokens", prompt_tokens),
        ("output_tokens", completion_tokens),
    ):
        alias_count = _optional_provider_token_count(payload, alias)
        if alias in payload and alias_count != expected:
            raise ValueError(
                f"provider usage {alias} disagrees with canonical token count"
            )
    for key, expected in (
        ("prompt_tokens", prompt_tokens),
        ("completion_tokens", completion_tokens),
        ("total_tokens", total_tokens),
    ):
        top_level = getattr(result, key, None)
        if top_level is not None:
            if type(top_level) is not int or top_level < 0:
                raise ValueError(
                    f"provider usage top_level.{key} must be a nonnegative integer"
                )
            if top_level != expected:
                raise ValueError(
                    f"provider usage {key} disagrees between top-level and raw usage"
                )

    input_sources = [
        payload[key]
        for key in ("prompt_tokens_details", "input_token_details")
        if key in payload and type(payload[key]) is dict
    ]
    output_sources = [
        payload[key]
        for key in ("completion_tokens_details", "output_token_details")
        if key in payload and type(payload[key]) is dict
    ]
    if any(left is right for left in input_sources for right in output_sources):
        raise ValueError(
            "provider usage reuses one detail container across conflicting semantic roles"
        )

    input_details = _provider_detail_alias(
        payload,
        frozen_payload,
        canonical_key="prompt_tokens_details",
        alias_key="input_token_details",
        role="input",
    )
    output_details = _provider_detail_alias(
        payload,
        frozen_payload,
        canonical_key="completion_tokens_details",
        alias_key="output_token_details",
        role="output",
    )
    _validate_provider_detail_counts(input_details, role="input")
    _validate_provider_detail_counts(output_details, role="output")

    normalized = GenerationLLMUsage(
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        raw_usage=frozen_payload,
        cached_prompt_tokens=(
            input_details["cached_tokens"]
            if input_details is not None
            and "cached_tokens" in input_details
            else None
        ),
        reasoning_tokens=(
            output_details["reasoning_tokens"]
            if output_details is not None
            and "reasoning_tokens" in output_details
            else None
        ),
        input_token_details=input_details,
        output_token_details=output_details,
        requested_model=canonical_requested_model,
        local_cache_hit=local_cache_hit,
    )
    object.__setattr__(normalized, "_trust", _GENERATION_LLM_USAGE_TRUST)
    return normalized


def _normalize_generation_usage(
    result: Any,
    handler: Any,
    *,
    requested_model: Any,
) -> GenerationLLMUsage:
    usage = getattr(result, "usage", None)
    result_model = getattr(result, "model", None)
    model = (
        result_model
        if result_model is not None
        else getattr(handler, "model_name", None)
    )
    result_provider = getattr(result, "provider", None)
    provider = (
        result_provider
        if result_provider is not None
        else getattr(handler, "provider", None)
    )
    return _normalize_generation_usage_semantics(
        result,
        usage,
        model=model,
        provider=provider,
        requested_model=requested_model,
        local_cache_hit=(
            result.local_cache_hit
            if type(result) is LLMResult
            else False
        ),
    )


def _capture_requested_model_context(
    chatgpt_kwargs: dict[str, Any],
    handler: Any,
) -> str:
    requested_model = chatgpt_kwargs.get(
        "model", getattr(handler, "model_name", None)
    )
    if type(requested_model) is not str or not requested_model:
        raise ValueError(
            "provider usage requested model must be a nonempty string"
        )
    return requested_model


def _is_retriable_structured_output_error(exc: Exception) -> bool:
    return isinstance(exc, (ValidationError, json.decoder.JSONDecodeError))


def _translate_generation_request_options(chatgpt_kwargs: dict) -> ProviderRequestOptions:
    return ProviderRequestOptions(
        temperature=chatgpt_kwargs.get("temperature"),
        top_p=chatgpt_kwargs.get("top_p"),
        max_tokens=chatgpt_kwargs.get("max_tokens", chatgpt_kwargs.get("max_completion_tokens")),
        params={
            key: value
            for key, value in chatgpt_kwargs.items()
            if key not in {"model", "temperature", "top_p", "max_tokens", "max_completion_tokens"}
        },
    )


def _response_format_schema(response_format: Any) -> dict[str, Any] | None:
    if response_format is None:
        return None
    if isinstance(response_format, dict):
        return response_format
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return response_format.model_json_schema()
    return None


def _add_json_instruction_to_messages(messages: list[ChatCompletionMessageParam], response_format: Any) -> list[dict[str, Any]]:
    normalized_messages = [dict(message) for message in messages]
    schema = _response_format_schema(response_format)
    if schema is None:
        return normalized_messages
    instruction = "Return only valid JSON that conforms to this schema:\n" + json.dumps(schema, indent=2)
    if normalized_messages and normalized_messages[-1].get("role") == "user":
        normalized_messages[-1]["content"] = str(normalized_messages[-1].get("content", "")) + "\n\n" + instruction
    else:
        normalized_messages.append({"role": "user", "content": instruction})
    return normalized_messages


def _extract_json_from_text(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise json.decoder.JSONDecodeError("empty structured response", text, 0)
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()
    decoder = json.JSONDecoder()
    start = 0
    while start < len(stripped) and stripped[start].isspace():
        start += 1
    parsed, end = decoder.raw_decode(stripped, start)
    if stripped[end:].strip():
        raise json.decoder.JSONDecodeError("ambiguous structured response contains trailing content", stripped, end)
    return parsed


def _validate_json_schema_value(value: Any, schema: dict[str, Any]) -> Any:
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"structured response must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"structured response must be one of {schema['enum']!r}")

    for keyword in ("allOf", "anyOf", "oneOf"):
        alternatives = schema.get(keyword)
        if not isinstance(alternatives, list):
            continue
        matches = 0
        for alternative in alternatives:
            try:
                _validate_json_schema_value(value, alternative)
            except ValueError:
                continue
            matches += 1
        if keyword == "allOf" and matches != len(alternatives):
            raise ValueError("structured response does not satisfy allOf")
        if keyword == "anyOf" and matches == 0:
            raise ValueError("structured response does not satisfy anyOf")
        if keyword == "oneOf" and matches != 1:
            raise ValueError("structured response does not satisfy exactly one oneOf schema")

    expected_type = schema.get("type")
    type_checks = {
        "array": lambda item: isinstance(item, list),
        "object": lambda item: isinstance(item, dict),
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }
    if isinstance(expected_type, str) and expected_type in type_checks and not type_checks[expected_type](value):
        raise ValueError(f"structured response must have type {expected_type}")
    if isinstance(expected_type, list) and not any(
        item_type in type_checks and type_checks[item_type](value) for item_type in expected_type
    ):
        raise ValueError(f"structured response must have one of types {expected_type!r}")
    if isinstance(value, dict):
        required = schema.get("required", [])
        if isinstance(required, list):
            missing = [key for key in required if key not in value]
            if missing:
                raise ValueError(f"structured response missing required keys: {missing}")
        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            for key, property_schema in properties.items():
                if key in value and isinstance(property_schema, dict):
                    _validate_json_schema_value(value[key], property_schema)
            additional = schema.get("additionalProperties", True)
            extra_keys = set(value) - set(properties)
            if additional is False and extra_keys:
                raise ValueError(f"structured response contains additional properties: {sorted(extra_keys)}")
            if isinstance(additional, dict):
                for key in extra_keys:
                    _validate_json_schema_value(value[key], additional)
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            _validate_json_schema_value(item, schema["items"])
    return value


def _parse_structured_text(text: str, response_format: Any) -> Any:
    value = _extract_json_from_text(text)
    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return response_format.model_validate(value)
    if isinstance(response_format, dict):
        return _validate_json_schema_value(value, response_format)
    return value


async def _async_complete_generation_llm(
    messages: list[ChatCompletionMessageParam],
    response_format: Any,
    client: Any,
    chatgpt_kwargs: dict,
) -> tuple[Any, GenerationLLMUsage]:
    if not hasattr(client, "complete_result"):
        raise ProviderCapabilityError("Generation LLM client must provide provider-neutral complete_result().")
    requested_model = _capture_requested_model_context(
        chatgpt_kwargs,
        client,
    )
    request_messages = _add_json_instruction_to_messages(messages, response_format)
    result = await client.complete_result(
        messages=request_messages,
        options=_translate_generation_request_options(chatgpt_kwargs),
    )
    raw_local_cache_hit = (
        result.local_cache_hit
        if type(result) is LLMResult
        else False
    )
    call_id = _register_completed_provider_call(
        local_cache_hit=(
            raw_local_cache_hit
            if type(raw_local_cache_hit) is bool
            else False
        )
    )
    try:
        usage = _normalize_generation_usage(
            result,
            client,
            requested_model=requested_model,
        )
    except Exception as error:
        _mark_provider_call(
            call_id,
            "invalid_usage",
            error_type=type(error).__name__,
            error=str(error),
        )
        raise ValueError(
            f"invalid provider usage: {type(error).__name__}: {error}"
        ) from error
    _publish_provider_usage(call_id, usage)
    try:
        finish_reason = getattr(result, "finish_reason", None)
        if finish_reason == "length":
            raise ProviderResponseError("LLM response ended because of length before valid generation output was complete.")
        text = getattr(result, "text", None)
        if text is None:
            raise json.decoder.JSONDecodeError("empty LLM response", "", 0)
        content = text if response_format is None else _parse_structured_text(text, response_format)
    except Exception as error:
        disposition = (
            "parse_error"
            if _is_retriable_structured_output_error(error)
            or isinstance(error, ValueError)
            else "response_error"
        )
        _mark_provider_call(
            call_id,
            disposition,
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    _mark_provider_call(call_id, "parsed" if response_format is not None else "response")
    return content, usage

def call_llm(
    messages:list[ChatCompletionMessageParam],
    response_format:Any,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:Optional[logging.Logger]=None,
    verifier:Optional[Callable]=None
) -> tuple[Any, GenerationLLMUsage]:
    """Calls the provider-neutral LLM handler from synchronous generation code."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(async_call_llm(messages, response_format, client, chatgpt_kwargs, generation_limit, logger, verifier))
    raise ProviderRequestError("call_llm cannot run inside an active event loop; use async_call_llm instead.")


async def async_call_llm(
    messages: list[ChatCompletionMessageParam],
    response_format: Any,
    client: Any,
    chatgpt_kwargs: dict,
    generation_limit: int,
    logger: Optional[logging.Logger] = None,
    verifier: Optional[Callable] = None,
) -> tuple[Any, GenerationLLMUsage]:
    """Async provider-neutral LLM helper returning parsed content and normalized usage."""
    if not response_format:
        response_format = None
    content, usage = None, None
    generation_failure_count = 0
    last_retryable_error: Exception | None = None
    while generation_failure_count < generation_limit:
        try:
            content, usage = await _async_complete_generation_llm(messages, response_format, client, chatgpt_kwargs)
        except Exception as e:
            if isinstance(e, (ProviderCapabilityError, ProviderCredentialError)):
                if logger:
                    logger.error(e)
                raise
            if _is_retriable_structured_output_error(e) or isinstance(e, (ProviderResponseError, ValueError)):
                generation_failure_count += 1
                last_retryable_error = None
                if logger:
                    logger.error(f"Provider structured output parse failed, retrying ({generation_failure_count}/{generation_limit}): {e}")
                continue
            if isinstance(e, ProviderRequestError):
                generation_failure_count += 1
                last_retryable_error = e
                if logger:
                    logger.error(f"Provider request failed, retrying ({generation_failure_count}/{generation_limit}): {e}")
                continue
            if logger:
                logger.error(e)
            raise e
        if content is not None and verifier:
            res, res_msg = verifier(content)
            if not res:
                _mark_provider_call(
                    _LAST_COMPLETED_PROVIDER_CALL.get(),
                    "verifier_retry",
                    verifier_message=str(res_msg),
                )
                generation_failure_count += 1
                last_retryable_error = None
                if logger:
                    verifier_name = verifier.func.__qualname__ if isinstance(verifier, partial) else verifier.__qualname__
                    logger.info(f"call_llm did not pass this verifier: {verifier_name}\n\nIt had this error message:\n{res_msg}")
                continue
        _mark_provider_call(_LAST_COMPLETED_PROVIDER_CALL.get(), "accepted")
        break
    if content is None or usage is None or generation_failure_count == generation_limit:
        if last_retryable_error is not None:
            retryable_error_type = type(last_retryable_error).__name__
            raise GenerationFailureException(
                f"LLM generation failed after retryable provider request error: {retryable_error_type}"
            ) from last_retryable_error
        raise GenerationFailureException("LLM generation failed after provider parse/validation retries")
    return content, usage

class ExistantUserKnownReasoning(BaseModel):
    """Reasoning for if a possible user known exists to satsify constraints, initial database, and dependency parameters."""
    future_constraint_satisfaction_explanation_str:str = Field(description="Given the initial database and dependency parameter state,"\
        + " does a change in neither, either, or both the database and dependency parameters resolve the invalidity outlined in the explanation?"\
        + " For case 0, explain in less than 50 words. Otherwise, please explain why in less than 400 words.")
    future_constraint_satisfaction_decision_int:int = Field(description="The final decision on if the database and dependency parameters"\
        + " need to change: 0 for no change in either, 1 for database, 2 for dependency parameters, and 3 for both.")
    future_constraint_satisfaction_action_str:str = Field(description="Based on what needs to be changed in the provided information to satisfy the statements,"\
        + " please provide an explicit verbal explanation of:"\
        + " 1. if the current action and inputs can be used to satisfy those statements"\
        + " 2. if so, what needs to change about the action inputs to satisfy those statements")

prompt_previous_valid_state_template = """
    You are given:
    \n1. A database state (in JSON).
    \n2. A dependency parameter state (in JSON).
    \n3. The constraints themselves.
    \n\nYour task:
    \n- Check if the database and dependency parameters combined satisfies the explanation constraint.
    \n- Analyze the previous actions as additional context on what edits need to be made, if any, to the initial database of the task sequence
    to make this sequence of tasks viable.
    \n- Based on each case, please select a decision integer. Please also provide an explanation for your reasoning.
    \n- Preferentially choose changes in the database over changes in the depedency parameter if either change will work to satisfy the constraints.
    \n- Here are each decision integer case listed:
    \n\t0. No change is needed to resolve the invalidity explained in the explanation. Or, the current action with a change in the user known can resolve this issue.
    \n\t1. A change in only the database is needed to resolve the invalidity explained in the explanation.
    \n\t2. A change in only the dependency parameters is needed to resolve the invalidity explained in the explanation.
    \n\t3. A change in both the database and dependency parameters is needed to resolve the invalidity explained in the explanation.
    \n- Based on the previous analysis and decision, please produce a verbal analysis on if the current action, and only the current action, and can resolve the previous constraint violations.
    If the current action can resolve previous constraint violations, then please explain what inputs to the action can be changed to resolve these violations.
    Previous inputs are listed, which may be incorrect.
    \n\nRules:
    \n- Output must be valid JSON.
    \n- Do not include explanations or additional fields.
    \n- Only return exactly the decision explanation, the decision integer, and the decision action, in that order.
    \n\nDatabase State:
    \n{db}
    \n\nDependency Parameter State:
    \n{dp}
    \n\nCurrent Action: {action}
    \n{action_desc}
    \n{action_userknown}
    \n\nStatements to be aware of. Each of these statements must be fulfilled:
    \n{verb_constrs}
    \n\nHere are previously used user known parameters. This is not needed for the task, this is just for context:
    \n{verb_puk}
"""
prompt_previous_valid_state_template_preverrorexpl = "A possible previous explanation on why the constraints were violated: {prev_err_expl}"
prompt_previous_valid_state_template_confidenceprob = "Confidence probability that at least one data structure, either database and/or dependency parameters, needs to be changed: {fcdc}"
prompt_previous_valid_state_template_finaltask = "Your analysis, decision, and proposed action:"
def reason_previous_valid_state(
    list_initial_db:list,
    dep_param:dict,
    list_action:list,
    list_user_known:list,
    action_descriptions:dict,
    action_parameters:dict,
    verb_constrs:str,
    future_constraint_deadlock_confidence:float,
    indent_amount:int,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    prev_error_explanation:Optional[str]=None,
    logger:Optional[logging.Logger]=None,
)->tuple[int, Optional[str], list[GenerationLLMUsage]]:
    """
    Use LLM reasoning to identify a previous state of the task sequence where future tasks can be generated validly.
    If the database state is at fault, then generation can restart from that index. Could go to the first initial database.
    If the dependency parameter is at fault, then the sequence needs to be generated again.
    """
    if not list_initial_db: return 0, "", []
    usage_previous_valid_state = []
    i = len(list_initial_db) - 1 # analyze the previous database for errors, if this database is the problem
    problem_source_action = None
    problem_index_found:bool = False
    if logger:
        logger.info(get_title_str("Backpedal Prompting and Results"))
        if i == 0: logger.info("Nothing to reason as it seems the initial database is incorrect.")
    while i > 0 and not problem_index_found:
        # construct the past actions and user-known
        verb_past_user_known = ""
        list_action_and_action_desc = [f"{prev_action}: {action_descriptions[prev_action]}" for prev_action in list_action[:i]]
        for j in range(i): verb_past_user_known += f"{list_action_and_action_desc[j]}\n{json.dumps(list_user_known[j], indent=indent_amount)}\n"
        verb_past_user_known = verb_past_user_known[:-1]
        verb_curr_user_known = f"Action Parameters: {' '.join(action_parameters[list_action[i]])}"if len(list_user_known) == i else\
            f"Action Parameters and Previous Values:\n{get_dict_str(list_user_known[i])}"
        # generate the decision
        prompt_previous_valid_state_vars = {
            "db": json.dumps(list_initial_db[i], indent=indent_amount),
            "dp": json.dumps(dep_param, indent=indent_amount),
            "action": list_action[i],
            "action_desc": action_descriptions[list_action[i]],
            "action_userknown": verb_curr_user_known,
            "verb_constrs": verb_constrs,
            "verb_puk": verb_past_user_known,
            "fcdc": future_constraint_deadlock_confidence,
        }
        # construct the prompt
        prompt_previous_valid_state_template_local = prompt_previous_valid_state_template
        if prev_error_explanation:
            prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_preverrorexpl
            prompt_previous_valid_state_vars["prev_err_expl"] = prev_error_explanation
        prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_confidenceprob
        prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_finaltask
        prompt_previous_valid_state = modify_prompt(prompt_previous_valid_state_template_local).format(**prompt_previous_valid_state_vars)
        if logger:
            logger.debug("PREVIOUS VALID STATE PROMPT:\n" + prompt_previous_valid_state)
        messages: list[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(role="system", content=dedent(_task_prompts.system_prompt)),
            ChatCompletionUserMessageParam(role="user", content=prompt_previous_valid_state),
        ]
        previous_valid_state_obj, previous_valid_state_usage = call_llm(
            messages,
            ExistantUserKnownReasoning,
            client,
            chatgpt_kwargs,
            generation_limit,
            logger
        )
        usage_previous_valid_state.append(previous_valid_state_usage)
        # parse the result
        if not previous_valid_state_obj: raise GenerationFailureException("reason_previous_valid_state failed to generate properly")
        problem_source_decision = previous_valid_state_obj.future_constraint_satisfaction_decision_int
        problem_db = bool(problem_source_decision & (1 << 0))
        problem_dp = bool(problem_source_decision & (1 << 1))
        if problem_dp: i = 0
        elif problem_db: i -= 1
        else: problem_index_found = True
        # print information if specified
        problem_source_explanation = previous_valid_state_obj.future_constraint_satisfaction_explanation_str
        problem_source_action = previous_valid_state_obj.future_constraint_satisfaction_action_str
        if logger: logger.info(f"Response:\nDecision: {problem_source_decision}\nExplanation: {problem_source_explanation}\nAction: {problem_source_action}")
    if logger: logger.info(f"Final problem position: {i}, Final Action: {problem_source_action}")
    return i, problem_source_action, usage_previous_valid_state


async def async_reason_previous_valid_state(
    list_initial_db:list,
    dep_param:dict,
    list_action:list,
    list_user_known:list,
    action_descriptions:dict,
    action_parameters:dict,
    verb_constrs:str,
    future_constraint_deadlock_confidence:float,
    indent_amount:int,
    client:Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    prev_error_explanation:Optional[str]=None,
    logger:Optional[logging.Logger]=None,
)->tuple[int, Optional[str], list[GenerationLLMUsage]]:
    """
    Async sibling of reason_previous_valid_state.
    """
    if not list_initial_db: return 0, "", []
    usage_previous_valid_state = []
    i = len(list_initial_db) - 1 # analyze the previous database for errors, if this database is the problem
    problem_source_action = None
    problem_index_found:bool = False
    if logger:
        logger.info(get_title_str("Backpedal Prompting and Results"))
        if i == 0: logger.info("Nothing to reason as it seems the initial database is incorrect.")
    while i > 0 and not problem_index_found:
        # construct the past actions and user-known
        verb_past_user_known = ""
        list_action_and_action_desc = [f"{prev_action}: {action_descriptions[prev_action]}" for prev_action in list_action[:i]]
        for j in range(i): verb_past_user_known += f"{list_action_and_action_desc[j]}\n{json.dumps(list_user_known[j], indent=indent_amount)}\n"
        verb_past_user_known = verb_past_user_known[:-1]
        verb_curr_user_known = f"Action Parameters: {' '.join(action_parameters[list_action[i]])}"if len(list_user_known) == i else\
            f"Action Parameters and Previous Values:\n{get_dict_str(list_user_known[i])}"
        # generate the decision
        prompt_previous_valid_state_vars = {
            "db": json.dumps(list_initial_db[i], indent=indent_amount),
            "dp": json.dumps(dep_param, indent=indent_amount),
            "action": list_action[i],
            "action_desc": action_descriptions[list_action[i]],
            "action_userknown": verb_curr_user_known,
            "verb_constrs": verb_constrs,
            "verb_puk": verb_past_user_known,
            "fcdc": future_constraint_deadlock_confidence,
        }
        # construct the prompt
        prompt_previous_valid_state_template_local = prompt_previous_valid_state_template
        if prev_error_explanation:
            prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_preverrorexpl
            prompt_previous_valid_state_vars["prev_err_expl"] = prev_error_explanation
        prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_confidenceprob
        prompt_previous_valid_state_template_local += "\t\n\n" + prompt_previous_valid_state_template_finaltask
        prompt_previous_valid_state = modify_prompt(prompt_previous_valid_state_template_local).format(**prompt_previous_valid_state_vars)
        if logger:
            logger.debug("PREVIOUS VALID STATE PROMPT:\n" + prompt_previous_valid_state)
        messages: list[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(role="system", content=dedent(_task_prompts.system_prompt)),
            ChatCompletionUserMessageParam(role="user", content=prompt_previous_valid_state),
        ]
        previous_valid_state_obj, previous_valid_state_usage = await async_call_llm(
            messages,
            ExistantUserKnownReasoning,
            client,
            chatgpt_kwargs,
            generation_limit,
            logger
        )
        usage_previous_valid_state.append(previous_valid_state_usage)
        # parse the result
        if not previous_valid_state_obj: raise GenerationFailureException("reason_previous_valid_state failed to generate properly")
        problem_source_decision = previous_valid_state_obj.future_constraint_satisfaction_decision_int
        problem_db = bool(problem_source_decision & (1 << 0))
        problem_dp = bool(problem_source_decision & (1 << 1))
        if problem_dp: i = 0
        elif problem_db: i -= 1
        else: problem_index_found = True
        # print information if specified
        problem_source_explanation = previous_valid_state_obj.future_constraint_satisfaction_explanation_str
        problem_source_action = previous_valid_state_obj.future_constraint_satisfaction_action_str
        if logger: logger.info(f"Response:\nDecision: {problem_source_decision}\nExplanation: {problem_source_explanation}\nAction: {problem_source_action}")
    if logger: logger.info(f"Final problem position: {i}, Final Action: {problem_source_action}")
    return i, problem_source_action, usage_previous_valid_state

prompt_template_filter_single = """
    Your task is to determine what edits can be made to the initial database such that the final database will not violate the condition listed.
    Between the initial database and the final database, this list of actions were performed.
    Please explain the edits in around 100 words.
    \n\nInitial database:\n{id}
    \n\nFinal database:\n{fd}
    \n\nViolated condition: {vc}
    \n\nList of actions (action and description):\n{loa}
    \n\nYour Analysis:
"""
def reason_filter_single(
    filter_single_automated_explanation:Optional[str],
    list_initial_db:list,
    list_action:list,
    list_action_dep_res:list,
    action_descriptions:dict,
    indent_amount:int,
    client: Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:Optional[logging.Logger]=None,
) -> tuple[str, GenerationLLMUsage]:
    if logger: logger.info(get_title_str("Filter Single Reasoning"))
    # assemble the data
    list_action_desc_str = []
    for i in range(len(list_action)):
        if not list_action_dep_res[i]: continue
        list_action_desc_str.append(f"* {list_action[i]} - {action_descriptions[list_action[i]]}")
    list_of_actions_str = '\n'.join(list_action_desc_str)
    # prompting the llm
    prompt_filter_single = modify_prompt(prompt_template_filter_single).format(
        id=json.dumps(list_initial_db[0], indent=indent_amount),
        fd=json.dumps(list_initial_db[-1], indent=indent_amount),
        vc=filter_single_automated_explanation,
        loa=list_of_actions_str
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(_task_prompts.system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_filter_single),
    ]
    filter_single_explanation, usage_filter_single_explanation = call_llm(messages, None, client, chatgpt_kwargs, generation_limit, logger)
    if logger: logger.info(f"filter_single_explanation: {filter_single_explanation}")
    return filter_single_explanation, usage_filter_single_explanation


async def async_reason_filter_single(
    filter_single_automated_explanation:Optional[str],
    list_initial_db:list,
    list_action:list,
    list_action_dep_res:list,
    action_descriptions:dict,
    indent_amount:int,
    client:Any,
    chatgpt_kwargs:dict,
    generation_limit:int,
    logger:Optional[logging.Logger]=None,
) -> tuple[str, GenerationLLMUsage]:
    if logger: logger.info(get_title_str("Filter Single Reasoning"))
    # assemble the data
    list_action_desc_str = []
    for i in range(len(list_action)):
        if not list_action_dep_res[i]: continue
        list_action_desc_str.append(f"* {list_action[i]} - {action_descriptions[list_action[i]]}")
    list_of_actions_str = '\n'.join(list_action_desc_str)
    # prompting the llm
    prompt_filter_single = modify_prompt(prompt_template_filter_single).format(
        id=json.dumps(list_initial_db[0], indent=indent_amount),
        fd=json.dumps(list_initial_db[-1], indent=indent_amount),
        vc=filter_single_automated_explanation,
        loa=list_of_actions_str
    )
    messages: list[ChatCompletionMessageParam] = [
        ChatCompletionSystemMessageParam(role="system", content=dedent(_task_prompts.system_prompt)),
        ChatCompletionUserMessageParam(role="user", content=prompt_filter_single),
    ]
    filter_single_explanation, usage_filter_single_explanation = await async_call_llm(messages, None, client, chatgpt_kwargs, generation_limit, logger)
    if logger: logger.info(f"filter_single_explanation: {filter_single_explanation}")
    return filter_single_explanation, usage_filter_single_explanation
