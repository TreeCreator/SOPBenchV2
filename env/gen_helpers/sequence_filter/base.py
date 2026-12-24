from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Any
from functools import partial
from env.helpers import call_safely


def _callable_name(func: Optional[Callable]) -> str:
    """Return a stable name for plain callables and partials."""
    if func is None:
        return "None"
    if isinstance(func, partial):
        return _callable_name(func.func)
    return getattr(func, "__qualname__", getattr(func, "__name__", repr(func)))


@dataclass(frozen=True)
class SequenceFilterVerifierSpec:
    source_filter: str
    prompt: Optional[str]
    verifiers: list[Callable]


@dataclass
class SequenceFilterVerifier:
    verifier_specs: list[SequenceFilterVerifierSpec]
    last_failed_filters: list[str] = field(default_factory=list)
    last_failed_prompts: list[str] = field(default_factory=list)
    last_failure_details: list[dict[str, Any]] = field(default_factory=list)
    remaining_actions: list[str] = field(default_factory=list)
    next_action_index: Optional[int] = None

    def __call__(self, database: Optional[Any], dep_params: Optional[dict]) -> bool:
        failed_verifiers: list[str] = []
        failed_prompts: list[str] = []
        failed_details: list[dict[str, Any]] = []
        for spec in self.verifier_specs:
            spec_failed_verifiers: list[str] = []
            for gen_constr in spec.verifiers:
                if call_safely(gen_constr, database=database, dep_params=dep_params):
                    continue
                verifier_name = _callable_name(gen_constr)
                failed_verifiers.append(verifier_name)
                spec_failed_verifiers.append(verifier_name)
            if spec_failed_verifiers:
                if spec.prompt:
                    failed_prompts.append(spec.prompt)
                failed_details.append(
                    {
                        "source_filter": spec.source_filter,
                        "failed_verifiers": spec_failed_verifiers,
                        "prompt": spec.prompt,
                    }
                )
        self.last_failed_filters = failed_verifiers
        self.last_failed_prompts = failed_prompts
        self.last_failure_details = failed_details
        return not failed_verifiers


class TaskSequenceFilter(ABC):
    """
    Action Filter
    Analigously to RL, this filters out the impossible actions based on state-based logic.
    
    Implements a generation constraint, checking to see if the task in a task sequence can be successfully generated.
    Pulls in relevant domain-specific generation constraints if relevant.
    Every generation constraint has a condition to determine relevancy, and the subsequent condition to check the state if relevant.
    The implication is that the same account is used throughout the conversation.
    """
    @property
    @abstractmethod
    def list_filter_sequence(self)->list[Callable]:
        """list of task sequence filters for this domain"""
        pass
    def filter_task_sequence(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int],
        constr_action_results:list[int]
    ) -> tuple[bool, list[str], Optional[SequenceFilterVerifier], list[str]]:
        """
        Takes in a list of actions, individual constraint results, and the overall dependency result.
        Determines on a surface level if the sequence of tasks is possible.
        Conditions for if task sequences will pass is custom made through code for each domain.
        If the initial database determines if the sequence of tasks can be achieved, an additional string prompt as well as the
        corresponding callable function to verify that the initial state is generated correctly.
        
        Called when the action sequence, action constraint permutation, and action dependency results are created.
        
        Returns:
            bool: boolean that denotes if the current sequence can be fullfilled or not
            list[str]: list of prompts to guide the LLM to generate the correct data to enable the task sequence
            SequenceFilterVerifier: verifier object built from the constraints emitted by sequence filters
        """
        # call the filters
        passed_filter = True
        list_seq_prompt = []
        verifier_specs: list[SequenceFilterVerifierSpec] = []
        list_failed_filter = []
        for filter_sequence in self.list_filter_sequence:
            seq_valid, seq_prompt, seq_constr = call_safely(
                filter_sequence,
                actions=actions,
                action_task_perms=action_task_perms,
                action_task_results=action_task_results,
                constr_action_results=constr_action_results
            )
            if not seq_valid:
                passed_filter = False
                list_failed_filter.append(filter_sequence.__qualname__)
                continue
            if not seq_prompt and not seq_constr:
                continue
            if seq_prompt:
                list_seq_prompt.append(seq_prompt)
            if isinstance(seq_constr, list):
                seq_constr_list = [constr for constr in seq_constr if constr is not None]
            elif seq_constr is not None:
                seq_constr_list = [seq_constr]
            else:
                seq_constr_list = []
            if seq_constr_list:
                verifier_specs.append(
                    SequenceFilterVerifierSpec(
                        source_filter=filter_sequence.__qualname__,
                        prompt=seq_prompt,
                        verifiers=seq_constr_list,
                    )
                )
        # gather the results
        if not passed_filter: return passed_filter, [], None, list_failed_filter
        sequence_filter_verifier = SequenceFilterVerifier(verifier_specs=verifier_specs)
        return passed_filter, list_seq_prompt, sequence_filter_verifier, list_failed_filter
    @property
    @abstractmethod
    def list_filter_single(self)->list[Callable]:
        """list of task single filters for this domain"""
        pass
    def filter_task_single(
        self,
        action:str,
        action_task_perm:dict[tuple,int],
        action_task_result:bool,
        constr_action_result:bool,
        database:Any,
        dep_params:dict,
        list_user_known:list[dict]
    ) -> tuple[bool, list[str], list[str]]:
        """
        Determines if the next task can be generated based on the current state of the database and dependency parameters.
        Does both filter and verify.
        
        Called after the previous task generation and before the next task generation.
        """
        # call the filters
        list_sing_valid = []
        list_sing_prompt = []
        list_failed_filter = []
        for filter_single in self.list_filter_single:
            filter_single_kwargs = {
                "action": action,
                "action_task_perm": action_task_perm,
                "action_task_result": action_task_result,
                "constr_action_result": constr_action_result,
                "database": database,
                "dep_params": dep_params,
                "list_user_known": list_user_known,
            }
            sing_valid, sing_prompt = call_safely(filter_single, **filter_single_kwargs)
            list_sing_valid.append(sing_valid)
            if not sing_valid: list_failed_filter.append(filter_single.__qualname__)
            if sing_prompt: list_sing_prompt.append(sing_prompt)
        # return the result
        return all(list_sing_valid), list_sing_prompt, list_failed_filter
