from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable, Optional, Any
from functools import partial
from env.helpers import call_safely



class DatabaseFilter(ABC):
    """
    State Filter
    Analigously to RL, this filters out the impossible states.
    
    Filters for database states and user-known information. For the database state, this is specifically the initial database.
    We check for the user-known because this information will result in database.
    These filters are called after the database format checker
    """
    @property
    @abstractmethod
    def list_filter_database(self)->list[Callable]:
        """list of database filters for this domain"""
        pass
    @property
    @abstractmethod
    def list_filter_depparam(self)->list[Callable]:
        """list of dependency parameter filters for this domain"""
        pass
    @property
    @abstractmethod
    def list_filter_userknown(self)->list[Callable]:
        """list of user known filters for this domain"""
        pass
    def filter_state(
        self,
        state:dict,
        state_option:int,
        action:Optional[str]=None
    ) -> tuple[bool, list[str], list[str]]:
        """
        Takes in the generated initial database of the domain. Runs through a list of custom checkers to ensure correctness.
        
        Args:
            state (dict): database, dependency parameters, or user-known information
            state_option (int): 0. database, 1. dependency parameters, 2. user-known
            action (Optional[str]): action to filter on, if needed
        
        Returns:
            bool: boolean that denotes if the current sequence can be fullfilled or not
            list[str]: list of prompts to guide the LLM to generate the correct data to enable the task sequence
            list[str]: list of filter names that rejected the generated state
        """
        # initialize the variables
        passed_filter = True
        list_db_prompt = []
        list_failed_filter = []
        # choose the correct state filters
        state_filter_handlers: dict[int, tuple[list[Any], Callable[[Any, Any], dict[str, Any]]]] = {
            0: (self.list_filter_database, lambda state, action: {"state": state}),
            1: (self.list_filter_depparam,  lambda state, action: {"state": state}),
            2: (self.list_filter_userknown, lambda state, action: {"state": state, "action": action}),
        }
        list_state, make_kwargs = [], None
        try:
            list_state, make_kwargs = state_filter_handlers[state_option]
        except KeyError as e:
            raise ValueError(f"Unknown state_option={state_option}") from e
        filter_kwargs = make_kwargs(state, action)
        # call the filters
        for filter_state in list_state:
            state_valid, state_prompt = call_safely(filter_state, **filter_kwargs)
            if not state_valid:
                passed_filter = False
                list_failed_filter.append(filter_state.__qualname__)
                if state_prompt:
                    list_db_prompt.append(state_prompt)
                continue
            if not state_prompt: continue
            list_db_prompt.append(state_prompt)
        # gather the results
        return passed_filter, list_db_prompt, list_failed_filter
