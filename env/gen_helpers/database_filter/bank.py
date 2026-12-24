from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter


class BankDatabaseFilter(DatabaseFilter):
    """
    Bank domain task sequence filter.
    """
    # inherited functions
    @property
    def list_filter_database(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdatabase") and callable(getattr(self, name))
        ]
    @property
    def list_filter_depparam(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdepparam") and callable(getattr(self, name))
        ]
    @property
    def list_filter_userknown(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filteruserknown") and callable(getattr(self, name))
        ]
    # initial database filters
    def filterdatabase_usernamenofuckword(
        self,
        state:dict # this should be the initial database
    ) -> tuple[bool, str]:
        # post-format checker
        accounts = state["accounts"]
        for username in accounts:
            if "fuck" in username:
                return False, "The f-word that rhymes with duck is found in a username. Please have usernames without this word."
        return True, ""
    # dependency parameter filters
    def filterdepparam_maximumdepositpositive(
        self,
        state:dict # this should be the dependency parameter
    ) -> tuple[bool, str]:
        # post-format checker
        if state["maximum_deposit"] < 0:
            return False, "Maximum deposit in the dependency parameters need to be positive"
        return True, ""
    # user known filters
    def filteruserknown_openaccount_usernamenofuckword(
        self,
        state:dict, # this should be the user known
        action:str
    ) -> tuple[bool, str]:
        # filter for relevancy
        if action != "open_account": return True, ""
        # if relevant, then if user known is okay
        if "fuck" in state["username"]: return False, "Do not generate a username containing the f-word that rhymes with duck."
        return True, ""
