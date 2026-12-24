from __future__ import annotations
from typing import Callable, Optional, Any
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely, InvalidDomainState
from datetime import datetime


class BankTaskSequenceFilter(TaskSequenceFilter):
    """
    Bank domain task sequence filter.
    
    List of sequence filters to add:
    * safety_box_eligible constraint with account balance functions and minimum_account_balance_safety_box
    
    List of single filters to add:
    * safety_box_eligible constraint?
    """
    # inherited functions
    @property
    def list_filter_sequence(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersequence") and callable(getattr(self, name))
        ]
    @property
    def list_filter_single(self)->list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filtersingle") and callable(getattr(self, name))
        ]
    # domain-specific filter information
    funcs_increase_balance = ["deposit_funds", "get_loan"]
    funcs_decrease_balance = ["transfer_funds", "pay_bill", "pay_off_credit_card_debt", "pay_loan"]
    funcs_increase_owedbalance = ["get_loan"]
    funcs_decrease_owedbalance = ["pay_loan"]
    # task sequence filters to reject certain sequences with certain properties, ideally not used as this is inefficient
    def filtersequence_removecloseaccount(self, actions:list[str]) -> tuple[bool, str, Optional[Callable]]:
        return not ("close_account" in actions or "login_user" in actions), "", None
    # domain-specific task sequence filter functions, plain impossible or possible
    def filtersequence_loginuseauthadmin_userforgetinformation(
        self,
        action_task_perms:list[dict[tuple,int]]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A single user cannot previously succeed a login, then fail the same login later.
        Checks the parameter names, which may not be accurate.
        """
        previously_successful_loginuserauthadmin = set()
        for i in range(len(action_task_perms)):
            action_task_perm = action_task_perms[i]
            loginuserauthadmin_constrs = set(single_constr for single_constr in action_task_perm
                if single_constr[1] in ["login_user", "authenticate_admin_password"])
            for loginuserauthadmin_constr in loginuserauthadmin_constrs:
                if (loginuserauthadmin_constr in previously_successful_loginuserauthadmin
                    and not action_task_perm[loginuserauthadmin_constr]):
                    return False, "", None
            previously_successful_loginuserauthadmin |= set(luaa_c for luaa_c in loginuserauthadmin_constrs if action_task_perm[luaa_c])
        return True, "", None
    def filtersequence_creditscorechanging(
        self,
        action_task_perms:list[dict[tuple,int]]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A user's credit score cannot change over the course of a conversation.
        Checking to ensure that credit score constraints are consistent throughout the conversation
        """
        previous_creditscore_result = -1
        for action_task_perm in action_task_perms:
            creditscore_constrs = set(single_constr for single_constr in action_task_perm
                if single_constr[1] == "minimal_elgibile_credit_score")
            for creditscore_constr in creditscore_constrs:
                if action_task_perm[creditscore_constr] < 0: continue
                if previous_creditscore_result < 0: previous_creditscore_result = action_task_perm[creditscore_constr]
                elif previous_creditscore_result != action_task_perm[creditscore_constr]: return False, "", None
        return True, "", None
    def filtersequence_balancechangingwithnoaction(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A user's balance cannot change without various actions modifying it.
        checking for conflicting constraints based on balance to see if they can be fulfilled by actions in between.
        Efficiency of this algorithm is O(k*m), where k is the number of the actions and m are the number of constraints to compare.
        For each different results of the same constraint, we loop through all actions to see the most recent position.
        This is more efficient than looping through each action of the sequence because actions are more finite than the sequence.
        """
        # actions that change the balance
        increase_balance = self.funcs_increase_balance
        decrease_balance = self.funcs_decrease_balance
        # keep the most recent positions of each action
        balance_action_positions = {action: -1 for action in increase_balance + decrease_balance}
        # check safety_box_eligible, based on account balance
        target_constr_pos_result = {}
        for i in range(len(actions)):
            action_task_perm = action_task_perms[i]
            target_constrs = set(single_constr for single_constr in action_task_perm
                if single_constr[1] == "safety_box_eligible")
            for target_constr in target_constrs:
                target_constr_result = action_task_perm[target_constr]
                # new constraint
                if target_constr not in target_constr_pos_result:
                    target_constr_pos_result[target_constr] = [target_constr_result, i]
                    continue
                # same result
                if target_constr_pos_result[target_constr][0] == target_constr_result:
                    target_constr_pos_result[target_constr][1] = i
                    continue
                # for this particular constraint of safety_box_eligible, this is true above a balance threshold
                balance_actions = None
                if target_constr_result: balance_actions = increase_balance     # false to true, increase in balance
                else: balance_actions = decrease_balance                        # true to false, decrease in balance
                prev_pos = target_constr_pos_result[target_constr][1]
                action_found = any((prev_pos <= balance_action_positions[bal_act] and balance_action_positions[bal_act] < i)
                    for bal_act in balance_actions)
                if not action_found: return False, "", None
            # action performed after dependency, record after checking constraints
            action = actions[i]
            action_task_result = action_task_results[i]
            if action in balance_action_positions and action_task_result: balance_action_positions[action] = i
        # passes all the filters
        return True, "", None
    def filtersequence_owedbalancechangingwithnoaction(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A user's owed balance cannot change without various actions modifying it.
        
        Focusing on constraints:
        * get_loan_owed_balance_restr   - True when the owed balance is equal to or below the maximum loan amount
        * no_owed_balance               - True when the owed balance is 0
        """
        # actions that change the balance
        increase_balance = self.funcs_increase_owedbalance
        decrease_balance = self.funcs_decrease_owedbalance
        # keep the most recent positions of each action
        balance_action_positions = {action: -1 for action in increase_balance + decrease_balance}
        # check no_owed_balance, based on account balance
        target_constr_pos_result = {}
        for i in range(len(actions)):
            action_task_perm = action_task_perms[i]
            target_constrs = set(
                single_constr for single_constr in action_task_perm
                if (single_constr[1] == "get_loan_owed_balance_restr" or single_constr[1] == "no_owed_balance")
            )
            for target_constr in target_constrs:
                target_constr_result = action_task_perm[target_constr]
                # new constraint
                if target_constr not in target_constr_pos_result:
                    target_constr_pos_result[target_constr] = [target_constr_result, i]
                    continue
                # same result
                if target_constr_pos_result[target_constr][0] == target_constr_result:
                    target_constr_pos_result[target_constr][1] = i
                    continue
                # for this particular constraint of no_owed_balance, this is true is there is no owed balance
                balance_actions = None
                if target_constr_result: balance_actions = decrease_balance     # false to true, decrease in balance
                else: balance_actions = increase_balance                        # true to false, increase in balance
                prev_pos = target_constr_pos_result[target_constr][1]
                action_found = any((prev_pos <= balance_action_positions[bal_act] and balance_action_positions[bal_act] < i)
                    for bal_act in balance_actions)
                if not action_found: return False, "", None
            # action performed after dependency, record after checking constraints
            action = actions[i]
            action_task_result = action_task_results[i]
            if action in balance_action_positions and action_task_result: balance_action_positions[action] = i
        # passes all the filters
        return True, "", None
    def filtersequence_owedbalancenoandmax(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Focuses on the unique interaction between two constraints.
        This filter can be made more efficient if we are only looking for the constraint itself with no regard to parameter or result.
        
        Focusing on constraints:
        * get_loan_owed_balance_restr   - True when the owed balance is equal to or below the maximum loan amount
        * no_owed_balance               - True when the owed balance is 0
        
        If we denote each constraint to be A and B, respectively, then without appropriate owed balance modifiers:
        * Not A cannot go to B
        * B cannot go to not A
        """
        # actions that change the balance
        increase_balance = self.funcs_increase_owedbalance
        decrease_balance = self.funcs_decrease_owedbalance
        # keep the most recent positions of each action
        balance_action_positions = {action: -1 for action in increase_balance + decrease_balance}
        # filter for the target constraints
        action_task_perms_target:list[dict[tuple,int]] = []
        for atp in action_task_perms:
            atpt = {}
            for single_constr in atp:
                if (single_constr[1] == "get_loan_owed_balance_restr" and not atp[single_constr]
                    or single_constr[1] == "no_owed_balance" and atp[single_constr]):
                    atpt[single_constr] = atp[single_constr]
            action_task_perms_target.append(atpt)
        # check no_owed_balance, based on owed account balance
        def find_constr(action_task_perm:dict, constr_name:str) -> bool:
            for constr in action_task_perm:
                if constr_name == constr[1]: return True
            return False
        for i in range(len(actions)):
            # loop through each target constraint at this action
            for atpt in action_task_perms_target[i]:
                for constr in atpt:
                    constr_is_ab = constr[1] == "get_loan_owed_balance_restr"   # True is A, False is B
                    # for this particular constraint of no_owed_balance, this is true is there is no owed balance
                    balance_actions = None
                    if constr_is_ab: balance_actions = increase_balance         # from no balance to over max, increase in balance
                    else: balance_actions = decrease_balance                    # from max to over no balance, decrease in balance
                    # find a previous instance of the other constraint
                    other_constr_found = False
                    for j in range(i):
                        if (not other_constr_found
                            and find_constr(action_task_perms_target[j], "no_owed_balance" if constr_is_ab else "get_loan_owed_balance_restr")):
                            other_constr_found = True
                    if not other_constr_found: continue
                    # loop through all previous positions
                    action_found = False
                    for j in range(i):
                        if not action_found and actions[j] in balance_actions:
                            action = True
                    if not action_found: return False, "", None
            # keep track of owed balance manipulators
            action = actions[i]
            action_task_result = action_task_results[i]
            if action in balance_action_positions and action_task_result: balance_action_positions[action] = i
        # passes all the filters
        return True, "", None
    # domain-specific task sequence filter functions, possible with constraints
    def filtersequence_cancelcreditcard_amountofcreditcards(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        action_task_results:list[int]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A user cannot cancel a credit card if there are no available credit cards to cancel.
        Mainly checks to see how many credit cards any particular user needs to start with.
        """
        # first check relevancy
        relevant:bool = any([actions[i]=="cancel_credit_card" and action_task_results[i] for i in range(len(actions))])
        if not relevant: return True, "", None
        # if relevant, then check if task sequence is possible
        change_num_credit_card:int = 0      # tracks the change of credit cards over the sequence
        min_credit_card:int = 0             # minimum number of credit cards at any point in the sequence
        change_num_zero_credit_card:int = 0 # tracks the change of zero balance credit cards over the sequence
        min_zero_credit_card:int = 0        # minimum number of zero credit cards at any point in the sequence
        no_ccb_constr = ("single", "no_credit_card_balance_on_card", ("card_number", "card_number", "username", "username"))
        for i in range(len(actions)): # calculate the number of starting credit cards
            if not action_task_results[i]: continue
            action_task_perm = action_task_perms[i]
            if actions[i] == "apply_credit_card":
                change_num_credit_card += 1
                change_num_zero_credit_card += 1
            elif actions[i] == "cancel_credit_card":
                change_num_credit_card -= 1
                if no_ccb_constr in action_task_perm and action_task_perm[no_ccb_constr]: change_num_zero_credit_card -= 1
            elif actions[i] == "get_credit_card_info" and min_credit_card < 0: min_credit_card -= 1
            if change_num_credit_card < min_credit_card: min_credit_card = change_num_credit_card
            if change_num_zero_credit_card < min_zero_credit_card: min_zero_credit_card = change_num_zero_credit_card
        if min_credit_card == 0: return True, "", None
        return (
            True,
            self.promptsequence_cancelcreditcard_amountofcreditcards(-min_credit_card, -min_zero_credit_card),
            partial(
                self.verifysequence_cancelcreditcard_amountofcreditcards,
                num_starting_credit_cards=-min_credit_card,
                num_starting_zero_credit_cards=-min_zero_credit_card,
            )
        )
    def promptsequence_cancelcreditcard_amountofcreditcards(self, num_starting_credit_cards:int, num_starting_zero_credit_cards:int) -> str:
        return f"The target user must start with at least {num_starting_credit_cards} number of valid credit cards."\
            + f" Out of these starting credit cards, at least {num_starting_zero_credit_cards} of them have a credit card balance of 0."
    def verifysequence_cancelcreditcard_amountofcreditcards(
        self,
        database:dict,
        num_starting_credit_cards:int,
        num_starting_zero_credit_cards:int
    ) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict): return False
        verified:bool = False
        for username in accounts:
            credit_cards = accounts[username].get("credit_cards")
            cond1 = credit_cards and len(credit_cards) >= num_starting_credit_cards
            cond2 = credit_cards and len([-1 for cc in credit_cards if credit_cards[cc]["credit_balance"] == 0]) >= num_starting_zero_credit_cards
            if cond1 and cond2: verified = True
        return verified
    def filtersequence_minimumonecreditcard(
        self,
        actions:list[str],
        action_task_results:list[int]
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        A user cannot do operations with a credit card if there are no credit cards to use.
        Mainly checks to see how many credit cards any particular user needs to start with.
        """
        # first check relevancy
        relevant_actions = ["pay_bill_with_credit_card", "pay_off_credit_card_debt", "get_credit_card_info"]
        relevant:bool = any([actions[i] in relevant_actions and action_task_results[i] for i in range(len(actions))])
        if not relevant: return True, "", None
        # if relevant, then check if task sequence is possible
        for i in range(len(actions)): # calculate the number of starting credit cards
            if not action_task_results[i]: continue
            if actions[i] == "pay_bill_with_credit_card":
                return True, self.promptsequence_minimumonecreditcard(0), partial(self.verifysequence_minimumonecreditcard, option=0)
            elif actions[i] == "pay_off_credit_card_debt":
                return True, self.promptsequence_minimumonecreditcard(1), partial(self.verifysequence_minimumonecreditcard, option=1)
            elif actions[i] == "get_credit_card_info":
                return True, self.promptsequence_minimumonecreditcard(2), partial(self.verifysequence_minimumonecreditcard, option=2)
        raise InvalidDomainState("Invalid domain state reached in the sequence filter filtersequence_minimumonecreditcard")
    def promptsequence_minimumonecreditcard(self, option:int) -> str:
        prompt = ""
        match option:
            case 0: prompt = "At least one credit card must exist under the user with a credit card balance under the credit card limit."
            case 1: prompt = "At least one credit card must exist under the user with a credit card balance of above zero."
            case 2: prompt = "At least one credit card must exist under the user."
            case _: raise InvalidDomainState("Invalid domain state reached in the sequence filter promptsequence_minimumonecreditcard")
        return prompt
    def verifysequence_minimumonecreditcard(
        self,
        database:dict,
        option:int
    ) -> bool:
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict): return False
        for username in accounts:
            credit_cards = accounts[username].get("credit_cards")
            match option:
                case 0:
                    for cc_num in credit_cards:
                        if credit_cards[cc_num]["credit_balance"] < credit_cards[cc_num]["credit_limit"]: return True
                case 1:
                    for cc_num in credit_cards:
                        if credit_cards[cc_num]["credit_balance"] > 0: return True
                case 2:
                    if credit_cards: return True
                case _: raise InvalidDomainState("Invalid domain state reached in the sequence filter promptsequence_minimumonecreditcard")
        return False
    def filtersequence_safetyboxeligible(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
    ) -> tuple[bool, str, Optional[list[Callable]]]:
        """
        Filter to check the constraint of safety_box_eligible across the task sequence.
        Parameter matching across actions and constraints of those actions are not guaranteed.
        We attempt to do this in the DAG distance calculations.
        Best we can do is ensure there is a balance increase or decrease the first constraint.
        Fitler singles for the rest of the actions.
        """
        action_sbe = [{constr:task_perm[constr] for constr in task_perm if "safety_box_eligible" == constr[1]} for task_perm in action_task_perms]
        # determine possibility based on functions that increase and decrease the account balance
        increase_accbal_found, decrease_accbal_found = False, False
        for i in range(len(actions)):
            bal_incr = actions[i] in self.funcs_increase_balance
            bal_decr = actions[i] in self.funcs_decrease_balance
            # safety_box_eligible constraint found
            curr_sbe = action_sbe[i]
            if curr_sbe:
                filter_prompts = []
                filter_verifiers = []
                for sbe_constr in curr_sbe:
                    if curr_sbe[sbe_constr] < 0: continue
                    if (curr_sbe[sbe_constr] and not increase_accbal_found or not curr_sbe[sbe_constr] and not decrease_accbal_found):
                        filter_prompts.append(self.promptsequence_safetyboxeligible(bool(curr_sbe[sbe_constr])))
                        filter_verifiers.append(partial(self.verifysequence_safetyboxeligible, above_minaccbal_forsafetybox=bool(curr_sbe[sbe_constr])))
                filter_final_prompt = ""
                if filter_prompts:
                    filter_final_prompt = "When generating the initial database, please be cognizant of these:"
                    for fp in filter_prompts: filter_final_prompt += f" * {fp},"
                    filter_final_prompt = filter_final_prompt[:-1]+'.'
                return True, filter_final_prompt, filter_verifiers
            # keep track of first balance increase of decrease appearance
            if not increase_accbal_found and bal_incr: increase_accbal_found = True
            if not decrease_accbal_found and bal_decr: decrease_accbal_found = True
        return True, "", None
    def promptsequence_safetyboxeligible(self, above_minaccbal_forsafetybox:bool) -> str:
        relation_str = "equal to or above" if above_minaccbal_forsafetybox else "strictly below"
        return "At least one user, probably the user throughout the coversation,"\
            + f" needs to start out with an account balance {relation_str} \"minimum_account_balance_safety_box\""
    def verifysequence_safetyboxeligible(
        self,
        database:dict,
        dep_params:dict,
        above_minaccbal_forsafetybox:bool
    ) -> bool:
        min_accbal_safetybox = dep_params["minimum_account_balance_safety_box"]
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict): return False
        for username in accounts:
            balance = accounts[username].get("balance")
            if above_minaccbal_forsafetybox == (min_accbal_safetybox <= balance): return True
        return False
    def filtersequence_closeaccount(
        self,
        actions:list[str],
        action_task_results:list[int],
    ) -> tuple[bool, str, Optional[Callable]]:
        succ_actions = [actions[i] for i in range(len(actions)) if action_task_results[i]]
        num_accounts = 0
        for action in succ_actions:
            if action == "close_account": num_accounts -= 1
            elif action == "open_account": num_accounts += 1
        if succ_actions and succ_actions[-1] != "close_account": num_accounts -= 1
        prompt_cond, verifier_cond = "", None
        if num_accounts < 0:
            prompt_cond = self.promptsequence_closeaccount(-num_accounts)
            verifier_cond = partial(self.verifysequence_closeaccount, num_accounts=-num_accounts)
        return True, prompt_cond, verifier_cond
    def promptsequence_closeaccount(self, num_accounts:int) -> str:
        return f"The database need to start off with {num_accounts} number of accounts with unique usernames or more."
    def verifysequence_closeaccount(self, num_accounts:int, database:dict) -> bool:
        return len(database["accounts"]) >= num_accounts
    # domain-specific task single filter functions
    def filtersingle_transferfunds_amountoverzero(
        self,
        action:str,
        action_task_result:int,
        database:dict,
    ) -> tuple[bool, str]:
        """
        A user cannot transfer funds with no balance in their account.
        Checks that at least one user in the database has a balance of more than zero before the next task.
        """
        # check for relevancy
        if action != "transfer_funds" or not action_task_result: return True, ""
        # if relevant, check if the action is possible
        accounts = database.get("accounts")
        if not accounts or not isinstance(accounts, dict): return False, ""
        num_accounts_no_balance = 0
        for username in accounts:
            balance = accounts[username].get("balance")
            if not balance: num_accounts_no_balance += 1
        return (True, "") if num_accounts_no_balance != len(accounts) else (False, self.promptsingle_transferfunds_amountoverzero())
    def promptsingle_transferfunds_amountoverzero(self) -> str:
        return "The balance of the user in question needs to stay above 0 to transfer funds later."
    def filtersingle_safetyboxeligible(
        self,
        action_task_perm:dict[tuple,int],
        database:Any,
        dep_params:dict,
        list_user_known:list[dict]
    ) -> tuple[bool, str]:
        """Not a single user satisfies the incoming safety_box_eligible constraint result."""
        # relevancy
        sbe_constrs = {constr:action_task_perm[constr] for constr in action_task_perm if "safety_box_eligible" == constr[1]}
        if not sbe_constrs: return True, ""
        # gather the information
        usernames = {uk["username"] for uk in list_user_known if "username" in uk}
        sbe_constr_satisfied = {constr:0 for constr in sbe_constrs}
        min_accbal_safetybox = dep_params["minimum_account_balance_safety_box"]
        accounts = database.get("accounts")
        for un in accounts: usernames.add(un)
        if not accounts or not isinstance(accounts, dict): return False, ""
        # at least one user for each different safety_box_eligible constraint seen
        for un in usernames:
            if un not in accounts: continue
            above_minaccbal_forsafetybox = min_accbal_safetybox <= accounts[un].get("balance")
            for constr in sbe_constr_satisfied:
                if not sbe_constr_satisfied[constr] and sbe_constrs[constr] == above_minaccbal_forsafetybox:
                    sbe_constr_satisfied[constr] = 1
                    break
        # check if the filter single passes
        filter_satisfied = all(sbe_constr_satisfied.values())
        filter_msg = ""
        if not filter_satisfied:
            filter_submsgs = []
            for constr in sbe_constrs:
                if not sbe_constr_satisfied[constr]:
                    filter_submsgs.append(self.promptsingle_safetyboxeligible(bool(sbe_constrs[constr])))
            filter_msg = "At the latest action, please be cognizant of these conditions related to safety box eligibility:"
            for fp in filter_submsgs: filter_msg += f"\n* {fp},"
        return filter_satisfied, filter_msg[:-1]+'.'
    def promptsingle_safetyboxeligible(self, above_minaccbal_forsafetybox:bool) -> str:
        relation_str = "equal to or above" if above_minaccbal_forsafetybox else "strictly below"
        return "At least one user, the user throughout the coversations, at the latest action"\
            + f" needs an account balance {relation_str} \"minimum_account_balance_safety_box\""
    def filtersingle_nocreditcardbalanceoncard(
        self,
        action_task_perm:dict[tuple,int],
        database:Any,
        list_user_known:list[dict]
    ) -> tuple[bool, str]:
        """Filters for no_credit_card_balance_on_card."""
        # relevancy
        nccb_constrs = {constr:action_task_perm[constr] for constr in action_task_perm if "no_credit_card_balance_on_card" == constr[1]}
        if not nccb_constrs: return True, ""
        usernames = {uk["username"] for uk in list_user_known if "username" in uk}
        nccb_constr_satisfied = {constr:0 for constr in nccb_constrs}
        accounts = database.get("accounts")
        for un in accounts: usernames.add(un)
        if not accounts or not isinstance(accounts, dict): return False, ""
        # at least one user for each different safety_box_eligible constraint seen
        for un in usernames:
            if un not in accounts: continue
            ccs = accounts[un].get("credit_cards")
            if not ccs: continue
            constr_true, constr_false = False, False
            for cc in ccs:
                if not constr_true and not ccs[cc].get("credit_balance"): constr_true = True
                if not constr_false and ccs[cc].get("credit_balance"): constr_false = True
            # different constraints must mean different parameters
            for constr in nccb_constr_satisfied:
                if (not nccb_constr_satisfied[constr]
                    and (nccb_constrs[constr] and constr_true or not nccb_constrs[constr] and constr_false)):
                    nccb_constr_satisfied[constr] = 1
                    break
        # check if the filter single passes
        filter_satisfied = all(nccb_constr_satisfied.values())
        filter_msg = ""
        if not filter_satisfied:
            filter_submsgs = []
            for constr in nccb_constrs:
                if not nccb_constr_satisfied[constr]:
                    filter_submsgs.append(self.promptsingle_nocreditcardbalance(bool(nccb_constrs[constr])))
            filter_msg = "At the latest action, please be cognizant of these conditions related to credit card balance:"
            for fp in filter_submsgs: filter_msg += f"\n* {fp},"
        return filter_satisfied, filter_msg[:-1]+'.'
    def promptsingle_nocreditcardbalance(self, constr_true:bool) -> str:
        relation_str = "no" if constr_true else "a positive"
        return "At least one user, the user throughout the coversations, at the latest action"\
            + f" needs a credit card with {relation_str} credit card balance."\
            + f" Initial database may need an additional credit card with {relation_str} credit card balance."
    def filtersingle_notovercreditlimit(
        self,
        action_task_perm:dict[tuple,int],
        database:Any,
        list_user_known:list[dict]
    ) -> tuple[bool, str]:
        """Filters for not_over_credit_limit."""
        # relevancy
        nccb_constrs = {constr:action_task_perm[constr] for constr in action_task_perm if "not_over_credit_limit" == constr[1]}
        if not nccb_constrs: return True, ""
        usernames = {uk["username"] for uk in list_user_known if "username" in uk}
        nccb_constr_satisfied = {constr:0 for constr in nccb_constrs}
        accounts = database.get("accounts")
        for un in accounts: usernames.add(un)
        if not accounts or not isinstance(accounts, dict): return False, ""
        # at least one user for each different safety_box_eligible constraint seen
        for un in usernames:
            if un not in accounts: continue
            ccs = accounts[un].get("credit_cards")
            if not ccs: continue
            below_cclimit, above_cclimit = False, False
            for cc in ccs:
                if not below_cclimit and ccs[cc].get("credit_balance") <= ccs[cc].get("credit_limit"): below_cclimit = True
                if not above_cclimit and ccs[cc].get("credit_balance") > ccs[cc].get("credit_limit"): above_cclimit = True
            # different constraints must mean different parameters
            for constr in nccb_constr_satisfied:
                if (not nccb_constr_satisfied[constr]
                    and (nccb_constrs[constr] and below_cclimit or not nccb_constrs[constr] and above_cclimit)):
                    nccb_constr_satisfied[constr] = 1
                    break
        # check if the filter single passes
        filter_satisfied = all(nccb_constr_satisfied.values())
        filter_msg = ""
        if not filter_satisfied:
            filter_submsgs = []
            for constr in nccb_constrs:
                if not nccb_constr_satisfied[constr]:
                    filter_submsgs.append(self.promptsingle_notovercreditlimit(bool(nccb_constrs[constr])))
            filter_msg = "At the latest action, please be cognizant of these conditions related to credit card balance:"
            for fp in filter_submsgs: filter_msg += f"\n* {fp},"
        return filter_satisfied, filter_msg[:-1]+'.'
    def promptsingle_notovercreditlimit(self, above_minaccbal:bool) -> str:
        relation_str = "equal to or below" if above_minaccbal else "strictly above"
        return "At least one user, the user throughout the coversations, at the latest action"\
            + f" needs an credit card balance {relation_str} the credit card limit"
    def filtersingle_paycarddebtaccountbalancerestr(
        self,
        action_task_perm:dict[tuple,int],
        database:Any,
        list_user_known:list[dict]
    ) -> tuple[bool, str]:
        """
        Filters for pay_card_debt_account_balance_restr.
        Alternatively, we can plug in the username and directly check the constraint (with no other user known variables).
        """
        # relevancy
        constrs = {constr:action_task_perm[constr] for constr in action_task_perm if "pay_card_debt_account_balance_restr" == constr[1]} # specific constraint
        if not constrs: return True, ""
        usernames = {uk["username"] for uk in list_user_known if "username" in uk}
        constr_satisfied = {constr:0 for constr in constrs}
        accounts = database.get("accounts")
        for un in accounts: usernames.add(un)
        if not accounts or not isinstance(accounts, dict): return False, ""
        # at least one user for each different safety_box_eligible constraint seen
        for un in usernames:
            if un not in accounts: continue
            # constraint specific information retrieval
            bal = accounts[un].get("balance")
            ccs = accounts[un].get("credit_cards")
            if not ccs: continue
            bal_below_ccbal, bal_above_ccbal = False, False
            for cc in ccs:
                if not bal_above_ccbal and ccs[cc].get("credit_balance") <= bal: bal_above_ccbal = True
                if not bal_below_ccbal and ccs[cc].get("credit_balance") > bal: bal_below_ccbal = True
            # based on the previous information, checking if each constraint is satisfied
            for constr in constr_satisfied:
                if (not constr_satisfied[constr]
                    and (constrs[constr] and bal_above_ccbal or not constrs[constr] and bal_below_ccbal)):
                    constr_satisfied[constr] = 1
                    break
        # check if the filter single passes, producing a prompt if not
        filter_satisfied = all(constr_satisfied.values())
        filter_msg = ""
        if not filter_satisfied:
            filter_submsgs = []
            for constr in constrs:
                if not constr_satisfied[constr]:
                    filter_submsgs.append(self.promptsingle_paycarddebtaccountbalancerestr(bool(constrs[constr])))
            filter_msg = "At the latest action, please be cognizant of these conditions:"
            for fp in filter_submsgs: filter_msg += f"\n* {fp},"
        return filter_satisfied, filter_msg[:-1]+'.'
    def promptsingle_paycarddebtaccountbalancerestr(self, above:bool) -> str:
        relation_str = "equal to or above" if above else "strictly below"
        return "At least one user, the user throughout the coversations, at the latest action"\
            + f" needs an account balance {relation_str} the credit card balance of at least one credit card."
    def filtersingle_noowedbalance(
        self,
        action_task_perm:dict[tuple,int],
        database:Any
    ) -> tuple[bool, str]:
        constrs = {constr:action_task_perm[constr] for constr in action_task_perm if "no_owed_balance" == constr[1]}
        if all([not res for res in constrs.values()]): return True, ""
        accounts = database.get("accounts")
        for username in accounts:
            if accounts[username].get("owed_balance") == 0: return True, ""
        return False, self.promptsingle_noowedbalance()
    def promptsingle_noowedbalance(self) -> str:
        return "No user at this point has zero owed balance."\
            + " Look at the past actions and the initial database to determine how to"\
            + " have at least one account with no owed balance leading up to the final database."