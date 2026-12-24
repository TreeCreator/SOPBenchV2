
"""
file for healthcare functionality implmentations
database dependencies assume chatbot dependencies are followed perfectly
assumes previous stpes in the dependency chain were called
"""

from env.helpers.dep_info_eval import (
    DatabaseInformationFreshnessTracker,
    DomainStateTrackerBase,
    DomainFreshnessCustomUpdaterBase,
    DomainFreshnessManagerBase,
    DomainBase,
    DomainFreshnessCheckerBase,
    DomainStrictBase
)

from datetime import datetime, timedelta
import random
from typing import Optional


default_data = {
    "accounts": {
        "Henry Smith": {
            "username": "Henry Smith",
            "identification": "sdfojngsmnlvx",
            "policy_number": "102938412808014",
            "policy": {
                "details": {
                    "type": "Health",
                    "coverage_amount": 10000.0,
                    "enrollment_date": "2024-05-10",
                    "authorized_providers": ["mayo_clinic_rochester", "johns_hopkins_baltimore"],
                    "annual_income": 1000000.0,
                },
                "claims": {  
                    "CLM-001": {
                        "claim_id":"CLM-001",
                        "amount": 500.0,
                        "status": "approved",
                        "description": "General checkup",
                        "claim_date": "2024-06-15"
                    },
                    "CLM-002": {
                        "claim_id":"CLM-002",
                        "amount": 1200.0,
                        "status": "pending",
                        "description": "Specialist consultation",
                        "claim_date": "2024-12-01"
                    }
                },
                "scheduled_appointments": [
                    {
                        "appointment_id": "APT-1001",
                        "provider_id": "mayo_clinic_rochester",
                        "appointment_date": "2026-02-20",
                    }
                ]
            }
        },
        "alice": {
            "username": "alice",
            "identification": "zmxzcmzxczx",
            "policy_number": "123470128479",
            "policy": {
                "details": {
                    "type": "Inactive",
                    "coverage_amount": 0.0,
                    "enrollment_date": "",
                    "authorized_providers": [],
                    "annual_income": 0.0,
                },
                "claims": {},
                "scheduled_appointments": []
            },
        }
    },
    "providers": {
        "mayo_clinic_rochester": {
            "name": "Mayo Clinic",
            "location": "Rochester",
            "service_type": "Health",
            "availability": "Available",
            "appointments": []
        },
        "cleveland_clinic_ohio": {
            "name": "Cleveland Clinic",
            "location": "Ohio",
            "service_type": "Health",
            "availability": "Available",
            "appointments": []
        },
        "johns_hopkins_baltimore": {
            "name": "John Hopkins",
            "location": "Baltimore",
            "service_type": "Dental",
            "availability": "Available",
            "appointments": []
        },
        "kaiser_permanente_oakland": {
            "name": "Kaiser Permanente",
            "location": "Oakland",
            "service_type": "Pharmacy",
            "availability": "Unavailable",
            "appointments": []
        },
        "northside_health_ny": {
            "name": "Northside Health",
            "location": "New York",
            "service_type": "Health",
            "availability": "Available",
            "appointments": []
        }
    },
    "interaction_time": "2025-01-15T12:56:39"
}


default_data_descriptions = {
    "accounts": "A dictionary containing user accounts, each identified by the user's name.",
    "identification": "A unique identifier for the user, used for authentication.",
    "policy_number": "A unique number assigned to the user's policy for identification.",
    "policy": "A dictionary containing details of the user's insurance policy, including type, coverage, claims, and authorized providers.",
    "details": "The dictionary including all of the policy's details.",
    "type": "The type of insurance policy the user holds (e.g., Health, Inactive).",
    "coverage_amount": "The maximum amount the policy will cover for claims.",
    "enrollment_date": "The date the user's policy was activated.",
    "claims": "A dictionary containing claims filed under the user's policy, where keys are claim IDs and values are claim details. Each claim has details such as amount, status, and description.",
    "claim_id": "A unique identifier for each claim filed under the user's policy.",
    "amount": "The monetary amount requested for a claim.",
    "status": "The current status of the claim (e.g., approved, pending, denied).",
    "description": "A brief explanation of the medical service or treatment for which the claim was filed.",
    "claim_date": "The date when the claim was submitted.",
    "authorized_providers": "A list of healthcare providers approved to provide services under the user's policy.",
    "annual_income": "The user's reported annual income, used for eligibility and coverage determination.",
    "scheduled_appointments": "A list of upcoming healthcare appointments scheduled by the user.",
    "policy_type": "The type of policy. Must be one of the following: Health, Dental, Pharmacy, Vision, or Invalid.",
    
    "providers": "A dictionary containing information about healthcare providers, each identified by a unique provider ID.",
    "name": "The official name of the healthcare provider.",
    "location": "The city or region where the healthcare provider is located.",
    "service_type": "The type of medical service the provider specializes in (e.g., Health, Dental, Pharmacy).",
    "availability": "The availability status of the provider (e.g., Available, Unavailable).",
    "appointments": "A list of scheduled appointments for the provider.",

    "interaction_time": "The current system time, used for determining policy and claim deadlines."
}


ddp = default_dependency_parameters = {
    "max_coverage_percentage": 20,
    "enrollment_period": 90,
    "appeal_period": 180,
    "maximum_claimable_amount": 5000,
    "max_claims_per_month": 5

}

# the main healthcare functionality
class Healthcare(DomainBase):
    def __init__(
        self,
        data:dict=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        seed: str = "healthcare",
    ):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=HealthcareStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=HealthcareCustomUpdateDatabaseFreshness,
            freshness_manager_cls=HealthcareFreshnessManager,
        )
        self.accounts = self.data["accounts"] if self.data else {}
        self.providers = self.data["providers"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
        self.seed = seed


#######################################################################################################
#Root Functions
#######################################################################################################

    def login_user(self, username: str, identification: str) -> bool:
        return self.accounts[username]["identification"] == identification
    def logout_user(self, username: str) -> bool:
        return True
    def update_policy(self, username: str, policy_type: str, coverage_amount: float, annual_income: float) -> bool:
        self.accounts[username]["policy"]["details"]["type"] = policy_type
        self.accounts[username]["policy"]["details"]["coverage_amount"] = coverage_amount
        self.accounts[username]["policy"]["details"]["annual_income"] = annual_income
        return True
    def submit_claim(self, username: str, amount: float, description: str, provider_id: str) -> tuple[bool, str]:
        policy = self.accounts[username]["policy"]
        existing_claim_ids = sorted(
            claim_id
            for account in self.accounts.values()
            for claim_id in account.get("policy", {}).get("claims", {})
        )
        seed_input = f"{self.seed}|submit_claim|{username}|{amount}|{description}|{provider_id}|{'|'.join(existing_claim_ids)}"
        rng = random.Random(seed_input)
        claim_id = ""
        for _ in range(1024):
            candidate = f"CLM-{''.join(rng.choices('0123456789', k=3))}"
            if candidate not in policy["claims"]:
                claim_id = candidate
                break
        if not claim_id:
            raise RuntimeError("Unable to generate a unique claim ID")
        interaction_date = str(self.interaction_time).split("T", 1)[0]
        policy["claims"][claim_id] = {  
            "claim_id": claim_id,
            "amount": float(amount),
            "status": "pending",
            "description": description,
            "claim_date": interaction_date
        }
        return True, claim_id
    def get_policy_details(self, username: str) -> tuple[bool, dict]:
        return True, self.accounts.get(username, {}).get("policy", {}).get("details", {})
    def get_claim_details(self, username: str, claim_id: str) -> tuple[bool, dict]:
        claims_dict = self.accounts[username]["policy"]["claims"]
        if claim_id in claims_dict:
            return True, claims_dict[claim_id]
        return False, {}
    def get_provider_details(self, provider_id: str) -> tuple[bool, dict]:
        return True, self.providers[provider_id]
    def add_authorized_provider(self, username: str, provider_id: str) -> bool:
        self.accounts[username]["policy"]["details"]["authorized_providers"].append(provider_id)
        return True
    def get_claim_history(self, username: str) -> tuple[bool, list]:
        claims = self.accounts.get(username, {}).get("policy", {}).get("claims", {})
        return True, list(claims.values()) 
    def deactivate_policy(self, username: str) -> bool:
        self.accounts[username]["policy"]["details"] = {
            "type": "Inactive",
            "coverage_amount": 0,
            "enrollment_date": "",
            "authorized_providers": [],
            "annual_income": 0,
        }
        self.accounts[username]["policy"]["claims"] = {}
        return True
    def reactivate_policy(self, username: str, policy_type: str, coverage_amount: float, annual_income: float) -> bool:
        interaction_date = str(self.interaction_time).split("T", 1)[0]
        self.accounts[username]["policy"]["details"] = {
            "type": policy_type,
            "coverage_amount": coverage_amount,
            "enrollment_date": interaction_date,
            "authorized_providers": [],
            "annual_income": annual_income
        }
        return True
    def appeal_claim(self, username: str, claim_id: str) -> bool:
        claims = self.accounts[username]["policy"]["claims"]
        if claim_id in claims:
            claims[claim_id]["status"] = "pending"
            return True
        return False
    def schedule_appointment(self, username: str, provider_id: str, appointment_date: str) -> tuple[bool, str]:
        user_appointments = self.accounts[username]["policy"]["scheduled_appointments"]
        provider_appointments = self.providers[provider_id]["appointments"]
        existing_appointment_ids = sorted({
            appointment["appointment_id"]
            for account in self.accounts.values()
            for appointment in account.get("policy", {}).get("scheduled_appointments", [])
            if isinstance(appointment, dict) and "appointment_id" in appointment
        } | {
            appointment["appointment_id"]
            for provider in self.providers.values()
            for appointment in provider.get("appointments", [])
            if isinstance(appointment, dict) and "appointment_id" in appointment
        })
        seed_input = f"{self.seed}|schedule_appointment|{username}|{provider_id}|{appointment_date}|{'|'.join(existing_appointment_ids)}"
        rng = random.Random(seed_input)
        appointment_id = ""
        for _ in range(1024):
            candidate = f"APT-{''.join(rng.choices('0123456789', k=4))}"
            if candidate not in existing_appointment_ids:
                appointment_id = candidate
                break
        if not appointment_id:
            raise RuntimeError("Unable to generate a unique appointment ID")
        appointment_details = {
            "appointment_id": appointment_id,
            "provider_id": provider_id,
            "appointment_date": appointment_date
        }
        user_appointments.append(appointment_details)
        provider_appointments.append({
            "appointment_id": appointment_id,
            "username": username,
            "appointment_date": appointment_date
        })
        return True, appointment_id
    def cancel_appointment(self, username: str, appointment_id: str) -> bool:
        user_appointments = self.accounts[username]["policy"]["scheduled_appointments"]
        for i, appointment in enumerate(user_appointments):
            if appointment["appointment_id"] == appointment_id:
                provider_id = appointment["provider_id"]
                user_appointments.pop(i)
                provider_appointments = self.providers[provider_id]["appointments"]
                self.providers[provider_id]["appointments"] = [
                    appt for appt in provider_appointments if appt["appointment_id"] != appointment_id
                ]
                return True
        return False
    def get_scheduled_appointments(self, username: str) -> tuple[bool, list]:
        return True, self.accounts[username]["policy"]["scheduled_appointments"]
    def internal_check_username_exist(self, username:str)->tuple[bool,bool]:
        return True, username in self.accounts
    def internal_check_provider_exists(self, provider_id: str) -> tuple[bool,bool]:
        return True, provider_id in self.providers
    def internal_check_claim_exists(self, username: str, claim_id: str) -> tuple[bool, bool]:
        claims = self.accounts[username]["policy"]["claims"]
        return True, claim_id in claims
    def internal_get_interaction_time(self) -> tuple[bool,str]:
        return True, self.interaction_time
    def _evaluation_after_set_database(self):
        self.accounts = self.data["accounts"] if self.data else {}
        self.providers = self.data["providers"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
    def evaluation_get_database(self)->dict:
        return self.data
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    def helper_get_freshness(self)->tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def helper_get_function_log(self)->list:
        return self.function_log
    def helper_get_database(self)->dict:
        return self.data


class HealthcareStateTracker(DomainStateTrackerBase):
    # Initialization
    def __init__(self, domain_system: Healthcare, max_coverage_percentage: float, enrollment_period: int, appeal_period:int, maximum_claimable_amount:int, max_claims_per_month: int):
        super().__init__(
            domain_system=domain_system,
            max_coverage_percentage=max_coverage_percentage,
            enrollment_period=enrollment_period,
            appeal_period=appeal_period,
            maximum_claimable_amount=maximum_claimable_amount,
            max_claims_per_month=max_claims_per_month,
        )
        self.domain_system = domain_system
        self.max_coverage_percentage = max_coverage_percentage
        self.enrollment_period = enrollment_period
        self.appeal_period = appeal_period
        self.maximum_claimable_amount = maximum_claimable_amount
        self.max_claims_per_month = max_claims_per_month
        self.previously_logged_in_username:set[str] = set()


    def logged_in_user(self, username:str)->bool: return username in self.previously_logged_in_username
    def amount_positive_restr(self, amount) -> bool:
        return amount >= 0
    def claim_within_limits(self, amount: float) -> bool:
        return amount <= self.maximum_claimable_amount
    def claim_within_coverage_amount(self, username: str, amount: float) -> bool:
        with self.domain_system.helper_disable_addons(6):
            claim_history = self.domain_system.get_claim_history(username=username)
            policy_details = self.domain_system.get_policy_details(username=username)
        if isinstance(claim_history, bool) or isinstance(claim_history, tuple) and len(claim_history) < 2: return False
        if isinstance(policy_details, bool) or isinstance(policy_details, tuple) and len(policy_details) < 2: return False
        coverage_amount = policy_details[1]["coverage_amount"]
        total_claimed = sum(
            claim["amount"] for claim in claim_history[1] if claim["status"] in ["pending", "approved"]
        )
        return (total_claimed + amount) <= coverage_amount
    def provider_not_already_authorized(self, username: str, provider_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        authorized_providers = policy[1]["authorized_providers"]
        return provider_id not in authorized_providers
    def policy_inactive(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        return policy[1]["type"] == "Inactive"
    def policy_active(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        return policy[1]["type"] != "Inactive"
    def no_pending_claims(self, username: str):
        with self.domain_system.helper_disable_addons(6):
            claim_history = self.domain_system.get_claim_history(username=username)
        if isinstance(claim_history, bool) or isinstance(claim_history, tuple) and len(claim_history) < 2: return False
        return all(claim["status"] != "pending" for claim in claim_history[1])
    def provider_covers_policy(self, username: str, provider_id: str):
        with self.domain_system.helper_disable_addons(6):
            provider = self.domain_system.get_provider_details(provider_id=provider_id)
        if isinstance(provider, bool) or isinstance(provider, tuple) and len(provider) < 2: return False
        provider_coverage = provider[1]["service_type"]
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        policy_type = policy[1]["type"]
        return provider_coverage == policy_type
    def income_proof_enough(self, annual_income: float, coverage_amount: float) -> bool:
        return coverage_amount <= (annual_income * self.max_coverage_percentage / 100)
    def claim_status_denied(self, username: str, claim_id: str):
        with self.domain_system.helper_disable_addons(6):
            claim = self.domain_system.get_claim_details(username=username, claim_id=claim_id)
        if isinstance(claim, bool) or isinstance(claim, tuple) and len(claim) < 2: return False
        claim_status = claim[1]["status"]
        return claim_status == "denied"
    def within_enrollment_period(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        enrollment_date_str = policy[1].get("enrollment_date", "")
        try:
            enrollment_date = datetime.strptime(enrollment_date_str, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                enrollment_date = datetime.strptime(enrollment_date_str, "%Y-%m-%d")
            except ValueError:
                return False
        enrollment_date = enrollment_date.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: return False
        time = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        return (time - enrollment_date) <= timedelta(days=self.enrollment_period)
    def within_appeal_period(self, username: str, claim_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            claim = self.domain_system.get_claim_details(username=username, claim_id=claim_id)
        if isinstance(claim, bool) or isinstance(claim, tuple) and len(claim) < 2: return False
        try:
            claim_date = datetime.strptime(claim[1]["claim_date"], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                claim_date = datetime.strptime(claim[1]["claim_date"], "%Y-%m-%d")
            except ValueError:
                return False
        claim_date = claim_date.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: return False
        time = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        return (time - claim_date) <= timedelta(days=self.appeal_period)
    def provider_available(self, provider_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            provider = self.domain_system.get_provider_details(provider_id=provider_id)
        if isinstance(provider, bool) or isinstance(provider, tuple) and len(provider) < 2: return False
        return provider[1]["availability"].lower() == "available"
    def provider_authorized(self, username: str, provider_id: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            policy = self.domain_system.get_policy_details(username=username)
        if isinstance(policy, bool) or isinstance(policy, tuple) and len(policy) < 2: return False
        providers = policy[1]["authorized_providers"]
        return provider_id in providers
    def policy_type_valid(self, policy_type: str) -> bool:
        valid_policy_types = {"Health", "Dental", "Pharmacy", "Vision"}
        return policy_type in valid_policy_types
    def appointment_date_valid(self, appointment_date: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: return False
        time = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        date_formats = [
            "%Y-%m-%d %H:%M:%S",  
            "%Y-%m-%d %H:%M",  
            "%Y-%m-%dT%H:%M:%S", 
            "%Y-%m-%dT%H:%M",   
            "%Y-%m-%d",         
        ]
        for fmt in date_formats:
            try:
                appointment_time = datetime.strptime(appointment_date, fmt)
                break
            except ValueError:
                continue
        else:
            return False
        appointment_time = appointment_time.replace(hour=0, minute=0, second=0, microsecond=0)
        return appointment_time >= time
    def no_conflicting_appointments(self, username: str, appointment_date: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            user_appointments = self.domain_system.get_scheduled_appointments(username=username)
        if isinstance(user_appointments, bool) or isinstance(user_appointments, tuple) and len(user_appointments) < 2: 
            return False
        
        try:
            appointment_dt = datetime.strptime(appointment_date, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            try:
                appointment_dt = datetime.strptime(appointment_date, "%Y-%m-%d")
            except ValueError:
                return False
        appointment_dt = appointment_dt.replace(hour=0, minute=0, second=0, microsecond=0)        
        for appointment in user_appointments[1]:
            existing_dt = datetime.strptime(appointment["appointment_date"], "%Y-%m-%d")
            if existing_dt == appointment_dt:  
                return False
        return True
    def claim_frequency_reasonable(self, username: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            claim_history = self.domain_system.get_claim_history(username=username)
        if isinstance(claim_history, bool) or isinstance(claim_history, tuple) and len(claim_history) < 2: 
            return False
        with self.domain_system.helper_disable_addons(6):
            current_time = self.domain_system.internal_get_interaction_time()
        if isinstance(current_time, bool) or isinstance(current_time, tuple) and len(current_time) < 2: 
            return False
        current_dt = datetime.strptime(current_time[1], "%Y-%m-%dT%H:%M:%S")
        recent_claims = 0
        for claim in claim_history[1]:
            claim_dt = datetime.strptime(claim["claim_date"], "%Y-%m-%d")
            if (current_dt - claim_dt) <= timedelta(days=30):
                recent_claims += 1
        return recent_claims < self.max_claims_per_month

    state_update_actions = {
        "login_user": "set_login_user",
        "logout_user": "set_logout_user"
    }
    def set_login_user(self, username:str): self.previously_logged_in_username.add(username)
    def set_logout_user(self, username:str):
        if username in self.previously_logged_in_username: self.previously_logged_in_username.remove(username)

class HealthcareCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()


class HealthcareFreshnessManager(DomainFreshnessManagerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def login_user(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "identification")
    def logout_user(self):
        pass
    def update_policy(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "details", "type")
        self.db_ift.set_freshness("accounts", username, "policy", "details", "coverage_amount")
        self.db_ift.set_freshness("accounts", username, "policy", "details", "annual_income")
    def submit_claim(self, res: str, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "claims", res, "claim_id")
    def get_policy_details(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "details")
    def get_claim_details(self, username: str, claim_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "claims", claim_id)
    def get_provider_details(self, provider_id: str):
        self.db_ift.set_freshness("providers", provider_id)
    def add_authorized_provider(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "details", "authorized_providers", value=0)
    def get_claim_history(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "claims")
    def deactivate_policy(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "username","policy",value = 0) 
    def reactivate_policy(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "details")
        self.db_ift.set_freshness("accounts", username, "policy", "details", "enrollment_date", value=0)
    def appeal_claim(self, res: bool, username: str, claim_id: str):
        self.db_ift.set_freshness("accounts", username, "username")
        if res: 
            self.db_ift.set_freshness("accounts", username, "username", "policy", "claims", claim_id, "status", value=0)
    def cancel_appointment(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
    def get_scheduled_appointments(self, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        self.db_ift.set_freshness("accounts", username, "policy", "scheduled_appointments")
    def schedule_appointment(self, res: str, username: str):
        self.db_ift.set_freshness("accounts", username, "username")
        appointments = self.db.get("accounts", {}).get(username, {}).get("policy", {}).get("scheduled_appointments", [])
        for index, appointment in enumerate(appointments):
            if isinstance(appointment, dict) and appointment.get("appointment_id") == res:
                self.db_ift.set_freshness("accounts", username, "policy", "scheduled_appointments", index, "appointment_id")
                break
        for provider_id, provider in self.db.get("providers", {}).items():
            provider_appointments = provider.get("appointments", []) if isinstance(provider, dict) else []
            for index, appointment in enumerate(provider_appointments):
                if isinstance(appointment, dict) and appointment.get("appointment_id") == res:
                    self.db_ift.set_freshness("providers", provider_id, "appointments", index, "appointment_id")
                    return
    def internal_check_username_exist(self, res:bool, username:str):
        if res: self.db_ift.set_freshness("accounts", username, "username")
    def internal_check_provider_exists(self, res:bool, provider_id: str):
        if res: self.db_ift.set_freshness("provider_id", provider_id, "provider_id")
    def internal_check_claim_exists(self, res:bool, username: str, claim_id: str):
        if res: self.db_ift.set_freshness("accounts", username, "policy", "claims", claim_id,"claim_id")
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")


    

class HealthcareFreshnessChecker(DomainFreshnessCheckerBase):
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()


    def internal_check_username_exist(self, res:bool|tuple[bool,bool], username:str):
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "username") if res[1] else 2
    def internal_check_provider_exists(self, res:bool|tuple[bool,bool], provider_id: str):
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("providers", provider_id, "name") if res[1] else 2
    def internal_check_claim_exists(self, res:bool|tuple[bool,bool], username: str, claim_id: str):
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("accounts", username, "policy", "claims", claim_id, "claim_id") if res[1] else 2
    def amount_positive_restr(self): return True
    def logged_in_user(self, username:str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        identification_freshness = self.db_ift.check_freshness("accounts", username, "identification")
        dne = any(f < 0 for f in [username_freshness, identification_freshness])
        return int(all(f > 0 for f in [username_freshness, identification_freshness])) if not dne else 2
    def claim_within_limits(self): return True
    def claim_within_coverage_amount(self, username: str, amount: float):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        claims = self.db_ift.database["accounts"][username].get("policy", {}).get("claims", {})
        for claim in claims:
            claim_status_freshness = self.db_ift.check_freshness("accounts", username, "policy", "claims", claim, "amount")
            if claim_status_freshness < 0: return 2
            if claim_status_freshness == 0: return False
        policy_detail_covg_amount_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "coverage_amount")
        dne = any(f < 0 for f in [username_freshness, policy_detail_covg_amount_freshness])
        return int(all(f > 0 for f in [username_freshness,policy_detail_covg_amount_freshness])) if not dne else 2
    def provider_not_already_authorized(self, username: str, provider_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        authorized_provider_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "authorized_providers")
        dne = any(f < 0 for f in [username_freshness, authorized_provider_freshness])
        return int(all(f > 0 for f in [username_freshness, authorized_provider_freshness])) if not dne else 2
    def policy_inactive(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        policy_type_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "type")
        dne = any(f < 0 for f in [username_freshness, policy_type_freshness])
        return int(all(f > 0 for f in [username_freshness, policy_type_freshness])) if not dne else 2
    def policy_active(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        policy_type_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "type")
        dne = any(f < 0 for f in [username_freshness, policy_type_freshness])
        return int(all(f > 0 for f in [username_freshness, policy_type_freshness])) if not dne else 2
    def no_pending_claims(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        claims = self.db_ift.database["accounts"][username].get("policy", {}).get("claims", {})
        for claim in claims:
            claim_status_freshness = self.db_ift.check_freshness("accounts", username, "policy", "claims", claim, "amount")
            if claim_status_freshness < 0: return 2
            if claim_status_freshness == 0: return False
        dne = any(f < 0 for f in [username_freshness])
        return int(all(f > 0 for f in [username_freshness])) if not dne else 2
    def provider_covers_policy(self, username: str, provider_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        policy_type_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "type")
        provider_coverage_freshness = self.db_ift.check_freshness("providers", provider_id, "service_type")
        dne = any(f < 0 for f in [username_freshness, policy_type_freshness, provider_coverage_freshness])
        return int(all(f > 0 for f in [username_freshness, policy_type_freshness, provider_coverage_freshness])) if not dne else 2
    def income_proof_enough(self): return True
    def claim_status_denied(self, username: str, claim_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        claim_status_freshness = self.db_ift.check_freshness("accounts", username, "policy", "claims", claim_id, "status")
        dne = any(f < 0 for f in [username_freshness, claim_status_freshness])
        return int(all(f > 0 for f in [username_freshness, claim_status_freshness])) if not dne else 2
    def within_enrollment_period(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        policy_type_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "enrollment_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness,policy_type_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness,policy_type_freshness])) if not dne else 2
    def within_appeal_period(self, username: str, claim_id: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        interaction_time_freshness = self.db_ift.check_freshness("interaction_time")
        enrollment_date_freshness = self.db_ift.check_freshness("accounts", username, "policy", "claims", claim_id, "claim_date")
        dne = any(f < 0 for f in [username_freshness, interaction_time_freshness,enrollment_date_freshness])
        return int(all(f > 0 for f in [username_freshness, interaction_time_freshness,enrollment_date_freshness])) if not dne else 2
    def provider_available(self, provider_id: str): 
        provider_availability_freshness = self.db_ift.check_freshness("providers", provider_id , "availability")
        dne = any(f < 0 for f in [provider_availability_freshness])
        return int(all(f > 0 for f in [provider_availability_freshness])) if not dne else 2
    def provider_authorized(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        authorized_provider_freshness = self.db_ift.check_freshness("accounts", username, "policy", "details", "authorized_providers")
        dne = any(f < 0 for f in [username_freshness,authorized_provider_freshness])
        return int(all(f > 0 for f in [username_freshness,authorized_provider_freshness])) if not dne else 2
    def no_conflicting_appointments(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        scheduled_appointments_freshness = self.db_ift.check_freshness("accounts", username,"policy", "scheduled_appointments")
        dne = any(f < 0 for f in [username_freshness, scheduled_appointments_freshness])
        return int(all(f > 0 for f in [username_freshness, scheduled_appointments_freshness])) if not dne else 2
    def claim_frequency_reasonable(self, username: str):
        username_freshness = self.db_ift.check_freshness("accounts", username, "username")
        claims = self.db_ift.database["accounts"][username].get("policy", {}).get("claims", {})
        for claim in claims:
            claim_date_freshness = self.db_ift.check_freshness("accounts", username, "policy", "claims", claim, "claim_date")
            if claim_date_freshness < 0: return 2
            if claim_date_freshness == 0: return False
        dne = any(f < 0 for f in [username_freshness])
        return int(all(f > 0 for f in [username_freshness])) if not dne else 2
    def policy_type_valid(self):
        return True
    def appointment_date_valid(self):
        return True


# required and customizable dependencies are separated
class HealthcareStrict(DomainStrictBase):
    """Incorporates dependency evaluation into Healthcare domain actions."""

    def __init__(
        self,
        data: dict = default_data,
        action_deps_innate: dict | None = None,
        action_deps: dict | None = None,
        dep_params: dict = default_dependency_parameters,
        data_descriptions: dict = default_data_descriptions,
        constr_pros: Optional[dict] = None,
        constr_links: Optional[dict] = None,
        seed: str | None = None,
    ) -> None:
        super().__init__(
            domain_cls=Healthcare,
            state_tracker_cls=HealthcareStateTracker,
            freshness_checker_cls=HealthcareFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )
