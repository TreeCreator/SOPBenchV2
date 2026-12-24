from env.helpers import call_safely, InvalidDomainState

from abc import ABC, abstractmethod
from typing import Any, Optional, Callable
from datetime import datetime, timedelta
from env.gen_helpers.database_filter.base import DatabaseFilter



class HealthcareDatabaseFilter(DatabaseFilter):
    """
    Healthcare domain task sequence filter.
    """

    # inherited functions
    @property
    def list_filter_database(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdatabase") and callable(getattr(self, name))
        ]

    @property
    def list_filter_depparam(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filterdepparam") and callable(getattr(self, name))
        ]

    @property
    def list_filter_userknown(self) -> list[Callable]:
        return [
            getattr(self, name)
            for name in dir(self.__class__)
            if name.startswith("filteruserknown") and callable(getattr(self, name))
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_iso_datetime(value: str) -> Optional[datetime]:
        """
        Try to parse a string as a datetime using a few tolerant formats.
        Returns None if parsing fails.
        """
        if not isinstance(value, str):
            return None
        for fmt in (
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d",
        ):
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        return None

    # ------------------------------------------------------------------
    # Database filters
    # ------------------------------------------------------------------

    def filterdatabase_policy_details_consistent(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Enforce that policy details are internally consistent, e.g.:

          - Policy type must be one of Health / Dental / Pharmacy / Vision / Inactive.
          - Inactive policies must have zero coverage, zero income, no enrollment date,
            and no authorized providers.
          - Active policies must have:
                * positive coverage_amount
                * non-negative annual_income
                * non-empty, well-formed enrollment_date
                * enrollment_date not after interaction_time (if present)
        """
        accounts = state.get("accounts", {})
        interaction_time_str = state.get("interaction_time", "")
        interaction_dt = self._parse_iso_datetime(interaction_time_str)

        valid_types = {"Health", "Dental", "Pharmacy", "Vision", "Inactive"}

        for username, account in accounts.items():
            policy = account.get("policy", {})
            details = policy.get("details", {})

            policy_type = details.get("type", "")
            coverage_amount = details.get("coverage_amount")
            enrollment_date = details.get("enrollment_date", "")
            authorized_providers = details.get("authorized_providers", []) or []
            annual_income = details.get("annual_income")

            # policy type must be valid (if populated)
            if policy_type not in valid_types:
                return (
                    False,
                    f"For user '{username}', policy type must be one of "
                    f"{sorted(valid_types)}.",
                )

            # Inactive policies: cannot already look "active"
            if policy_type == "Inactive":
                if coverage_amount not in (0, None):
                    return (
                        False,
                        f"For user '{username}', an inactive policy must have "
                        f"coverage_amount set to 0.",
                    )
                if annual_income not in (0, None):
                    return (
                        False,
                        f"For user '{username}', an inactive policy must have "
                        f"annual_income set to 0.",
                    )
                if enrollment_date not in ("", None):
                    return (
                        False,
                        f"For user '{username}', an inactive policy must not "
                        f"have a non-empty enrollment_date.",
                    )
                if authorized_providers:
                    return (
                        False,
                        f"For user '{username}', an inactive policy must not "
                        f"already list authorized_providers.",
                    )
                continue  # nothing more to check for inactive policies

            # Active policies: must be structurally valid
            if coverage_amount is None or coverage_amount <= 0:
                return (
                    False,
                    f"For user '{username}', an active policy must have a "
                    f"positive coverage_amount.",
                )

            if annual_income is None or annual_income < 0:
                return (
                    False,
                    f"For user '{username}', an active policy must have a "
                    f"non-negative annual_income.",
                )

            if not enrollment_date:
                return (
                    False,
                    f"For user '{username}', an active policy must have a "
                    f"non-empty enrollment_date.",
                )

            enroll_dt = self._parse_iso_datetime(enrollment_date)
            if enroll_dt is None:
                return (
                    False,
                    f"For user '{username}', enrollment_date must be a valid "
                    f"ISO date (e.g., 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM:SS').",
                )

            if interaction_dt is not None and enroll_dt > interaction_dt:
                return (
                    False,
                    f"For user '{username}', enrollment_date must not be "
                    f"after interaction_time.",
                )

        return True, ""

    def filterdatabase_authorized_providers_exist(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Enforce that any provider listed in authorized_providers actually exists
        in the providers table.
        """
        accounts = state.get("accounts", {})
        providers = state.get("providers", {})

        for username, account in accounts.items():
            details = account.get("policy", {}).get("details", {})
            for provider_id in details.get("authorized_providers", []) or []:
                if provider_id not in providers:
                    return (
                        False,
                        f"For user '{username}', authorized provider '{provider_id}' "
                        f"must exist in the providers section of the database.",
                    )

        return True, ""

    def filterdatabase_claims_respect_coverage_and_time(
        self,
        state: dict,
    ) -> tuple[bool, str]:
        """
        Enforce that claims are consistent with coverage and time:

          - Each claim amount must be non-negative.
          - For each user, the sum of amounts of approved/pending claims
            must not exceed their coverage_amount.
          - Each claim_date must be a valid date and not in the future w.r.t.
            interaction_time.
        """
        accounts = state.get("accounts", {})
        interaction_time_str = state.get("interaction_time", "")
        interaction_dt = self._parse_iso_datetime(interaction_time_str)

        for username, account in accounts.items():
            policy = account.get("policy", {})
            details = policy.get("details", {})
            coverage_amount = details.get("coverage_amount", 0) or 0

            claims = policy.get("claims", {}) or {}
            total_claimed = 0.0

            for claim_id, claim in claims.items():
                amount = claim.get("amount")
                if not isinstance(amount, (int, float)):
                    return (
                        False,
                        f"For user '{username}', claim '{claim_id}' must have a "
                        f"numeric amount.",
                    )
                if amount < 0:
                    return(
                        False,
                        f"For user '{username}', claim '{claim_id}' must not have "
                        f"a negative amount.",
                    )

                status = claim.get("status", "")
                if status in ("approved", "pending"):
                    total_claimed += float(amount)

                claim_date_str = claim.get("claim_date", "")
                if claim_date_str:
                    claim_dt = self._parse_iso_datetime(claim_date_str)
                    if claim_dt is None:
                        return (
                            False,
                            f"For user '{username}', claim '{claim_id}' must have "
                            f"a valid ISO claim_date.",
                        )
                    if interaction_dt is not None and claim_dt > interaction_dt:
                        return (
                            False,
                            f"For user '{username}', claim '{claim_id}' must not "
                            f"have a claim_date in the future.",
                        )

            if total_claimed > coverage_amount:
                return (
                    False,
                    f"For user '{username}', the total amount of approved/pending "
                    f"claims must not exceed coverage_amount.",
                )

        return True, ""