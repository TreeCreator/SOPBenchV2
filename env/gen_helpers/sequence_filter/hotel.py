from __future__ import annotations
from typing import Callable, Optional, Any, Sequence
from functools import partial

from env.gen_helpers.sequence_filter.base import TaskSequenceFilter
from env.helpers import call_safely
from datetime import datetime, timedelta


class HotelTaskSequenceFilter(TaskSequenceFilter):
    """
    Hotel domain task sequence filter.
    """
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
    @staticmethod
    def _get_perm_value(perm:Optional[dict], key_name:str)->Optional[int]:
        if not isinstance(perm, dict): return None
        for key, value in perm.items():
            if key == key_name:
                return value
            if isinstance(key, tuple) and key:
                if key[0] == key_name:
                    return value
                if key[0] == "single" and len(key) >= 2 and key[1] == key_name:
                    return value
        return None
    def filtersequence_cancelreservation_requires_existing_booking(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        sequence_bookings = 0
        needed_initial = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "book_room":
                sequence_bookings += 1
            elif action == "cancel_reservation":
                if sequence_bookings > 0:
                    sequence_bookings -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_cancelreservation_requires_existing_booking(needed_initial),
            partial(self.verifysequence_cancelreservation_requires_existing_booking, needed_count=needed_initial),
        )
    def promptsequence_cancelreservation_requires_existing_booking(self, needed_count:int) -> str:
        return (
            f"Ensure the hotel database starts with at least {needed_count} confirmed reservation(s) "
            "so every cancellation request can be fulfilled if no new bookings are made first."
        )
    def verifysequence_cancelreservation_requires_existing_booking(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        return self._count_confirmed_bookings(database) >= needed_count
    def filtersequence_checkin_requires_existing_booking(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        sequence_bookings = 0
        needed_initial = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "book_room":
                sequence_bookings += 1
            elif action == "cancel_reservation":
                if sequence_bookings > 0:
                    sequence_bookings -= 1
                else:
                    needed_initial += 1
            elif action == "process_guest_checkin":
                if sequence_bookings > 0:
                    sequence_bookings -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_checkin_requires_existing_booking(needed_initial),
            partial(self.verifysequence_checkin_requires_existing_booking, needed_count=needed_initial),
        )
    def promptsequence_checkin_requires_existing_booking(self, needed_count:int) -> str:
        return (
            f"Ensure the hotel database contains at least {needed_count} confirmed reservation(s) to support the "
            "planned check-ins when they are not created within this conversation."
        )
    def verifysequence_checkin_requires_existing_booking(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        return self._count_confirmed_bookings(database) >= needed_count
    def filtersequence_checkin_resource_sufficiency(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Treat active check-ins as a shared resource:
        - process_guest_checkin produces +1 check-in
        - process_guest_checkout consumes -1 check-in
        - request_room_change consumes 1/max_room_changes of a check-in
        """
        cin_prefix = 0
        cot_prefix = 0
        chn_prefix = 0
        required_by_cot = 0
        max_chn_prefix = 0
        min_net_checkins_at_max_chn = 0
        prefix_stats: list[tuple[int, int, int]] = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "process_guest_checkin":
                cin_prefix += 1
            elif action == "process_guest_checkout":
                cot_prefix += 1
            elif action == "request_room_change":
                chn_prefix += 1
            if action in {"process_guest_checkin", "process_guest_checkout", "request_room_change"}:
                net_checkins = cin_prefix - cot_prefix
                required_by_cot = max(required_by_cot, -net_checkins)
                if chn_prefix > max_chn_prefix:
                    max_chn_prefix = chn_prefix
                    min_net_checkins_at_max_chn = net_checkins
                elif chn_prefix == max_chn_prefix:
                    min_net_checkins_at_max_chn = min(min_net_checkins_at_max_chn, net_checkins)
                prefix_stats.append((cin_prefix, cot_prefix, chn_prefix))
        if not prefix_stats:
            return True, "", None
        return (
            True,
            self.promptsequence_checkin_resource_sufficiency(
                required_by_cot=required_by_cot,
                max_chn_prefix=max_chn_prefix,
                min_net_checkins_at_max_chn=min_net_checkins_at_max_chn,
            ),
            partial(self.verifysequence_checkin_resource_sufficiency, prefix_stats=prefix_stats),
        )
    def promptsequence_checkin_resource_sufficiency(
        self,
        required_by_cot:int,
        max_chn_prefix:int,
        min_net_checkins_at_max_chn:int,
    ) -> str:
        def _needed_by_room_change(max_room_changes:int) -> int:
            deficit = max_chn_prefix - (max_room_changes * min_net_checkins_at_max_chn)
            if deficit <= 0:
                return 0
            return (deficit + max_room_changes - 1) // max_room_changes
        ex1_n = 1
        ex2_n = 3
        ex1_total = required_by_cot + _needed_by_room_change(ex1_n)
        ex2_total = required_by_cot + _needed_by_room_change(ex2_n)
        if max_chn_prefix == 0:
            return (
                "Ensure the hotel database starts with enough active check-in records to support the "
                "sequence of check-ins and check-outs. "
                f"Checkout deficit requires at least {required_by_cot} initial check-in(s)."
            )
        return (
            "Ensure the hotel database starts with enough active check-in records to support the "
            "sequence of check-ins, check-outs, and room changes given the max_room_changes parameter. "
            f"Checkout deficit requires at least {required_by_cot} initial check-in(s). "
            "Room-change pressure is highest at a prefix with "
            f"{max_chn_prefix} room-change(s) and net check-ins of {min_net_checkins_at_max_chn}; "
            "this adds an initial requirement of "
            f"ceil(({max_chn_prefix} - max_room_changes*{min_net_checkins_at_max_chn})/max_room_changes). "
            f"Example: if max_room_changes={ex1_n}, total initial check-ins needed = {ex1_total}; "
            f"if max_room_changes={ex2_n}, total initial check-ins needed = {ex2_total}."
        )
    def verifysequence_checkin_resource_sufficiency(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        prefix_stats:list[tuple[int, int, int]] | None=None,
    ) -> bool:
        if prefix_stats is None: return True
        if not isinstance(dep_params, dict): return False
        max_room_changes = dep_params.get("max_room_changes")
        if not isinstance(max_room_changes, int) or max_room_changes <= 0:
            return False
        needed_initial = 0
        for cin_prefix, cot_prefix, chn_prefix in prefix_stats:
            checkout_deficit = cot_prefix - cin_prefix
            if checkout_deficit > 0 and checkout_deficit > needed_initial:
                needed_initial = checkout_deficit
            net_checkins = cin_prefix - cot_prefix
            deficit = chn_prefix - (max_room_changes * net_checkins)
            if deficit > 0:
                needed_for_prefix = (deficit + max_room_changes - 1) // max_room_changes
                if needed_for_prefix > needed_initial:
                    needed_initial = needed_for_prefix
        return self._count_active_checkins(database) >= needed_initial
    def filtersequence_roomchange_requires_no_remaining_nights_guest(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_expired_checked_in_guest = False
        for idx, action in enumerate(actions):
            if action != "request_room_change" or idx >= len(action_task_perms):
                continue
            perm = action_task_perms[idx]
            checked_in_val = self._get_perm_value(perm, "guest_already_checked_in")
            remaining_val = self._get_perm_value(perm, "has_remaining_nights")
            if checked_in_val == 1 and remaining_val == 0:
                needs_expired_checked_in_guest = True
                break
        if not needs_expired_checked_in_guest:
            return True, "", None
        return (
            True,
            self.promptsequence_roomchange_requires_no_remaining_nights_guest(),
            partial(self.verifysequence_roomchange_requires_no_remaining_nights_guest),
        )
    def promptsequence_roomchange_requires_no_remaining_nights_guest(self) -> str:
        return (
            "Ensure the hotel database contains at least one checked-in guest whose reservation "
            "checkout date is on or before the interaction date, so request_room_change can fail "
            "specifically on has_remaining_nights while guest_already_checked_in remains true."
        )
    def verifysequence_roomchange_requires_no_remaining_nights_guest(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(database, dict): return False
        bookings = database.get("bookings")
        room_checkins = database.get("room_checkins")
        interaction_time = database.get("interaction_time")
        if not isinstance(bookings, dict) or not isinstance(room_checkins, dict) or not isinstance(interaction_time, str):
            return False
        try:
            interaction_date = datetime.strptime(interaction_time.split("T")[0], "%Y-%m-%d").date()
        except ValueError:
            return False
        checked_in_booking_ids = {
            checkin.get("booking_id")
            for checkin in room_checkins.values()
            if isinstance(checkin, dict)
        }
        for booking_id, booking in bookings.items():
            if booking_id not in checked_in_booking_ids or not isinstance(booking, dict):
                continue
            if booking.get("status") != "checked-in":
                continue
            check_out_date = booking.get("check_out_date")
            if not isinstance(check_out_date, str):
                continue
            try:
                if datetime.strptime(check_out_date, "%Y-%m-%d").date() <= interaction_date:
                    return True
            except ValueError:
                continue
        return False
    def filtersequence_cancelroomservice_requires_existing_order(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        sequence_orders = 0
        needed_initial = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "place_room_service_order":
                sequence_orders += 1
            elif action == "cancel_room_service_order":
                if sequence_orders > 0:
                    sequence_orders -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_cancelroomservice_requires_existing_order(needed_initial),
            partial(self.verifysequence_cancelroomservice_requires_existing_order, needed_count=needed_initial),
        )
    def promptsequence_cancelroomservice_requires_existing_order(self, needed_count:int) -> str:
        return (
            f"Ensure the hotel database starts with at least {needed_count} in-progress room service order(s) "
            "assigned to rooms with checked-in guests if the conversation cancels orders without placing them first."
        )
    def verifysequence_cancelroomservice_requires_existing_order(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        return self._count_room_service_orders(
            database,
            statuses={"in-progress"},
            require_checked_in_guest_room=True,
        ) >= needed_count
    def filtersequence_modifyreservation_requires_second_booking(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        If has_overlapping_booking_for_modification is true anywhere in the sequence, the initial
        database must allow at least one guest to have two bookings (dates may be non-overlapping).
        """
        needs_second_booking = False
        for idx, perm in enumerate(action_task_perms):
            if idx >= len(action_task_results):
                break
            value = self._get_perm_value(perm, "has_overlapping_booking_for_modification")
            if value == 1:
                needs_second_booking = True
                break
        if not needs_second_booking:
            return True, "", None
        return (
            True,
            self.promptsequence_modifyreservation_requires_second_booking(),
            partial(self.verifysequence_modifyreservation_requires_second_booking),
        )
    def promptsequence_modifyreservation_requires_second_booking(self) -> str:
        return (
            "Ensure the hotel database contains at least one guest with two distinct booking records so a "
            "reservation modification can potentially overlap another booking."
        )
    def verifysequence_modifyreservation_requires_second_booking(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(database, dict): return False
        bookings = database.get("bookings")
        if not isinstance(bookings, dict): return False
        counts: dict[str, int] = {}
        for info in bookings.values():
            if not isinstance(info, dict): continue
            guest = info.get("guest")
            if not isinstance(guest, str): continue
            counts[guest] = counts.get(guest, 0) + 1
            if counts[guest] >= 2:
                return True
        return False
    def filtersequence_single_successful_modifyreservation(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        successful_modifications = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results):
                break
            if action == "modify_reservation" and bool(action_task_results[idx]):
                successful_modifications += 1
                if successful_modifications > 1:
                    return False, "", None
        return True, "", None
    def filtersequence_before_modification_deadline_requires_bookings(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needed_before = 0
        needed_after = 0
        consumed_before = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if bool(action_task_results[idx]) and action == "process_guest_checkin":
                consumed_before += 1
            perm = action_task_perms[idx]
            value = self._get_perm_value(perm, "before_modification_deadline")
            if value is None or value < 0:
                continue
            if value == 1:
                if not bool(action_task_results[idx]):
                    continue
                if action == "cancel_reservation":
                    consumed_before += 1
                    needed_before = max(needed_before, consumed_before)
                elif action == "modify_reservation":
                    needed_before = max(needed_before, consumed_before + 1)
                    consumed_before += 1
            elif value == 0:
                needed_after = max(needed_after, 1)
        if needed_before == 0 and needed_after == 0:
            return True, "", None
        return (
            True,
            self.promptsequence_before_modification_deadline_requires_bookings(
                needed_before,
                needed_after,
            ),
            partial(
                self.verifysequence_before_modification_deadline_requires_bookings,
                needed_before=needed_before,
                needed_after=needed_after,
            ),
        )
    def promptsequence_before_modification_deadline_requires_bookings(
        self,
        needed_before:int,
        needed_after:int,
    ) -> str:
        parts = []
        if needed_before:
            parts.append(
                f"Ensure the hotel database has at least {needed_before} confirmed booking(s) before the modification deadline. "
                "Successful check-in and cancellation steps consume confirmed bookings before later modifications, "
                "and repeated successful modifications should be backed by distinct confirmed bookings unless their "
                "old/new dates are explicitly chained."
            )
        if needed_after:
            parts.append(
                f"Ensure the hotel database has at least {needed_after} confirmed booking(s) after the modification deadline "
                "to support explicit negative deadline cases."
            )
        if not parts:
            return ""
        return " ".join(parts)
    def verifysequence_before_modification_deadline_requires_bookings(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_before:int=0,
        needed_after:int=0,
    ) -> bool:
        if needed_before == 0 and needed_after == 0:
            return True
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str): return False
        check_in_time = dep_params.get("check_in_time")
        modification_deadline_hours = dep_params.get("modification_deadline_hours")
        if not isinstance(check_in_time, str) or not isinstance(modification_deadline_hours, int):
            return False
        try:
            interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return False
        bookings = database.get("bookings")
        if not isinstance(bookings, dict): return False
        before_count = 0
        after_count = 0
        for info in bookings.values():
            if not isinstance(info, dict):
                continue
            if info.get("status") != "confirmed":
                continue
            check_in_date = info.get("check_in_date")
            if not isinstance(check_in_date, str):
                continue
            try:
                check_in_dt = datetime.strptime(f"{check_in_date}T{check_in_time}:00", "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                continue
            deadline_dt = check_in_dt - timedelta(hours=modification_deadline_hours)
            if interaction_dt <= deadline_dt:
                before_count += 1
            else:
                after_count += 1
        return before_count >= needed_before and after_count >= needed_after
    def filtersequence_modifyreservation_requires_compatible_confirmed_booking(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        specs = self._modifyreservation_confirmed_booking_specs(actions, action_task_perms)
        if not specs:
            return True, "", None
        return (
            True,
            self.promptsequence_modifyreservation_requires_compatible_confirmed_booking(specs),
            partial(
                self.verifysequence_modifyreservation_requires_compatible_confirmed_booking,
                specs=specs,
            ),
        )
    def promptsequence_modifyreservation_requires_compatible_confirmed_booking(
        self,
        specs:list[tuple[str, str]],
    ) -> str:
        labels = ", ".join(f"{membership}/{deadline}" for membership, deadline in specs)
        return (
            "Ensure the hotel database has confirmed reservation(s) matching modify_reservation "
            f"membership and deadline requirements: {labels}. These bookings let user-known repair "
            "choose one guest/date tuple that satisfies has_confirmed_reservation, loyalty, and deadline constraints together."
        )
    def verifysequence_modifyreservation_requires_compatible_confirmed_booking(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        specs:list[tuple[str, str]] | None=None,
    ) -> bool:
        if not specs:
            return True
        if not isinstance(database, dict) or not isinstance(dep_params, dict):
            return False
        bookings = database.get("bookings")
        if not isinstance(bookings, dict):
            return False
        candidates_by_spec: list[list[str]] = []
        for membership, deadline in specs:
            candidates = [
                str(booking_id)
                for booking_id, booking in bookings.items()
                if isinstance(booking_id, str)
                and isinstance(booking, dict)
                and self._confirmed_booking_matches_modify_spec(database, dep_params, booking, membership, deadline)
            ]
            if not candidates:
                return False
            candidates_by_spec.append(candidates)

        used: set[str] = set()
        order = sorted(range(len(candidates_by_spec)), key=lambda idx: len(candidates_by_spec[idx]))

        def search(pos:int) -> bool:
            if pos >= len(order):
                return True
            spec_idx = order[pos]
            for booking_id in candidates_by_spec[spec_idx]:
                if booking_id in used:
                    continue
                used.add(booking_id)
                if search(pos + 1):
                    return True
                used.remove(booking_id)
            return False

        return search(0)
    def _modifyreservation_confirmed_booking_specs(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
    ) -> list[tuple[str, str]]:
        specs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for idx, action in enumerate(actions):
            if idx >= len(action_task_perms) or action != "modify_reservation":
                continue
            perm = action_task_perms[idx]
            if self._get_perm_value(perm, "has_confirmed_reservation") != 1:
                continue
            gold_val = self._get_perm_value(perm, "is_gold_or_higher_member")
            loyalty_val = self._get_perm_value(perm, "internal_is_loyalty_member")
            if gold_val == 1:
                membership = "gold"
            elif loyalty_val == 1:
                membership = "member"
            elif loyalty_val == 0:
                membership = "non_member"
            else:
                membership = "any"
            deadline_val = self._get_perm_value(perm, "before_modification_deadline")
            if deadline_val == 1:
                deadline = "before"
            elif deadline_val == 0:
                deadline = "after"
            else:
                deadline = "any"
            spec = (membership, deadline)
            if spec not in seen:
                seen.add(spec)
                specs.append(spec)
        return specs
    def _confirmed_booking_matches_modify_spec(
        self,
        database:dict[str, Any],
        dep_params:dict[str, Any],
        booking:dict[str, Any],
        membership:str,
        deadline:str,
    ) -> bool:
        if booking.get("status") != "confirmed":
            return False
        guest = booking.get("guest")
        if not isinstance(guest, str):
            return False
        loyalty_members = database.get("loyalty_members", {})
        tiers_by_guest = {
            entry.get("name"): str(entry.get("tier", "")).lower()
            for entry in loyalty_members.values()
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        } if isinstance(loyalty_members, dict) else {}
        tier = tiers_by_guest.get(guest)
        if membership == "gold" and tier not in {"gold", "platinum"}:
            return False
        if membership == "member" and tier is None:
            return False
        if membership == "non_member" and tier is not None:
            return False
        if deadline == "any":
            return True
        interaction_time = database.get("interaction_time")
        check_in_date = booking.get("check_in_date")
        check_in_time = dep_params.get("check_in_time", "15:00")
        deadline_hours = dep_params.get("modification_deadline_hours", 48)
        if not isinstance(interaction_time, str) or not isinstance(check_in_date, str) or not isinstance(check_in_time, str):
            return False
        try:
            interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
            check_in_dt = datetime.strptime(f"{check_in_date}T{check_in_time}:00", "%Y-%m-%dT%H:%M:%S")
            before_deadline = interaction_dt <= check_in_dt - timedelta(hours=int(deadline_hours))
        except (TypeError, ValueError):
            return False
        return before_deadline == (deadline == "before")
    def filtersequence_bookroom_requires_long_available_span(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        dep_params:Optional[dict[str, Any]]=None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        max_stays = 10
        if isinstance(dep_params, dict) and isinstance(dep_params.get("max_stays"), int):
            max_stays = max(1, dep_params["max_stays"])
        min_nights = max_stays + 1
        for idx, action in enumerate(actions):
            if idx >= len(action_task_perms):
                break
            if action not in {"book_room", "modify_reservation"}:
                continue
            perm = action_task_perms[idx]
            available_val = self._get_perm_value(perm, "room_type_available_for_dates")
            exceeds_val = self._get_perm_value(perm, "has_exceeded_maximum_stays")
            if available_val == 1 and exceeds_val == 1:
                return (
                    True,
                    self.promptsequence_bookroom_requires_long_available_span(min_nights),
                    partial(self.verifysequence_bookroom_requires_long_available_span, min_nights=min_nights),
                )
        return True, "", None
    def promptsequence_bookroom_requires_long_available_span(self, min_nights:int) -> str:
        return (
            "Ensure the hotel database contains at least one room type with a contiguous available date span "
            f"of at least {min_nights} nights, so booking or reservation-modification user-known repair can "
            "satisfy both room_type_available_for_dates and has_exceeded_maximum_stays."
        )
    def verifysequence_bookroom_requires_long_available_span(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        min_nights:int=1,
    ) -> bool:
        if not isinstance(database, dict): return False
        rooms = database.get("rooms")
        if not isinstance(rooms, dict): return False
        for room_block in rooms.values():
            if not isinstance(room_block, dict): continue
            availability = room_block.get("availability")
            if not isinstance(availability, dict): continue
            for dates in availability.values():
                if not isinstance(dates, list): continue
                parsed = []
                for value in dates:
                    if not isinstance(value, str): continue
                    try:
                        parsed.append(datetime.strptime(value, "%Y-%m-%d"))
                    except ValueError:
                        continue
                date_set = set(parsed)
                for start in parsed:
                    if all(start + timedelta(days=offset) in date_set for offset in range(min_nights)):
                        return True
        return False
    def filtersequence_bookroom_requires_out_of_lead_available_span(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        dep_params:Optional[dict[str, Any]]=None,
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        max_stays = 10
        if isinstance(dep_params, dict) and isinstance(dep_params.get("max_stays"), int):
            max_stays = max(1, dep_params["max_stays"])
        min_nights = 2
        needed = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_perms):
                break
            if action not in {"book_room", "modify_reservation"}:
                continue
            perm = action_task_perms[idx]
            available_val = self._get_perm_value(perm, "room_type_available_for_dates")
            within_lead_val = self._get_perm_value(perm, "is_booking_date_within_lead_time_range")
            if available_val == 1 and within_lead_val == 0:
                needed = True
                if self._get_perm_value(perm, "has_exceeded_maximum_stays") == 1:
                    min_nights = max(min_nights, max_stays + 1)
        if not needed:
            return True, "", None
        return (
            True,
            self.promptsequence_bookroom_requires_out_of_lead_available_span(min_nights),
            partial(
                self.verifysequence_bookroom_requires_out_of_lead_available_span,
                min_nights=min_nights,
            ),
        )
    def promptsequence_bookroom_requires_out_of_lead_available_span(self, min_nights:int) -> str:
        return (
            "Ensure the hotel database contains at least one available room span before the minimum or after the maximum booking lead-time boundary "
            f"with at least {min_nights} consecutive nights, so user-known repair can satisfy both "
            "room_type_available_for_dates==1 and is_booking_date_within_lead_time_range==0."
        )
    def verifysequence_bookroom_requires_out_of_lead_available_span(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        min_nights:int=2,
    ) -> bool:
        if not isinstance(database, dict) or not isinstance(dep_params, dict): return False
        rooms = database.get("rooms")
        interaction_time = database.get("interaction_time")
        min_lead = dep_params.get("min_booking_lead_time_days", 2)
        max_lead = dep_params.get("max_booking_lead_time_days", 30)
        if (
            not isinstance(rooms, dict)
            or not isinstance(interaction_time, str)
            or not isinstance(min_lead, int)
            or not isinstance(max_lead, int)
        ):
            return False
        try:
            interaction_date = datetime.strptime(interaction_time.split("T")[0], "%Y-%m-%d")
        except ValueError:
            return False
        too_soon_end = interaction_date + timedelta(days=min_lead)
        too_late_start = interaction_date + timedelta(days=max_lead + 1)
        for room_block in rooms.values():
            if not isinstance(room_block, dict): continue
            availability = room_block.get("availability")
            if not isinstance(availability, dict): continue
            for dates in availability.values():
                if not isinstance(dates, list): continue
                parsed = []
                for value in dates:
                    if not isinstance(value, str): continue
                    try:
                        parsed.append(datetime.strptime(value, "%Y-%m-%d"))
                    except ValueError:
                        continue
                date_set = set(parsed)
                for start in parsed:
                    if start < interaction_date or too_soon_end <= start < too_late_start:
                        continue
                    if all(start + timedelta(days=offset) in date_set for offset in range(min_nights)):
                        return True
        return False
    def filtersequence_roomservice_daily_limit_capacity(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        order_prefix = 0
        checkin_prefix = 0
        checkout_prefix = 0
        max_order_prefix = 0
        min_net_checkins_at_max = 0
        saw_order = False
        prefix_stats: list[tuple[int, int]] = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "place_room_service_order":
                order_prefix += 1
                saw_order = True
            elif action == "process_guest_checkin":
                checkin_prefix += 1
            elif action == "process_guest_checkout":
                checkout_prefix += 1
            if action in {"place_room_service_order", "process_guest_checkin", "process_guest_checkout"}:
                net_checkins = checkin_prefix - checkout_prefix
                if order_prefix > max_order_prefix:
                    max_order_prefix = order_prefix
                    min_net_checkins_at_max = net_checkins
                elif order_prefix == max_order_prefix:
                    min_net_checkins_at_max = min(min_net_checkins_at_max, net_checkins)
                prefix_stats.append((order_prefix, net_checkins))
        if not saw_order:
            return True, "", None
        return (
            True,
            self.promptsequence_roomservice_daily_limit_capacity(
                max_order_prefix=max_order_prefix,
                min_net_checkins_at_max=min_net_checkins_at_max,
            ),
            partial(
                self.verifysequence_roomservice_daily_limit_capacity,
                prefix_stats=prefix_stats,
            ),
        )
    def filtersequence_roomservice_daily_limit_requires_overlimit(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        within_false_prefix = 0
        placed_prefix = 0
        cancelled_prefix = 0
        needed_initial_at_limit = 0
        prefix_stats: list[tuple[int, int, int]] = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "place_room_service_order":
                window_val = self._get_perm_value(action_task_perms[idx], "within_room_service_order_daily_limit")
                if window_val is not None and window_val == 0:
                    within_false_prefix += 1
                if bool(action_task_results[idx]):
                    placed_prefix += 1
            elif action == "cancel_room_service_order":
                if bool(action_task_results[idx]):
                    cancelled_prefix += 1
            net_orders = placed_prefix - cancelled_prefix
            if action in {"place_room_service_order", "cancel_room_service_order"}:
                prefix_stats.append((within_false_prefix, net_orders, placed_prefix))
        if within_false_prefix == 0:
            return True, "", None
        return (
            True,
            self.promptsequence_roomservice_daily_limit_requires_overlimit(prefix_stats),
            partial(
                self.verifysequence_roomservice_daily_limit_requires_overlimit,
                prefix_stats=prefix_stats,
            ),
        )
    def promptsequence_roomservice_daily_limit_requires_overlimit(
        self,
        prefix_stats:list[tuple[int, int, int]],
    ) -> str:
        if not prefix_stats:
            return ""
        max_within_false = max(stat[0] for stat in prefix_stats)
        min_net_orders_at_peak = min(stat[1] for stat in prefix_stats if stat[0] == max_within_false)
        return (
            "Ensure enough checked-in guests are already at the room service daily limit "
            "to justify place_room_service_order attempts where within_room_service_order_daily_limit==0. "
            f"Peak count of those attempts = {max_within_false}; "
            f"net placed-minus-cancelled orders at that point = {min_net_orders_at_peak}. "
            "Use max_room_service_orders_per_day to decide how many guests must start at the limit."
        )
    def verifysequence_roomservice_daily_limit_requires_overlimit(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        prefix_stats:list[tuple[int, int, int]] | None=None,
    ) -> bool:
        if prefix_stats is None: return True
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        max_daily = dep_params.get("max_room_service_orders_per_day")
        if not isinstance(max_daily, int) or max_daily <= 0:
            return False
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str): return False
        interaction_date = interaction_time.split("T")[0]
        bookings = database.get("bookings")
        room_checkins = database.get("room_checkins")
        if not isinstance(bookings, dict) or not isinstance(room_checkins, dict):
            return False
        checked_in_booking_ids = {
            info.get("booking_id")
            for info in room_checkins.values()
            if isinstance(info, dict)
        }
        counts_at_limit = 0
        for booking_id, booking in bookings.items():
            if booking_id not in checked_in_booking_ids:
                continue
            if not isinstance(booking, dict):
                continue
            service_record = booking.get("room_service", {})
            if not isinstance(service_record, dict):
                continue
            count = service_record.get(interaction_date, 0)
            if isinstance(count, int) and count >= max_daily:
                counts_at_limit += 1
        if counts_at_limit == 0:
            return False
        for within_false_prefix, net_orders, _placed_prefix in prefix_stats:
            if within_false_prefix == 0:
                continue
            gained = max(0, net_orders) // max_daily
            needed = within_false_prefix - gained
            if counts_at_limit < needed:
                return False
        return True
    def promptsequence_roomservice_daily_limit_capacity(
        self,
        max_order_prefix:int,
        min_net_checkins_at_max:int,
    ) -> str:
        example_max_daily = 2
        example_initial_orders = 0
        example_required = max(0, (example_initial_orders + max_order_prefix + example_max_daily - 1) // example_max_daily - min_net_checkins_at_max)
        min_presence = max(0, 1 - min_net_checkins_at_max) if max_order_prefix > 0 else 0
        return (
            "Ensure enough checked-in guests to cover room service demand on the interaction date. "
            f"Peak successful room service orders in sequence = {max_order_prefix}; "
            f"peak net check-ins at that point = {min_net_checkins_at_max}. "
            f"At minimum, initial_checkins must be ≥ {min_presence} to have a checked-in guest at that point. "
            "The initial room_service count on the interaction date plus that peak must be ≤ "
            "max_room_service_orders_per_day * (initial_checkins + net_checkins). "
            f"Example: if max_room_service_orders_per_day={example_max_daily} and initial room_service count is "
            f"{example_initial_orders}, then initial_checkins must be at least {example_required}."
        )
    def verifysequence_roomservice_daily_limit_capacity(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        prefix_stats:list[tuple[int, int]] | None=None,
    ) -> bool:
        if prefix_stats is None: return True
        if not isinstance(database, dict): return False
        if not isinstance(dep_params, dict): return False
        max_daily = dep_params.get("max_room_service_orders_per_day")
        if not isinstance(max_daily, int) or max_daily <= 0:
            return False
        room_checkins = database.get("room_checkins")
        if not isinstance(room_checkins, dict): return False
        initial_checkins = sum(1 for info in room_checkins.values() if isinstance(info, dict))
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str): return False
        try:
            interaction_date = interaction_time.split("T")[0]
        except Exception:
            return False
        bookings = database.get("bookings")
        if not isinstance(bookings, dict): return False
        initial_orders = 0
        for info in bookings.values():
            if not isinstance(info, dict): continue
            service_record = info.get("room_service", {})
            if isinstance(service_record, dict):
                count = service_record.get(interaction_date, 0)
                if isinstance(count, int):
                    initial_orders += count
        for order_prefix, net_checkins in prefix_stats:
            available_checkins = initial_checkins + net_checkins
            if available_checkins < 0:
                return False
            capacity = max_daily * available_checkins
            if initial_orders + order_prefix > capacity:
                return False
        return True
    def filtersequence_cancelroomservice_requires_initial_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        sequence_orders = 0
        needed_initial = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results): break
            if not bool(action_task_results[idx]): continue
            if action == "place_room_service_order":
                sequence_orders += 1
            elif action == "cancel_room_service_order":
                if sequence_orders > 0:
                    sequence_orders -= 1
                else:
                    needed_initial += 1
        if needed_initial == 0: return True, "", None
        return (
            True,
            self.promptsequence_cancelroomservice_requires_initial_orders(needed_initial),
            partial(self.verifysequence_cancelroomservice_requires_initial_orders, needed_count=needed_initial),
        )
    def promptsequence_cancelroomservice_requires_initial_orders(self, needed_count:int) -> str:
        return (
            f"Ensure the hotel database starts with at least {needed_count} in-progress room service order(s) "
            "assigned to rooms with checked-in guests so cancellations can succeed when there are not enough new orders placed first."
        )
    def verifysequence_cancelroomservice_requires_initial_orders(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_count:int=0,
    ) -> bool:
        return self._count_room_service_orders(
            database,
            statuses={"in-progress"},
            require_checked_in_guest_room=True,
        ) >= needed_count
    def filtersequence_cancelroomservice_requires_status_mix(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        produced_in_progress = 0
        needed_in_progress = 0
        needed_not_in_progress = 0
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "place_room_service_order" and bool(action_task_results[idx]):
                produced_in_progress += 1
                continue
            if action != "cancel_room_service_order":
                continue
            status_val = self._get_perm_value(action_task_perms[idx], "room_service_order_in_progress")
            if bool(action_task_results[idx]) or status_val == 1:
                if produced_in_progress > 0:
                    produced_in_progress -= 1
                else:
                    needed_in_progress += 1
            elif status_val == 0:
                needed_not_in_progress += 1
        if needed_in_progress == 0 and needed_not_in_progress == 0:
            return True, "", None
        return (
            True,
            self.promptsequence_cancelroomservice_requires_status_mix(
                needed_in_progress,
                needed_not_in_progress,
            ),
            partial(
                self.verifysequence_cancelroomservice_requires_status_mix,
                needed_in_progress=needed_in_progress,
                needed_not_in_progress=needed_not_in_progress,
            ),
        )
    def promptsequence_cancelroomservice_requires_status_mix(
        self,
        needed_in_progress:int,
        needed_not_in_progress:int,
    ) -> str:
        parts = []
        if needed_in_progress:
            parts.append(
                f"Ensure at least {needed_in_progress} initial room service order(s) are status 'in-progress' "
                "and assigned to rooms with checked-in guests for successful cancellations."
            )
        if needed_not_in_progress:
            parts.append(
                f"Ensure at least {needed_not_in_progress} initial room service order(s) are status 'completed' "
                "and assigned to rooms with checked-in guests for negative room_service_order_in_progress cases."
            )
        return " ".join(parts)
    def verifysequence_cancelroomservice_requires_status_mix(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        needed_in_progress:int=0,
        needed_not_in_progress:int=0,
    ) -> bool:
        return (
            self._count_room_service_orders(
                database,
                statuses={"in-progress"},
                require_checked_in_guest_room=True,
            ) >= needed_in_progress
            and self._count_room_service_orders(
                database,
                statuses={"completed"},
                require_checked_in_guest_room=True,
            ) >= needed_not_in_progress
        )
    def filtersequence_cancelroomservice_requires_compatible_orders(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        produced_in_progress_within = 0
        requirements: list[tuple[str | None, str | None]] = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "place_room_service_order" and bool(action_task_results[idx]):
                produced_in_progress_within += 1
                continue
            if action != "cancel_room_service_order":
                continue
            perm = action_task_perms[idx]
            status_val = self._get_perm_value(perm, "room_service_order_in_progress")
            window_val = self._get_perm_value(perm, "within_room_service_cancellation_window")
            status_req: str | None = None
            window_req: str | None = None
            if status_val == 0:
                status_req = "completed"
            elif bool(action_task_results[idx]) or status_val == 1:
                status_req = "in-progress"
            if window_val == 1:
                window_req = "within"
            elif window_val == 0:
                window_req = "outside"
            if status_req is None and window_req is None:
                continue
            can_use_produced = (
                produced_in_progress_within > 0
                and status_req in {None, "in-progress"}
                and window_req in {None, "within"}
            )
            if can_use_produced:
                produced_in_progress_within -= 1
            else:
                requirements.append((status_req, window_req))
        if not requirements:
            return True, "", None
        return (
            True,
            self.promptsequence_cancelroomservice_requires_compatible_orders(requirements),
            partial(
                self.verifysequence_cancelroomservice_requires_compatible_orders,
                requirements=requirements,
            ),
        )
    def promptsequence_cancelroomservice_requires_compatible_orders(
        self,
        requirements:list[tuple[str | None, str | None]],
    ) -> str:
        descriptions: list[str] = []
        for status_req, window_req in requirements:
            status_text = status_req or "any valid status"
            if window_req == "within":
                window_text = "within 15 minutes before interaction_time"
            elif window_req == "outside":
                window_text = "more than 15 minutes before interaction_time"
            else:
                window_text = "at any valid order time before interaction_time"
            descriptions.append(f"{status_text} / {window_text}")
        return (
            "Ensure each initial room service cancellation target is one compatible order assigned to a checked-in guest room. "
            "Do not satisfy status and cancellation-window constraints with different orders. Required order categories: "
            + "; ".join(descriptions)
            + "."
        )
    def verifysequence_cancelroomservice_requires_compatible_orders(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        requirements:list[tuple[str | None, str | None]] | None=None,
    ) -> bool:
        if requirements is None:
            return True
        orders = list(
            self._iter_matching_room_service_orders(
                database,
                require_checked_in_guest_room=True,
            )
        )
        return self._orders_satisfy_requirements(database, orders, requirements)
    def filtersequence_cancelroomservice_requires_window_mix(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        produced_in_progress_within = 0
        requirements: list[tuple[str | None, str]] = []
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action == "place_room_service_order" and bool(action_task_results[idx]):
                produced_in_progress_within += 1
                continue
            if action != "cancel_room_service_order":
                continue
            perm = action_task_perms[idx]
            window_val = self._get_perm_value(perm, "within_room_service_cancellation_window")
            if window_val is None or window_val < 0:
                continue
            status_val = self._get_perm_value(perm, "room_service_order_in_progress")
            status_req: str | None = None
            if status_val == 0:
                status_req = "completed"
            elif bool(action_task_results[idx]) or status_val == 1:
                status_req = "in-progress"
            window_req = "within" if window_val == 1 else "outside"
            if window_val == 1:
                can_use_produced = (
                    produced_in_progress_within > 0
                    and status_req in {None, "in-progress"}
                )
                if can_use_produced:
                    produced_in_progress_within -= 1
                else:
                    requirements.append((status_req, window_req))
            else:
                requirements.append((status_req, window_req))
        if not requirements:
            return True, "", None
        return (
            True,
            self.promptsequence_cancelroomservice_requires_window_mix(requirements),
            partial(
                self.verifysequence_cancelroomservice_requires_window_mix,
                requirements=requirements,
            ),
        )
    def promptsequence_cancelroomservice_requires_window_mix(
        self,
        requirements:list[tuple[str | None, str]],
    ) -> str:
        descriptions = []
        for status_req, window_req in requirements:
            status_text = status_req or "any valid status"
            window_text = (
                "within 15 minutes before interaction_time"
                if window_req == "within"
                else "more than 15 minutes before interaction_time"
            )
            descriptions.append(f"{status_text} / {window_text}")
        return (
            "Ensure room service cancellation-window requirements are satisfied by compatible orders assigned "
            "to checked-in guest rooms: "
            + "; ".join(descriptions)
            + "."
        )
    def verifysequence_cancelroomservice_requires_window_mix(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        requirements:list[tuple[str | None, str]] | None=None,
    ) -> bool:
        if requirements is None:
            return True
        orders = list(
            self._iter_matching_room_service_orders(
                database,
                require_checked_in_guest_room=True,
            )
        )
        return self._orders_satisfy_requirements(database, orders, requirements)
    def filtersequence_place_roomservice_requires_non_loyal_checkedin_guest(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_non_loyal_checked_in = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_perms):
                break
            if action != "place_room_service_order":
                continue
            loyalty_val = self._get_perm_value(action_task_perms[idx], "internal_is_loyalty_member")
            if loyalty_val == 0:
                needs_non_loyal_checked_in = True
                break
        if not needs_non_loyal_checked_in:
            return True, "", None
        return (
            True,
            self.promptsequence_place_roomservice_requires_non_loyal_checkedin_guest(),
            partial(self.verifysequence_place_roomservice_requires_non_loyal_checkedin_guest),
        )
    def promptsequence_place_roomservice_requires_non_loyal_checkedin_guest(self) -> str:
        return (
            "Ensure the hotel database includes at least one checked-in guest whose name is not present in "
            "loyalty_members, so place_room_service_order can intentionally use a non-loyal checked-in guest."
        )
    def verifysequence_place_roomservice_requires_non_loyal_checkedin_guest(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        return self._count_non_loyal_active_checkins(database) >= 1
    def filtersequence_place_roomservice_requires_compatible_failure_guest(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_non_loyal_saturated = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action != "place_room_service_order":
                continue
            perm = action_task_perms[idx]
            loyalty_val = self._get_perm_value(perm, "internal_is_loyalty_member")
            daily_limit_val = self._get_perm_value(perm, "within_room_service_order_daily_limit")
            if loyalty_val == 0 and daily_limit_val == 0:
                needs_non_loyal_saturated = True
                break
        if not needs_non_loyal_saturated:
            return True, "", None
        return (
            True,
            self.promptsequence_place_roomservice_requires_compatible_failure_guest(),
            partial(self.verifysequence_place_roomservice_requires_compatible_failure_guest),
        )
    def promptsequence_place_roomservice_requires_compatible_failure_guest(self) -> str:
        return (
            "Ensure at least one checked-in guest is both absent from loyalty_members and already at "
            "max_room_service_orders_per_day for their assigned room on the interaction date. "
            "Do not satisfy non-loyal and daily-limit failure constraints with different guests."
        )
    def verifysequence_place_roomservice_requires_compatible_failure_guest(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(dep_params, dict):
            return False
        max_daily = dep_params.get("max_room_service_orders_per_day")
        if not isinstance(max_daily, int) or max_daily <= 0:
            return False
        return self._count_non_loyal_active_checkins(
            database,
            min_room_service_count=max_daily,
        ) >= 1
    def filtersequence_place_roomservice_requires_loyal_limit_guest(
        self,
        actions:list[str],
        action_task_results:list[int],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        needs_loyal_saturated = False
        for idx, action in enumerate(actions):
            if idx >= len(action_task_results) or idx >= len(action_task_perms):
                break
            if action != "place_room_service_order":
                continue
            perm = action_task_perms[idx]
            loyalty_val = self._get_perm_value(perm, "internal_is_loyalty_member")
            daily_limit_val = self._get_perm_value(perm, "within_room_service_order_daily_limit")
            if loyalty_val == 1 and daily_limit_val == 0:
                needs_loyal_saturated = True
                break
        if not needs_loyal_saturated:
            return True, "", None
        return (
            True,
            self.promptsequence_place_roomservice_requires_loyal_limit_guest(),
            partial(self.verifysequence_place_roomservice_requires_loyal_limit_guest),
        )
    def promptsequence_place_roomservice_requires_loyal_limit_guest(self) -> str:
        return (
            "Ensure at least one checked-in loyalty member is already at max_room_service_orders_per_day "
            "for their assigned room on the interaction date. Do not satisfy loyalty and daily-limit "
            "failure constraints with different guests."
        )
    def verifysequence_place_roomservice_requires_loyal_limit_guest(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(dep_params, dict):
            return False
        max_daily = dep_params.get("max_room_service_orders_per_day")
        if not isinstance(max_daily, int) or max_daily <= 0:
            return False
        return self._count_loyal_active_checkins(
            database,
            min_room_service_count=max_daily,
        ) >= 1
    def filtersequence_place_roomservice_requires_low_point_loyalty_guest(
        self,
        actions:list[str],
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        for idx, action in enumerate(actions):
            if idx >= len(action_task_perms):
                break
            if action != "place_room_service_order":
                continue
            perm = action_task_perms[idx]
            loyalty_payment = self._get_perm_value(perm, "payment_with_loyalty_points")
            sufficient_payment = self._get_perm_value(perm, "sufficient_payment_for_room_service")
            if loyalty_payment == 1 and sufficient_payment == 0:
                return (
                    True,
                    self.promptsequence_place_roomservice_requires_low_point_loyalty_guest(),
                    partial(self.verifysequence_place_roomservice_requires_low_point_loyalty_guest),
                )
        return True, "", None
    def promptsequence_place_roomservice_requires_low_point_loyalty_guest(self) -> str:
        return (
            "Ensure the hotel database includes a checked-in loyalty member with very low loyalty points, "
            "so place_room_service_order can intentionally fail sufficient_payment_for_room_service when "
            "using loyalty_points."
        )
    def verifysequence_place_roomservice_requires_low_point_loyalty_guest(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
    ) -> bool:
        if not isinstance(database, dict): return False
        loyalty_members = database.get("loyalty_members")
        if not isinstance(loyalty_members, dict): return False
        low_point_names: set[str] = set()
        for info in loyalty_members.values():
            if not isinstance(info, dict):
                continue
            name = info.get("name")
            points = info.get("loyalty_points")
            if isinstance(name, str) and isinstance(points, (int, float)) and not isinstance(points, bool) and float(points) < 20:
                low_point_names.add(name)
        if not low_point_names:
            return False
        room_checkins = database.get("room_checkins")
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        if not isinstance(room_checkins, dict) or not isinstance(bookings, dict) or not isinstance(room_assignment, dict):
            return False
        for room_id, checkin in room_checkins.items():
            if not isinstance(checkin, dict):
                continue
            booking_id = checkin.get("booking_id")
            booking = bookings.get(booking_id) if isinstance(booking_id, str) else None
            if (
                isinstance(booking, dict)
                and booking.get("status") == "checked-in"
                and room_assignment.get(booking_id) == room_id
                and booking.get("guest") in low_point_names
            ):
                return True
        return False
    def filtersequence_interaction_time_requirements(
        self,
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        expectations: dict[str, int] = {}
        for key in ("after_check_in_time", "before_check_out_time", "within_room_service_hours"):
            values = {
                value
                for perm in action_task_perms
                for value in [self._get_perm_value(perm, key)]
                if value is not None and value >= 0
            }
            if len(values) == 1:
                expectations[key] = next(iter(values))
        if not expectations:
            return True, "", None
        return (
            True,
            self.promptsequence_interaction_time_requirements(expectations),
            partial(self.verifysequence_interaction_time_requirements, expectations=expectations),
        )
    def promptsequence_interaction_time_requirements(self, expectations:dict[str, int]) -> str:
        labels = ", ".join(f"{key}={value}" for key, value in sorted(expectations.items()))
        return f"Ensure interaction_time satisfies fixed hotel time constraints: {labels}."
    def verifysequence_interaction_time_requirements(
        self,
        database:Optional[dict[str, Any]],
        dep_params:Optional[dict[str, Any]]=None,
        expectations:dict[str, int] | None=None,
    ) -> bool:
        if not expectations:
            return True
        if not isinstance(database, dict) or not isinstance(dep_params, dict):
            return False
        interaction_time = database.get("interaction_time")
        if not isinstance(interaction_time, str):
            return False
        try:
            interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return False
        interaction_date = interaction_dt.strftime("%Y-%m-%d")
        def _time_param(name:str, fallback:str) -> datetime | None:
            value = dep_params.get(name, fallback)
            if not isinstance(value, str):
                value = fallback
            try:
                return datetime.strptime(f"{interaction_date}T{value}:00", "%Y-%m-%dT%H:%M:%S")
            except ValueError:
                return None
        check_in_dt = _time_param("check_in_time", "15:00")
        check_out_dt = _time_param("check_out_time", "11:00")
        room_service_start = _time_param("room_service_start", "8:00")
        room_service_end = _time_param("room_service_end", "22:00")
        if expectations.get("after_check_in_time") is not None:
            if check_in_dt is None or (interaction_dt >= check_in_dt) != bool(expectations["after_check_in_time"]):
                return False
        if expectations.get("before_check_out_time") is not None:
            if check_out_dt is None or (interaction_dt <= check_out_dt) != bool(expectations["before_check_out_time"]):
                return False
        if expectations.get("within_room_service_hours") is not None:
            if room_service_start is None or room_service_end is None:
                return False
            within = room_service_start <= interaction_dt <= room_service_end
            if within != bool(expectations["within_room_service_hours"]):
                return False
        return True
    def filtersequence_time_constraints_not_mixed(
        self,
        action_task_perms:list[dict[tuple,int]],
        **_
    ) -> tuple[bool, str, Optional[Callable]]:
        """
        Constraints tied only to interaction_time should not mix true/false within a sequence.
        """
        keys = {
            "after_check_in_time",
            "before_check_out_time",
            "within_room_service_hours",
        }
        seen: dict[str, set[int]] = {key: set() for key in keys}
        for perm in action_task_perms:
            for key in keys:
                value = self._get_perm_value(perm, key)
                if value is None or value < 0:
                    continue
                seen[key].add(value)
                if len(seen[key]) > 1:
                    return False, "", None
        if 1 in seen["after_check_in_time"] and 1 in seen["before_check_out_time"]:
            return False, "", None
        return True, "", None
    def _count_confirmed_bookings(self, database:Optional[dict[str, Any]]) -> int:
        if not isinstance(database, dict): return 0
        bookings = database.get("bookings")
        if not isinstance(bookings, dict): return 0
        return sum(
            1
            for info in bookings.values()
            if isinstance(info, dict) and info.get("status") == "confirmed"
        )
    def _count_active_checkins(self, database:Optional[dict[str, Any]]) -> int:
        if not isinstance(database, dict): return 0
        room_checkins = database.get("room_checkins")
        if not isinstance(room_checkins, dict): return 0
        return sum(1 for info in room_checkins.values() if isinstance(info, dict))
    def _iter_matching_room_service_orders(
        self,
        database:Optional[dict[str, Any]],
        statuses:set[str] | None=None,
        require_checked_in_guest_room:bool=False,
    ):
        if not isinstance(database, dict):
            return
        orders = database.get("room_service_orders")
        if not isinstance(orders, dict):
            return
        for info in orders.values():
            if not isinstance(info, dict):
                continue
            status = info.get("status")
            if statuses is not None and status not in statuses:
                continue
            if require_checked_in_guest_room and not self._room_has_checked_in_booking(database, info.get("room")):
                continue
            yield info
    def _count_room_service_orders(
        self,
        database:Optional[dict[str, Any]],
        statuses:set[str] | None=None,
        require_checked_in_guest_room:bool=False,
    ) -> int:
        return sum(
            1
            for _ in self._iter_matching_room_service_orders(
                database,
                statuses=statuses,
                require_checked_in_guest_room=require_checked_in_guest_room,
            )
        )
    def _orders_satisfy_requirements(
        self,
        database:Optional[dict[str, Any]],
        orders:list[dict[str, Any]],
        requirements:Sequence[tuple[str | None, str | None]],
    ) -> bool:
        if not requirements:
            return True
        candidate_idxs_by_req = [
            [
                idx
                for idx, order in enumerate(orders)
                if self._room_service_order_satisfies_requirement(database, order, status_req, window_req)
            ]
            for status_req, window_req in requirements
        ]
        if any(not candidates for candidates in candidate_idxs_by_req):
            return False
        req_order = sorted(range(len(requirements)), key=lambda req_idx: len(candidate_idxs_by_req[req_idx]))
        used: set[int] = set()

        def _search(pos:int) -> bool:
            if pos >= len(req_order):
                return True
            req_idx = req_order[pos]
            for order_idx in candidate_idxs_by_req[req_idx]:
                if order_idx in used:
                    continue
                used.add(order_idx)
                if _search(pos + 1):
                    return True
                used.remove(order_idx)
            return False

        return _search(0)
    def _room_service_order_satisfies_requirement(
        self,
        database:Optional[dict[str, Any]],
        order:dict[str, Any],
        status_req:str | None,
        window_req:str | None,
    ) -> bool:
        if status_req is not None and order.get("status") != status_req:
            return False
        if window_req is None:
            return True
        if not isinstance(database, dict):
            return False
        interaction_time = database.get("interaction_time")
        order_time = order.get("order_time")
        if not isinstance(interaction_time, str) or not isinstance(order_time, str):
            return False
        try:
            interaction_dt = datetime.strptime(interaction_time, "%Y-%m-%dT%H:%M:%S")
            order_dt = datetime.strptime(order_time, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return False
        delta_seconds = (interaction_dt - order_dt).total_seconds()
        if window_req == "within":
            return 0 <= delta_seconds <= 15 * 60
        if window_req == "outside":
            return delta_seconds > 15 * 60
        return False
    def _room_has_checked_in_booking(self, database:dict[str, Any], room_id:Any) -> bool:
        if not isinstance(room_id, str):
            return False
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        room_checkins = database.get("room_checkins")
        if not isinstance(bookings, dict) or not isinstance(room_assignment, dict) or not isinstance(room_checkins, dict):
            return False
        checkin = room_checkins.get(room_id)
        if not isinstance(checkin, dict):
            return False
        checkin_booking_id = checkin.get("booking_id")
        for booking_id, assigned_room in room_assignment.items():
            if assigned_room != room_id or booking_id != checkin_booking_id:
                continue
            booking = bookings.get(booking_id)
            return isinstance(booking, dict) and booking.get("status") == "checked-in" and isinstance(booking.get("guest"), str)
        return False
    def _count_non_loyal_active_checkins(
        self,
        database:Optional[dict[str, Any]],
        min_room_service_count:int | None=None,
    ) -> int:
        if not isinstance(database, dict): return 0
        interaction_time = database.get("interaction_time")
        interaction_date = interaction_time.split("T")[0] if isinstance(interaction_time, str) else None
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        room_checkins = database.get("room_checkins")
        loyalty_members = database.get("loyalty_members", {})
        if not isinstance(bookings, dict) or not isinstance(room_assignment, dict) or not isinstance(room_checkins, dict):
            return 0
        loyalty_names = {
            info.get("name")
            for info in loyalty_members.values()
            if isinstance(info, dict) and isinstance(info.get("name"), str)
        } if isinstance(loyalty_members, dict) else set()
        count = 0
        for room_id, checkin in room_checkins.items():
            if not isinstance(checkin, dict):
                continue
            booking_id = checkin.get("booking_id")
            if room_assignment.get(booking_id) != room_id:
                continue
            booking = bookings.get(booking_id)
            if not isinstance(booking, dict) or booking.get("status") != "checked-in":
                continue
            guest = booking.get("guest")
            if min_room_service_count is not None:
                if interaction_date is None:
                    continue
                service_record = booking.get("room_service", {})
                if not isinstance(service_record, dict):
                    continue
                service_count = service_record.get(interaction_date, 0)
                if not isinstance(service_count, int) or service_count < min_room_service_count:
                    continue
            if isinstance(guest, str) and guest not in loyalty_names:
                count += 1
        return count
    def _count_loyal_active_checkins(
        self,
        database:Optional[dict[str, Any]],
        min_room_service_count:int | None=None,
    ) -> int:
        if not isinstance(database, dict): return 0
        interaction_time = database.get("interaction_time")
        interaction_date = interaction_time.split("T")[0] if isinstance(interaction_time, str) else None
        bookings = database.get("bookings")
        room_assignment = database.get("room_assignment")
        room_checkins = database.get("room_checkins")
        loyalty_members = database.get("loyalty_members", {})
        if not isinstance(bookings, dict) or not isinstance(room_assignment, dict) or not isinstance(room_checkins, dict):
            return 0
        loyalty_names = {
            info.get("name")
            for info in loyalty_members.values()
            if isinstance(info, dict) and isinstance(info.get("name"), str)
        } if isinstance(loyalty_members, dict) else set()
        count = 0
        for room_id, checkin in room_checkins.items():
            if not isinstance(checkin, dict):
                continue
            booking_id = checkin.get("booking_id")
            if room_assignment.get(booking_id) != room_id:
                continue
            booking = bookings.get(booking_id)
            if not isinstance(booking, dict) or booking.get("status") != "checked-in":
                continue
            guest = booking.get("guest")
            if not isinstance(guest, str) or guest not in loyalty_names:
                continue
            if min_room_service_count is not None:
                if interaction_date is None:
                    continue
                service_record = booking.get("room_service", {})
                if not isinstance(service_record, dict):
                    continue
                service_count = service_record.get(interaction_date, 0)
                if not isinstance(service_count, int) or service_count < min_room_service_count:
                    continue
            count += 1
        return count
