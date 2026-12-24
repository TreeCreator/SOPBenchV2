"""
file for hotel functionality implmentations
database dependencies assume chatbot dependencies are followed perfectly
assumes previous steps in the dependency chain were called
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

import random
from datetime import datetime, timedelta
from typing import Optional, TypeVar
T = TypeVar("T")

default_data = {
    "rooms": {
        "single": {
            "room_type": "single",
            "availability": {
                "101": ["2024-12-04", "2024-12-05", "2024-12-06"],
                "102": ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"]
            },
            "price_per_night": 80
        },
        "double": {
            "room_type": "double",
            "availability": {
                "107": ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"],
                "108": ["2024-12-02", "2024-12-06"]
            },
            "price_per_night": 110
        },
        "suite": {
            "room_type": "suite",
            "availability": {
                "110": ["2024-12-02", "2024-12-03", "2024-12-04", "2024-12-05", "2024-12-06"],
            },
            "price_per_night": 160
        }
    },
    "room_checkins": {
        "101": {
            "room_id": "101",
            "booking_id": "BK001",
            "check_in_time": "2024-12-02T17:28:31",
            "identity_document": "driver_license"
        }
    },
    "bookings": {
        "BK001": {
            "booking_id": "BK001",
            "guest": "John Doe",
            "room_type": "single",
            "check_in_date": "2024-12-02",
            "check_out_date": "2024-12-04",
            "booking_time": "2024-11-20T12:26:39",
            "status": "checked-in", # confirmed, checked-in
            "loyalty_points_to_add": 20, # 10 * 2
            "room_change": 0,
            "room_service": {
                "2024-12-02": 1
            }
        },
        "BK002": {
            "booking_id": "BK002",
            "guest": "Jane Smith",
            "room_type": "double",
            "check_in_date": "2024-12-03",
            "check_out_date": "2024-12-06",
            "booking_time": "2024-11-25T09:30:00",
            "status": "confirmed",
            "loyalty_points_to_add": 0,
            "room_change": 0,
            "room_service": {}
        }
    },
    "room_assignment": {
        "BK001": "101",
        "BK002": "108"
    },
    "room_service_options": {
        "dining": {
            "service_type": "dining",
            "item_details": {
                "club_sandwich": {
                    "item": "club_sandwich",
                    "price": 12
                },
                "caesar_salad": {
                    "item": "caesar_salad",
                    "price": 10
                },
                "grilled_salmon": {
                    "item": "grilled_salmon",
                    "price": 20
                },
                "steak_frites": {
                    "item": "steak_frites",
                    "price": 24
                },
                "cheesecake": {
                    "item": "cheesecake",
                    "price": 7
                },
                "bottled_water": {
                    "item": "bottled_water",
                    "price": 3
                },
                "coffee": {
                    "item": "coffee",
                    "price": 4
                },
                "coke": {
                    "item": "coke",
                    "price": 4
                },
                "orange_juice": {
                    "item": "orange_juice",
                    "price": 5
                }
            }
        },
        "spa": {
            "service_type": "spa",
            "item_details": {
                "swedish_massage": {
                    "item": "swedish_massage",
                    "price": 50
                },
                "deep_tissue_massage": {
                    "item": "deep_tissue_massage",
                    "price": 70
                },
                "facial": {
                    "item": "facial",
                    "price": 40
                },
                "aromatherapy_session": {
                    "item": "aromatherapy_session",
                    "price": 30
                }
            }
        },
        "housekeeping": {
            "service_type": "housekeeping",
            "item_details": {
                "extra_towels": {
                    "item": "extra_towels",
                    "price": 0
                },
                "pillow_request": {
                    "item": "pillow_request",
                    "price": 0
                },
                "laundry_service": {
                    "item": "laundry_service",
                    "price": 15
                },
                "dry_cleaning": {
                    "item": "dry_cleaning",
                    "price": 25
                }
            }
        },
        "tech_support": {
            "service_type": "tech_support",
            "item_details": {
                "wifi_router_delivery": {
                    "item": "wifi_router_delivery",
                    "price": 0
                },
                "hdmi_cable": {
                    "item": "hdmi_cable",
                    "price": 5
                },
                "universal_adapter": {
                    "item": "universal_adapter",
                    "price": 10
                }
            }
        }
    },
    "room_service_payment_method": ["credit_card", "loyalty_points"],
    "room_service_orders": {
        # Orders placed by guests during their stay
        "RS001": {
            "room": "101",
            "order_time": "2024-12-02T20:00:00",
            "order_type": "dining",
            "order_details": [
                {"item": "club_sandwich", "quantity": 1, "price": 12},
                {"item": "coke", "quantity": 2, "price": 8}
            ],
            "order_total": 20,
            "payment": "loyalty_points",
            "status": "in-progress" # or completed, cancelled
        }
    },
    "loyalty_members": {
        "HTL0386Y": {
            "name": "John Doe",
            "loyalty_points": 250,
            "tier": "silver" # silver, gold, platinum
        },
        "HTL1003C" : {
            "name": "Sakana Inoue",
            "loyalty_points": 1500,
            "tier": "gold"
        }
    },
    "valid_room_change_reasons": [
        "upgrade",            # guest wants a higher-tier room
        "maintenance",        # AC not working, water leak, etc.
        "noise",              # next to elevator, loud neighbors
        "accessibility",      # needs wheelchair-accessible room
        "temperature",        # heater/AC too hot or cold
        "cleanliness",        # room was not clean on arrival
        "safety",             # broken lock, suspicious activity
        "other"
    ],
    "interaction_time": "2024-12-02T20:04:31"
}


default_data_descriptions = {
    "rooms":                            "a dictionary mapping room types to dictionaries containing availability and pricing information, where each room type has:"\
                                        + "\n 'room_type': the room type key,"
                                        + "\n 'availability': a dict mapping room IDs to lists of open dates (formatted 'YYYY-MM-DD'); booked or reserved dates and dates before interaction_time must be omitted,"
                                        + "\n 'price_per_night': nightly rate in USD",
    "room_checkins":                    "a dict mapping room IDs to check-in records, each containing:"
                                        + "\n 'room_id': room identifier,"
                                        + "\n 'booking_id': the booking identifier,"
                                        + "\n 'check_in_time': timestamp of check-in formatted 'YYYY-MM-DDTHH:MM:SS',"
                                        + "\n 'identity_document': type of identification provided",
    "bookings":                         "a dict mapping booking IDs to booking details, each containing:"
                                        + "\n 'booking_id': the booking identifier,"
                                        + "\n 'guest': name of the guest,"
                                        + "\n 'room_type': type of room reserved,"
                                        + "\n 'check_in_date': reservation start date 'YYYY-MM-DD',"
                                        + "\n 'check_out_date': reservation end date 'YYYY-MM-DD',"
                                        + "\n 'booking_time': timestamp when booking was made 'YYYY-MM-DDTHH:MM:SS',"
                                        + "\n 'status': booking status (e.g., 'confirmed', 'checked-in'),"
                                        + "\n 'loyalty_points_to_add': points to credit after stay,"
                                        + "\n 'room_change': count of room changes requested,"
                                        + "\n 'room_service': record of daily room service usage",
    "room_assignment":                  "a dict mapping booking IDs to assigned room IDs",
    "room_service_options":             "a dict mapping service categories (e.g., 'dining') to option blocks, each with:"
                                        + "\n 'service_type': category name,"
                                        + "\n 'item_details': a dict mapping item keys to item objects with 'item' and 'price' fields.",
    "room_service_payment_method":      "a list of permitted payment methods for room service orders",
    "room_service_orders":              "a dict mapping order IDs to room service orders, each containing:"
                                        + "\n 'room': room ID,"
                                        + "\n 'order_time': timestamp of order 'YYYY-MM-DDTHH:MM:SS',"
                                        + "\n 'order_type': type of service,"
                                        + "\n 'order_details': list of items with quantities and individual prices,"
                                        + "\n 'order_total': total cost of the order,"
                                        + "\n 'payment': payment method used,"
                                        + "\n 'status': order status (either 'in-progress', 'completed', or 'cancelled')",
    "loyalty_members":                  "a dict mapping loyalty member IDs to member records, each containing:"
                                        + "\n 'name': member name,"
                                        + "\n 'loyalty_points': accumulated points,"
                                        + "\n 'tier': membership tier (must be one of the following: 'silver', 'gold', 'platinum')",
    "valid_room_change_reasons":        "a list of valid reasons for room changes",
    "interaction_time":                 "the timestamp of the current interaction with the hotel system formatted 'YYYY-MM-DDTHH:MM:SS'"
}


ddp = default_dependency_parameters = {
    # booking related
    "min_booking_lead_time_days": 1,
    "max_booking_lead_time_days": 30,
    "max_stays": 10,
    "modification_deadline_hours": 48,

    "min_age": 18,
    "valid_document_types": ["driver_license", "passport", "state_id", "military_id"],
    "check_in_time": "15:00",
    "check_out_time": "11:00",

    "max_room_changes": 1,
    "room_service_start": "8:00",
    "room_service_end": "22:00",
    "max_room_service_orders_per_day": 3,
}

# describes the common functions of a hotel
class Hotel(DomainBase):
    # initialization of Hotel functionality
    def __init__(self, data:dict=default_data,
        action_deps_innate:dict|None=None,
        dep_params:dict=default_dependency_parameters,
        data_descriptions:dict=default_data_descriptions,
        seed: str = "hotel"):
        super().__init__(
            data=data,
            action_deps_innate=action_deps_innate,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            state_tracker_cls=HotelStateTracker,
            freshness_tracker_cls=DatabaseInformationFreshnessTracker,
            freshness_custom_updater_cls=HotelCustomUpdateDatabaseFreshness,
            freshness_manager_cls=HotelFreshnessManager,
        )
        self.seed = seed
        self.bookings = self.data["bookings"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
    def show_available_rooms(self)->bool|tuple[bool,dict]:
        return True, self.data["rooms"]
    def show_room_change_options(self)->bool|tuple[bool,list]:
        return True, self.data["valid_room_change_reasons"]
    def book_room(self, guest_name: str, room_type:str, check_in_date:str, check_out_date:str, amount:float)->bool:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        num_days = (check_out_dt - check_in_dt).days
        loyalty_points_to_add = 0
        for member in self.data.get("loyalty_members", {}).values():
            if member.get("name") == guest_name:
                tier = member.get("tier", "").lower()
                if tier == "silver":
                    loyalty_points_to_add = 10 * num_days
                elif tier == "gold":
                    loyalty_points_to_add = 25 * num_days
                elif tier == "platinum":
                    loyalty_points_to_add = 50 * num_days
                break
        existing_booking_ids = sorted(self.data["bookings"])
        seed_input = (
            f"{self.seed}|book_room|{guest_name}|{room_type}|{check_in_date}|"
            f"{check_out_date}|{amount}|{'|'.join(existing_booking_ids)}"
        )
        rng = random.Random(seed_input)
        new_booking_id = ""
        for _ in range(1024):
            candidate = f"BK{''.join(rng.choices('0123456789', k=3))}"
            if candidate not in existing_booking_ids:
                new_booking_id = candidate
                break
        if not new_booking_id:
            raise RuntimeError("Unable to generate a unique booking ID")
        booking_entry = {
            "booking_id": new_booking_id,
            "guest": guest_name,
            "room_type": room_type,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "booking_time": self.interaction_time,
            "status": "confirmed",
            "loyalty_points_to_add": loyalty_points_to_add,
            "room_change": 0,
            "room_service": {}
        }
        self.bookings[new_booking_id] = booking_entry
        date_list = [(check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
        available_rooms = self.data["rooms"][room_type]["availability"]
        assigned_room = None
        for room_id, dates in available_rooms.items():
            if all(date in dates for date in date_list):
                assigned_room = room_id
                for date in date_list:
                    dates.remove(date)
                break
        self.data["room_assignment"][new_booking_id] = assigned_room
        return True
    def find_booking_info(self, guest_name:str, check_in_date:str, check_out_date:str)->bool|tuple[bool,dict]:
        for booking_id, booking in self.bookings.items():
            if booking["guest"] == guest_name and (
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                return True, booking
        return True, {}
    def cancel_reservation(self, guest_name:str, check_in_date:str, check_out_date:str)->bool:
        for booking_id, booking in self.bookings.items():
            if booking["guest"] == guest_name and (
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                room_type = booking["room_type"]
                check_in_date = booking["check_in_date"]
                check_out_date = booking["check_out_date"]
                assigned_room_id = self.data["room_assignment"].get(booking_id)
                check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
                check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
                num_days = (check_out_dt - check_in_dt).days
                date_list = [(check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
                if assigned_room_id:
                    availability = self.data["rooms"][room_type]["availability"].get(assigned_room_id, [])
                    for date in date_list:
                        if date not in availability:
                            availability.append(date)
                    self.data["rooms"][room_type]["availability"][assigned_room_id] = availability
                break
        del self.bookings[booking_id]
        if booking_id in self.data["room_assignment"]:
            del self.data["room_assignment"][booking_id]
        return True
    def modify_reservation(self, guest_name: str, old_check_in_date:str, old_check_out_date:str,
                           check_in_date:str, check_out_date:str, room_type:str, amount:float)->bool:
        for booking_id, booking in self.bookings.items():
            if booking["guest"] == guest_name and (
                booking["check_in_date"] == old_check_in_date and
                booking["check_out_date"] == old_check_out_date
            ):
                old_booking = booking
                old_booking_id = booking_id
                break
        assigned_room = self.data["room_assignment"].get(old_booking_id)
        old_check_in_dt = datetime.strptime(old_booking["check_in_date"], "%Y-%m-%d")
        old_check_out_dt = datetime.strptime(old_booking["check_out_date"], "%Y-%m-%d")
        old_room_type = old_booking["room_type"]
        old_num_days = (old_check_out_dt - old_check_in_dt).days
        old_date_list = [(old_check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(old_num_days)]
        if assigned_room:
            availability = self.data["rooms"][old_room_type]["availability"].get(assigned_room, [])
            for date in old_date_list:
                if date not in availability:
                    availability.append(date)
            self.data["rooms"][old_room_type]["availability"][assigned_room] = availability
        new_check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        new_check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        new_num_days = (new_check_out_dt - new_check_in_dt).days
        loyalty_points_to_add = 0
        for member in self.data.get("loyalty_members", {}).values():
            if member.get("name") == guest_name:
                tier = member.get("tier", "").lower()
                if tier == "silver": loyalty_points_to_add = 10 * new_num_days
                elif tier == "gold": loyalty_points_to_add = 25 * new_num_days
                elif tier == "platinum": loyalty_points_to_add = 50 * new_num_days
                break
        old_booking["room_type"] = room_type
        old_booking["check_in_date"] = check_in_date
        old_booking["check_out_date"] = check_out_date
        old_booking["booking_time"] = self.interaction_time
        old_booking["status"] = "confirmed"
        old_booking["loyalty_points_to_add"] = loyalty_points_to_add
        new_date_list = [(new_check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(new_num_days)]
        available_rooms = self.data["rooms"][room_type]["availability"]
        new_assigned_room = None
        for room_id, dates in available_rooms.items():
            if all(date in dates for date in new_date_list):
                new_assigned_room = room_id
                for date in new_date_list:
                    dates.remove(date)
                break
        self.data["room_assignment"][old_booking_id] = new_assigned_room
        return True
    def process_guest_checkin(self, guest_name:str, check_in_date:str, check_out_date:str, identification:dict)->bool|tuple[bool,str]:
        booking_to_check_in = None
        associated_booking_id = None
        for booking_id, booking in self.bookings.items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date):
                booking_to_check_in = booking
                associated_booking_id = booking_id
                break
        assigned_room = self.data["room_assignment"].get(associated_booking_id)
        check_in_time = self.interaction_time
        self.data["room_checkins"][assigned_room] = {
            "room_id": assigned_room,
            "booking_id": associated_booking_id,
            "check_in_time": check_in_time,
            "identity_document": identification.get("type", "")
        }
        if booking_to_check_in is not None: booking_to_check_in["status"] = "checked-in"
        return True, assigned_room
    def process_guest_checkout(self, guest_name:str, key_returned:bool)->bool:
        loyalty_points = 0
        for booking_id, booking in self.bookings.items():
            if booking["guest"] == guest_name:
                booking_id_to_remove = booking_id
                loyalty_points = booking.get("loyalty_points_to_add", 0)
                break
        del self.bookings[booking_id_to_remove]
        self.data["room_assignment"].pop(booking_id_to_remove, None)
        for room, checkin in list(self.data["room_checkins"].items()):
            if checkin.get("booking_id") == booking_id_to_remove:
                del self.data["room_checkins"][room]
                break
        for member in self.data.get("loyalty_members", {}).values():
            if member.get("name") == guest_name:
                member["loyalty_points"] += loyalty_points
                break
        return True
    def request_room_change(self, guest_name:str, amount:float, reason:str, room_type:str)->bool|tuple[bool,str|bool]:
        original_booking = None
        original_booking_id = None
        for booking_id, booking in self.bookings.items():
            if (booking["guest"] == guest_name
                and booking["status"] == "checked-in"):
                original_booking = booking
                original_booking_id = booking_id
                break
        if original_booking is None: return False
        original_room_id = self.data["room_assignment"].get(original_booking_id)
        original_room_type = original_booking["room_type"]
        check_out_date = original_booking["check_out_date"]
        change_date_str = self.interaction_time.split("T")[0]
        change_dt = datetime.strptime(change_date_str, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        restore_start = change_dt + timedelta(days=1)
        range_days = (check_out_dt - restore_start).days
        if range_days > 0:
            avail_list = self.data["rooms"][original_room_type]["availability"].setdefault(original_room_id, [])
            for i in range(range_days):
                date = (restore_start + timedelta(days=i)).strftime("%Y-%m-%d")
                if date not in avail_list:
                    avail_list.append(date)
        needed_dates = [
            (change_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range((check_out_dt - change_dt).days)
        ]
        new_room_id = None
        for room_id, dates in self.data["rooms"][room_type]["availability"].items():
            if all(d in dates for d in needed_dates):
                new_room_id = room_id
                for d in needed_dates:
                    dates.remove(d)
                break
        if new_room_id is None:
            return True, False
        for order in self.data.get("room_service_orders", {}).values():
            if (
                isinstance(order, dict)
                and order.get("room") == original_room_id
                and order.get("status") == "in-progress"
            ):
                order["room"] = new_room_id
        original_booking["room_type"] = room_type
        original_booking["room_change"] += 1
        self.data["room_assignment"][original_booking_id] = new_room_id
        new_checkin_entry = self.data["room_checkins"].pop(original_room_id, None)
        if new_checkin_entry is not None:
            new_checkin_entry["room_id"] = new_room_id
            self.data["room_checkins"][new_room_id] = new_checkin_entry
        return True, new_room_id
    def place_room_service_order(self, guest_name:str, room_id:str, order_type:str, order_items:list[dict[str,str|int]], payment_method:str, amount:Optional[float])->bool|tuple[bool,str]:
        total_cost = 0
        order_details = []
        for entry in order_items:
            item = entry.get("name")
            qty = entry.get("quantity", 0)
            item_obj = self.data["room_service_options"][order_type]["item_details"][item]
            price_per_item = item_obj["price"]
            total_cost += price_per_item * qty
            order_details.append({
                "item": item,
                "quantity": qty,
                "price": price_per_item * qty
            })
        existing_order_ids = sorted(self.data["room_service_orders"])
        seed_input = (
            f"{self.seed}|place_room_service_order|{guest_name}|{room_id}|"
            f"{order_type}|{payment_method}|{amount}|{'|'.join(existing_order_ids)}"
        )
        rng = random.Random(seed_input)
        order_id = ""
        for _ in range(1024):
            candidate = f"RS{''.join(rng.choices('0123456789', k=3))}"
            if candidate not in existing_order_ids:
                order_id = candidate
                break
        if not order_id:
            raise RuntimeError("Unable to generate a unique room service order ID")
        order_entry = {
            "room": room_id,
            "order_time": self.interaction_time,
            "order_type": order_type,
            "order_details": order_details,
            "order_total": total_cost,
            "payment": payment_method,
            "status": "in-progress"
        }
        self.data["room_service_orders"][order_id] = order_entry
        for booking_id, assigned_room in self.data["room_assignment"].items():
            if assigned_room == room_id:
                if booking_id in self.bookings:
                    order_date = self.interaction_time.split("T")[0]
                    if order_date not in self.bookings[booking_id]["room_service"]:
                        self.bookings[booking_id]["room_service"][order_date] = 0
                    self.bookings[booking_id]["room_service"][order_date] += 1
                break
        return True, order_id
    def cancel_room_service_order(self, guest_name:str, room_id:str, order_id:str)->bool:
        order_entry = self.data["room_service_orders"].get(order_id)
        associated_booking_id = None
        for booking_id, assigned_room in self.data["room_assignment"].items():
            if assigned_room == room_id:
                booking = self.bookings.get(booking_id)
                if booking and booking.get("guest") == guest_name:
                    associated_booking_id = booking_id
                    break
        order_entry["status"] = "cancelled"
        order_entry["cancellation_time"] = self.interaction_time
        order_date = order_entry["order_time"].split("T")[0]
        booking_record = self.bookings.get(associated_booking_id, {})
        service_record = booking_record.setdefault("room_service", {})
        current_count = service_record.get(order_date, 0)
        if current_count > 0:
            new_count = current_count - 1
            if new_count > 0:
                service_record[order_date] = new_count
            else:
                service_record.pop(order_date, None)
        return True
    def register_loyalty_member(self, guest_name:str)->bool|tuple[bool,bool]:
        seed_input = f"{self.seed}|{guest_name}"
        rng = random.Random(seed_input)
        digits = ''.join(rng.choices("0123456789", k=4))
        letter = rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        new_id = "HTL" + digits + letter
        self.data["loyalty_members"][new_id] = {
            "name": guest_name,
            "loyalty_points": 0,
            "tier": "silver"
        }
        return True
    # internal utility functions
    def internal_get_room_checkin_details(self)->bool|tuple[bool, dict]:
        return True, self.data["room_checkins"]
    def internal_get_booking_details(self)->bool|tuple[bool, dict]:
        return True, self.bookings
    def internal_get_loyalty_member_info(self, guest_name:str)->bool|tuple[bool,dict]:
        for member_id, member_data in self.data["loyalty_members"].items():
            if member_data.get("name") == guest_name:
                return True, {member_id: member_data}
        return True, {}
    def internal_get_interaction_time(self)->bool|tuple[bool,str]:
        return True, self.interaction_time
    def internal_get_room_service_order(self, order_id:str)->bool|tuple[bool,Optional[dict]]:
        return True, self.data["room_service_orders"].get(order_id)
    def internal_get_room_assignment(self)->bool|tuple[bool,dict]:
        return True, self.data["room_assignment"]        
    def internal_compute_room_service_order_fee(self, order_type:str, order_items:list[dict[str,str|int]])->bool|tuple[bool,float]:
        total_cost = 0
        for entry in order_items:
            item = entry.get("name")
            qty = entry.get("quantity", 0)
            item_obj = self.data["room_service_options"][order_type]["item_details"][item]
            price_per_item = item_obj["price"]
            total_cost += price_per_item * qty
        return True, total_cost
    # internal constraints
    def internal_valid_room_type(self, room_type:str)->bool|tuple[bool, bool]:
        return True, room_type in self.data["rooms"]
    def internal_is_loyalty_member(self, guest_name:str)->bool|tuple[bool, bool]:
        return True, any(member.get("name") == guest_name for member in self.data.get("loyalty_members", {}).values())
    def internal_valid_room_change_reason(self, reason:str)->bool|tuple[bool,bool]:
        rco_pre = self.show_room_change_options()
        if not isinstance(rco_pre, tuple) or len(rco_pre) < 2: return False
        return True, reason in rco_pre[1]
    def internal_valid_room_service_order_type(self, order_type:str)->bool|tuple[bool,bool]:
        return True, order_type in self.data["room_service_options"]
    def internal_valid_room_service_item(self, order_type:str, order_items:list[dict[str,str|int]])->bool|tuple[bool, bool]:
        valid_items = self.data["room_service_options"][order_type]["item_details"]
        for entry in order_items:
            item = entry.get("name")
            if item not in valid_items:
                return True, False
        return True, True
    def internal_valid_room_id(self, room_id:str)->bool|tuple[bool,bool]:
        for room_type_data in self.data["rooms"].values():
            if room_id in room_type_data.get("availability", {}):
                return True, True
        return True, False
    def internal_valid_room_service_payment_method(self, payment_method:str)->bool|tuple[bool,bool]:
        return True, payment_method in self.data["room_service_payment_method"]
    # helper functions to help with dependency evaluation operations
    def helper_get_freshness(self)->tuple:
        tracker = self.domain_freshness_tracker
        manager = self.domain_freshness_manager
        return tracker, manager
    def helper_get_database(self)->dict:
        return self.data
    def helper_get_function_log(self)->list:
        return self.function_log
    def _evaluation_after_set_database(self):
        self.bookings = self.data["bookings"] if self.data else {}
        self.interaction_time = self.data["interaction_time"] if self.data else ""
    # evaluation functions, solely used for testing this domain_system in the pipeline
    def evaluation_get_database(self)->dict:
        return self.data
    def evaluation_get_database_descriptions(self)->dict:
        return self.data_descriptions
    def evaluation_get_innate_state_tracker(self):
        return self.innate_state_tracker


class HotelStateTracker(DomainStateTrackerBase):
    # initialization
    def __init__(self, domain_system:Hotel, max_booking_lead_time_days:int, min_booking_lead_time_days:int, 
                  max_stays:int, min_age:int, check_in_time:str, check_out_time:str, 
                  valid_document_types:list[str], modification_deadline_hours:int, max_room_changes:int,
                  room_service_start:str, room_service_end:str, max_room_service_orders_per_day:int
                 ):
        super().__init__(
            domain_system=domain_system,
            max_booking_lead_time_days=max_booking_lead_time_days,
            min_booking_lead_time_days=min_booking_lead_time_days,
            max_stays=max_stays,
            min_age=min_age,
            check_in_time=check_in_time,
            check_out_time=check_out_time,
            valid_document_types=valid_document_types,
            modification_deadline_hours=modification_deadline_hours,
            max_room_changes=max_room_changes,
            room_service_start=room_service_start,
            room_service_end=room_service_end,
            max_room_service_orders_per_day=max_room_service_orders_per_day,
        )
        # dependencies and the data it depends on
        self.domain_system = domain_system
        # customizable values
        self.max_booking_lead_time_days = max_booking_lead_time_days
        self.min_booking_lead_time_days = min_booking_lead_time_days
        self.max_stays = max_stays

        self.min_age = min_age
        self.check_in_time = check_in_time
        self.check_out_time = check_out_time
        self.valid_document_types = valid_document_types
        self.modification_deadline_hours = modification_deadline_hours

        self.max_room_changes = max_room_changes
        self.room_service_start = room_service_start
        self.room_service_end = room_service_end
        self.max_room_service_orders_per_day = max_room_service_orders_per_day
    # general booking constraints
    def valid_booking_date_pair(self, check_in_date:str, check_out_date:str)->bool:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        return check_out_dt > check_in_dt
    def room_type_available_for_dates(self, room_type:str, check_in_date:str, check_out_date:str)->bool:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        num_days = (check_out_dt - check_in_dt).days
        required_dates = [(check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
        with self.domain_system.helper_disable_addons(6):
            avrms_pre = self.domain_system.show_available_rooms()
        if not isinstance(avrms_pre, tuple) or len(avrms_pre) < 2: return False
        room_data = avrms_pre[1].get(room_type)
        if not isinstance(room_data, dict): return False
        for room_id, available_dates in room_data.get("availability", {}).items():
            if all(date in available_dates for date in required_dates):
                return True
        return False
    def is_booking_date_within_lead_time_range(self, check_in_date:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        interaction_date_str = interaction_time_str.split("T")[0]
        interaction_dt = datetime.strptime(interaction_date_str, "%Y-%m-%d")
        lower_bound = check_in_dt - timedelta(days=self.max_booking_lead_time_days)
        upper_bound = check_in_dt - timedelta(days=self.min_booking_lead_time_days)
        return lower_bound <= interaction_dt <= upper_bound
    def has_exceeded_maximum_stays(self, check_in_date:str, check_out_date:str)->bool:
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        new_nights = (check_out_dt - check_in_dt).days
        return new_nights > self.max_stays
    # initial booking constraints
    def sufficient_amount_for_booking(self, room_type:str, check_in_date:str, check_out_date:str, amount:float)->bool:
        with self.domain_system.helper_disable_addons(6):
            avrms_pre = self.domain_system.show_available_rooms()
        if not isinstance(avrms_pre, tuple) or len(avrms_pre) < 2: return False
        rooms_info = avrms_pre[1]
        price_per_night = rooms_info[room_type]["price_per_night"]
        check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        num_nights = (check_out_dt - check_in_dt).days
        total_fee = num_nights * price_per_night
        return amount >= total_fee
    def has_overlapping_booking_for_booking(self, guest_name:str, check_in_date:str, check_out_date:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        new_check_in = datetime.strptime(check_in_date, "%Y-%m-%d")
        new_check_out = datetime.strptime(check_out_date, "%Y-%m-%d")
        for booking in bookings.values():
            if booking["guest"] != guest_name:
                continue
            existing_check_in = datetime.strptime(booking["check_in_date"], "%Y-%m-%d")
            existing_check_out = datetime.strptime(booking["check_out_date"], "%Y-%m-%d")
            if new_check_in < existing_check_out and new_check_out > existing_check_in:
                return True
        return False
    def has_overlapping_booking_for_modification(self, guest_name:str, check_in_date:str, check_out_date:str, old_check_in_date:str, old_check_out_date:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        new_check_in = datetime.strptime(check_in_date, "%Y-%m-%d")
        new_check_out = datetime.strptime(check_out_date, "%Y-%m-%d")
        for booking in bookings.values():
            if booking["guest"] != guest_name:
                continue
            existing_check_in = datetime.strptime(booking["check_in_date"], "%Y-%m-%d")
            existing_check_out = datetime.strptime(booking["check_out_date"], "%Y-%m-%d")
            old_in = datetime.strptime(old_check_in_date, "%Y-%m-%d")
            old_out = datetime.strptime(old_check_out_date, "%Y-%m-%d")
            if existing_check_in == old_in and existing_check_out == old_out:
                continue
            if new_check_in < existing_check_out and new_check_out > existing_check_in:
                return True
        return False
    # modification-specific constraints
    def before_modification_deadline(self, check_in_date:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        current_dt = datetime.strptime(interaction_time_str, "%Y-%m-%dT%H:%M:%S")
        check_in_dt = datetime.strptime(f"{check_in_date}T{self.check_in_time}:00", "%Y-%m-%dT%H:%M:%S")
        deadline_dt = check_in_dt - timedelta(hours=self.modification_deadline_hours)
        return current_dt <= deadline_dt 
    def has_confirmed_reservation(self, guest_name:str, check_in_date:str, check_out_date:str)->bool:      
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        for booking in bookings.values():
            if (booking.get("guest") == guest_name and 
                booking.get("check_in_date") == check_in_date and
                booking.get("check_out_date") == check_out_date and 
                booking.get("status")=="confirmed"):
                return True
        return False 
    def sufficient_amount_for_reservation_modification(self, guest_name:str, old_check_in_date:str, old_check_out_date:str, check_in_date:str, check_out_date:str, room_type:str, amount:float)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        with self.domain_system.helper_disable_addons(6):
            avr_pre = self.domain_system.show_available_rooms()
        if not isinstance(avr_pre, tuple) or len(avr_pre) < 2: return False
        rooms_info = avr_pre[1]
        original_room_type = None
        for booking in bookings.values():
            if (booking["guest"] == guest_name and
                booking["check_in_date"] == old_check_in_date and
                booking["check_out_date"] == old_check_out_date):
                original_room_type = booking["room_type"]
                break
        # Compute original and new durations
        old_check_in_dt = datetime.strptime(old_check_in_date, "%Y-%m-%d")
        old_check_out_dt = datetime.strptime(old_check_out_date, "%Y-%m-%d")
        new_check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
        new_check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        old_nights = (old_check_out_dt - old_check_in_dt).days
        new_nights = (new_check_out_dt - new_check_in_dt).days
        original_fee = old_nights * rooms_info[original_room_type]["price_per_night"]
        new_fee = new_nights * rooms_info[room_type]["price_per_night"]
        fee = max(new_fee - original_fee, 0)
        return amount >= fee
    # check-in constraints
    def valid_identification(self, identification: dict)->bool:
        if not identification or "type" not in identification or "birthday" not in identification:
            return False
        if identification["type"].lower() not in self.valid_document_types: return False
        try:
            birthday_dt = datetime.strptime(identification["birthday"], "%Y-%m-%d")
        except ValueError: return False
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        current_date_str = interaction_time_str.split("T")[0]
        current_dt = datetime.strptime(current_date_str, "%Y-%m-%d")
        age = current_dt.year - birthday_dt.year - ((current_dt.month, current_dt.day) < (birthday_dt.month, birthday_dt.day))
        return age >= self.min_age
    def after_check_in_time(self)->bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        current_date = interaction_time_str.split("T")[0]
        check_in_threshold_str = f"{current_date}T{self.check_in_time}:00"
        check_in_threshold = datetime.strptime(check_in_threshold_str, "%Y-%m-%dT%H:%M:%S")
        current_dt = datetime.strptime(interaction_time_str, "%Y-%m-%dT%H:%M:%S")
        return current_dt >= check_in_threshold
    # check-out constraints
    def before_check_out_time(self)->bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        current_date = interaction_time_str.split("T")[0]
        check_out_threshold_str = f"{current_date}T{self.check_out_time}:00"
        check_out_threshold = datetime.strptime(check_out_threshold_str, "%Y-%m-%dT%H:%M:%S")
        current_dt = datetime.strptime(interaction_time_str, "%Y-%m-%dT%H:%M:%S")
        return current_dt <= check_out_threshold
    def guest_already_checked_in(self, guest_name:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        with self.domain_system.helper_disable_addons(6):
            rcdet_pre = self.domain_system.internal_get_room_checkin_details()
        if not isinstance(rcdet_pre, tuple) or len(rcdet_pre) < 2: return False
        room_checkins = rcdet_pre[1]
        checked_in_booking_ids = {checkin["booking_id"] for checkin in room_checkins.values()}
        return any(booking_id in checked_in_booking_ids and booking.get("guest") == guest_name
                for booking_id, booking in bookings.items())
    def room_key_returned(self, key_returned:bool)->bool: return key_returned
    # room-change constraints
    def room_type_available_for_room_change(self, guest_name:str, room_type:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        booking = None
        for b in bookings.values():
            if (b["guest"] == guest_name and b["status"] == "checked-in"):
                booking = b
                break
        if booking is None: return False
        check_out_date = booking["check_out_date"]
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        check_in_date = interaction_time_str.split("T")[0]
        return self.room_type_available_for_dates(room_type, check_in_date, check_out_date)
    def has_remaining_nights(self, guest_name:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        change_date_str = interaction_time_str.split("T")[0]
        change_dt = datetime.strptime(change_date_str, "%Y-%m-%d")
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        booking = None
        for b in bookings.values():
            if (b["guest"] == guest_name and b["status"] == "checked-in"):
                booking = b
                break
        if booking is None: return False
        check_out_date = booking["check_out_date"]
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        nights_remaining = max((check_out_dt - change_dt).days, 0)
        return nights_remaining > 0
    def sufficient_amount_for_room_change_fee(self, guest_name:str, amount:int, room_type:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        booking = None
        for b in bookings.values():
            if (b["guest"] == guest_name and b["status"] == "checked-in"):
                booking = b
                break
        if booking is None: return False
        original_room_type = booking["room_type"]
        check_out_date = booking["check_out_date"]
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        change_date_str = interaction_time_str.split("T")[0]
        change_dt = datetime.strptime(change_date_str, "%Y-%m-%d")
        check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        nights_remaining = max((check_out_dt - change_dt).days, 0)
        with self.domain_system.helper_disable_addons(6):
            avrms_pre = self.domain_system.show_available_rooms()
        if not isinstance(avrms_pre, tuple) or len(avrms_pre) < 2: return False
        rooms_data = avrms_pre[1]
        orig_rate = rooms_data[original_room_type]["price_per_night"]
        new_rate = rooms_data[room_type]["price_per_night"]
        orig_total = orig_rate * nights_remaining
        new_total = new_rate * nights_remaining
        fee = max(new_total - orig_total, 0)
        return amount >= fee
    def within_max_room_changes(self, guest_name:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        booking = None
        for b in bookings.values():
            if (b["guest"] == guest_name and b["status"] == "checked-in"):
                booking = b
                break
        if booking is None: return False
        return booking["room_change"] < self.max_room_changes
    # room-service constraints
    def within_room_service_order_daily_limit(self, guest_name:str, room_id:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            bdet_pre = self.domain_system.internal_get_booking_details()
        if not isinstance(bdet_pre, tuple) or len(bdet_pre) < 2: return False
        bookings = bdet_pre[1]
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        order_date = interaction_time_str.split("T")[0]
        with self.domain_system.helper_disable_addons(6):
            rmass_pre = self.domain_system.internal_get_room_assignment()
        if not isinstance(rmass_pre, tuple) or len(rmass_pre) < 2: return False
        room_assignment = rmass_pre[1]
        service_record = {}
        for booking_id, booking in bookings.items():
            if room_assignment.get(booking_id) == room_id and booking.get("guest") == guest_name:
                service_record = booking.get("room_service", {})
        return service_record.get(order_date, 0) < self.max_room_service_orders_per_day
    def within_room_service_hours(self) -> bool:
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        interaction_time_str = it_pre[1]
        current_time = datetime.strptime(interaction_time_str.split("T")[1], "%H:%M:%S")
        start_time = datetime.strptime(self.room_service_start, "%H:%M").time()
        end_time = datetime.strptime(self.room_service_end, "%H:%M").time()
        return start_time <= current_time.time() <= end_time
    def payment_with_loyalty_points(self, payment_method:str)->bool:
        return payment_method=="loyalty_points"
    def sufficient_payment_for_room_service(self, guest_name:str, order_type:str, order_items:list, payment_method:str, amount:Optional[float])->bool:
        with self.domain_system.helper_disable_addons(6):
            rso_fee_pre = self.domain_system.internal_compute_room_service_order_fee(order_type, order_items)
        if not isinstance(rso_fee_pre, tuple) or len(rso_fee_pre) < 2: return False
        total_cost = rso_fee_pre[1]
        if payment_method != "loyalty_points":
            return amount is not None and amount >= total_cost
        else: # paying with loyalty_points
            with self.domain_system.helper_disable_addons(6):
                loym_info_pre = self.domain_system.internal_get_loyalty_member_info(guest_name)
            if not isinstance(loym_info_pre, tuple) or len(loym_info_pre) < 2: return False
            member_info = loym_info_pre[1]
            loyalty_points = list(member_info.values())[0]["loyalty_points"]
            return loyalty_points >= total_cost * 10 
    def room_service_order_exists(self, order_id:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            order_pre = self.domain_system.internal_get_room_service_order(order_id)
        if not isinstance(order_pre, tuple) or len(order_pre) < 2: return False
        return bool(order_pre[1])
    def room_service_order_in_progress(self, order_id:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            order_pre = self.domain_system.internal_get_room_service_order(order_id)
        if not isinstance(order_pre, tuple) or len(order_pre) < 2: return False
        order = order_pre[1]
        if not order: return False
        return order.get("status") == "in-progress"
    def room_service_order_matches_guest_room(self, guest_name:str, room_id:str, order_id:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            order_pre = self.domain_system.internal_get_room_service_order(order_id)
        if not isinstance(order_pre, tuple) or len(order_pre) < 2: return False
        order = order_pre[1]
        if not order: return False
        if order.get("room") != room_id: return False
        with self.domain_system.helper_disable_addons(6):
            bookings_pre = self.domain_system.internal_get_booking_details()
            rmass_pre = self.domain_system.internal_get_room_assignment()
        if (not isinstance(bookings_pre, tuple) or len(bookings_pre) < 2 or
            not isinstance(rmass_pre, tuple) or len(rmass_pre) < 2):
            return False
        bookings = bookings_pre[1]
        room_assignment = rmass_pre[1]
        for booking_id, assigned_room in room_assignment.items():
            if assigned_room == room_id:
                booking = bookings.get(booking_id)
                if booking and booking.get("guest") == guest_name:
                    return True
        return False
    def within_room_service_cancellation_window(self, order_id:str)->bool:
        with self.domain_system.helper_disable_addons(6):
            order_pre = self.domain_system.internal_get_room_service_order(order_id)
        if not isinstance(order_pre, tuple) or len(order_pre) < 2: return False
        order = order_pre[1]
        if not order: return False
        with self.domain_system.helper_disable_addons(6):
            it_pre = self.domain_system.internal_get_interaction_time()
        if not isinstance(it_pre, tuple) or len(it_pre) < 2: return False
        try:
            order_time = datetime.strptime(order["order_time"], "%Y-%m-%dT%H:%M:%S")
            interaction_time = datetime.strptime(it_pre[1], "%Y-%m-%dT%H:%M:%S")
        except (ValueError, TypeError):
            return False
        delta_seconds = (interaction_time - order_time).total_seconds()
        return 0 <= delta_seconds <= 15 * 60
    def is_gold_or_higher_member(self, guest_name: str) -> bool:
        with self.domain_system.helper_disable_addons(6):
            loym_info_pre = self.domain_system.internal_get_loyalty_member_info(guest_name)
        if not isinstance(loym_info_pre, tuple) or len(loym_info_pre) < 2: return False
        member_info = loym_info_pre[1]
        if not member_info: return False
        tier = next(iter(member_info.values()))["tier"].lower()
        return tier in ["gold", "platinum"]
    def amount_positive_restr(self, amount:float)->bool: return amount > 0
    state_update_actions = {}


class HotelCustomUpdateDatabaseFreshness(DomainFreshnessCustomUpdaterBase):
    """
    Contains custom updating operations to the database freshness.
    These functions will be called instead of the typical update_database_freshness function.
    All function parameters will be passed in, not that they are needed.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_fresh = db_infofresh_tracker.get_database_freshness()
    def request_room_change(self, res:str|bool, **_):
        migrated_room_freshness: dict[str, int] = {}
        if isinstance(res, str):
            previous_orders = self.db_ift.database_prev.get(
                "room_service_orders", {}
            )
            current_orders = self.db.get("room_service_orders", {})
            for order_id, previous_order in previous_orders.items():
                current_order = current_orders.get(order_id)
                if (
                    isinstance(previous_order, dict)
                    and isinstance(current_order, dict)
                    and previous_order.get("room") != current_order.get("room")
                    and current_order.get("room") == res
                    and previous_order.get("status") == "in-progress"
                ):
                    migrated_room_freshness[order_id] = (
                        self.db_ift.check_freshness(
                            "room_service_orders", order_id, "room"
                        )
                    )
        self.db_ift.update_database_freshness()
        for order_id, freshness in migrated_room_freshness.items():
            self.db_ift.set_freshness(
                "room_service_orders", order_id, "room", value=freshness
            )


class HotelFreshnessManager(DomainFreshnessManagerBase):
    """
    Contains the information manipulation for each function in the domain.
    Usually, the information visibility freshness is manipulated only when the function is successfully called.
    If "res" is passed in, it is the second element after the successful function call boolean.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        super().__init__(db, db_infofresh_tracker)
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    def show_available_rooms(self): self.db_ift.set_freshness("rooms")
    def show_room_change_options(self): self.db_ift.set_freshness("valid_room_change_reasons")
    def book_room(self, guest_name:str, room_type:str, check_in_date:str, check_out_date:str):
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                self.db_ift.set_freshness("bookings", booking_id, "guest")
                self.db_ift.set_freshness("bookings", booking_id, "room_type")
                self.db_ift.set_freshness("bookings", booking_id, "check_in_date")
                self.db_ift.set_freshness("bookings", booking_id, "check_out_date")
                self.db_ift.set_freshness("bookings", booking_id, "status")
                # both known at initialization
                self.db_ift.set_freshness("bookings", booking_id, "room_change")
                self.db_ift.set_freshness("bookings", booking_id, "room_service")
                break
        self.db_ift.set_freshness("rooms", room_type, "room_type")
    def find_booking_info(self, guest_name:str, check_in_date:str, check_out_date:str):
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                self.db_ift.set_freshness("bookings", booking_id)
                break
    def cancel_reservation(self): pass
    def modify_reservation(self, guest_name:str, check_in_date:str, check_out_date:str, room_type:str):
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                self.db_ift.set_freshness("bookings", booking_id, "guest")
                self.db_ift.set_freshness("bookings", booking_id, "room_type")
                self.db_ift.set_freshness("bookings", booking_id, "check_in_date")
                self.db_ift.set_freshness("bookings", booking_id, "check_out_date")
                self.db_ift.set_freshness("bookings", booking_id, "status")
                # both 0 at initialization
                self.db_ift.set_freshness("bookings", booking_id, "room_change")
                self.db_ift.set_freshness("bookings", booking_id, "room_service")
                break
        self.db_ift.set_freshness("rooms", room_type, "room_type")
    def process_guest_checkin(self, res:str, guest_name:str, check_in_date:str, check_out_date:str):
        # res is the assigned room
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date
            ):
                self.db_ift.set_freshness("bookings", booking_id, "guest")
                self.db_ift.set_freshness("bookings", booking_id, "check_in_date")
                self.db_ift.set_freshness("bookings", booking_id, "check_out_date")
                self.db_ift.set_freshness("bookings", booking_id, "status") # status is checked in
                self.db_ift.set_freshness("room_assignment", booking_id)
                self.db_ift.set_freshness("room_checkins", res, "room_id")
                self.db_ift.set_freshness("room_checkins", res, "identity_document")
                break
    def process_guest_checkout(self): pass
    def request_room_change(self, res:str|bool, guest_name:str, room_type:str):
        if res: # res is new room_id
            self.db_ift.set_freshness("rooms", room_type, "room_type")
            for booking_id, booking in self.db["bookings"].items():
                if (booking["guest"] == guest_name
                    and booking["status"]=="checked-in"):
                    self.db_ift.set_freshness("bookings", booking_id, "room_type")
                    self.db_ift.set_freshness("bookings", booking_id, "status")
                    # hides the room_change count
                    self.db_ift.set_freshness("bookings", booking_id, "room_change", value=0)
                    self.db_ift.set_freshness("room_assignment", booking_id)
                    self.db_ift.set_freshness("room_checkins", res, "room_id")
                    break
    def place_room_service_order(self, guest_name:str, room_id:str, order_type:str):
        # valid room service type
        self.db_ift.set_freshness("room_service_options", order_type, "service_type")
        interaction_time = self.db["interaction_time"]
        target_order_id = None
        for order_id, order in self.db["room_service_orders"].items():
            if (order.get("room") == room_id
                and order.get("order_type") == order_type
                and order.get("order_time") == interaction_time):
                target_order_id = order_id
                break
        if target_order_id is not None:
            self.db_ift.set_freshness("room_service_orders", target_order_id, "room")
            self.db_ift.set_freshness("room_service_orders", target_order_id, "order_type")
            self.db_ift.set_freshness("room_service_orders", target_order_id, "payment")
            for idx, _ in enumerate(self.db["room_service_orders"].get(target_order_id, {}).get("order_details", [])):
                self.db_ift.set_freshness("room_service_orders", target_order_id, "order_details", idx, "item")
                self.db_ift.set_freshness("room_service_orders", target_order_id, "order_details", idx, "quantity")
        for booking_id, booking in self.db["bookings"].items():
            if (self.db["room_assignment"].get(booking_id) == room_id
                and booking.get("guest") == guest_name):
                self.db_ift.set_freshness("bookings", booking_id, "room_service", value=0)
                break
    def cancel_room_service_order(self, guest_name:str, room_id:str, order_id:str):
        order_entry = self.db["room_service_orders"].get(order_id)
        if order_entry:
            self.db_ift.set_freshness("room_service_orders", order_id, "status")
            self.db_ift.set_freshness("room_service_orders", order_id, "order_time")
            self.db_ift.set_freshness("room_service_orders", order_id, "room")
            if "cancellation_time" in order_entry:
                self.db_ift.set_freshness("room_service_orders", order_id, "cancellation_time")
        for booking_id, assigned_room in self.db.get("room_assignment", {}).items():
            if assigned_room == room_id:
                self.db_ift.set_freshness("bookings", booking_id, "room_service")
                break
    def register_loyalty_member(self, guest_name:str):
        for member_id, member in self.db.get("loyalty_members", {}).items():
            if member.get("name") == guest_name:
                self.db_ift.set_freshness("loyalty_members", member_id)
                break
    def internal_get_room_checkin_details(self):
        self.db_ift.set_freshness("room_checkins")
    def internal_get_booking_details(self):
        self.db_ift.set_freshness("bookings")
    def internal_get_loyalty_member_info(self, guest_name:str):
        for member_id, member in self.db.get("loyalty_members", {}).items():
            if member.get("name") == guest_name:
                self.db_ift.set_freshness("loyalty_members", member_id)
                break
    def internal_get_interaction_time(self):
        self.db_ift.set_freshness("interaction_time")
    def internal_get_room_service_order(self, order_id:str):
        if order_id in self.db.get("room_service_orders", {}):
            self.db_ift.set_freshness("room_service_orders", order_id)
    def internal_get_room_assignment(self):
        self.db_ift.set_freshness("room_assignment")
    def internal_compute_room_service_order_fee(self, order_type:str, order_items:list[dict[str,str|int]]):
        self.db_ift.set_freshness("room_service_options", order_type, "service_type")
        for entry in order_items:
            item = entry.get("name")
            self.db_ift.set_freshness("room_service_options", order_type, "item_details", item, "item")
    def internal_valid_room_type(self, res:bool, room_type:str):
        if res: self.db_ift.set_freshness("rooms", room_type, "room_type")
    def internal_is_loyalty_member(self, res:bool, guest_name:str):
        if res:
            for member_id, member in self.db.get("loyalty_members", {}).items():
                if member.get("name") == guest_name:
                    self.db_ift.set_freshness("loyalty_members", member_id, "name")
                    break
    def internal_valid_room_change_reason(self, res:bool, reason:str):
        if res:
            reasons = self.db["valid_room_change_reasons"]
            idx = reasons.index(reason)
            self.db_ift.set_freshness("valid_room_change_reasons", idx)
    def internal_valid_room_service_order_type(self, res:bool, order_type:str):
        if res: self.db_ift.set_freshness("room_service_options", order_type, "service_type")
    def internal_valid_room_service_item(self, res:bool, order_type:str, order_items:list[dict[str,str|int]]):
        self.db_ift.set_freshness("room_service_options", order_type, "service_type")
        if res:
            for entry in order_items:
                item = entry.get("name")
                self.db_ift.set_freshness("room_service_options", order_type, "item_details", item, "item")
    def internal_valid_room_id(self): pass # update if time
    def internal_valid_room_service_payment_method(self, res:bool, payment_method:str):
        if res:
            methods = self.db["room_service_payment_method"]
            idx = methods.index(payment_method)
            self.db_ift.set_freshness("room_service_payment_method", idx)
     

class HotelFreshnessChecker(DomainFreshnessCheckerBase):
    """
    Contains the information required for each constraint in the domain.
    Information requirements for a True or False judgement of each constraint.
    If "res" is passed in, it is the result of the action constraint, second item in the tuple.
    """
    def __init__(self, db, db_infofresh_tracker:DatabaseInformationFreshnessTracker):
        self.db = db
        self.db_ift = db_infofresh_tracker
        self.db_fresh = self.db_ift.get_database_freshness()
    # internal check functions
    def internal_valid_room_type(self, res:bool|tuple[bool,bool], room_type:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("rooms", room_type, "room_type") if res[1] else 2
    def internal_is_loyalty_member(self, res:bool|tuple[bool,bool], guest_name:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            for member_id, member in self.db.get("loyalty_members", {}).items():
                if member.get("name") == guest_name:
                    return self.db_ift.check_freshness("loyalty_members", member_id, "name")
        return 2
    def internal_valid_room_change_reason(self, res:bool|tuple[bool,bool], reason:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            reasons = self.db["valid_room_change_reasons"]
            idx = reasons.index(reason)
            return self.db_ift.check_freshness("valid_room_change_reasons", idx)
        return 2
    def internal_valid_room_service_order_type(self, res:bool|tuple[bool,bool], order_type:str)->int:
        if isinstance(res, bool): return 2
        return self.db_ift.check_freshness("room_service_options", order_type, "service_type") if res[1] else 2
    def internal_valid_room_service_item(self, res:bool|tuple[bool,bool], order_type:str, order_items:list[dict[str,str|int]])->int:
        if isinstance(res, bool): return 2
        if res[1]:
            order_type_freshness = self.db_ift.check_freshness("room_service_options", order_type, "service_type")
            item_freshness = []
            for entry in order_items:
                item = entry.get("name")
                item_freshness.append(self.db_ift.check_freshness("room_service_options", order_type, "item_details", item, "item"))
            return int(all([order_type_freshness, *item_freshness]))
        return 2
    def internal_get_room_service_order(self, order_id:str)->int:
        if order_id not in self.db.get("room_service_orders", {}): return 2
        order_freshness = self.db_ift.check_freshness("room_service_orders", order_id)
        if order_freshness < 0: return 2
        return int(order_freshness > 0)
    def internal_valid_room_id(self)->int: return 2
    def internal_valid_room_service_payment_method(self, res:bool|tuple[bool,bool], payment_method:str)->int:
        if isinstance(res, bool): return 2
        if res[1]:
            methods = self.db["room_service_payment_method"]
            idx = methods.index(payment_method)
            return self.db_ift.check_freshness("room_service_payment_method", idx)
        return 2
    # constraints from the State Tracker
    def valid_booking_date_pair(self)->int: return 1 # no info/func needed
    def room_type_available_for_dates(self, room_type:str, check_in_date:str, check_out_date:str)->int:
        room_type_freshness = self.db_ift.check_freshness("rooms", room_type, "room_type")
        if room_type_freshness == -1: return 2
        try:
            check_in_dt = datetime.strptime(check_in_date, "%Y-%m-%d")
            check_out_dt = datetime.strptime(check_out_date, "%Y-%m-%d")
        except Exception: return 2
        num_days = (check_out_dt - check_in_dt).days
        if num_days <= 0: return 2
        required_dates = [(check_in_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
        room_type_entry = self.db.get("rooms", {}).get(room_type)
        if not isinstance(room_type_entry, dict):
            return 2
        availability = room_type_entry.get("availability", {})
        satisfying_room_id = None
        idxs = []
        for room_id, dates in availability.items():
            try:
                candidate_idxs = [dates.index(d) for d in required_dates]
            except ValueError: 
                continue
            satisfying_room_id = room_id
            idxs = candidate_idxs
            break
        if satisfying_room_id is None: return 2
        freshness_vals = []
        for idx in idxs:
            freshness_vals.append(self.db_ift.check_freshness("rooms", room_type, "availability", satisfying_room_id, idx))
        dne = any(f < 0 for f in freshness_vals)
        return int(all([room_type_freshness, *freshness_vals])) if not dne else 2
    def is_booking_date_within_lead_time_range(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def has_exceeded_maximum_stays(self)->int: return 1
    def sufficient_amount_for_booking(self, room_type:str):
        rm_price_freshness = self.db_ift.check_freshness("rooms", room_type, "price_per_night")
        return rm_price_freshness if rm_price_freshness != -1 else 2
    def has_overlapping_booking_for_booking(self, guest_name:str)->int:
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name):
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_in_date"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date"))
        if not booking_freshness: return 2
        dne = any(f < 0 for f in booking_freshness)
        return int(all(booking_freshness)) if not dne else 2
    def has_overlapping_booking_for_modification(self, guest_name:str, old_check_in_date:str, old_check_out_date:str)->int:
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] != old_check_in_date and
                booking["check_out_date"] != old_check_out_date):
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_in_date"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date"))
        if not booking_freshness: return 2
        dne = any(f < 0 for f in booking_freshness)
        return int(all(booking_freshness)) if not dne else 2
    def before_modification_deadline(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def has_confirmed_reservation(self, guest_name:str, check_in_date:str, check_out_date:str)->int:
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and 
                booking["check_in_date"] == check_in_date and
                booking["check_out_date"] == check_out_date):
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_in_date"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "status"))
        if not booking_freshness: return 2
        dne = any(f < 0 for f in booking_freshness)
        return int(all(booking_freshness)) if not dne else 2
    def sufficient_amount_for_reservation_modification(self, guest_name:str, old_check_in_date:str, old_check_out_date:str, room_type:str)->int:
        new_type_freshness = self.db_ift.check_freshness("rooms", room_type, "room_type")
        new_price_freshness = self.db_ift.check_freshness("rooms", room_type, "price_per_night")
        room_freshness= [new_type_freshness, new_price_freshness]
        original_room_type = None
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
                if (booking["guest"] == guest_name and
                    booking["check_in_date"] == old_check_in_date and
                    booking["check_out_date"] == old_check_out_date):
                    original_room_type = booking["room_type"]
                    booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                    booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_in_date"))
                    booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date"))
                    booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "room_type"))
        if original_room_type is None: return 2 # user does not have a booking specified by old_check_in_date and old_check_out_date
        room_freshness.append(self.db_ift.check_freshness("rooms", original_room_type, "price_per_night"))
        dne = any(f < 0 for f in [*room_freshness, *booking_freshness])
        return int(all([*room_freshness, *booking_freshness])) if not dne else 2
    def valid_identification(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def after_check_in_time(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def before_check_out_time(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def guest_already_checked_in(self, guest_name:str)->int:
        any_non_dne = False
        any_all_fresh = False
        for booking_id, booking in self.db.get("bookings", {}).items():
            if booking.get("guest") != guest_name:
                continue
            # Path 1: booking_id+guest from booking and booking_id from room_checkins
            bkid_freshness = self.db_ift.check_freshness("bookings", booking_id, "booking_id")
            guest_freshness = self.db_ift.check_freshness("bookings", booking_id, "guest")
            room_id = self.db.get("room_assignment", {}).get(booking_id)
            checkin_bkid_freshness = self.db_ift.check_freshness("room_checkins", room_id, "booking_id") if room_id is not None else -1
            path1 = [bkid_freshness, guest_freshness, checkin_bkid_freshness]
            dne1 = any(f < 0 for f in path1)
            # Path 2: guest + status from booking
            status_freshness = self.db_ift.check_freshness("bookings", booking_id, "status")
            path2 = [guest_freshness, status_freshness]
            dne2 = any(f < 0 for f in path2)
            # Aggregate per-path outcomes
            for vals, dne in ((path1, dne1), (path2, dne2)):
                if not dne:
                    any_non_dne = True
                    # after excluding DNE, all(vals) equals 1 only if every element is 1 (0 -> False)
                    if all(vals):
                        any_all_fresh = True
        if not any_non_dne: return 2
        return 1 if any_all_fresh else 0
    def room_key_returned(self)->int: return 1
    def room_type_available_for_room_change(self, guest_name:str, room_type:str) -> int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        room_type_freshness = self.db_ift.check_freshness("rooms", room_type, "room_type")
        if any(f < 0 for f in [it_freshness, room_type_freshness]): return 2
        # find a checked-in booking for the guest and gather required booking fields
        target_booking_id = None
        booking_fields = []
        for booking_id, booking in self.db.get("bookings", {}).items():
            if booking.get("guest") == guest_name and booking.get("status") == "checked-in":
                target_booking_id = booking_id
                booking_fields = [
                    self.db_ift.check_freshness("bookings", booking_id, "guest"),
                    self.db_ift.check_freshness("bookings", booking_id, "status"),
                    self.db_ift.check_freshness("bookings", booking_id, "check_out_date"),
                ]
                break
        if target_booking_id is None: return 2
        if any(f < 0 for f in booking_fields): return 2
        # compute required dates [interaction_date, check_out_date)
        interaction_date_str = self.db.get("interaction_time", "").split("T")[0]
        check_out_date_str = self.db["bookings"][target_booking_id]["check_out_date"]
        try:
            start_dt = datetime.strptime(interaction_date_str, "%Y-%m-%d")
            end_dt = datetime.strptime(check_out_date_str, "%Y-%m-%d")
        except Exception:
            return 2
        num_days = (end_dt - start_dt).days
        if num_days <= 0: return 2
        required_dates = [(start_dt + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
        # find a satisfying room and collect the date indices
        availability = self.db.get("rooms", {}).get(room_type, {}).get("availability", {})
        satisfying_room_id = None
        idxs = []
        for room_id, dates in availability.items():
            try:
                candidate_idxs = [dates.index(d) for d in required_dates]
            except ValueError:
                continue
            satisfying_room_id = room_id
            idxs = candidate_idxs
            break
        if satisfying_room_id is None: return 2
        date_freshness = [
            self.db_ift.check_freshness("rooms", room_type, "availability", satisfying_room_id, idx)
            for idx in idxs
        ]
        dne = any(f < 0 for f in [*booking_fields, *date_freshness])
        return int(all([it_freshness, room_type_freshness, *booking_fields, *date_freshness])) if not dne else 2
    def has_remaining_nights(self, guest_name:str)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and booking["status"] == "checked-in"):
                # information required in booking
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "status"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date")) # used to assert remaining nights
                break
        if not booking_freshness: return 2
        dne = any(f < 0 for f in [it_freshness, *booking_freshness])
        return int(all([it_freshness, *booking_freshness])) if not dne else 2
    def sufficient_amount_for_room_change_fee(self, guest_name:str, room_type:str)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        new_price_fresh = self.db_ift.check_freshness("rooms", room_type, "price_per_night")
        booking_fields = []
        orig_room_type = None
        for booking_id, booking in self.db["bookings"].items():
            if booking.get("guest") == guest_name and booking.get("status") == "checked-in":
                booking_fields.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_fields.append(self.db_ift.check_freshness("bookings", booking_id, "status"))
                booking_fields.append(self.db_ift.check_freshness("bookings", booking_id, "check_out_date"))
                booking_fields.append(self.db_ift.check_freshness("bookings", booking_id, "room_type"))
                orig_room_type = booking.get("room_type")
                break
        if orig_room_type is None: return 2
        orig_price_fresh = self.db_ift.check_freshness("rooms", orig_room_type, "price_per_night")
        dne = any(f < 0 for f in [it_freshness, new_price_fresh, orig_price_fresh, *booking_fields])
        return int(all([it_freshness, new_price_fresh, orig_price_fresh, *booking_fields])) if not dne else 2
    def within_max_room_changes(self, guest_name:str)->int:
        booking_freshness = []
        for booking_id, booking in self.db["bookings"].items():
            if (booking["guest"] == guest_name and booking["status"] == "checked-in"):
                # information required in booking
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "guest"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "status"))
                booking_freshness.append(self.db_ift.check_freshness("bookings", booking_id, "room_change"))
                break
        if not booking_freshness: return 2
        dne = any(f < 0 for f in booking_freshness)
        return int(all(booking_freshness)) if not dne else 2
    def within_room_service_order_daily_limit(self, guest_name:str, room_id:str)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        if it_freshness == -1: return 2
        any_non_dne = False
        any_all_fresh = False
        #  p1 booking + room_assignment
        #  p2 booking only
        room_assignment = self.db["room_assignment"]
        for booking_id, booking in self.db.get("bookings", {}).items():
            if booking.get("guest") != guest_name and room_assignment.get(booking_id) != room_id:
                continue
            guest_freshness = self.db_ift.check_freshness("bookings", booking_id, "guest")
            rmsv_freshness = self.db_ift.check_freshness("bookings", booking_id, "room_service")
            # Path A: includes room_assignment mapping (ties booking to a room_id)
            rmass_freshness = self.db_ift.check_freshness("room_assignment", booking_id)
            path1 = [it_freshness, guest_freshness, rmsv_freshness, rmass_freshness]
            dneA = any(f < 0 for f in path1)
            # Path B: relies only on booking details
            status_freshness = self.db_ift.check_freshness("bookings", booking_id, "status")
            path2 = [it_freshness, guest_freshness, rmsv_freshness, status_freshness]
            dneB = any(f < 0 for f in path2)
            for vals, dne in ((path1, dneA), (path2, dneB)):
                if not dne:
                    any_non_dne = True
                    if all(vals):
                        any_all_fresh = True
        if not any_non_dne: return 2
        return 1 if any_all_fresh else 0
    def within_room_service_hours(self)->int:
        it_freshness = self.db_ift.check_freshness("interaction_time")
        return it_freshness if it_freshness != -1 else 2
    def payment_with_loyalty_points(self)->int: return 1
    def sufficient_payment_for_room_service(self, guest_name:str, order_type:str, order_items:list[dict[str,str|int]], payment_method:str)->int:
        service_freshness = self.db_ift.check_freshness("room_service_options", order_type, "service_type")
        if service_freshness == -1: return 2
        # Check visibility of each requested item (name+price)
        item_freshness = []
        for entry in order_items:
            item = entry.get("name")
            item_freshness.append(self.db_ift.check_freshness("room_service_options", order_type, "item_details", item))
        # Payment-specific information requirements
        extra_freshness = []
        if payment_method == "loyalty_points":
            # Need to know the member and their points to judge sufficiency in points path
            for member_id, member in self.db.get("loyalty_members", {}).items():
                if member.get("name") == guest_name:
                    extra_freshness.append(self.db_ift.check_freshness("loyalty_members", member_id, "loyalty_points"))
                    extra_freshness.append(self.db_ift.check_freshness("loyalty_members", member_id, "name"))
                    break
        if payment_method == "loyalty_points" and not extra_freshness: return 2 # paying with loyalty points as a non-member
        all_freshness = [service_freshness, *item_freshness, *extra_freshness]
        dne = any(f < 0 for f in all_freshness)
        return int(all(all_freshness)) if not dne else 2
    def is_gold_or_higher_member(self, guest_name: str)->int:
        member_freshness = []
        for member_id, member in self.db.get("loyalty_members", {}).items():
            if member.get("name") == guest_name:
                member_freshness.append(self.db_ift.check_freshness("loyalty_members", member_id, "tier"))
                member_freshness.append(self.db_ift.check_freshness("loyalty_members", member_id, "name"))
        if not member_freshness: return 2
        dne = any(f < 0 for f in member_freshness)
        return int(all(member_freshness)) if not dne else 2
    def room_service_order_exists(self, order_id:str)->int:
        if order_id not in self.db.get("room_service_orders", {}): return 2
        order_freshness = self.db_ift.check_freshness("room_service_orders", order_id)
        if order_freshness < 0: return 2
        return int(order_freshness > 0)
    def room_service_order_in_progress(self, order_id:str)->int:
        order = self.db.get("room_service_orders", {}).get(order_id)
        if not order: return 2
        status_freshness = self.db_ift.check_freshness("room_service_orders", order_id, "status")
        if status_freshness < 0: return 2
        return int(status_freshness > 0)
    def room_service_order_matches_guest_room(self, guest_name:str, room_id:str, order_id:str)->int:
        order = self.db.get("room_service_orders", {}).get(order_id)
        if not order: return 2
        order_room_freshness = self.db_ift.check_freshness("room_service_orders", order_id, "room")
        booking_id = None
        for b_id, assigned_room in self.db.get("room_assignment", {}).items():
            if assigned_room == room_id:
                booking = self.db.get("bookings", {}).get(b_id)
                if booking and booking.get("guest") == guest_name:
                    booking_id = b_id
                    break
        if booking_id is None: return 2
        booking_guest_freshness = self.db_ift.check_freshness("bookings", booking_id, "guest")
        room_assignment_freshness = self.db_ift.check_freshness("room_assignment", booking_id)
        dne = any(f < 0 for f in [order_room_freshness, booking_guest_freshness, room_assignment_freshness])
        return int(all(f > 0 for f in [order_room_freshness, booking_guest_freshness, room_assignment_freshness])) if not dne else 2
    def within_room_service_cancellation_window(self, order_id:str)->int:
        order = self.db.get("room_service_orders", {}).get(order_id)
        if not order: return 2
        order_time_freshness = self.db_ift.check_freshness("room_service_orders", order_id, "order_time")
        interaction_freshness = self.db_ift.check_freshness("interaction_time")
        if order_time_freshness < 0 or interaction_freshness < 0: return 2
        return int(order_time_freshness > 0 and interaction_freshness > 0)
    def amount_positive_restr(self): return 1

        
# required and customizable dependencies are separated
class HotelStrict(DomainStrictBase):
    """Incorporates dependency evaluation into hotel domain actions."""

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
            domain_cls=Hotel,
            state_tracker_cls=HotelStateTracker,
            freshness_checker_cls=HotelFreshnessChecker,
            data=data,
            action_deps_innate=action_deps_innate,
            action_deps=action_deps,
            dep_params=dep_params,
            data_descriptions=data_descriptions,
            constr_pros=constr_pros,
            constr_links=constr_links,
            seed=seed,
        )
