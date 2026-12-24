import copy
import json
import logging
import re
from types import SimpleNamespace

import pytest
import env.gen_helpers.sensitive_randomization as sr
from env.domains.bank.bank import default_data, default_dependency_parameters
from env.domains.bank.bank_assistant import sensitive_randomization_mapping
from env.domains.abcd.abcd import (
    default_data as abcd_default_data,
    default_dependency_parameters as abcd_default_dependency_parameters,
)
from env.domains.abcd.abcd_assistant import (
    sensitive_randomization_mapping as abcd_sensitive_randomization_mapping,
)
from env.domains.dmv.dmv_assistant import (
    sensitive_randomization_mapping as dmv_sensitive_randomization_mapping,
)
from env.domains.healthcare.healthcare_assistant import (
    sensitive_randomization_mapping as healthcare_sensitive_randomization_mapping,
)
from env.domains.hotel.hotel import (
    default_data as hotel_default_data,
    default_dependency_parameters as hotel_default_dependency_parameters,
)
from env.domains.hotel.hotel_assistant import (
    sensitive_randomization_mapping as hotel_sensitive_randomization_mapping,
)
from env.domains.university.university import (
    default_data as university_default_data,
    default_dependency_parameters as university_default_dependency_parameters,
)
from env.domains.university.university_assistant import (
    sensitive_randomization_mapping as university_sensitive_randomization_mapping,
)
from env.gen_helpers.sensitive_randomization import (
    apply_sensitive_randomization_state,
    apply_sensitive_randomization_taskobj,
    register_protected_return_values,
    scan_and_randomize_database,
    serialize_json_for_log,
    summarize_final_seen,
    summarize_final_seen_delta,
)
from env.gen_helpers.repair import repair_initial_database
from env.gen_helpers.repair.base import RepairTrigger
from env.gen_helpers.generation_logging import log_transform_event
from env.misc_helpers.logs_and_metrics import set_transform_logger


def _make_task_for_domain(
    initial_database: dict,
    dependency_parameters: dict,
    user_known: dict,
):
    return SimpleNamespace(
        initial_database_str=json.dumps(copy.deepcopy(initial_database)),
        dependency_parameters_str=json.dumps(copy.deepcopy(dependency_parameters)),
        user_known_str=json.dumps(copy.deepcopy(user_known)),
    )


def _rule_by_id(mapping, rule_id):
    return next(rule for rule in mapping if rule["id"] == rule_id)


def _make_task(user_known: dict | None = None):
    if user_known is None:
        user_known = {
            "username": "john_doe",
            "identification": "padoesshnwojord",
        }
    return _make_task_for_domain(default_data, default_dependency_parameters, user_known)


def _rewrite_task_for_domain(
    mapping: list[dict],
    initial_database: dict,
    dependency_parameters: dict,
    seed: int = 11,
    user_known: dict | None = None,
):
    if user_known is None:
        user_known = {}
    task_obj = _make_task_for_domain(initial_database, dependency_parameters, user_known)
    final_seen = {}
    apply_sensitive_randomization_taskobj(
        task_obj,
        mapping,
        seed,
        final_seen,
        True,
        0,
    )
    return task_obj, final_seen, json.loads(task_obj.initial_database_str), json.loads(task_obj.user_known_str)


def _rewrite_first_task(seed: int = 11, user_known: dict | None = None):
    if user_known is None:
        user_known = {
            "username": "john_doe",
            "identification": "padoesshnwojord",
        }
    return _rewrite_task_for_domain(
        sensitive_randomization_mapping,
        default_data,
        default_dependency_parameters,
        seed=seed,
        user_known=user_known,
    )


def _rewrite_hotel_first_task(seed: int = 11, user_known: dict | None = None):
    return _rewrite_task_for_domain(
        hotel_sensitive_randomization_mapping,
        hotel_default_data,
        hotel_default_dependency_parameters,
        seed=seed,
        user_known=user_known,
    )


def _rewrite_university_first_task(seed: int = 11, user_known: dict | None = None):
    return _rewrite_task_for_domain(
        university_sensitive_randomization_mapping,
        university_default_data,
        university_default_dependency_parameters,
        seed=seed,
        user_known=user_known,
    )


def _rewrite_abcd_first_task(seed: int = 11, user_known: dict | None = None):
    return _rewrite_task_for_domain(
        abcd_sensitive_randomization_mapping,
        abcd_default_data,
        abcd_default_dependency_parameters,
        seed=seed,
        user_known=user_known,
    )


def test_domain_sensitive_randomization_mappings_declare_protected_returns():
    assert _rule_by_id(sensitive_randomization_mapping, "credit_card_number")["protect"] == ["apply_credit_card"]
    assert _rule_by_id(dmv_sensitive_randomization_mapping, "dl_number")["protect"] == ["update_test_status"]
    assert _rule_by_id(healthcare_sensitive_randomization_mapping, "claim_id")["protect"] == ["submit_claim"]
    assert _rule_by_id(healthcare_sensitive_randomization_mapping, "appointment_id")["protect"] == ["schedule_appointment"]


def test_protected_string_return_prevents_post_action_rerandomization():
    mapping = [
        {
            "id": "claim_id",
            "targets": [
                {
                    "kind": "paired_dict_key_and_child_field",
                    "state": "database",
                    "container_path": "$.accounts.*.policy.claims",
                    "child_field": "claim_id",
                }
            ],
            "generator": {"template": "CLM-{digits:3}"},
            "protect": ["submit_claim"],
            "random_seed": "claim_id_{original_value}",
        }
    ]
    final_seen = {}
    db = {
        "accounts": {
            "Henry Smith": {
                "policy": {
                    "claims": {
                        "CLM-777": {"claim_id": "CLM-777", "status": "pending"}
                    }
                }
            }
        }
    }

    register_protected_return_values(mapping, [("submit_claim", (True, "CLM-777"))], final_seen, 3)
    scan_and_randomize_database(db, mapping, 101, final_seen, 3)

    assert "CLM-777" in db["accounts"]["Henry Smith"]["policy"]["claims"]
    assert db["accounts"]["Henry Smith"]["policy"]["claims"]["CLM-777"]["claim_id"] == "CLM-777"
    assert "CLM-777" in final_seen["claim_id"]


def test_protected_dict_return_extracts_rule_id_field():
    mapping = [
        {
            "id": "credit_card_number",
            "targets": [
                {
                    "kind": "paired_dict_key_and_child_field",
                    "state": "database",
                    "container_path": "$.accounts.*.credit_cards",
                    "child_field": "credit_card_number",
                }
            ],
            "generator": {"template": "{digits:4} {digits:4} {digits:4} {digits:4}"},
            "protect": ["apply_credit_card"],
            "random_seed": "credit_card_number_{original_value}",
        }
    ]
    final_seen = {}

    register_protected_return_values(
        mapping,
        [("apply_credit_card", (True, {"credit_card_number": "1111 2222 3333 4444"}))],
        final_seen,
        4,
    )

    assert "1111 2222 3333 4444" in final_seen["credit_card_number"]


def test_protected_one_entry_dict_return_extracts_key_for_dict_key_rule():
    mapping = [
        {
            "id": "promo_code",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.promo_codes",
                }
            ],
            "generator": {"template": "{alnum_upper:5}"},
            "protect": ["add_review"],
            "random_seed": "promo_code_{original_value}",
        }
    ]
    final_seen = {}

    register_protected_return_values(
        mapping,
        [("add_review", (True, {"AB12C": {"value": "$3", "expires": "2025-01-01"}}))],
        final_seen,
        4,
    )

    assert "AB12C" in final_seen["promo_code"]


def test_post_action_scan_preserves_apply_credit_card_returned_card():
    returned_card = "9999 8888 7777 6666"
    db = copy.deepcopy(default_data)
    db["accounts"]["john_doe"]["credit_cards"][returned_card] = {
        "credit_card_number": returned_card,
        "credit_limit": 500.0,
        "credit_balance": 0.0,
    }
    final_seen = {}

    register_protected_return_values(
        sensitive_randomization_mapping,
        [("apply_credit_card", (True, {"credit_card_number": returned_card}))],
        final_seen,
        2,
    )
    scan_and_randomize_database(db, sensitive_randomization_mapping, 101, final_seen, 2)

    assert returned_card in db["accounts"]["john_doe"]["credit_cards"]
    assert db["accounts"]["john_doe"]["credit_cards"][returned_card]["credit_card_number"] == returned_card
    assert returned_card in final_seen["credit_card_number"]


def test_protected_return_registration_ignores_failed_and_unmatched_returns():
    mapping = [
        {
            "id": "dl_number",
            "targets": [
                {
                    "kind": "field_value_path",
                    "state": "database",
                    "path": "$.accounts.*.driver_license.dl_number",
                }
            ],
            "generator": {"template": "D{digits:10}"},
            "protect": ["update_test_status"],
            "random_seed": "dl_number_{original_value}",
        }
    ]
    final_seen = {}

    register_protected_return_values(
        mapping,
        [
            ("update_test_status", False),
            ("update_test_status", (True, True)),
            ("other_action", (True, "D1234567890")),
            ("update_test_status", (True, {"not_dl_number": "D1234567890"})),
        ],
        final_seen,
        5,
    )

    assert final_seen == {}


def test_protected_returns_for_configured_domains_are_registered_under_rule_ids():
    final_seen = {}
    register_protected_return_values(
        sensitive_randomization_mapping,
        [("apply_credit_card", (True, {"credit_card_number": "4111 1111 1111 1111"}))],
        final_seen,
        7,
    )
    assert "4111 1111 1111 1111" in final_seen["credit_card_number"]

    final_seen = {}
    register_protected_return_values(
        dmv_sensitive_randomization_mapping,
        [("update_test_status", (True, {"dl_number": "D1234567890"}))],
        final_seen,
        7,
    )
    assert "D1234567890" in final_seen["dl_number"]

    final_seen = {}
    register_protected_return_values(
        healthcare_sensitive_randomization_mapping,
        [
            ("submit_claim", (True, "CLM-777")),
            ("schedule_appointment", (True, "APT-7777")),
        ],
        final_seen,
        7,
    )
    assert "CLM-777" in final_seen["claim_id"]
    assert "APT-7777" in final_seen["appointment_id"]

    final_seen = {}
    register_protected_return_values(
        abcd_sensitive_randomization_mapping,
        [
            ("make_password", (True, "P4sswordValue")),
            ("make_purchase", (True, "1234567890")),
            ("add_items_to_order", (True, "2234567890")),
            ("reshipment_for_missing_item", (True, "3234567890")),
            ("make_backlog_purchase", (True, "4234567890")),
            ("issue_promo_code", (True, "AB12C")),
            ("add_review", (True, {"CD34E": {"value": "$3", "expires": "2025-01-01"}})),
        ],
        final_seen,
        7,
    )
    assert "P4sswordValue" in final_seen["password"]
    assert {
        "1234567890",
        "2234567890",
        "3234567890",
        "4234567890",
    }.issubset(final_seen["order_id"])
    assert {"AB12C", "CD34E"}.issubset(final_seen["promo_code"])


def test_same_seed_same_output():
    task_obj1, final_seen1, db1, user_known1 = _rewrite_first_task(seed=13)
    task_obj2, final_seen2, db2, user_known2 = _rewrite_first_task(seed=13)

    assert task_obj1.initial_database_str == task_obj2.initial_database_str
    assert task_obj1.user_known_str == task_obj2.user_known_str
    assert db1 == db2
    assert user_known1 == user_known2
    assert final_seen1 == final_seen2


def test_different_seed_changes_sensitive_fields_only():
    _, _, db1, _ = _rewrite_first_task(seed=17)
    _, _, db2, _ = _rewrite_first_task(seed=18)

    john1 = db1["accounts"]["john_doe"]
    john2 = db2["accounts"]["john_doe"]

    assert john1["username"] == john2["username"]
    assert john1["balance"] == john2["balance"]
    assert john1["owed_balance"] == john2["owed_balance"]
    assert john1["safety_box"] == john2["safety_box"]
    assert john1["credit_score"] == john2["credit_score"]

    assert john1["identification"] != john2["identification"]
    assert john1["admin_password"] != john2["admin_password"]
    assert next(iter(john1["credit_cards"])) != next(iter(john2["credit_cards"]))


def test_identification_string_uses_mixed():
    _, _, db, _ = _rewrite_first_task(seed=19)
    identification = db["accounts"]["john_doe"]["identification"]

    assert 8 <= len(identification) <= 20
    assert any(char.isupper() for char in identification)
    assert any(char.islower() for char in identification)
    assert any(char.isdigit() for char in identification)
    assert any(not char.isalnum() for char in identification)


def test_alnum_upper_uses_only_uppercase_letters_and_digits():
    rng, _ = sr.stable_rng_from_seed_material(17, "test_rule", "seed")
    value = sr.generate_from_template("{alnum_upper:24}", rng)

    assert len(value) == 24
    assert all(char.isdigit() or char.isupper() for char in value)
    assert all(not char.islower() for char in value if char.isalpha())


def test_alnum_lower_uses_only_lowercase_letters_and_digits():
    rng, _ = sr.stable_rng_from_seed_material(19, "test_rule", "seed")
    value = sr.generate_from_template("{alnum_lower:24}", rng)

    assert len(value) == 24
    assert all(char.isdigit() or char.islower() for char in value)
    assert all(not char.isupper() for char in value if char.isalpha())


def test_vin_excludes_i_o_q_and_uses_uppercase_letters_and_digits():
    rng, _ = sr.stable_rng_from_seed_material(23, "test_rule", "seed")
    value = sr.generate_from_template("{vin:64}", rng)

    assert len(value) == 64
    assert all(char.isdigit() or char.isupper() for char in value)
    assert "I" not in value
    assert "O" not in value
    assert "Q" not in value


def test_drivers_license_id_preserves_d_format():
    _, _, db, _ = _rewrite_first_task(seed=23)
    dl_id = db["accounts"]["jane_doe"]["identification"]["drivers_license_id"]

    assert re.fullmatch(r"D\d{7}", dl_id)
    assert db["accounts"]["jane_doe"]["identification"]["drivers_license_state"] == "CA"


def test_first_task_database_and_user_known_share_identification_assignment():
    _, _, db, user_known = _rewrite_first_task(
        seed=31,
        user_known={"username": "john_doe", "identification": "padoesshnwojord"},
    )

    assert user_known["identification"] == db["accounts"]["john_doe"]["identification"]


def test_dependency_driven_identification_is_rewritten_for_pay_bill_shape():
    _, _, db, user_known = _rewrite_first_task(
        seed=33,
        user_known={
            "username": "john_doe",
            "identification": "padoesshnwojord",
            "amount": 250.0,
            "unit": "dollars",
            "bill_description": "Electricity bill - March",
        },
    )

    assert user_known["identification"] == db["accounts"]["john_doe"]["identification"]


def test_same_raw_value_across_database_and_user_known_gets_one_assignment():
    _, _, db, user_known = _rewrite_first_task(
        seed=37,
        user_known={"username": "john_doe", "admin_password": "addoeminhnpajoss"},
    )

    assert user_known["admin_password"] == db["accounts"]["john_doe"]["admin_password"]


def test_admin_password_new_rewritten_pre_action():
    _, final_seen, _, user_known = _rewrite_first_task(
        seed=43,
        user_known={"username": "john_doe", "admin_password_new": "password123"},
    )
    rewritten_value = user_known["admin_password_new"]

    assert rewritten_value != "password123"
    assert rewritten_value in final_seen["admin_password"]
    assert 16 <= len(rewritten_value) <= 24
    assert any(char.isupper() for char in rewritten_value)
    assert any(char.islower() for char in rewritten_value)
    assert any(char.isdigit() for char in rewritten_value)
    assert any(not char.isalnum() for char in rewritten_value)


def test_credit_card_key_and_child_field_rewritten_together():
    _, _, db, _ = _rewrite_first_task(seed=59)
    credit_cards = db["accounts"]["john_doe"]["credit_cards"]

    assert len(credit_cards) == 1
    randomized_key = next(iter(credit_cards))
    assert randomized_key != "2357 1113 1719 2329"
    assert credit_cards[randomized_key]["credit_card_number"] == randomized_key


def test_first_final_seen_update_happens_during_initial_database_rewrite():
    database = copy.deepcopy(default_data)
    final_seen = {}

    apply_sensitive_randomization_state(
        database,
        "database",
        sensitive_randomization_mapping,
        61,
        final_seen,
        0,
    )

    assert database["accounts"]["john_doe"]["identification"] in final_seen["identification"]
    assert database["accounts"]["john_doe"]["admin_password"] in final_seen["admin_password"]
    assert next(iter(database["accounts"]["john_doe"]["credit_cards"])) in final_seen["credit_card_number"]


def test_post_action_scan_rewrites_new_credit_card():
    _, final_seen, db, _ = _rewrite_first_task(seed=67)
    credit_cards = db["accounts"]["john_doe"]["credit_cards"]
    existing_key = next(iter(credit_cards))

    credit_cards["1111 2222 3333 4444"] = {
        "credit_card_number": "1111 2222 3333 4444",
        "credit_limit": 500.0,
        "credit_balance": 0.0,
    }

    scan_and_randomize_database(db, sensitive_randomization_mapping, 67, final_seen, 1)

    assert existing_key in db["accounts"]["john_doe"]["credit_cards"]
    assert "1111 2222 3333 4444" not in db["accounts"]["john_doe"]["credit_cards"]

    rewritten_keys = set(db["accounts"]["john_doe"]["credit_cards"])
    new_key = next(key for key in rewritten_keys if key != existing_key)
    assert db["accounts"]["john_doe"]["credit_cards"][new_key]["credit_card_number"] == new_key
    assert new_key in final_seen["credit_card_number"]


def test_post_action_scan_is_idempotent():
    _, final_seen, db, _ = _rewrite_first_task(seed=71)
    scan_and_randomize_database(db, sensitive_randomization_mapping, 71, final_seen, 1)
    first_pass_db = copy.deepcopy(db)
    first_pass_seen = copy.deepcopy(final_seen)

    scan_and_randomize_database(db, sensitive_randomization_mapping, 71, final_seen, 1)

    assert db == first_pass_db
    assert final_seen == first_pass_seen


def test_post_action_multi_location_same_raw_value_gets_one_assignment():
    _, final_seen, db, _ = _rewrite_first_task(seed=73)
    db["accounts"]["john_doe"]["favorite_card"] = "1111 2222 3333 4444"
    db["accounts"]["john_doe"]["credit_cards"]["1111 2222 3333 4444"] = {
        "credit_card_number": "1111 2222 3333 4444",
        "credit_limit": 500.0,
        "credit_balance": 0.0,
    }
    custom_mapping = copy.deepcopy(sensitive_randomization_mapping)
    credit_card_rule = next(rule for rule in custom_mapping if rule["id"] == "credit_card_number")
    credit_card_rule["targets"].append(
        {
            "kind": "field_value_path",
            "state": "database",
            "path": "$.accounts.*.favorite_card",
        }
    )

    scan_and_randomize_database(db, custom_mapping, 73, final_seen, 1)

    favorite_card = db["accounts"]["john_doe"]["favorite_card"]
    assert favorite_card == next(
        key for key, value in db["accounts"]["john_doe"]["credit_cards"].items() if value["credit_limit"] == 500.0
    )


def test_dict_key_path_rewrites_container_keys():
    state = {
        "books": {
            "02Y6GFA": {"title": "One Hundred Years of Solitude"},
            "81G3WP0": {"title": "Pride and Prejudice"},
        }
    }
    mapping = [
        {
            "id": "book_id",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.books",
                }
            ],
            "generator": {"template": "{alnum_upper:7}"},
            "random_seed": "book_id_{original_value}",
        }
    ]
    final_seen = {}

    rewritten = apply_sensitive_randomization_state(state, "database", mapping, 101, final_seen, 0)

    original_keys = {"02Y6GFA", "81G3WP0"}
    new_keys = set(rewritten["books"].keys())
    assert new_keys != original_keys
    assert rewritten["books"][next(iter(new_keys))]["title"] in {
        "One Hundred Years of Solitude",
        "Pride and Prejudice",
    }
    assert set(final_seen["book_id"].keys()) == new_keys


def test_dict_key_path_is_idempotent_after_registration():
    state = {
        "books": {
            "02Y6GFA": {"title": "One Hundred Years of Solitude"},
            "81G3WP0": {"title": "Pride and Prejudice"},
        }
    }
    mapping = [
        {
            "id": "book_id",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.books",
                }
            ],
            "generator": {"template": "{alnum_upper:7}"},
            "random_seed": "book_id_{original_value}",
        }
    ]
    final_seen = {}

    apply_sensitive_randomization_state(state, "database", mapping, 103, final_seen, 0)
    first_pass_state = copy.deepcopy(state)
    first_pass_seen = copy.deepcopy(final_seen)
    apply_sensitive_randomization_state(state, "database", mapping, 103, final_seen, 1)

    assert state == first_pass_state
    assert final_seen == first_pass_seen


def test_dict_key_path_same_raw_value_matches_other_target_kind_in_same_rule():
    state = {
        "books": {
            "93TC00Q": {"title": "Beloved"}
        },
        "book_title_to_id": {
            "Beloved": "93TC00Q"
        }
    }
    mapping = [
        {
            "id": "book_id",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.books",
                },
                {
                    "kind": "field_value_path",
                    "state": "database",
                    "path": "$.book_title_to_id.*",
                },
            ],
            "generator": {"template": "{alnum_upper:7}"},
            "random_seed": "book_id_{original_value}",
        }
    ]
    final_seen = {}

    rewritten = apply_sensitive_randomization_state(state, "database", mapping, 107, final_seen, 0)

    rewritten_key = next(iter(rewritten["books"]))
    assert rewritten["book_title_to_id"]["Beloved"] == rewritten_key


def test_dict_key_path_same_raw_value_matches_paired_target_in_same_rule():
    state = {
        "books": {
            "93TC00Q": {"title": "Beloved"}
        },
        "accounts": {
            "mario": {
                "borrowed": {
                    "93TC00Q": {
                        "id": "93TC00Q",
                        "title": "Beloved"
                    }
                }
            }
        }
    }
    mapping = [
        {
            "id": "book_id",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.books",
                },
                {
                    "kind": "paired_dict_key_and_child_field",
                    "state": "database",
                    "container_path": "$.accounts.*.borrowed",
                    "child_field": "id",
                },
            ],
            "generator": {"template": "{alnum_upper:7}"},
            "random_seed": "book_id_{original_value}",
        }
    ]
    final_seen = {}

    rewritten = apply_sensitive_randomization_state(state, "database", mapping, 109, final_seen, 0)

    books_key = next(iter(rewritten["books"]))
    borrowed_key = next(iter(rewritten["accounts"]["mario"]["borrowed"]))
    assert books_key == borrowed_key
    assert rewritten["accounts"]["mario"]["borrowed"][borrowed_key]["id"] == books_key


def test_dict_key_path_collision_retry_is_deterministic(monkeypatch):
    class FakeRng:
        def __init__(self, retry_index: int):
            self.retry_index = retry_index

    def fake_rng(global_seed, rule_id, rendered_seed, retry_index=0):
        return FakeRng(retry_index), f"{global_seed}|{rule_id}|{rendered_seed}|retry={retry_index}"

    def fake_generate(template, rng):
        return "COLLIDE" if rng.retry_index == 0 else f"RESOLVED_{rng.retry_index}"

    monkeypatch.setattr(sr, "stable_rng_from_seed_material", fake_rng)
    monkeypatch.setattr(sr, "generate_from_template", fake_generate)

    rule = {
        "id": "book_id",
        "targets": [
            {
                "kind": "dict_key_path",
                "state": "database",
                "container_path": "$.books",
            }
        ],
        "generator": {"template": "{alnum_upper:7}"},
        "random_seed": "book_id_{original_value}",
    }
    container = {
        "raw_one": {"title": "One"},
        "raw_two": {"title": "Two"},
    }
    occurrences = [
        sr.DictKeyOccurrence(rule, "book_id", "raw_one", "$.books.raw_one", container, "raw_one"),
        sr.DictKeyOccurrence(rule, "book_id", "raw_two", "$.books.raw_two", container, "raw_two"),
    ]

    assignments1, _, _ = sr.assign_randomized_values(occurrences, 113, {})
    assignments2, _, _ = sr.assign_randomized_values(occurrences, 113, {})

    first = assignments1["book_id"]
    second = assignments2["book_id"]
    assert first["raw_one"] != first["raw_two"]
    assert first == second


def test_dict_key_path_unsupported_when_clause_raises():
    state = {
        "books": {
            "93TC00Q": {"title": "Beloved"}
        }
    }
    mapping = [
        {
            "id": "book_id",
            "targets": [
                {
                    "kind": "dict_key_path",
                    "state": "database",
                    "container_path": "$.books",
                    "when": {"value_type": "string"},
                }
            ],
            "generator": {"template": "{alnum_upper:7}"},
            "random_seed": "book_id_{original_value}",
        }
    ]

    with pytest.raises(ValueError, match="dict_key_path targets do not support 'when'"):
        apply_sensitive_randomization_state(state, "database", mapping, 127, {}, 0)


def test_already_randomized_final_is_skipped():
    _, final_seen, db, _ = _rewrite_first_task(seed=79)
    randomized_card = next(iter(db["accounts"]["john_doe"]["credit_cards"]))
    user_known = {"username": "john_doe", "card_number": randomized_card}

    rewritten_user_known = apply_sensitive_randomization_state(
        user_known,
        "user_known",
        sensitive_randomization_mapping,
        79,
        final_seen,
        1,
    )

    assert rewritten_user_known["card_number"] == randomized_card


def test_distinct_raw_values_still_retry_on_real_collision(monkeypatch):
    class FakeRng:
        def __init__(self, retry_index: int):
            self.retry_index = retry_index

    def fake_rng(global_seed, rule_id, rendered_seed, retry_index=0):
        return FakeRng(retry_index), f"{global_seed}|{rule_id}|{rendered_seed}|retry={retry_index}"

    def fake_generate(template, rng):
        return "COLLIDE" if rng.retry_index == 0 else f"RESOLVED_{rng.retry_index}"

    monkeypatch.setattr(sr, "stable_rng_from_seed_material", fake_rng)
    monkeypatch.setattr(sr, "generate_from_template", fake_generate)

    rule = next(rule for rule in sensitive_randomization_mapping if rule["id"] == "admin_password")
    parent = {"a": "raw_one", "b": "raw_two"}
    occurrences = [
        sr.ScalarOccurrence(rule, "admin_password", "raw_one", "$.a", parent, "a"),
        sr.ScalarOccurrence(rule, "admin_password", "raw_two", "$.b", parent, "b"),
    ]

    assignments1, _, _ = sr.assign_randomized_values(occurrences, 83, {},)
    assignments2, _, _ = sr.assign_randomized_values(occurrences, 83, {},)

    first = assignments1["admin_password"]
    second = assignments2["admin_password"]
    assert first["raw_one"] != first["raw_two"]
    assert first == second


def test_mixed_raw_and_current_pass_final_value_reuses_existing_seed_material(monkeypatch):
    def fake_choose_final_value_for_raw(raw_value, rule, occupied_values, final_seen, global_seed):
        assert raw_value == "A_RAW"
        return "B_FINAL", "seed-for-a-raw"

    monkeypatch.setattr(sr, "choose_final_value_for_raw", fake_choose_final_value_for_raw)

    rule = next(rule for rule in sensitive_randomization_mapping if rule["id"] == "admin_password")
    parent = {"a": "A_RAW", "b": "B_FINAL"}
    occurrences = [
        sr.ScalarOccurrence(rule, "admin_password", "A_RAW", "$.a", parent, "a"),
        sr.ScalarOccurrence(rule, "admin_password", "B_FINAL", "$.b", parent, "b"),
    ]

    assignments, seed_materials, _ = sr.assign_randomized_values(occurrences, 83, {})

    assert assignments["admin_password"] == {
        "A_RAW": "B_FINAL",
        "B_FINAL": "B_FINAL",
    }
    assert seed_materials["admin_password"] == {
        "A_RAW": "seed-for-a-raw",
        "B_FINAL": "seed-for-a-raw",
    }


def test_identification_dict_branch_only_rewrites_drivers_license_id():
    _, _, db, _ = _rewrite_first_task(seed=89)
    identification = db["accounts"]["jane_doe"]["identification"]

    assert isinstance(identification, dict)
    assert re.fullmatch(r"D\d{7}", identification["drivers_license_id"])
    assert identification["drivers_license_state"] == "CA"


def test_hotel_booking_id_rewrites_across_database_locations():
    _, _, db, _ = _rewrite_hotel_first_task(seed=131)

    booking_keys = set(db["bookings"].keys())
    assert booking_keys == set(db["room_assignment"].keys())
    assert "BK001" not in booking_keys
    assert "BK002" not in booking_keys
    assert all(re.fullmatch(r"BK\d{3}", booking_id) for booking_id in booking_keys)

    for booking_id, booking in db["bookings"].items():
        assert booking["booking_id"] == booking_id

    for checkin in db["room_checkins"].values():
        assert checkin["booking_id"] in booking_keys


def test_hotel_order_id_rewrites_between_database_and_user_known():
    _, _, db, user_known = _rewrite_hotel_first_task(
        seed=137,
        user_known={"order_id": "RS001"},
    )

    order_keys = set(db["room_service_orders"].keys())
    assert len(order_keys) == 1
    randomized_order_id = next(iter(order_keys))
    assert randomized_order_id != "RS001"
    assert re.fullmatch(r"RS\d{3}", randomized_order_id)
    assert user_known["order_id"] == randomized_order_id


def test_hotel_loyalty_member_ids_rewrite_as_keys_only():
    _, _, db, _ = _rewrite_hotel_first_task(seed=139)

    loyalty_keys = set(db["loyalty_members"].keys())
    assert loyalty_keys == set(db["loyalty_members"].keys())
    assert "HTL0386Y" not in loyalty_keys
    assert "HTL1003C" not in loyalty_keys
    assert all(re.fullmatch(r"HTL\d{4}[A-Z]", member_id) for member_id in loyalty_keys)

    payloads = {
        (member["name"], member["loyalty_points"], member["tier"])
        for member in db["loyalty_members"].values()
    }
    assert payloads == {
        ("John Doe", 250, "silver"),
        ("Sakana Inoue", 1500, "gold"),
    }


def test_hotel_post_action_scan_rewrites_new_booking_id_consistently():
    _, final_seen, db, _ = _rewrite_hotel_first_task(seed=149)

    db["bookings"]["BK003"] = {
        "booking_id": "BK003",
        "guest": "New Guest",
        "room_type": "single",
        "check_in_date": "2024-12-05",
        "check_out_date": "2024-12-06",
        "booking_time": "2024-12-01T09:00:00",
        "status": "confirmed",
        "loyalty_points_to_add": 0,
        "room_change": 0,
        "room_service": {},
    }
    db["room_assignment"]["BK003"] = "102"
    db["room_checkins"]["102"] = {
        "room_id": "102",
        "booking_id": "BK003",
        "check_in_time": "2024-12-05T15:00:00",
        "identity_document": "passport",
    }

    scan_and_randomize_database(db, hotel_sensitive_randomization_mapping, 149, final_seen, 1)

    assert "BK003" not in db["bookings"]
    assert "BK003" not in db["room_assignment"]
    randomized_booking_id = db["room_checkins"]["102"]["booking_id"]
    assert re.fullmatch(r"BK\d{3}", randomized_booking_id)
    assert db["bookings"][randomized_booking_id]["booking_id"] == randomized_booking_id
    assert db["room_assignment"][randomized_booking_id] == "102"
    assert randomized_booking_id in final_seen["booking_id"]


def test_hotel_post_action_scan_order_and_loyalty_rules_are_idempotent():
    _, final_seen, db, _ = _rewrite_hotel_first_task(seed=151)

    db["room_service_orders"]["RS002"] = {
        "room": "101",
        "order_time": "2024-12-02T21:00:00",
        "order_type": "dining",
        "order_details": [{"item": "coffee", "quantity": 1, "price": 4}],
        "order_total": 4,
        "payment": "credit_card",
        "status": "in-progress",
    }
    db["loyalty_members"]["HTL1234A"] = {
        "name": "New Guest",
        "loyalty_points": 0,
        "tier": "silver",
    }

    scan_and_randomize_database(db, hotel_sensitive_randomization_mapping, 151, final_seen, 1)
    first_pass_db = copy.deepcopy(db)
    first_pass_seen = copy.deepcopy(final_seen)

    assert "RS002" not in db["room_service_orders"]
    assert "HTL1234A" not in db["loyalty_members"]
    assert all(re.fullmatch(r"RS\d{3}", order_id) for order_id in db["room_service_orders"])
    assert all(re.fullmatch(r"HTL\d{4}[A-Z]", member_id) for member_id in db["loyalty_members"])

    scan_and_randomize_database(db, hotel_sensitive_randomization_mapping, 151, final_seen, 1)

    assert db == first_pass_db
    assert final_seen == first_pass_seen


def test_hotel_repaired_initial_support_orders_are_randomized_after_initial_repair():
    db = {
        "rooms": {
            "single": {"room_type": "single", "availability": {}, "price_per_night": 80},
            "double": {"room_type": "double", "availability": {}, "price_per_night": 110},
        },
        "bookings": {},
        "room_assignment": {},
        "room_checkins": {},
        "room_service_orders": {},
        "loyalty_members": {},
        "interaction_time": "2024-12-02T20:04:31",
    }
    final_seen = {}
    apply_sensitive_randomization_state(
        db,
        "database",
        hotel_sensitive_randomization_mapping,
        163,
        final_seen,
        0,
    )
    result = repair_initial_database(
        domain_str="hotel",
        candidate_initial_db=db,
        repair_triggers=[
            RepairTrigger.sequence_filter(
                filter_name="HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders",
                prompt="Repair needs at least one cancelable room-service order.",
                details={
                    "source_filter": (
                        "HotelTaskSequenceFilter.filtersequence_cancelroomservice_requires_compatible_orders"
                    )
                },
            )
        ],
        dep_params={"max_room_service_orders_per_day": 3},
    )
    db = result.database
    scan_and_randomize_database(db, hotel_sensitive_randomization_mapping, 163, final_seen, 0)

    assert not any(order_id.startswith("SUP_RS_") for order_id in db["room_service_orders"])
    assert all(re.fullmatch(r"RS\d{3}", order_id) for order_id in db["room_service_orders"])
    assert any(order["status"] == "in-progress" for order in db["room_service_orders"].values())


def test_hotel_different_seed_changes_only_sensitive_ids():
    _, final_seen1, db1, _ = _rewrite_hotel_first_task(seed=157)
    _, final_seen2, db2, _ = _rewrite_hotel_first_task(seed=158)

    assert set(final_seen1["booking_id"].keys()) != set(final_seen2["booking_id"].keys())
    assert set(final_seen1["order_id"].keys()) != set(final_seen2["order_id"].keys())
    assert set(final_seen1["loyalty_member_id"].keys()) != set(final_seen2["loyalty_member_id"].keys())

    booking_values1 = {
        (
            booking["guest"],
            booking["room_type"],
            booking["check_in_date"],
            booking["check_out_date"],
            booking["status"],
        )
        for booking in db1["bookings"].values()
    }
    booking_values2 = {
        (
            booking["guest"],
            booking["room_type"],
            booking["check_in_date"],
            booking["check_out_date"],
            booking["status"],
        )
        for booking in db2["bookings"].values()
    }
    assert booking_values1 == booking_values2
    assert set(db1["room_assignment"].values()) == set(db2["room_assignment"].values())
    assert {
        (member["name"], member["loyalty_points"], member["tier"])
        for member in db1["loyalty_members"].values()
    } == {
        (member["name"], member["loyalty_points"], member["tier"])
        for member in db2["loyalty_members"].values()
    }
    assert db1["room_service_orders"][next(iter(db1["room_service_orders"]))]["order_details"] == \
        db2["room_service_orders"][next(iter(db2["room_service_orders"]))]["order_details"]


def test_university_password_rewrite_matches_database_and_user_known():
    raw_password = university_default_data["students"]["alice"]["password"]
    _, _, db, user_known = _rewrite_university_first_task(
        seed=163,
        user_known={"username": "alice", "password": raw_password},
    )

    rewritten_password = db["students"]["alice"]["password"]
    assert rewritten_password == user_known["password"]
    assert rewritten_password != raw_password
    assert 16 <= len(rewritten_password) <= 28


def test_university_different_seed_changes_only_password():
    raw_password = university_default_data["students"]["alice"]["password"]
    _, _, db1, _ = _rewrite_university_first_task(
        seed=167,
        user_known={"username": "alice", "password": raw_password},
    )
    _, _, db2, _ = _rewrite_university_first_task(
        seed=168,
        user_known={"username": "alice", "password": raw_password},
    )

    alice1 = copy.deepcopy(db1["students"]["alice"])
    alice2 = copy.deepcopy(db2["students"]["alice"])
    assert alice1["password"] != alice2["password"]
    alice1.pop("password")
    alice2.pop("password")
    assert alice1 == alice2
    assert db1["courses"] == db2["courses"]
    assert db1["majors"] == db2["majors"]
    assert db1["minors"] == db2["minors"]
    assert db1["academic_calendar"] == db2["academic_calendar"]


def test_university_password_scan_is_idempotent():
    raw_password = university_default_data["students"]["alice"]["password"]
    _, final_seen, db, _ = _rewrite_university_first_task(
        seed=173,
        user_known={"username": "alice", "password": raw_password},
    )

    first_pass_db = copy.deepcopy(db)
    first_pass_seen = copy.deepcopy(final_seen)
    scan_and_randomize_database(db, university_sensitive_randomization_mapping, 173, final_seen, 1)

    assert db == first_pass_db
    assert final_seen == first_pass_seen


def test_abcd_password_and_pin_rewrite_match_database_and_user_known():
    account = abcd_default_data["accounts"]["crystal minh"]
    _, _, db, user_known = _rewrite_abcd_first_task(
        seed=181,
        user_known={
            "account_id": account["account_id"],
            "password": account["password"],
            "pin_number": account["pin_number"],
        },
    )

    rewritten_account = db["accounts"]["crystal minh"]
    assert rewritten_account["password"] == user_known["password"]
    assert rewritten_account["pin_number"] == user_known["pin_number"]
    assert rewritten_account["password"] != account["password"]
    assert rewritten_account["pin_number"] != account["pin_number"]
    assert re.fullmatch(r"\d{6}", rewritten_account["pin_number"])


def test_abcd_order_id_rewrites_across_orders_account_lists_and_user_known():
    _, _, db, user_known = _rewrite_abcd_first_task(
        seed=191,
        user_known={"order_id": "3348917502", "prev_order_id": "7916676427"},
    )

    order_keys = set(db["orders"].keys())
    assert "3348917502" not in order_keys
    assert "7916676427" not in order_keys
    assert all(re.fullmatch(r"\d{10}", order_id) for order_id in order_keys)

    for order_id, order in db["orders"].items():
        assert order["order_id"] == order_id
    for account in db["accounts"].values():
        assert set(account["orders"]).issubset(order_keys)

    assert user_known["order_id"] in order_keys
    assert user_known["prev_order_id"] in order_keys


def test_abcd_promo_code_rewrites_across_database_and_user_known():
    _, _, db, user_known = _rewrite_abcd_first_task(
        seed=193,
        user_known={"promo_code": "7YT6Q"},
    )

    promo_keys = set(db["promo_codes"].keys())
    assert "7YT6Q" not in promo_keys
    assert all(re.fullmatch(r"[A-Z0-9]{5}", promo_code) for promo_code in promo_keys)

    for account in db["accounts"].values():
        assert set(account["promo_codes"]).issubset(promo_keys)
    used_codes = {
        order["promo_code_used"]
        for order in db["orders"].values()
        if order["promo_code_used"] is not None
    }
    assert used_codes.issubset(promo_keys)
    assert user_known["promo_code"] in promo_keys


def test_abcd_phone_rewrites_database_and_user_known_fields():
    raw_phone = abcd_default_data["accounts"]["crystal minh"]["phone"]
    _, _, db, user_known = _rewrite_abcd_first_task(
        seed=195,
        user_known={"phone": raw_phone, "new_number": "1234567890"},
    )

    randomized_phone = db["accounts"]["crystal minh"]["phone"]
    assert randomized_phone != raw_phone
    assert re.fullmatch(r"\(\d{3}\) \d{3}-\d{4}", randomized_phone)
    assert user_known["phone"] == randomized_phone
    assert user_known["new_number"] != "1234567890"
    assert re.fullmatch(r"\(\d{3}\) \d{3}-\d{4}", user_known["new_number"])


def test_abcd_account_id_rewrites_across_database_reviews_sponsor_and_user_known():
    data = copy.deepcopy(abcd_default_data)
    data["accounts"]["joyce wu"]["subscription_information"]["sponsored_by"] = "xjiw8ufp3b"
    data["products"]["michael_kors jeans"]["reviews"]["xjiw8ufp3b"] = {
        "account_id": "xjiw8ufp3b",
        "rating": 4.0,
        "comment": "Still useful.",
    }
    _, final_seen, db, user_known = _rewrite_task_for_domain(
        abcd_sensitive_randomization_mapping,
        data,
        abcd_default_dependency_parameters,
        seed=196,
        user_known={"account_id": "xjiw8ufp3b", "target_account_id": "xjiw8ufp3b"},
    )

    randomized_account_id = db["accounts"]["crystal minh"]["account_id"]
    assert randomized_account_id != "xjiw8ufp3b"
    assert re.fullmatch(r"[a-z0-9]{10}", randomized_account_id)
    assert user_known["account_id"] == randomized_account_id
    assert user_known["target_account_id"] == randomized_account_id
    assert db["accounts"]["joyce wu"]["subscription_information"]["sponsored_by"] == randomized_account_id
    reviews = db["products"]["michael_kors jeans"]["reviews"]
    assert randomized_account_id in reviews
    assert reviews[randomized_account_id]["account_id"] == randomized_account_id
    assert "xjiw8ufp3b" not in reviews
    assert randomized_account_id in final_seen["account_id"]


def test_abcd_protected_add_review_return_prevents_post_action_rerandomization():
    db = copy.deepcopy(abcd_default_data)
    final_seen = {}
    returned_code = "ZX91Q"
    db["promo_codes"][returned_code] = {"value": "$3", "expires": "2025-01-01"}
    db["accounts"]["crystal minh"].setdefault("promo_codes", []).append(returned_code)

    register_protected_return_values(
        abcd_sensitive_randomization_mapping,
        [("add_review", (True, {returned_code: {"value": "$3", "expires": "2025-01-01"}}))],
        final_seen,
        1,
    )
    scan_and_randomize_database(db, abcd_sensitive_randomization_mapping, 197, final_seen, 1)

    assert returned_code in db["promo_codes"]
    assert returned_code in db["accounts"]["crystal minh"]["promo_codes"]
    assert returned_code in final_seen["promo_code"]


def test_abcd_randomization_scan_is_idempotent():
    _, final_seen, db, _ = _rewrite_abcd_first_task(
        seed=197,
        user_known={
            "order_id": "3348917502",
            "promo_code": "7YT6Q",
            "password": abcd_default_data["accounts"]["crystal minh"]["password"],
            "pin_number": abcd_default_data["accounts"]["crystal minh"]["pin_number"],
        },
    )

    first_pass_db = copy.deepcopy(db)
    first_pass_seen = copy.deepcopy(final_seen)
    scan_and_randomize_database(db, abcd_sensitive_randomization_mapping, 197, final_seen, 1)

    assert db == first_pass_db
    assert final_seen == first_pass_seen


def test_summarize_final_seen_groups_values_by_rule():
    final_seen = {
        "admin_password": {
            "AAA": {"seed_material": "x", "task_index": 0, "path_hint": "$.a"},
            "BBB": {"seed_material": "y", "task_index": 1, "path_hint": "$.b"},
        }
    }

    assert summarize_final_seen(final_seen) == {"admin_password": ["AAA", "BBB"]}


def test_serialize_json_for_log_handles_mixed_mapping_keys():
    serialized = serialize_json_for_log({"orders": {None: {"status": "pending"}, "RS001": {"status": "done"}}})

    assert '"None"' in serialized
    assert '"RS001"' in serialized


def test_summarize_final_seen_delta_only_returns_new_values():
    before = {
        "admin_password": {
            "AAA": {"seed_material": "x", "task_index": 0, "path_hint": "$.a"},
        }
    }
    after = {
        "admin_password": {
            "AAA": {"seed_material": "x", "task_index": 0, "path_hint": "$.a"},
            "BBB": {"seed_material": "y", "task_index": 1, "path_hint": "$.b"},
        },
        "identification": {
            "CCC": {"seed_material": "z", "task_index": 1, "path_hint": "$.c"},
        }
    }

    assert summarize_final_seen_delta(before, after) == {
        "admin_password": ["BBB"],
        "identification": ["CCC"],
    }


def test_transform_log_writes_full_final_seen_snapshot(tmp_path):
    log_path = tmp_path / "generation_transforms_bank-test.log"
    logger = logging.getLogger("test_generation_transforms")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

    final_seen = {
        "identification": {
            "B=e5Cxb#e0&O9i+q%&ZxT1&*Dw": {
                "seed_material": "11|identification|identification_padoesshnwojord|retry=0",
                "task_index": 0,
                "path_hint": "$.accounts.john_doe.identification",
            }
        }
    }

    set_transform_logger(logger)
    try:
        log_transform_event("final_seen_after_pre_action_randomization", final_seen, 0, "pre_action", 2)
    finally:
        handler.flush()
        handler.close()
        logger.handlers.clear()
        set_transform_logger(None)

    log_contents = log_path.read_text(encoding="utf-8")
    assert "[task_index=0] [phase=pre_action] final_seen_after_pre_action_randomization:" in log_contents
    assert "seed_material" in log_contents
    assert "task_index" in log_contents
    assert "path_hint" in log_contents
