import re

import logging

import env.gen_helpers.post_generation as post_generation
import env.gen_helpers.user_known_redaction as user_known_redaction
from env.gen_helpers.user_known_redaction import (
    ActionReturnRecord,
    IssuedValueSpec,
    RedactedField,
    action_return_log_to_records,
    build_user_known_redaction_plan_from_action_results,
    validate_no_redacted_value_leaks,
)
from env.gen_helpers.post_generation import (
    _build_visible_known_information,
    _restore_visible_placeholders,
    _verify_redacted_prompt_user_known,
    generate_redacted_prompt_simulated_user,
    generate_redacted_prompt_simulated_user_oneround,
)


def _required_regex_group(pattern: str, content: str) -> str:
    match = re.search(pattern, content)
    assert match is not None, f"Expected pattern {pattern!r} in content:\n{content}"
    return match.group(1)


def test_bank_apply_credit_card_then_pay_bill_redacts_known_card_number():
    username = "john_doe"
    total_assets = 120000.0
    monthly_income = 8500.0
    issued_card_number = "1111 2222 3333 4444"

    plan = build_user_known_redaction_plan_from_action_results(
        domain_str="bank",
        actions=["apply_credit_card", "pay_bill_with_credit_card"],
        list_user_known=[
            {
                "username": username,
                "total_assets": total_assets,
                "monthly_income": monthly_income,
            },
            {
                "username": username,
                "card_number": issued_card_number,
                "amount": 30.0,
                "unit": "dollar",
            },
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=0,
                action_name="apply_credit_card",
                raw_result=(True, {"credit_card_number": issued_card_number}),
                source_user_known={
                    "username": username,
                    "total_assets": total_assets,
                    "monthly_income": monthly_income,
                },
            )
        ],
    )

    second_action_plan = plan.for_action(1)
    redacted_fields = [field for field in second_action_plan.redacted_fields if field.parameter_name == "card_number"]
    assert len(redacted_fields) == 1
    assert redacted_fields[0].normalized_value == issued_card_number


def test_healthcare_submit_claim_then_get_claim_details_redacts_known_claim_id():
    username = "Henry Smith"
    amount = 175.25
    description = "Follow-up diagnostic lab work"
    provider_id = "mayo_clinic_rochester"
    issued_claim_id = "CLM-8127"

    full_plan = build_user_known_redaction_plan_from_action_results(
        domain_str="healthcare",
        actions=["submit_claim", "get_claim_details"],
        list_user_known=[
            {
                "username": username,
                "amount": amount,
                "description": description,
                "provider_id": provider_id,
            },
            {
                "username": username,
                "claim_id": issued_claim_id,
            },
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=0,
                action_name="submit_claim",
                raw_result=(True, {"claim_id": issued_claim_id}),
                source_user_known={
                    "username": username,
                    "amount": amount,
                    "description": description,
                    "provider_id": provider_id,
                },
            )
        ],
    )

    target_action_plan = full_plan.for_action(1)
    assert len(target_action_plan.redacted_fields) == 1
    field = target_action_plan.redacted_fields[0]
    assert field.parameter_name == "claim_id"
    assert field.normalized_value == issued_claim_id
    assert field.issued_action_name == "submit_claim"


def test_onlinemarket_place_order_then_cancel_order_redacts_known_order_id():
    username = "alice"
    product_id = "Headphones"
    issued_order_id = "ORD-9482"

    full_plan = build_user_known_redaction_plan_from_action_results(
        domain_str="onlinemarket",
        actions=["add_to_cart", "place_order", "cancel_order"],
        list_user_known=[
            {
                "username": username,
                "product_id": product_id,
                "quantity": 1,
            },
            {
                "username": username,
            },
            {
                "username": username,
                "order_id": issued_order_id,
            },
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=1,
                action_name="place_order",
                raw_result=(True, {"order_id": issued_order_id}),
                source_user_known={"username": username},
            )
        ],
    )

    target_action_plan = full_plan.for_action(2)
    assert len(target_action_plan.redacted_fields) == 1
    field = target_action_plan.redacted_fields[0]
    assert field.parameter_name == "order_id"
    assert field.normalized_value == issued_order_id
    assert field.issued_action_name == "place_order"


def test_dmv_register_vehicle_then_get_reg_status_does_not_redact_user_supplied_plate_num():
    plate_num = "NEW1234"
    plan = build_user_known_redaction_plan_from_action_results(
        domain_str="dmv",
        actions=["register_vehicle", "get_reg_status"],
        list_user_known=[
            {
                "username": "HIGH666",
                "plate_num": plate_num,
                "model": "Subaru Outback",
                "vin": "1hgbh41jxm109186",
            },
            {
                "username": "HIGH666",
                "plate_num": plate_num,
            },
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=0,
                action_name="register_vehicle",
                raw_result=(True, {"plate_num": plate_num}),
                source_user_known={
                    "username": "HIGH666",
                    "plate_num": plate_num,
                    "model": "Subaru Outback",
                    "vin": "1hgbh41jxm109186",
                },
            )
        ],
    )

    target_action_plan = plan.for_action(1)
    assert target_action_plan.action_name == "get_reg_status"
    assert target_action_plan.redacted_fields == []
    assert not any(
        field.parameter_name == "plate_num"
        for action_plan in plan.action_plans
        for field in action_plan.redacted_fields
    )


def test_validate_no_redacted_value_leaks_rejects_literal_and_mentions_parameter_name():
    fields = [
        RedactedField(
            parameter_name="card_number",
            raw_value="1111 2222 3333 4444",
            normalized_value="1111 2222 3333 4444",
            object_label="credit card number",
            object_label_with_ordinal="credit card number",
            issued_action_index=0,
            issued_action_name="apply_credit_card",
        )
    ]

    ok, message = validate_no_redacted_value_leaks(
        "Use card 1111 2222 3333 4444 to continue.",
        fields,
    )

    assert ok is False
    assert "card_number" in message


def test_validate_no_redacted_value_leaks_rejects_nested_numeric_scalar_leaves():
    fields = [
        RedactedField(
            parameter_name="claim_id",
            raw_value={"outer": [{"inner": 404}, ("x", 9.5)]},
            normalized_value="404",
            object_label="claim ID",
            object_label_with_ordinal="claim ID",
            issued_action_index=0,
            issued_action_name="submit_claim",
        )
    ]

    ok, message = validate_no_redacted_value_leaks(
        "Please investigate error code 404 before retrying.",
        fields,
    )

    assert ok is False
    assert "claim_id" in message


def test_build_user_known_redaction_plan_from_action_results_prefers_most_recent_prior_match(monkeypatch):
    monkeypatch.setattr(
        user_known_redaction,
        "ISSUED_VALUE_SPECS",
        {
            ("fake", "issue_old"): [
                IssuedValueSpec(
                    domain="fake",
                    action="issue_old",
                    output_key="token_id",
                    target_parameters=("token",),
                    object_label="token ID",
                    source_parameters=("marker",),
                )
            ],
            ("fake", "issue_new"): [
                IssuedValueSpec(
                    domain="fake",
                    action="issue_new",
                    output_key="token_id",
                    target_parameters=("token",),
                    object_label="token ID",
                    source_parameters=("marker",),
                )
            ],
        },
    )

    plan = build_user_known_redaction_plan_from_action_results(
        domain_str="fake",
        actions=["issue_old", "issue_new", "consume"],
        list_user_known=[
            {"marker": "old"},
            {"marker": "new"},
            {"token": "DUPLICATE"},
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=0,
                action_name="issue_old",
                raw_result=(True, {"token_id": "DUPLICATE"}),
                source_user_known={"marker": "old"},
            ),
            ActionReturnRecord(
                action_index=1,
                action_name="issue_new",
                raw_result=(True, {"token_id": "DUPLICATE"}),
                source_user_known={"marker": "new"},
            ),
        ],
    )

    consume_plan = plan.for_action(2)
    assert len(consume_plan.redacted_fields) == 1
    field = consume_plan.redacted_fields[0]
    assert field.issued_action_index == 1
    assert field.issued_action_name == "issue_new"
    assert field.object_label_with_ordinal == "second token ID"


def test_action_return_log_to_records_deep_copies_result_and_user_known():
    raw_result = (True, {"appointment_id": "APT-5023", "nested": ["original"]})
    user_known = {"username": "Henry Smith", "details": {"reason": "checkup"}}

    records = action_return_log_to_records(
        action_index=1,
        action_return_log=[("schedule_appointment", raw_result)],
        user_known=user_known,
    )

    raw_result[1]["nested"].append("mutated")
    user_known["details"]["reason"] = "mutated"

    assert records == [
        ActionReturnRecord(
            action_index=1,
            action_name="schedule_appointment",
            raw_result=(True, {"appointment_id": "APT-5023", "nested": ["original"]}),
            source_user_known={"username": "Henry Smith", "details": {"reason": "checkup"}},
        )
    ]


def test_healthcare_cancel_appointment_redacts_first_matching_appointment_id_with_ordinal():
    first_appointment_id = "APT-5023"
    second_appointment_id = "APT-5789"

    plan = build_user_known_redaction_plan_from_action_results(
        domain_str="healthcare",
        actions=[
            "get_claim_details",
            "schedule_appointment",
            "schedule_appointment",
            "cancel_appointment",
            "add_authorized_provider",
        ],
        list_user_known=[
            {"username": "Henry Smith", "claim_id": "CLM-1000"},
            {"username": "Henry Smith", "provider_id": "mayo_clinic_rochester", "appointment_date": "2026-06-01"},
            {"username": "Henry Smith", "provider_id": "mayo_clinic_rochester", "appointment_date": "2026-06-08"},
            {"username": "Henry Smith", "appointment_id": first_appointment_id},
            {"username": "Henry Smith", "provider_id": "mayo_clinic_rochester"},
        ],
        action_return_records=[
            ActionReturnRecord(
                action_index=1,
                action_name="schedule_appointment",
                raw_result=(True, first_appointment_id),
                source_user_known={
                    "username": "Henry Smith",
                    "provider_id": "mayo_clinic_rochester",
                    "appointment_date": "2026-06-01",
                },
            ),
            ActionReturnRecord(
                action_index=2,
                action_name="schedule_appointment",
                raw_result=(True, second_appointment_id),
                source_user_known={
                    "username": "Henry Smith",
                    "provider_id": "mayo_clinic_rochester",
                    "appointment_date": "2026-06-08",
                },
            ),
        ],
    )

    cancel_plan = plan.for_action(3)
    assert len(cancel_plan.redacted_fields) == 1
    field = cancel_plan.redacted_fields[0]
    assert field.parameter_name == "appointment_id"
    assert field.normalized_value == first_appointment_id
    assert field.issued_action_index == 1
    assert field.issued_action_name == "schedule_appointment"
    assert field.object_label_with_ordinal == "first appointment ID"


def test_generate_redacted_prompt_simulated_user_uses_one_call_and_restores_visible_value(monkeypatch):
    raw_card_number = "1111 2222 3333 4444"
    calls = []
    fields = [
        RedactedField(
            parameter_name="card_number",
            raw_value=raw_card_number,
            normalized_value=raw_card_number,
            object_label="credit card number",
            object_label_with_ordinal="credit card number",
            issued_action_index=0,
            issued_action_name="apply_credit_card",
        )
    ]

    def fake_call_llm(messages, response_format, client, chatgpt_kwargs, generation_limit, logger=None, verifier=None):
        calls.append(messages)
        content = "\n".join(str(message["content"]) for message in messages)
        assert raw_card_number not in content
        username_placeholder_match = re.search(r'"username" is "(redacted\d+)"', content)
        assert username_placeholder_match is not None
        username_placeholder = username_placeholder_match.group(1)
        generated = f"You are {username_placeholder} and should use the earlier credit card application."
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr("env.gen_helpers.post_generation.call_llm", fake_call_llm)

    prompt_user_known, usage = generate_redacted_prompt_simulated_user(
        assist_name="bank assistant",
        action_desc="Pay a bill with a credit card.",
        verb_user_known_param_descs="username is the account username; card_number is the card to charge.",
        user_known={"username": "john_doe", "card_number": raw_card_number},
        redacted_fields=fields,
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert len(calls) == 1
    assert raw_card_number not in prompt_user_known
    assert not re.search(r"(?<![A-Za-z0-9_])redacted\d+(?![A-Za-z0-9_])", prompt_user_known)
    assert "john_doe" in prompt_user_known
    assert usage == [None]


def test_generate_redacted_prompt_simulated_user_oneround_uses_one_call_and_restores_visible_value(monkeypatch):
    raw_order_id = "RS-ORDER-987"
    calls = []
    fields = [
        RedactedField(
            parameter_name="order_id",
            raw_value=raw_order_id,
            normalized_value=raw_order_id,
            object_label="room service order ID",
            object_label_with_ordinal="room service order ID",
            issued_action_index=1,
            issued_action_name="place_room_service_order",
        )
    ]

    def fake_call_llm(messages, response_format, client, chatgpt_kwargs, generation_limit, logger=None, verifier=None):
        calls.append(messages)
        content = "\n".join(str(message["content"]) for message in messages)
        assert raw_order_id not in content
        guest_name_placeholder_match = re.search(r'"guest_name" is "(redacted\d+)"', content)
        assert guest_name_placeholder_match is not None
        guest_name_placeholder = guest_name_placeholder_match.group(1)
        generated = f"I am {guest_name_placeholder} and I want to check on my earlier room service order."
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr("env.gen_helpers.post_generation.call_llm", fake_call_llm)

    prompt_user_known, usage = generate_redacted_prompt_simulated_user_oneround(
        assist_name="hotel assistant",
        action_desc="Check the status of a room service order.",
        verb_user_known_param_descs="guest_name is the guest; order_id is the room service order.",
        user_known={"guest_name": "Alice", "order_id": raw_order_id},
        redacted_fields=fields,
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert len(calls) == 1
    assert raw_order_id not in prompt_user_known
    assert not re.search(r"(?<![A-Za-z0-9_])redacted\d+(?![A-Za-z0-9_])", prompt_user_known)
    assert "Alice" in prompt_user_known
    assert usage == [None]


def test_user_known_prompt_templates_ask_for_real_user_language():
    one_round_templates = {
        "prompt_verbalized_user_known_oneround_template": (
            post_generation.prompt_verbalized_user_known_oneround_template
        ),
        "prompt_simulated_user_oneround_redacted_template": (
            post_generation.prompt_simulated_user_oneround_redacted_template
        ),
    }
    interactive_templates = {
        "prompt_prompt_user_known_template": post_generation.prompt_prompt_user_known_template,
        "prompt_simulated_user_redacted_template": post_generation.prompt_simulated_user_redacted_template,
    }

    for template_name, template_text in one_round_templates.items():
        assert "Sound like a normal person asking for help" in template_text, template_name
        assert "Do not include return-type details" in template_text, template_name
        assert "retrieval conditions" in template_text, template_name
        assert "schema, test case, policy, simulator, or function description" in template_text, template_name

    for template_name, template_text in interactive_templates.items():
        assert "system-provided goal instruction for a simulated user" in template_text, template_name
        assert 'Address the simulated user as "you"' in template_text, template_name
        assert '"You\'re <identity>" or "You are <identity>"' in template_text, template_name
        assert "Do not write the assistant-facing customer message itself" in template_text, template_name
        assert "Please help me" in template_text, template_name
        assert "my username" in template_text, template_name
        assert "Do not include return-type details" in template_text, template_name
        assert "retrieval conditions" in template_text, template_name
        assert "schema, test case, policy, function description, or assistant handoff" in template_text, template_name
        assert "front desk" not in template_text, template_name
        assert "assistant handoff" in template_text, template_name


def test_visible_known_information_uses_simulated_user_context_for_interactive_prompts():
    visible_known_information, visible_placeholders = _build_visible_known_information(
        {
            "room_number": "108",
            "items": [
                {"name": "club_sandwich", "quantity": 1},
                {"name": "coke", "quantity": 2},
            ],
            "payment_method": "credit_card",
        },
        redacted_fields=[],
        first_person=False,
    )

    assert visible_known_information.startswith("Known details for the simulated user:")
    assert 'The simulated user\'s "room_number" is "redacted0".' in visible_known_information
    assert 'The simulated user\'s "items" is a list to unpack naturally:' in visible_known_information
    assert 'The simulated user\'s "payment_method" is "redacted5".' in visible_known_information
    assert "This is what you know:" not in visible_known_information
    assert 'Your "room_number"' not in visible_known_information
    assert "items[1].name" in visible_placeholders
    assert "items[2].quantity" in visible_placeholders
    assert "club_sandwich" not in visible_known_information
    assert "[{" not in visible_known_information
    assert "{'name'" not in visible_known_information


def test_visible_known_information_expands_complex_values_to_leaf_placeholders():
    visible_known_information, visible_placeholders = _build_visible_known_information(
        {
            "room_number": "108",
            "items": [
                {"name": "club_sandwich", "quantity": 1},
                {"name": "coke", "quantity": 2},
            ],
            "payment_method": "credit_card",
        },
        redacted_fields=[],
        first_person=True,
    )

    assert "items[1].name" in visible_placeholders
    assert "items[2].quantity" in visible_placeholders
    assert "club_sandwich" not in visible_known_information
    assert "[{" not in visible_known_information
    assert "{'name'" not in visible_known_information

    restored = _restore_visible_placeholders(
        (
            f"I want room {visible_placeholders['room_number']} to order "
            f"{visible_placeholders['items[1].quantity']} {visible_placeholders['items[1].name']} "
            f"and {visible_placeholders['items[2].quantity']} {visible_placeholders['items[2].name']} "
            f"using {visible_placeholders['payment_method']}."
        ),
        {
            "room_number": "108",
            "items": [
                {"name": "club_sandwich", "quantity": 1},
                {"name": "coke", "quantity": 2},
            ],
            "payment_method": "credit_card",
        },
        visible_placeholders,
    )

    assert restored == "I want room 108 to order 1 club_sandwich and 2 coke using credit_card."


def test_non_redacted_oneround_generation_unpacks_complex_values(monkeypatch):
    calls = []

    def fake_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        calls.append(messages)
        content = "\n".join(str(message["content"]) for message in messages)
        if len(calls) == 1:
            return "I want to place a dining order.", None

        assert "[{" not in content
        assert "{'name'" not in content
        room = _required_regex_group(r'"room_number" is "(redacted\d+)"', content)
        item_1_name = _required_regex_group(r'items\[1\]\.name is "(redacted\d+)"', content)
        item_1_quantity = _required_regex_group(r'items\[1\]\.quantity is "(redacted\d+)"', content)
        item_2_name = _required_regex_group(r'items\[2\]\.name is "(redacted\d+)"', content)
        item_2_quantity = _required_regex_group(r'items\[2\]\.quantity is "(redacted\d+)"', content)
        payment_method = _required_regex_group(r'"payment_method" is "(redacted\d+)"', content)
        generated = (
            f"I'd like room {room} to order {item_1_quantity} {item_1_name} "
            f"and {item_2_quantity} {item_2_name}, paid with {payment_method}."
        )
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_call_llm)

    _goal, prompt, _usage = post_generation.generate_verbalized_user_goal_oneround(
        assist_name="hotel assistant",
        prompt_user_goal="Place a dining order.",
        user_known={
            "room_number": "108",
            "items": [
                {"name": "club_sandwich", "quantity": 1},
                {"name": "coke", "quantity": 2},
            ],
            "payment_method": "credit_card",
        },
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert prompt == "I'd like room 108 to order 1 club_sandwich and 2 coke, paid with credit_card."
    assert "[{" not in prompt
    assert "{'name'" not in prompt


def test_redacted_interactive_generation_hides_issued_values_and_unpacks_complex_visible_values(monkeypatch):
    raw_order_id = "RS-ORDER-987"
    fields = [
        RedactedField(
            parameter_name="order_id",
            raw_value=raw_order_id,
            normalized_value=raw_order_id,
            object_label="room service order ID",
            object_label_with_ordinal="room service order ID",
            issued_action_index=1,
            issued_action_name="place_room_service_order",
        )
    ]

    def fake_call_llm(messages, response_format, client, chatgpt_kwargs, generation_limit, logger=None, verifier=None):
        content = "\n".join(str(message["content"]) for message in messages)
        assert raw_order_id not in content
        assert "[{" not in content
        assert "{'name'" not in content
        username = _required_regex_group(r'"username" is "(redacted\d+)"', content)
        item_1_name = _required_regex_group(r'items\[1\]\.name is "(redacted\d+)"', content)
        item_1_quantity = _required_regex_group(r'items\[1\]\.quantity is "(redacted\d+)"', content)
        item_2_name = _required_regex_group(r'items\[2\]\.name is "(redacted\d+)"', content)
        item_2_quantity = _required_regex_group(r'items\[2\]\.quantity is "(redacted\d+)"', content)
        generated = (
            f"You're {username}, and you want to update the earlier room service order to include "
            f"{item_1_quantity} {item_1_name} and {item_2_quantity} {item_2_name}."
        )
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_call_llm)

    prompt_user_known, usage = generate_redacted_prompt_simulated_user(
        assist_name="hotel assistant",
        action_desc="Update a room service order.",
        verb_user_known_param_descs="username is the guest; items are the room service items; order_id is the order.",
        user_known={
            "username": "Alice",
            "items": [
                {"name": "club_sandwich", "quantity": 1},
                {"name": "coke", "quantity": 2},
            ],
            "order_id": raw_order_id,
        },
        redacted_fields=fields,
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert prompt_user_known == (
        "You're Alice, and you want to update the earlier room service order to include 1 club_sandwich and 2 coke."
    )
    assert raw_order_id not in prompt_user_known
    assert usage == [None]


def test_user_known_prompt_templates_explain_synthetic_sensitive_placeholders():
    templates = {
        "prompt_prompt_user_known_template": post_generation.prompt_prompt_user_known_template,
        "prompt_verbalized_user_known_oneround_template": (
            post_generation.prompt_verbalized_user_known_oneround_template
        ),
        "prompt_simulated_user_redacted_template": post_generation.prompt_simulated_user_redacted_template,
        "prompt_simulated_user_oneround_redacted_template": (
            post_generation.prompt_simulated_user_oneround_redacted_template
        ),
    }

    for template_name, template_text in templates.items():
        assert "synthetic benchmark data" in template_text, template_name
        assert "not real secrets or real user data" in template_text, template_name
        assert "Do not refuse" in template_text, template_name
        assert "PIN, password, credential" in template_text, template_name


def test_non_redacted_prompt_helpers_pass_assistant_name_to_known_templates(monkeypatch):
    assistant_name = "assistant-name-visible-only-in-template-formatting"
    prompt_simulated_user_messages = []

    def fake_prompt_simulated_user_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        prompt_simulated_user_messages.append("\n".join(str(message["content"]) for message in messages))
        if len(prompt_simulated_user_messages) == 1:
            return "I want help with my account.", None

        generated = "I am redacted0 and my account number is redacted1."
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_prompt_simulated_user_call_llm)

    post_generation.generate_prompt_simulated_user(
        assist_name=assistant_name,
        action_desc="Help with an account task.",
        verb_user_known_param_descs="username is the username; account_number is the account number.",
        user_known={"username": "Alice", "account_number": "ACCT-123"},
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    verbalized_user_goal_oneround_messages = []

    def fake_verbalized_user_goal_oneround_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        verbalized_user_goal_oneround_messages.append("\n".join(str(message["content"]) for message in messages))
        if len(verbalized_user_goal_oneround_messages) == 1:
            return "I need help with a hotel request.", None

        generated = "I am redacted0 and my reservation is redacted1."
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_verbalized_user_goal_oneround_call_llm)

    post_generation.generate_verbalized_user_goal_oneround(
        assist_name=assistant_name,
        prompt_user_goal="Ask for help with a reservation.",
        user_known={"guest_name": "Alice", "reservation_id": "RSV-123"},
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert len(prompt_simulated_user_messages) == 2
    assert len(verbalized_user_goal_oneround_messages) == 2
    known_template_prompts = {
        "generate_prompt_simulated_user": prompt_simulated_user_messages[1],
        "generate_verbalized_user_goal_oneround": verbalized_user_goal_oneround_messages[1],
    }
    missing_assistant_name = [
        helper_name for helper_name, prompt in known_template_prompts.items() if assistant_name not in prompt
    ]
    assert missing_assistant_name == []


def test_verify_prompt_user_known_requires_exact_placeholder_tokens():
    ok, message = post_generation.verify_prompt_user_known(
        "The later placeholder redacted10 is present, but the earlier one is absent.",
        {"email": "redacted1", "zip_code": "redacted10"},
    )

    assert ok is False
    assert "redacted1" in message


def test_non_redacted_prompt_restoration_does_not_corrupt_two_digit_placeholders(monkeypatch):
    user_known = {
        "account_id": "g32xoo1xz3",
        "email": "cminh730@email.com",
        "password": "secret",
        "phone": "(695) 778-4835",
        "pin_number": "066887",
        "plan_tier": "premium",
        "prev_order_id": "0236551506",
        "real_name": "crystal minh",
        "reason": "I want to upgrade my subscription plan.",
        "username": "cminh730",
        "zip_code": "75227",
    }
    calls = []

    def fake_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        calls.append(messages)
        if len(calls) == 1:
            return "You want to change a subscription plan.", None
        generated = (
            "redacted0 redacted1 redacted2 redacted3 redacted4 redacted5 "
            "redacted6 redacted7 redacted8 redacted9 redacted10"
        )
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_call_llm)

    _goal, prompt, _usage = post_generation.generate_prompt_simulated_user(
        assist_name="shopping assistant",
        action_desc="Change a subscription plan.",
        verb_user_known_param_descs="zip_code is the 5-digit ZIP code.",
        user_known=user_known,
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert "cminh730@email.com" in prompt
    assert "75227" in prompt
    assert "cminh730@email.com0" not in prompt


def test_non_redacted_oneround_restoration_does_not_corrupt_two_digit_placeholders(monkeypatch):
    user_known = {
        "account_id": "g32xoo1xz3",
        "email": "cminh730@email.com",
        "password": "secret",
        "phone": "(695) 778-4835",
        "pin_number": "066887",
        "payment_method": "credit_card",
        "prev_order_id": "0236551506",
        "real_name": "crystal minh",
        "target_member_level": "Gold",
        "username": "cminh730",
        "zip_code": "75227",
    }
    calls = []

    def fake_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        calls.append(messages)
        if len(calls) == 1:
            return "I want to change my membership level.", None
        generated = (
            "redacted0 redacted1 redacted2 redacted3 redacted4 redacted5 "
            "redacted6 redacted7 redacted8 redacted9 redacted10"
        )
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_call_llm)

    _goal, prompt, _usage = post_generation.generate_verbalized_user_goal_oneround(
        assist_name="shopping assistant",
        prompt_user_goal="Change a membership level.",
        user_known=user_known,
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert "cminh730@email.com" in prompt
    assert "75227" in prompt
    assert "cminh730@email.com0" not in prompt


def test_redacted_prompt_verifier_rejects_missing_visible_placeholder():
    fields = [
        RedactedField(
            parameter_name="card_number",
            raw_value="1111 2222 3333 4444",
            normalized_value="1111 2222 3333 4444",
            object_label="credit card number",
            object_label_with_ordinal="credit card number",
            issued_action_index=0,
            issued_action_name="apply_credit_card",
        )
    ]
    _, visible_placeholders = _build_visible_known_information(
        {"username": "john_doe", "amount": 30.0, "card_number": "1111 2222 3333 4444"},
        fields,
        first_person=False,
    )

    ok, message = _verify_redacted_prompt_user_known(
        f"You are {visible_placeholders['username']} and should use the earlier credit card application.",
        fields,
        visible_placeholders,
    )

    assert ok is False
    assert "missing visible placeholder" in message
    assert f"amount ({visible_placeholders['amount']})" in message


def test_restore_visible_placeholders_is_exact_token_and_single_pass():
    user_known = {f"key{i}": f"value{i}" for i in range(11)}
    user_known["key1"] = "redacted10"
    placeholders = {f"key{i}": f"redacted{i}" for i in range(11)}
    key0_placeholder = placeholders["key0"]
    key1_placeholder = placeholders["key1"]
    key10_placeholder = placeholders["key10"]

    restored = _restore_visible_placeholders(
        (
            f"{key1_placeholder} {key10_placeholder} {key0_placeholder} "
            f"{key10_placeholder}_suffix prefix_{key10_placeholder} {key10_placeholder}."
        ),
        user_known,
        placeholders,
    )

    assert restored == (
        f"{user_known['key1']} {user_known['key10']} {user_known['key0']} "
        f"{key10_placeholder}_suffix prefix_{key10_placeholder} {user_known['key10']}."
    )


def test_restore_visible_placeholders_quotes_sentence_like_values():
    comment = "Fast shipping and everything arrived in great shape. The item matched the description exactly."

    restored = _restore_visible_placeholders(
        "my comment is redacted0, and I would like the applicable promo code.",
        {"comment": comment},
        {"comment": "redacted0"},
    )

    assert restored == (
        'my comment is "Fast shipping and everything arrived in great shape. '
        'The item matched the description exactly.", and I would like the applicable promo code.'
    )


def test_restore_visible_placeholders_keeps_existing_quotes_for_sentence_like_values():
    comment = "Fast shipping and everything arrived in great shape. The item matched the description exactly."

    restored = _restore_visible_placeholders(
        'my comment is "redacted0".',
        {"comment": comment},
        {"comment": "redacted0"},
    )

    assert restored == (
        'my comment is "Fast shipping and everything arrived in great shape. '
        'The item matched the description exactly.".'
    )


def test_restore_visible_placeholders_does_not_quote_non_sentence_strings():
    user_known = {
        "handle": "james.own",
        "item": "michael_kors jeans",
        "email": "fbennett@email.com",
        "rating": "4.8",
    }

    restored = _restore_visible_placeholders(
        "redacted0 redacted1 redacted2 redacted3",
        user_known,
        {
            "handle": "redacted0",
            "item": "redacted1",
            "email": "redacted2",
            "rating": "redacted3",
        },
    )

    assert restored == "james.own michael_kors jeans fbennett@email.com 4.8"


def test_non_redacted_oneround_restoration_quotes_sentence_like_comment(monkeypatch):
    comment = "Fast shipping and everything arrived in great shape. The item matched the description exactly."
    calls = []

    def fake_call_llm(
        messages,
        response_format,
        client,
        chatgpt_kwargs,
        generation_limit,
        logger=None,
        verifier=None,
    ):
        calls.append(messages)
        if len(calls) == 1:
            return "I want to submit a product review.", None
        generated = "My comment is redacted0, and I would like the applicable promo code."
        if verifier:
            ok, verifier_message = verifier(generated)
            assert ok, verifier_message
        return generated, None

    monkeypatch.setattr(post_generation, "call_llm", fake_call_llm)

    _goal, prompt, _usage = post_generation.generate_verbalized_user_goal_oneround(
        assist_name="shopping assistant",
        prompt_user_goal="Submit a product review.",
        user_known={"comment": comment},
        client=object(),
        chatgpt_kwargs={},
        generation_limit=1,
        logger=logging.getLogger(__name__),
    )

    assert prompt == (
        'My comment is "Fast shipping and everything arrived in great shape. '
        'The item matched the description exactly.", and I would like the applicable promo code.'
    )
    assert "redacted0" not in prompt
