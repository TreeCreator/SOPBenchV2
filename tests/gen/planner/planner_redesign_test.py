from types import SimpleNamespace

import pytest

from env.helpers import dict_to_tuple


def _perm_value(name: str, variables: dict[str, str], expected: int) -> dict[tuple, int]:
    return {("single", name, dict_to_tuple(variables)): expected}


def test_failed_constraint_evidence_uses_canonical_parameterless_task_key():
    from env.gen_helpers.planning.evidence import _flatten_failed_constraint_task

    dependency = ("single", "ready", {})
    canonical_task_perm = {("single", "ready", None): 0}

    assert _flatten_failed_constraint_task(dependency, canonical_task_perm) == canonical_task_perm


def test_domain_guidance_modules_do_not_define_old_prompt_guidance_objects():
    import env.gen_helpers.planner.guidance.abcd as abcd
    import env.gen_helpers.planner.guidance.bank as bank
    import env.gen_helpers.planner.guidance.dmv as dmv
    import env.gen_helpers.planner.guidance.healthcare as healthcare
    import env.gen_helpers.planner.guidance.hotel as hotel
    import env.gen_helpers.planner.guidance.library as library
    import env.gen_helpers.planner.guidance.onlinemarket as onlinemarket
    import env.gen_helpers.planner.guidance.university as university

    for module in (abcd, bank, dmv, healthcare, hotel, library, onlinemarket, university):
        assert hasattr(module, "ACTION_STATE_CHANGES")
        assert not any(name.endswith("_PLANNER_GUIDANCE") for name in dir(module))


def test_planner_prompt_uses_new_contract_and_deterministic_state_change_evidence():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements

    evidence = PlannerEvidencePacket(
        domain="library",
        state_change_summaries=[
            "Step 0: `borrow_book` expected `SUCCESS`.",
            "  - Decreases the selected book's available copy count by one.",
        ],
        inherent_limitations=["The scenario reference time/date is fixed."],
        implicit_rules=["Authenticated identity should generally remain coherent."],
    )

    prompt = build_planner_prompt(
        domain_str="library",
        requirements=PlannerRequirements(prompt_requirements=[]),
        evidence=evidence,
    )

    assert '"decision": "pass | conditional_pass | reject"' in prompt
    assert "database_conditions" in prompt
    assert "dependency_parameter_conditions" in prompt
    assert "user_known_conditions" in prompt
    assert (
        "Do not audit whether deterministic checks are correct. Assume the displayed constraint truth values and "
        "deterministic guidance are true. Your job is to reason forward through the sequence and decide whether "
        "generated DB, dependency parameters, or user-known values need additional conditions for the sequence to be feasible."
    ) in prompt
    assert "Use deterministic state-change summaries to reason forward through the sequence" in prompt
    assert "Decreases the selected book's available copy count by one." in prompt
    assert "scenario reference time/date is fixed" in prompt
    assert "authenticated identity coherent" in prompt
    assert "## Sequence Requirements From Deterministic Filters" not in prompt
    assert "Do not choose concrete rows" not in prompt
    assert "literal user-known values" not in prompt
    assert "Treat these parameter names as placeholders" not in prompt
    assert "Intentional failed login/authentication steps" not in prompt
    assert "interaction_time" not in prompt
    for legacy_term in ("legacy", "blueprint", "failure_reason", "database_changes", "step blueprints"):
        assert legacy_term not in prompt
    assert "resource_examples" not in prompt
    assert "Boundary Examples" not in prompt


def test_planner_prompt_omits_login_identity_guidance_for_hotel():
    from env.gen_helpers.planner.admission_prompts import build_planner_prompt
    from env.gen_helpers.planner.types import PlannerEvidencePacket, PlannerRequirements

    prompt = build_planner_prompt(
        domain_str="hotel",
        requirements=PlannerRequirements(prompt_requirements=[]),
        evidence=PlannerEvidencePacket(domain="hotel"),
    )

    assert "authenticated identity coherent" not in prompt


def test_planner_evidence_renders_constraint_catalog_and_compact_step_references():
    from env.gen_helpers.planner.markdown_rendering import render_planner_evidence_markdown
    from env.gen_helpers.planner.types import ConstraintProgressionRow, PlannerEvidencePacket, PlannerStepContext

    repeated_description = "The user exists in the database and can be authenticated."
    evidence = PlannerEvidencePacket(
        domain="university",
        step_contexts=[
            PlannerStepContext(
                step_index=0,
                action="login_user",
                expected_outcome="failure",
                action_description="Logs the user in.",
                constraint_descriptions=[repeated_description],
                failed_constraint_descriptions=[repeated_description],
                parameter_placeholders=["username", "password"],
            ),
            PlannerStepContext(
                step_index=1,
                action="change_major",
                expected_outcome="success",
                constraint_descriptions=[repeated_description],
                parameter_placeholders=["username", "password", "new_major"],
            ),
        ],
        constraint_progression=[
            ConstraintProgressionRow(
                constraint_name="login_correct",
                description=repeated_description,
                parameters={"password": "password", "username": "username"},
                values=["F", "T"],
            ),
            ConstraintProgressionRow(
                constraint_name="major_exists",
                description="The target major exists.",
                parameters={"new_major": "new_major"},
                values=["not_applicable", "T"],
            ),
        ],
    )

    rendered = render_planner_evidence_markdown(evidence)

    assert "## Constraint Catalog" in rendered
    assert "## Step Evidence" in rendered
    assert rendered.count(repeated_description) == 1
    assert "| constraint_name | parameters | action_0 | action_1 |" in rendered
    assert "| constraint_name | description | parameters |" not in rendered
    assert "- Constraint descriptions:" not in rendered
    assert "- Failed constraint descriptions:" not in rendered
    assert '`login_correct` with parameters `{"password": "password", "username": "username"}` => `F`' in rendered
    assert '`login_correct` with parameters `{"password": "password", "username": "username"}` => `T`' in rendered
    assert "### Step 0: `login_user`" in rendered
    step_0_section = rendered.split("### Step 0: `login_user`", 1)[1].split("### Step 1: `change_major`", 1)[0]
    assert "major_exists" not in step_0_section
    assert "not_applicable" not in step_0_section


def test_planner_evidence_keeps_same_constraint_name_with_different_parameters_distinct():
    from env.gen_helpers.planner.markdown_rendering import render_planner_evidence_markdown
    from env.gen_helpers.planner.types import ConstraintProgressionRow, PlannerEvidencePacket, PlannerStepContext

    evidence = PlannerEvidencePacket(
        domain="dmv",
        step_contexts=[
            PlannerStepContext(step_index=0, action="transfer_title", expected_outcome="success"),
        ],
        constraint_progression=[
            ConstraintProgressionRow(
                constraint_name="user_exists",
                description="The source owner exists.",
                parameters={"username": "username"},
                values=["T"],
            ),
            ConstraintProgressionRow(
                constraint_name="user_exists",
                description="The target owner exists.",
                parameters={"username": "target_owner"},
                values=["T"],
            ),
        ],
    )

    rendered = render_planner_evidence_markdown(evidence)

    catalog_section = rendered.split("## Constraint Catalog", 1)[1].split("## Step Evidence", 1)[0]
    assert catalog_section.count("- `user_exists`") == 2
    assert '`{"username": "username"}`' in rendered
    assert '`{"username": "target_owner"}`' in rendered
    assert '| `user_exists` | `{"username": "username"}` | `T` |' in rendered
    assert '| `user_exists` | `{"username": "target_owner"}` | `T` |' in rendered


def test_planner_evidence_markdown_canonicalizes_optional_and_literal_parameter_display():
    from env.gen_helpers.planner.markdown_rendering import render_planner_evidence_markdown
    from env.gen_helpers.planner.types import ConstraintProgressionRow, PlannerEvidencePacket, PlannerStepContext

    evidence = PlannerEvidencePacket(
        domain="bank",
        step_contexts=[
            PlannerStepContext(step_index=0, action="apply_credit_card", expected_outcome="success"),
        ],
        constraint_progression=[
            ConstraintProgressionRow(
                constraint_name="credit_check",
                description="Credit check evidence.",
                parameters={
                    "account": "account_id",
                    "flag": "optional use_credit",
                    "literal_flag": "value True",
                    "literal_policy": 'value "refund"',
                },
                values=["T"],
            ),
        ],
    )

    rendered = render_planner_evidence_markdown(evidence)

    assert "optional use_credit" not in rendered
    assert '"flag": "use_credit"' in rendered
    assert '"literal_flag": true' in rendered
    assert '"literal_policy": "refund"' in rendered
    assert "the literal value" not in rendered
    assert '`credit_check` with parameters `{"account": "account_id", "flag": "use_credit", "literal_flag": true, "literal_policy": "refund"}` => `T`' in rendered
    assert '| `credit_check` | `{"account": "account_id", "flag": "use_credit", "literal_flag": true, "literal_policy": "refund"}` | `T` |' in rendered


def test_planner_evidence_groups_reasoning_notes_and_scopes_verifier_checks():
    from env.gen_helpers.planner.markdown_rendering import render_planner_evidence_markdown
    from env.gen_helpers.planner.types import PlannerEvidencePacket

    evidence = PlannerEvidencePacket(
        domain="bank",
        deterministic_filter_guidance=["A transfer cannot exceed the source balance after earlier withdrawals."],
        verifier_owned_checks=["Per-step verifier checks the transfer amount."],
        implicit_rules=["Authenticated identity should generally remain coherent."],
        inherent_limitations=["The scenario reference time/date is fixed."],
    )

    rendered = render_planner_evidence_markdown(evidence)

    assert "## Deterministic Sequence-Filter Guidance" in rendered
    assert "already checked by deterministic code" in rendered
    assert "do not re-validate those checks" in rendered
    assert "## Verifier-Owned Checks" in rendered
    assert "Do not audit these checks" in rendered
    assert "## Sequence Reasoning Notes" in rendered
    assert "Authenticated identity should generally remain coherent." in rendered
    assert "The scenario reference time/date is fixed." in rendered
    assert "## Implicit Rules" not in rendered
    assert "## Inherent Limitations" not in rendered


def test_build_planner_evidence_packet_gathers_constraint_progression_and_state_changes():
    import env.gen_helpers.planning.evidence as generation_module

    evidence = generation_module.build_planner_evidence_packet(
        domain_str="library",
        actions=["borrow_book", "return_book", "borrow_book"],
        action_task_perms=[
            {
                **_perm_value("internal_check_book_available", {"book_title": "book_title"}, 1),
                **_perm_value("within_borrow_limit", {"username": "username"}, 0),
            },
            {},
            {
                **_perm_value("internal_check_book_available", {"book_title": "book_title"}, 0),
                **_perm_value("internal_check_book_available", {"book_title": "other_book_title"}, 1),
                **_perm_value("undocumented_constraint", {"username": "username"}, 1),
            },
        ],
        action_task_results=[1, 0, 1],
        constr_action_results=[0, -1, 1],
        list_sequence_prompt=[],
        action_dependency_trees={},
        prompting_static_info=(
            "assistant",
            "instructions",
            {"borrow_book": "Borrow a book.", "return_book": "Return a book."},
            {},
            {
                "internal_check_book_available": 'The book "{book_title}" is available.',
                "within_borrow_limit": 'The user "{username}" is within the borrow limit.',
            },
            {
                "internal_check_book_available": 'The book "{book_title}" is unavailable.',
                "within_borrow_limit": 'The user "{username}" is over the borrow limit.',
            },
            {},
            set(),
            {},
        ),
        prompting_constructed_info=({}, {}, {}, {}, {}, set()),
    )

    assert evidence.step_contexts[0].expected_outcome == "failure"
    assert [row.constraint_name for row in evidence.constraint_progression] == [
        "internal_check_book_available",
        "within_borrow_limit",
        "internal_check_book_available",
        "undocumented_constraint",
    ]
    assert [row.values for row in evidence.constraint_progression] == [
        ["T", "not_applicable", "F"],
        ["F", "not_applicable", "not_applicable"],
        ["not_applicable", "not_applicable", "T"],
        ["not_applicable", "not_applicable", "T"],
    ]
    assert any("borrow_book" in summary for summary in evidence.state_change_summaries)


def test_build_planner_evidence_packet_includes_abcd_action_state_guidance():
    import env.gen_helpers.planning.evidence as generation_module

    actions = [
        "verify_identity_for_username_recovery",
        "verify_identity_for_order_management",
        "verify_identity_for_account_management",
        "verify_identity_for_purchase",
        "authenticate_factors",
        "validate_purchase",
        "update_order_delivery_time",
        "return_item",
        "make_purchase",
        "add_items_to_order",
    ]

    evidence = generation_module.build_planner_evidence_packet(
        domain_str="abcd",
        actions=actions,
        action_task_perms=[{} for _ in actions],
        action_task_results=[1 for _ in actions],
        constr_action_results=[1 for _ in actions],
        list_sequence_prompt=[],
        action_dependency_trees={},
        prompting_static_info=(
            "assistant",
            "instructions",
            {action: f"{action} description." for action in actions},
            {},
            {},
            {},
            {},
            set(),
            {},
        ),
        prompting_constructed_info=({}, {}, {}, {}, {}, set()),
    )

    rendered_guidance = "\n".join(evidence.state_change_summaries)

    for action in actions:
        assert f"`{action}` expected `SUCCESS`" in rendered_guidance

    expected_guidance_snippets = [
        "session verification for username recovery",
        "session verification for the same account/order",
        "session verification for account management",
        "session verification for purchase",
        "credential-factor authentication for the account",
        "purchase validation for the order",
        "delivery_time",
        "morning",
        "night",
        "returned item quantities",
        "return method",
        "does not issue an immediate refund",
        "decreases catalog stock for purchased products",
        "decreases catalog stock for added products",
    ]
    for snippet in expected_guidance_snippets:
        assert snippet in rendered_guidance


def test_build_planner_evidence_packet_omits_hotel_identity_exception_wording():
    import env.gen_helpers.planning.evidence as generation_module

    evidence = generation_module.build_planner_evidence_packet(
        domain_str="hotel",
        actions=["search_hotel"],
        action_task_perms=[{}],
        action_task_results=[1],
        constr_action_results=[1],
        list_sequence_prompt=[],
        action_dependency_trees={},
        prompting_static_info=(
            "assistant",
            "instructions",
            {"search_hotel": "Searches for hotels."},
            {},
            {},
            {},
            {},
            set(),
            {},
        ),
        prompting_constructed_info=({}, {}, {}, {}, {}, set()),
    )

    assert not any("authenticated identity" in rule for rule in evidence.implicit_rules)
    assert not any("hotel is the known exception" in rule for rule in evidence.implicit_rules)
    assert evidence.inherent_limitations == [
        "The scenario reference time/date is fixed and does not progress during the generated sequence."
    ]


@pytest.mark.asyncio
async def test_initial_state_critic_skips_when_planner_has_no_db_or_dp_conditions():
    from env.gen_helpers.planner.service import async_critique_initial_state
    from env.gen_helpers.planner.types import SequencePlanningResult

    critique = await async_critique_initial_state(
        domain_str="library",
        planning_result=SequencePlanningResult(decision="pass", rationale="No special initial-state needs."),
        initial_database={},
        dependency_parameters={},
        deterministic_verifier_guidance=[],
        client=SimpleNamespace(),
        critic_chatgpt_kwargs={},
    )

    assert critique.decision == "pass"
