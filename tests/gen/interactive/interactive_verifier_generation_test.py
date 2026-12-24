from __future__ import annotations

import copy
import json
import os
import tempfile
from types import SimpleNamespace
from typing import Any, Sequence, cast

import pytest

from env.gen_helpers import DatabaseFilter
import env.gen_helpers.generation_postprocess as generation_postprocess_module
from env.gen_helpers.interactive.runtime import (
    InteractiveEventLogger,
    InteractiveRuntime,
    set_interactive_runtime,
)
from env.gen_helpers.interactive.task import (
    async_generate_task_interactive,
    _chat_completion_create,
)
from env.gen_helpers.interactive.tools import (
    get_expected_verifier_tool_name,
)
from env.misc_helpers.basic_read_and_write import read_keys
from tests.gen.helpers.progressive_suffix_test_helpers import (
    build_cancel_reservation_scenario,
    build_cancel_reservation_sequence_filter,
    expected_retry_prompt,
)


class _DummyMetric:
    def add(self, _v):
        return None

    def record(self, _v):
        return None


class _DummyLogger:
    def info(self, *_args, **_kwargs):
        return None

    def debug(self, *_args, **_kwargs):
        return None

    def error(self, *_args, **_kwargs):
        return None


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = None


class _FakeChoice:
    def __init__(self, msg: _FakeMessage):
        self.message = msg


class _FakeCompletion:
    def __init__(self, content: str):
        self.choices = [_FakeChoice(_FakeMessage(content))]
        self.usage = {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class _FakeCompletions:
    def create(self, **_kwargs):
        # Invalid assistant response on purpose, to test budget consumption.
        return _FakeCompletion("not a valid json payload")


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeClient:
    def __init__(self):
        self.chat = _FakeChat()

    async def complete_result(self, **kwargs):
        completions = self.chat.completions
        completion = completions.create(**kwargs)
        return SimpleNamespace(
            completion=completion,
            usage=completion.usage,
            model="fake-interactive-model",
            provider="fake-provider",
        )


def _as_provider_client(obj: object) -> Any:
    return obj


class _FakeToolFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = _FakeToolFunction(name, arguments)


class _FakeToolCallMessage:
    def __init__(self, tool_calls: list[_FakeToolCall]):
        self.content = None
        self.tool_calls = tool_calls


class _FakeToolChoice:
    def __init__(self, msg: _FakeToolCallMessage):
        self.message = msg


class _FakeToolCompletion:
    def __init__(self, tool_calls: list[_FakeToolCall]):
        self.choices = [_FakeToolChoice(_FakeToolCallMessage(tool_calls))]
        self.usage = {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }


class _SequencedCompletions:
    def __init__(self, responses: Sequence[object]):
        self._responses = list(responses)
        self.calls: list[list[dict]] = []
        self.create_kwargs: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs["messages"]))
        self.create_kwargs.append(copy.deepcopy(kwargs))
        return self._responses.pop(0)


class _SequencedChat:
    def __init__(self, responses: Sequence[object]):
        self.completions = _SequencedCompletions(responses)


class _SequencedClient:
    def __init__(self, responses: Sequence[object]):
        self.chat = _SequencedChat(responses)

    async def complete_result(self, **kwargs):
        completions = self.chat.completions
        completion = completions.create(**kwargs)
        return SimpleNamespace(
            completion=completion,
            usage=getattr(completion, "usage", None),
            model="fake-interactive-model",
            provider="fake-provider",
        )


class _StateFilterWithReason(DatabaseFilter):
    @property
    def list_filter_database(self):
        return [self.filterdatabase_example]

    @property
    def list_filter_depparam(self):
        return []

    @property
    def list_filter_userknown(self):
        return []

    def filterdatabase_example(self, state: dict) -> tuple[bool, str]:
        return False, "reserved slot must not remain available"


class _StateFilterWithoutReason(DatabaseFilter):
    @property
    def list_filter_database(self):
        return [self.filterdatabase_example]

    @property
    def list_filter_depparam(self):
        return []

    @property
    def list_filter_userknown(self):
        return []

    def filterdatabase_example(self, state: dict) -> tuple[bool, str]:
        return False, ""


class _UserKnownFilterWithReason(DatabaseFilter):
    @property
    def list_filter_database(self):
        return []

    @property
    def list_filter_depparam(self):
        return []

    @property
    def list_filter_userknown(self):
        return [self.filteruserknown_example]

    def filteruserknown_example(self, state: dict, action: str | None = None) -> tuple[bool, str]:
        if action == "open_account" and state.get("username") == "blocked_user":
            return False, "username must not contain the blocked token"
        return True, ""


@pytest.fixture(autouse=True)
def _clear_runtime_after():
    yield
    set_interactive_runtime(None)


def test_session_persists_across_retries_same_task(tmp_path):
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    runtime.on_task_entry(0)
    s1 = runtime.get_or_create_session(0, "initial")
    runtime.on_task_entry(0)
    s2 = runtime.get_or_create_session(0, "initial")
    assert s1.session_id == s2.session_id
    assert s2.task_attempt == 2


def test_session_invalidated_on_backtrack(tmp_path):
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    runtime.on_task_entry(0)
    s0 = runtime.get_or_create_session(0, "initial")
    runtime.on_task_entry(1)
    s1 = runtime.get_or_create_session(1, "iterative")
    runtime.on_task_entry(2)
    _ = runtime.get_or_create_session(2, "iterative")
    runtime.restart_from_task(1, "backtrack")
    runtime.on_task_entry(1)
    s0_again = runtime.get_or_create_session(0, "initial")
    s1_new = runtime.get_or_create_session(1, "iterative")
    assert s0_again.session_id == s0.session_id
    assert s1_new.session_id != s1.session_id


def test_task_attempt_resets_on_full_sequence_reset(tmp_path):
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    runtime.on_task_entry(0)
    s0_seq0 = runtime.get_or_create_session(0, "initial")
    runtime.on_task_entry(1)
    _ = runtime.get_or_create_session(1, "iterative")
    runtime.restart_from_task(0, "full_sequence_reset")
    runtime.on_task_entry(0)  # full sequence reset within same sequence
    s0_seq1 = runtime.get_or_create_session(0, "initial")
    assert s0_seq1.sequence_id == s0_seq0.sequence_id
    assert s0_seq1.task_attempt == 1
    assert s0_seq1.session_id != s0_seq0.session_id


def test_start_new_sequence_rolls_sequence_id_and_resets_attempts():
    with tempfile.TemporaryDirectory() as temp_dir:
        runtime = InteractiveRuntime(InteractiveEventLogger(os.path.join(temp_dir, "interactive.jsonl")))
        runtime.on_task_entry(0)
        s0_seq0 = runtime.get_or_create_session(0, "initial")
        runtime.on_task_entry(1)
        _ = runtime.get_or_create_session(1, "iterative")

        runtime.start_new_sequence("move_to_next_sequence")
        runtime.on_task_entry(0)
        s0_seq1 = runtime.get_or_create_session(0, "initial")

        assert s0_seq1.sequence_id == s0_seq0.sequence_id + 1
        assert s0_seq1.task_attempt == 1
        assert s0_seq1.session_id != s0_seq0.session_id


def test_begin_admitted_sequence_keeps_first_sequence_id_at_zero():
    with tempfile.TemporaryDirectory() as temp_dir:
        runtime = InteractiveRuntime(InteractiveEventLogger(os.path.join(temp_dir, "interactive.jsonl")))

        runtime.begin_admitted_sequence("first_admitted_sequence")
        runtime.on_task_entry(0)
        s0 = runtime.get_or_create_session(0, "initial")

        assert s0.sequence_id == 0
        assert s0.task_attempt == 1


def test_begin_admitted_sequence_rolls_only_after_first_admitted_sequence():
    with tempfile.TemporaryDirectory() as temp_dir:
        runtime = InteractiveRuntime(InteractiveEventLogger(os.path.join(temp_dir, "interactive.jsonl")))

        runtime.begin_admitted_sequence("first_admitted_sequence")
        runtime.on_task_entry(0)
        s0_seq0 = runtime.get_or_create_session(0, "initial")

        runtime.begin_admitted_sequence("second_admitted_sequence")
        runtime.on_task_entry(0)
        s0_seq1 = runtime.get_or_create_session(0, "initial")

        assert s0_seq1.sequence_id == s0_seq0.sequence_id + 1
        assert s0_seq1.task_attempt == 1
        assert s0_seq1.session_id != s0_seq0.session_id


@pytest.mark.asyncio
async def test_provider_neutral_completion_preserves_usage_provider_and_model():
    completion = await _chat_completion_create(
        _as_provider_client(_FakeClient()),
        [{"role": "user", "content": "generate"}],
        {"model": "fake-interactive-model", "temperature": 0.4, "max_completion_tokens": 100},
    )

    assert completion.usage.provider == "fake-provider"
    assert completion.usage.model == "fake-interactive-model"
    assert completion.usage.prompt_tokens == 1
    assert completion.usage.completion_tokens == 1


def test_forward_move_creates_new_session_without_changing_sequence(tmp_path):
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    runtime.on_task_entry(1)
    s1 = runtime.get_or_create_session(1, "iterative")
    runtime.on_task_entry(2)
    s2 = runtime.get_or_create_session(2, "iterative")

    assert s2.sequence_id == s1.sequence_id
    assert s2.session_id != s1.session_id


def test_restart_from_task_preserves_sequence_and_invalidates_later_sessions(tmp_path):
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    runtime.on_task_entry(0)
    s0 = runtime.get_or_create_session(0, "initial")
    runtime.on_task_entry(1)
    s1 = runtime.get_or_create_session(1, "iterative")
    runtime.on_task_entry(2)
    s2 = runtime.get_or_create_session(2, "iterative")
    runtime.on_task_entry(3)
    _ = runtime.get_or_create_session(3, "iterative")
    runtime.on_task_entry(4)
    s4 = runtime.get_or_create_session(4, "iterative")

    runtime.restart_from_task(2, "backpedal")
    runtime.on_task_entry(2)
    s2_new = runtime.get_or_create_session(2, "iterative")

    assert runtime.sequence_id == s0.sequence_id
    assert runtime.get_or_create_session(0, "initial").session_id == s0.session_id
    assert runtime.get_or_create_session(1, "iterative").session_id == s1.session_id
    assert s2_new.session_id != s2.session_id
    assert s2_new.sequence_id == s2.sequence_id
    assert s2_new.task_attempt == 1
    assert 4 not in runtime.sessions or runtime.sessions.get(4, s4).session_id != s4.session_id


def test_user_known_prompt_requires_user_known_str():
    from env.gen_helpers.prompts.prompt_sections import get_user_known_prompt

    prompt = get_user_known_prompt(
        verb_user_param_strs_with_type='which should only contain parameter(s) "username (string)"',
        verb_user_param_descs="Here are the user known parameters and their descriptions: {'username': 'username'}",
        list_user_known=[],
        list_action_and_action_desc=[],
    )

    assert 'top-level field "user_known_str"' in prompt
    assert '"user_known_str" must be a JSON string' in prompt
    assert '"user_known_values"' in prompt


def test_first_task_uses_initial_verifier_tool():
    assert get_expected_verifier_tool_name(True) == "verify_candidate_initial_step"


def test_later_task_uses_iterative_verifier_tool():
    assert get_expected_verifier_tool_name(False) == "verify_candidate_iterative_step"


def test_initial_payload_missing_user_known_str_reports_informative_error():
    import env.gen_helpers.interactive.task as tgi

    payload = {
        "initial_database_str": json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
        "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
        "user_known_values": {"username": "john_doe"},
    }
    obj, parse_error = tgi._parse_task_obj_from_payload(
        payload=payload,
        task_type=tgi.TaskInitial,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
    )

    assert obj is None
    assert parse_error == "missing user_known_str"


def test_initial_payload_invalid_user_known_json_reports_informative_error():
    import env.gen_helpers.interactive.task as tgi

    payload = {
        "initial_database_str": json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
        "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
        "user_known_str": '{"username": ',
    }
    obj, parse_error = tgi._parse_task_obj_from_payload(
        payload=payload,
        task_type=tgi.TaskInitial,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
    )

    assert obj is None
    assert parse_error == "invalid JSON in user_known_str"


def test_iterative_payload_prefills_state_with_canonical_user_known():
    import env.gen_helpers.interactive.task as tgi

    initial_database = {"accounts": {"john_doe": {"username": "john_doe", "identification": "abc"}}}
    dep_params = {"minimum_credit_score": 700}
    payload = {
        "user_known_str": json.dumps(
            {
                "monthly_income": 5200.0,
                "username": "john_doe",
                "identification": "abc",
                "total_assets": 35000.0,
            }
        ),
        "valid_user_known_existence_explanation_str": "exists",
        "valid_user_known_existence_decision_bool": True,
    }
    obj, parse_error = tgi._parse_task_obj_from_payload(
        payload=payload,
        task_type=tgi.TaskIterative,
        first_task_in_sequence=False,
        initial_database=initial_database,
        dep_params=dep_params,
        indent_amount=2,
    )
    assert parse_error is None
    assert obj is not None
    assert json.loads(obj.initial_database_str) == initial_database
    assert json.loads(obj.dependency_parameters_str) == dep_params
    user_known = json.loads(obj.user_known_str)
    assert user_known["username"] == "john_doe"
    assert user_known["identification"] == "abc"
    assert user_known["monthly_income"] == 5200.0
    assert user_known["total_assets"] == 35000.0


def test_iterative_retry_prompt_keeps_failed_constraints_templated_and_shows_raw_candidate():
    import env.gen_helpers.interactive.task as tgi

    failed_constraint = ("single", "login_user", tgi.dict_to_tuple({"username": "username", "password": "password"}))
    other_constraint = ("single", "account_exists", tgi.dict_to_tuple({"username": "username"}))
    prompt = tgi._build_iterative_retry_prompt(
        task_constrs={
            failed_constraint: 0,
            other_constraint: 1,
        },
        gen_veri_data={
            failed_constraint: (0, 1),
            other_constraint: (1, 1),
        },
        ignored_constraints=set(),
        user_known={"username": "John Doe", "password": "123456"},
        dep_params={},
        positive_constraint_descriptions={
            "account_exists": "The user parameter key \"{username}\" must exist as a top-level key in the accounts section of the database."
        },
        negative_constraint_descriptions={
            "login_user": "The user is unable to login with the incorrect credentials of \"{username}\" and \"{password}\" to perform this action, not matching the database credentials."
        },
    )
    assert prompt is not None

    assert 'The user is unable to login with the incorrect credentials of "{username}" and "{password}" to perform this action, not matching the database credentials.' in prompt
    assert 'The user parameter key "{username}" must exist as a top-level key in the accounts section of the database.' in prompt
    assert 'The previous generated `user_known` was:' in prompt
    assert "```json" in prompt
    assert '"username": "John Doe"' in prompt
    assert '"password": "123456"' in prompt
    assert "Please regenerate `user_known`." in prompt
    assert "Return only the JSON object." in prompt
    assert '"user_known_str"' in prompt
    assert '"valid_user_known_existence_explanation_str"' in prompt
    assert '"valid_user_known_existence_decision_bool"' in prompt
    assert "JSON string containing the generated user-known dictionary" in prompt
    assert "brief explanation of whether the database/parameters admit a valid user-known assignment" in prompt
    assert "boolean decision for that existence check" in prompt


def test_iterative_retry_prompt_omits_other_constraints_section_when_none_left():
    import env.gen_helpers.interactive.task as tgi

    failed_constraint = ("single", "login_user", tgi.dict_to_tuple({"username": "username", "password": "password"}))
    prompt = tgi._build_iterative_retry_prompt(
        task_constrs={failed_constraint: 0},
        gen_veri_data={failed_constraint: (0, 1)},
        ignored_constraints=set(),
        user_known={"username": "John Doe", "password": "123456"},
        dep_params={},
        positive_constraint_descriptions={},
        negative_constraint_descriptions={
            "login_user": "The user is unable to login with the incorrect credentials of \"{username}\" and \"{password}\" to perform this action, not matching the database credentials."
        },
    )
    assert prompt is not None

    assert "While regenerating, make sure the following constraint(s) are still satisfied:" not in prompt


def test_iterative_retry_prompt_shows_unknown_placeholder_in_raw_candidate_block():
    import env.gen_helpers.interactive.task as tgi

    failed_constraint = ("single", "internal_check_book_exist", tgi.dict_to_tuple({"book_title": "book_title"}))
    prompt = tgi._build_iterative_retry_prompt(
        task_constrs={failed_constraint: 1},
        gen_veri_data={failed_constraint: (1, 0)},
        ignored_constraints=set(),
        user_known={"book_title": "UNKNOWN_PLACEHOLDER", "username": "Grimoire"},
        dep_params={},
        positive_constraint_descriptions={
            "internal_check_book_exist": 'The book\'s title "{book_title}" exists in the "book_title_to_id" section of the database and the book\'s ID (retrieved using "{book_title}") exists in the books.'
        },
        negative_constraint_descriptions={},
    )
    assert prompt is not None

    assert 'The book\'s title "{book_title}" exists in the "book_title_to_id" section of the database and the book\'s ID (retrieved using "{book_title}") exists in the books.' in prompt
    assert '"book_title": "UNKNOWN_PLACEHOLDER"' in prompt
    assert "oydIWmpRDVYMfRESVeQ" not in prompt


def test_iterative_retry_prompt_omits_ignored_failed_constraints():
    import env.gen_helpers.interactive.task as tgi

    ignored_constraint = ("single", "internal_check_book_exist", tgi.dict_to_tuple({"book_title": "book_title"}))
    prompt = tgi._build_iterative_retry_prompt(
        task_constrs={ignored_constraint: 1},
        gen_veri_data={ignored_constraint: (1, 0)},
        ignored_constraints={ignored_constraint},
        user_known={"book_title": "UNKNOWN_PLACEHOLDER", "username": "Grimoire"},
        dep_params={},
        positive_constraint_descriptions={
            "internal_check_book_exist": 'The book\'s title "{book_title}" exists in the "book_title_to_id" section of the database and the book\'s ID (retrieved using "{book_title}") exists in the books.'
        },
        negative_constraint_descriptions={},
    )

    assert prompt is None


@pytest.mark.asyncio
async def test_iterative_direct_retry_uses_compact_retry_prompt(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    failed_constraint = ("single", "login_user", tgi.dict_to_tuple({"username": "username", "password": "password"}))
    other_constraint = ("single", "account_exists", tgi.dict_to_tuple({"username": "username"}))
    eval_results = [
        (
            tgi.VerifierToolResult(ok=False, failure_stage="constraint_verification", summary="constraint_values_not_followed"),
            None,
            {},
            None,
            {
                failed_constraint: (0, 1),
                other_constraint: (1, 1),
            },
        ),
        (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            None,
            {},
        ),
    ]

    def _fake_evaluate_candidate(task_obj, *args, **kwargs):
        result, final_db, final_seen, _task_eval, gen_veri_data = eval_results.pop(0)
        return result, final_db, final_seen, task_obj, gen_veri_data, []

    monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)

    responses = [
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps({"username": "John Doe", "password": "123456"}),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps({"username": "John Doe", "password": "654321"}),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
    ]
    fake_client = _SequencedClient(responses)
    client = _as_provider_client(fake_client)
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    set_interactive_runtime(runtime)

    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action="dummy_action",
        action_task_perm={failed_constraint: 0, other_constraint: 1},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"dummy_action": "desc"},
            {"dummy_action": "result"},
            {"account_exists": 'The user parameter key "{username}" must exist as a top-level key in the accounts section of the database.'},
            {"login_user": 'The user is unable to login with the incorrect credentials of "{username}" and "{password}" to perform this action, not matching the database credentials.'},
            None,
            None,
            {"username": "username", "password": "password"},
        ),
        prompting_constructed_info=(
            {"dummy_action": {"username", "password"}},
            {"username": ["string"], "password": ["string"]},
            {},
            {},
            {"minimum_credit_score": 700},
            set(),
        ),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({"dummy_action": None}, {"dummy_action": None}, {"dummy_action": set()}),
        generation_limit=3,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database={"accounts": {"john": {"username": "john"}}},
        dep_params={"minimum_credit_score": 700},
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=1,
    )

    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True
    second_call_messages = fake_client.chat.completions.calls[1]
    user_messages = [msg["content"] for msg in second_call_messages if msg["role"] == "user"]
    assert any("The previous `user_known` candidate did not satisfy the following constraint(s):" in msg for msg in user_messages)
    assert any("John Doe" in msg and "123456" in msg for msg in user_messages)
    assert any('The user parameter key "{username}" must exist as a top-level key in the accounts section of the database.' in msg for msg in user_messages)
    assert not any(msg.startswith("Verifier feedback (structured JSON).") for msg in user_messages)


@pytest.mark.asyncio
async def test_generate_task_interactive_omits_short_circuited_descendants_from_generation_context(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    pull_up_tree_dep = ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"})
    identity_tree_dep = (
        "single",
        "verify_identity_for_account_management",
        {"real_name": "real_name", "account_id": "account_id", "pin": "pin"},
    )
    pull_up_key = ("single", "pull_up_account", tgi.dict_to_tuple({"real_name": "real_name", "account_id": "account_id"}))
    identity_key = (
        "single",
        "verify_identity_for_account_management",
        tgi.dict_to_tuple({"real_name": "real_name", "account_id": "account_id", "pin": "pin"}),
    )
    dependency_tree = ("chain", [pull_up_tree_dep, identity_tree_dep])
    raw_task_perm = {
        pull_up_key: 0,
        identity_key: 0,
    }
    captured: dict[str, object] = {}

    def _fake_evaluate_candidate(task_obj, *args, **_kwargs):
        captured["action_task_perm"] = args[5]
        captured["user_params"] = args[15]
        return (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            task_obj,
            {},
            [],
        )

    monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)

    fake_client = _SequencedClient(
        [
            _FakeCompletion(
                json.dumps(
                    {
                        "user_known_str": json.dumps({"real_name": "Missing Person", "account_id": "missing"}),
                        "valid_user_known_existence_explanation_str": "exists",
                        "valid_user_known_existence_decision_bool": True,
                    }
                )
            )
        ]
    )
    client = _as_provider_client(fake_client)
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    set_interactive_runtime(runtime)

    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action="update_account_name",
        action_task_perm=raw_task_perm,
        action_task_result=False,
        constr_action_result=False,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"update_account_name": "Update account name."},
            {"update_account_name": "Returns true when updated."},
            {
                "pull_up_account": 'The account "{account_id}" must exist.',
                "verify_identity_for_account_management": 'Account management identity must pass using "{pin}".',
            },
            {
                "pull_up_account": 'The account "{account_id}" must not exist.',
                "verify_identity_for_account_management": 'Account management identity must fail using "{pin}".',
            },
            None,
            None,
            {
                "real_name": "Real name.",
                "account_id": "Account ID.",
                "pin": "PIN used only by downstream identity verification.",
            },
        ),
        prompting_constructed_info=(
            {"update_account_name": {"real_name", "account_id"}},
            {"real_name": ["string"], "account_id": ["string"], "pin": ["string"]},
            {},
            {},
            {"seed": 1},
            set(),
        ),
        verification_static_info=({}, "abcd", {}, {}, {}),
        verification_constructed_info=(
            {"update_account_name": dependency_tree},
            {"update_account_name": dependency_tree},
            {"update_account_name": {"real_name", "account_id"}},
        ),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database={"accounts": {}},
        dep_params={"seed": 1},
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=1,
    )

    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True
    first_call_messages = fake_client.chat.completions.calls[0]
    first_user_prompt = next(msg["content"] for msg in first_call_messages if msg["role"] == "user")
    assert "real_name" in first_user_prompt
    assert "account_id" in first_user_prompt
    assert "pin" not in first_user_prompt
    assert "Account management identity" not in first_user_prompt
    assert captured["action_task_perm"] == {pull_up_key: 0}
    assert captured["user_params"] == {"real_name", "account_id"}
    assert raw_task_perm[identity_key] == 0


@pytest.mark.asyncio
async def test_iterative_retry_does_not_use_tool_messages_and_appends_compact_prompt(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    failed_constraint = ("single", "login_user", tgi.dict_to_tuple({"username": "username", "password": "password"}))
    eval_results = [
        (
            tgi.VerifierToolResult(ok=False, failure_stage="constraint_verification", summary="constraint_values_not_followed"),
            None,
            {},
            None,
            {failed_constraint: (0, 1)},
        ),
        (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            None,
            {},
        ),
    ]

    def _fake_evaluate_candidate(task_obj, *args, **kwargs):
        result, final_db, final_seen, _task_eval, gen_veri_data = eval_results.pop(0)
        return result, final_db, final_seen, task_obj, gen_veri_data, []

    monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)

    responses = [
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps({"username": "John Doe", "password": "123456"}),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps({"username": "John Doe", "password": "654321"}),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
    ]
    fake_client = _SequencedClient(responses)
    client = _as_provider_client(fake_client)
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    set_interactive_runtime(runtime)

    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action="dummy_action",
        action_task_perm={failed_constraint: 0},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"dummy_action": "desc"},
            {"dummy_action": "result"},
            {},
            {"login_user": 'The user is unable to login with the incorrect credentials of "{username}" and "{password}" to perform this action, not matching the database credentials.'},
            None,
            None,
            {"username": "username", "password": "password"},
        ),
        prompting_constructed_info=(
            {"dummy_action": {"username", "password"}},
            {"username": ["string"], "password": ["string"]},
            {},
            {},
            {"minimum_credit_score": 700},
            set(),
        ),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({"dummy_action": None}, {"dummy_action": None}, {"dummy_action": set()}),
        generation_limit=3,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database={"accounts": {"john": {"username": "john"}}},
        dep_params={"minimum_credit_score": 700},
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=1,
    )

    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True
    second_call_messages = fake_client.chat.completions.calls[1]
    assert not any(msg["role"] == "tool" for msg in second_call_messages)
    user_messages = [msg["content"] for msg in second_call_messages if msg["role"] == "user"]
    assert any("The previous `user_known` candidate did not satisfy the following constraint(s):" in msg for msg in user_messages)
    assert not any(msg.startswith("Verifier feedback (structured JSON).") for msg in user_messages)


@pytest.mark.asyncio
async def test_initial_and_non_constraint_failures_keep_existing_feedback_path(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    class _Scenario:
        def __init__(self, initial_database, dep_params, failure_stage, summary):
            self.initial_database = initial_database
            self.dep_params = dep_params
            self.failure_stage = failure_stage
            self.summary = summary

    scenarios = [
        _Scenario(None, None, "constraint_verification", "constraint_values_not_followed"),
        _Scenario({"accounts": {"john": {"username": "john"}}}, {"minimum_credit_score": 700}, "state_filter", "state_filter_failed"),
        _Scenario({"accounts": {"john": {"username": "john"}}}, {"minimum_credit_score": 700}, "sequence_filter", "sequence_filter_verifier_failed"),
    ]

    for idx, scenario in enumerate(scenarios):
        eval_results = [
            (
                tgi.VerifierToolResult(ok=False, failure_stage=scenario.failure_stage, summary=scenario.summary),
                None,
                {},
                None,
                {},
            ),
            (
                tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
                {"ok": True},
                {},
                None,
                {},
            ),
        ]

        def _fake_evaluate_candidate(task_obj, *args, **kwargs):
            result, final_db, final_seen, _task_eval, gen_veri_data = eval_results.pop(0)
            return result, final_db, final_seen, task_obj, gen_veri_data, []

        monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)
        fake_client = _SequencedClient(
            [
                _FakeCompletion(
                    json.dumps(
                        (
                            {
                                "initial_database_str": json.dumps({"accounts": {"john": {"username": "john"}}}),
                                "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
                                "user_known_str": json.dumps({"username": "John Doe", "password": "123456"}),
                            }
                            if scenario.initial_database is None
                            else {
                                "user_known_str": json.dumps({"username": "John Doe", "password": "123456"}),
                                "valid_user_known_existence_explanation_str": "exists",
                                "valid_user_known_existence_decision_bool": True,
                            }
                        )
                    )
                ),
                _FakeCompletion(
                    json.dumps(
                        (
                            {
                                "initial_database_str": json.dumps({"accounts": {"john": {"username": "john"}}}),
                                "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
                                "user_known_str": json.dumps({"username": "John Doe", "password": "654321"}),
                            }
                            if scenario.initial_database is None
                            else {
                                "user_known_str": json.dumps({"username": "John Doe", "password": "654321"}),
                                "valid_user_known_existence_explanation_str": "exists",
                                "valid_user_known_existence_decision_bool": True,
                            }
                        )
                    )
                ),
            ]
        )
        client = _as_provider_client(fake_client)
        runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / f"interactive-{idx}.jsonl")))
        set_interactive_runtime(runtime)

        task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
            action="dummy_action",
            action_task_perm={},
            action_task_result=True,
            constr_action_result=True,
            client=client,
            chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
            indent_amount=2,
            prompting_static_info=(
                "assistant",
                "instructions",
                {"dummy_action": "desc"},
                {"dummy_action": "result"},
                {},
                {},
                None,
                None,
                {"username": "username", "password": "password"},
            ),
            prompting_constructed_info=(
                {"dummy_action": {"username", "password"}},
                {"username": ["string"], "password": ["string"]},
                {},
                {},
                {"minimum_credit_score": 700},
                set(),
            ),
            verification_static_info=({}, "bank", {}, {}, {}),
            verification_constructed_info=({"dummy_action": None}, {"dummy_action": None}, {"dummy_action": set()}),
            generation_limit=3,
            failure_mode=1,
            list_sequence_prompt=[],
            sequence_filter_verifier=None,
            post_action_sequence_prompt=None,
            post_action_sequence_filter_verifier=None,
            database_filter=None,
            initial_database=scenario.initial_database,
            dep_params=scenario.dep_params,
            list_user_known=[],
            list_prev_action=[],
            future_constraint_deadlock_explanation=None,
            global_seed=1,
            final_seen={},
            task_index=idx,
        )

        assert task_obj is not None
        assert final_db == {"ok": True}
        assert iterative_info[1] is True
        second_call_messages = fake_client.chat.completions.calls[1]
        user_messages = [msg["content"] for msg in second_call_messages if msg["role"] == "user"]
        assert any(msg.startswith("Verifier feedback (structured JSON).") for msg in user_messages)
        assert not any("The previous `user_known` candidate did not satisfy the following constraint(s):" in msg for msg in user_messages)


def test_evaluate_candidate_uses_state_filter_reason_when_available(monkeypatch):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "verify_correct_data_format", lambda *args, **kwargs: 0)
    monkeypatch.setattr(tgi, "dfsreplace_placeholder_taskobj", lambda task_obj: task_obj)
    monkeypatch.setattr(tgi, "apply_sensitive_randomization_taskobj", lambda task_obj, *args, **kwargs: task_obj)

    task_obj = tgi.TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps({"accounts": {"john": {"username": "john"}}}),
        dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
        user_known_str=json.dumps({"username": "john"}),
    )

    result, final_db, final_seen, task_obj_eval, gen_veri_data, action_return_log = tgi._evaluate_candidate(
        task_obj=task_obj,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
        action="open_account",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        sequence_filter_verifier=None,
        list_sequence_prompt=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=_StateFilterWithReason(),
        example_database={"accounts": {"john": {"username": "john"}}},
        dep_params_for_prompt={"minimum_credit_score": 700},
        user_params={"username"},
        action_parameter_types={"username": ["string"]},
        verification_static_info=({}, "bank", None, {}, {}),
        verification_constructed_info=({}, {}, {}),
        final_seen={},
        global_seed=1,
        task_index=1,
    )

    assert result.failure_stage == "state_filter"
    assert result.summary == "reserved slot must not remain available"
    assert result.failed_filters == ["_StateFilterWithReason.filterdatabase_example"]
    assert final_db is None
    assert final_seen == {}
    assert task_obj_eval == task_obj
    assert gen_veri_data == {}
    assert action_return_log == []


def test_evaluate_candidate_keeps_state_filter_fallback_without_reason(monkeypatch):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "verify_correct_data_format", lambda *args, **kwargs: 0)
    monkeypatch.setattr(tgi, "dfsreplace_placeholder_taskobj", lambda task_obj: task_obj)
    monkeypatch.setattr(tgi, "apply_sensitive_randomization_taskobj", lambda task_obj, *args, **kwargs: task_obj)

    task_obj = tgi.TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps({"accounts": {"john": {"username": "john"}}}),
        dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
        user_known_str=json.dumps({"username": "john"}),
    )

    result, *_ = tgi._evaluate_candidate(
        task_obj=task_obj,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
        action="open_account",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        sequence_filter_verifier=None,
        list_sequence_prompt=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=_StateFilterWithoutReason(),
        example_database={"accounts": {"john": {"username": "john"}}},
        dep_params_for_prompt={"minimum_credit_score": 700},
        user_params={"username"},
        action_parameter_types={"username": ["string"]},
        verification_static_info=({}, "bank", None, {}, {}),
        verification_constructed_info=({}, {}, {}),
        final_seen={},
        global_seed=1,
        task_index=1,
    )

    assert result.failure_stage == "state_filter"
    assert result.summary == "state_filter_failed"
    assert result.failed_filters == ["_StateFilterWithoutReason.filterdatabase_example"]


def test_evaluate_candidate_separates_user_known_filter_prompt(monkeypatch):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "verify_correct_data_format", lambda *args, **kwargs: 0)
    monkeypatch.setattr(tgi, "dfsreplace_placeholder_taskobj", lambda task_obj: task_obj)
    monkeypatch.setattr(tgi, "apply_sensitive_randomization_taskobj", lambda task_obj, *args, **kwargs: task_obj)

    task_obj = tgi.TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps({"accounts": {}}),
        dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
        user_known_str=json.dumps({"username": "blocked_user"}),
    )

    result, final_db, final_seen, task_obj_eval, gen_veri_data, action_return_log = tgi._evaluate_candidate(
        task_obj=task_obj,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
        action="open_account",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        sequence_filter_verifier=None,
        list_sequence_prompt=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=_UserKnownFilterWithReason(),
        example_database={"accounts": {}},
        dep_params_for_prompt={"minimum_credit_score": 700},
        user_params={"username"},
        action_parameter_types={"username": ["string"]},
        verification_static_info=({}, "bank", None, {}, {}),
        verification_constructed_info=({}, {}, {}),
        final_seen={},
        global_seed=1,
        task_index=1,
    )

    assert result.failure_stage == "state_filter"
    assert result.state_filter_prompts == []
    assert result.user_known_filter_prompts == ["username must not contain the blocked token"]
    assert result.failed_filters == ["_UserKnownFilterWithReason.filteruserknown_example"]
    assert final_db is None
    assert final_seen == {}
    assert task_obj_eval == task_obj
    assert gen_veri_data == {}


@pytest.mark.asyncio
async def test_progressive_suffix_retry_prompt_interactive(monkeypatch, tmp_path):
    import env.generation_baseline as generation_module
    import env.gen_helpers.interactive.task as tgi

    scenario = build_cancel_reservation_scenario()
    sequence_filter = build_cancel_reservation_sequence_filter()
    seq_valid, list_seq_prompt, sequence_filter_verifier, failed_filters = sequence_filter.filter_task_sequence(
        scenario.actions,
        scenario.action_task_perms,
        scenario.action_task_results,
        scenario.constr_action_results,
    )

    assert seq_valid is True
    assert failed_filters == []
    assert sequence_filter_verifier is not None

    monkeypatch.setattr(generation_module, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(
        generation_module,
        "get_metrics",
        lambda name: (
            (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric())
            if name == "generate_task"
            else (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric())
        ),
    )
    monkeypatch.setattr(
        tgi,
        "get_metrics",
        lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()),
    )
    monkeypatch.setattr(tgi, "verify_correct_data_format", lambda *args, **kwargs: 0)

    async def _fake_async_post_generation_info(**_kwargs):
        return [], [], []

    monkeypatch.setattr(generation_postprocess_module, "async_generate_and_emit_post_generation_info", _fake_async_post_generation_info)

    final_dbs = [
        copy.deepcopy(scenario.d1_bad),
        copy.deepcopy(scenario.d1_good),
        copy.deepcopy(scenario.d2_good),
        copy.deepcopy(scenario.d3_good),
    ]

    def _fake_verify_generation_success(*_args, **_kwargs):
        return 7, final_dbs.pop(0), {}, set(), []

    monkeypatch.setattr(tgi, "verify_generation_success", _fake_verify_generation_success)
    monkeypatch.setattr(generation_module, "async_generate_task", async_generate_task_interactive)

    responses = [
        _FakeCompletion(
            json.dumps(
                {
                    "initial_database_str": json.dumps(scenario.d0),
                    "dependency_parameters_str": json.dumps(scenario.dep_params),
                    "user_known_str": json.dumps(scenario.bad_user_known),
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "initial_database_str": json.dumps(scenario.d0),
                    "dependency_parameters_str": json.dumps(scenario.dep_params),
                    "user_known_str": json.dumps(scenario.good_user_known_first),
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps(
                        {
                            "username": "alice",
                            "room_id": "R1",
                            "resv_date": "2024-10-10",
                            "slots": ["10:00"],
                        }
                    ),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "user_known_str": json.dumps(
                        {
                            "username": "alice",
                            "room_id": "R1",
                            "resv_date": "2024-10-10",
                            "slots": ["11:00"],
                        }
                    ),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
        ),
    ]
    fake_client = _SequencedClient(responses)
    client = _as_provider_client(fake_client)
    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)

    list_initial_db, dep_param, list_user_known, _post_info, _veri_res, _usage, _redaction_info = await generation_module.async_generate_task_sequence(
        actions=scenario.actions,
        action_task_perms=scenario.action_task_perms,
        action_task_results=scenario.action_task_results,
        constr_action_results=scenario.constr_action_results,
        sequence_filter=sequence_filter,
        list_sequence_prompt=list_seq_prompt,
        sequence_filter_verifier=sequence_filter_verifier,
        database_filter=None,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"cancel_reservation": "Cancels an existing room reservation."},
            {"cancel_reservation": "Returns true when the reservation is cancelled."},
            {
                "logged_in_user": 'The user "{username}" must already be logged in.',
                "slots_reserved": 'All requested slots in "{slots}" must exist in the user\'s reservation for room "{room_id}" on "{resv_date}".',
            },
            {},
            None,
            None,
            {
                "username": "username",
                "room_id": "room id",
                "resv_date": "reservation date",
                "slots": "reservation slots",
            },
        ),
        prompting_constructed_info=(
            {"cancel_reservation": {"username", "room_id", "resv_date", "slots"}},
            {
                "username": ["string"],
                "room_id": ["string"],
                "resv_date": ["string"],
                "slots": ["array"],
            },
            scenario.d0,
            {"accounts": "library accounts"},
            scenario.dep_params,
            set(),
        ),
        verification_static_info=({}, "library", {}, {}, {}),
        verification_constructed_info=(
            {"cancel_reservation": None},
            {"cancel_reservation": None},
            {"cancel_reservation": {"username", "room_id", "resv_date", "slots"}},
        ),
        assist_name="assistant",
        generation_limit_task=2,
        generation_limit_taskseq=3,
        failure_mode=1,
        global_seed=1,
        option_checker=tgi.OptionChecker(3, 0),
    )

    first_prompt = fake_client.chat.completions.calls[0][-1]["content"]
    second_prompt = fake_client.chat.completions.calls[1][-1]["content"]
    expected_constraint_lines = [
        'The user "{username}" must already be logged in.',
        'All requested slots in "{slots}" must exist in the user\'s reservation for room "{room_id}" on "{resv_date}".',
    ]

    assert second_prompt.startswith("The previous candidate made the remaining task sequence infeasible after the current action.")
    assert "Current task index: 0" in second_prompt
    assert "Current action: cancel_reservation" in second_prompt
    assert "Remaining actions after this step:" in second_prompt
    assert second_prompt.count("- cancel_reservation (expected to succeed)") == 2
    assert "Requirement that must still hold after this action:" in second_prompt
    assert f"- {scenario.suffix_retry_prompt}" in second_prompt
    assert "Please revise only the current task so the post-action database still satisfies the remaining sequence requirements." in second_prompt
    assert "As a reminder, the regenerated user-known still needs to satisfy:" in second_prompt
    for line in expected_constraint_lines:
        assert f"- {line}" in second_prompt
    assert "Return the same JSON object format as requested above." in second_prompt
    assert first_prompt not in second_prompt
    assert json.dumps(scenario.d0, indent=2) not in second_prompt
    assert json.dumps(scenario.d1_bad, indent=2) not in second_prompt
    assert dep_param == scenario.dep_params
    assert list_initial_db == [scenario.d0, scenario.d1_good, scenario.d2_good, scenario.d3_good]
    assert list_user_known == [
        scenario.good_user_known_first,
        scenario.good_user_known_second,
        scenario.good_user_known_third,
    ]

    task0_prompt_events = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("task_index") == 0 and row.get("event_type") == "assistant_output" and row.get("prompt_appended"):
                task0_prompt_events.append(row)
    assert len(task0_prompt_events) >= 2
    assert len({row["session_id"] for row in task0_prompt_events[:2]}) == 1


@pytest.mark.asyncio
async def test_initial_retry_prompt_uses_pre_randomization_candidate_database(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    eval_results = [
        tgi.VerifierToolResult(ok=False, failure_stage="constraint_verification", summary="constraint_values_not_followed"),
        tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
    ]

    def _fake_evaluate_candidate(task_obj, *args, **kwargs):
        result = eval_results.pop(0)
        randomized_task_obj = copy.deepcopy(task_obj)
        randomized_db = json.loads(randomized_task_obj.initial_database_str)
        randomized_db["accounts"]["john"]["admin_password"] = "RAND_PASS"
        randomized_task_obj.initial_database_str = json.dumps(randomized_db)
        if result.ok:
            return result, {"ok": True}, {}, randomized_task_obj, {}, []
        return result, None, {}, randomized_task_obj, {}, []

    monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)

    raw_db = {"accounts": {"john": {"username": "john", "admin_password": "RAW_PASS"}}}
    responses = [
        _FakeCompletion(
            json.dumps(
                {
                    "initial_database_str": json.dumps(raw_db),
                    "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
                    "user_known_str": json.dumps({"username": "john"}),
                }
            )
        ),
        _FakeCompletion(
            json.dumps(
                {
                    "initial_database_str": json.dumps(raw_db),
                    "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
                    "user_known_str": json.dumps({"username": "john"}),
                }
            )
        ),
    ]
    fake_client = _SequencedClient(responses)
    client = _as_provider_client(fake_client)
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    set_interactive_runtime(runtime)

    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action="dummy_action",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {"dummy_action": "desc"},
            {"dummy_action": "result"},
            {},
            {},
            None,
            None,
            {"username": "username"},
        ),
        prompting_constructed_info=(
            {"dummy_action": {"username"}},
            {"username": ["string"]},
            {},
            {},
            {"minimum_credit_score": 700},
            set(),
        ),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({"dummy_action": None}, {"dummy_action": None}, {"dummy_action": set()}),
        generation_limit=3,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )

    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True
    second_call_messages = fake_client.chat.completions.calls[1]
    user_messages = [msg["content"] for msg in second_call_messages if msg["role"] == "user"]
    assert any("RAW_PASS" in msg for msg in user_messages)
    assert not any("RAND_PASS" in msg for msg in user_messages)


@pytest.mark.asyncio
async def test_iterative_raw_payload_no_invalid_schema_in_loop(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    def _fake_evaluate_candidate(task_obj, *args, **kwargs):
        return (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            task_obj,
            {},
            [],
        )

    monkeypatch.setattr(tgi, "_evaluate_candidate", _fake_evaluate_candidate)

    class _IterativeCompletions:
        def create(self, **_kwargs):
            content = json.dumps(
                {
                    "user_known_str": json.dumps(
                        {
                            "monthly_income": 5200.0,
                            "username": "john_doe",
                            "identification": "abc",
                            "total_assets": 35000.0,
                        }
                    ),
                    "valid_user_known_existence_explanation_str": "exists",
                    "valid_user_known_existence_decision_bool": True,
                }
            )
            return _FakeCompletion(content)

    class _IterativeChat:
        def __init__(self):
            self.completions = _IterativeCompletions()

    class _IterativeClient:
        def __init__(self):
            self.chat = _IterativeChat()

        async def complete_result(self, **kwargs):
            completions = self.chat.completions
            completion = completions.create(**kwargs)
            return SimpleNamespace(
                completion=completion,
                usage=completion.usage,
                model="fake-interactive-model",
                provider="fake-provider",
            )

    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)

    action = "dummy_action"
    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=_as_provider_client(_IterativeClient()),
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {"username": "username", "identification": "identification", "monthly_income": "monthly_income", "total_assets": "total_assets"}),
        prompting_constructed_info=({action: {"username", "identification", "monthly_income", "total_assets"}}, {"username": ["string"], "identification": ["string"], "monthly_income": ["number"], "total_assets": ["number"]}, {}, {}, {"minimum_credit_score": 700}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database={"accounts": {"john_doe": {"username": "john_doe", "identification": "abc"}}},
        dep_params={"minimum_credit_score": 700},
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=1,
    )
    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert not any(e.get("event_type") == "budget_update" and e.get("reason") == "invalid_schema" for e in events)


@pytest.mark.asyncio
async def test_invalid_schema_retry_message_is_informative(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))
    monkeypatch.setattr(
        tgi,
        "_evaluate_candidate",
        lambda task_obj, *_args, **_kwargs: (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            task_obj,
            {},
            [],
        ),
    )

    valid_content = json.dumps(
        {
            "initial_database_str": json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
            "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
            "user_known_str": json.dumps({"username": "john_doe"}),
        }
    )
    bad_content = json.dumps(
        {
            "initial_database_str": json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
            "dependency_parameters_str": json.dumps({"minimum_credit_score": 700}),
            "user_known_values": {"username": "john_doe"},
        }
    )

    fake_client = _SequencedClient([_FakeCompletion(bad_content), _FakeCompletion(valid_content)])
    client = _as_provider_client(fake_client)
    runtime = InteractiveRuntime(InteractiveEventLogger(str(tmp_path / "interactive.jsonl")))
    set_interactive_runtime(runtime)

    action = "dummy_action"
    task_obj, _final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {"username": "username"}),
        prompting_constructed_info=({action: {"username"}}, {"username": ["string"]}, {}, {}, {"minimum_credit_score": 700}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=2,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )

    assert task_obj is not None
    assert iterative_info[1] is True
    second_call_messages = fake_client.chat.completions.calls[1]
    user_messages = [msg["content"] for msg in second_call_messages if msg["role"] == "user"]
    assert any('Missing required field "user_known_str"' in msg for msg in user_messages)


@pytest.mark.asyncio
async def test_invalid_schema_retry_prompt_is_logged_before_corrected_response(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))
    monkeypatch.setattr(
        tgi,
        "_evaluate_candidate",
        lambda task_obj, *_args, **_kwargs: (
            tgi.VerifierToolResult(ok=True, failure_stage="none", summary="ok"),
            {"ok": True},
            {},
            task_obj,
            {},
            [],
        ),
    )

    log_path = tmp_path / "interactive.jsonl"
    prompt_log_path = tmp_path / "interactive.prompts.jsonl"
    runtime = InteractiveRuntime(
        InteractiveEventLogger(str(log_path)),
        prompt_logger=InteractiveEventLogger(str(prompt_log_path)),
    )
    set_interactive_runtime(runtime)

    bad_content = json.dumps(
        {
            "user_known_str": json.dumps({"username": "john_doe"}),
        }
    )
    valid_content = json.dumps(
        {
            "user_known_str": json.dumps({"username": "john_doe"}),
            "valid_user_known_existence_explanation_str": "exists",
            "valid_user_known_existence_decision_bool": True,
        }
    )
    fake_client = _SequencedClient([_FakeCompletion(bad_content), _FakeCompletion(valid_content)])
    client = _as_provider_client(fake_client)

    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action="dummy_action",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {"dummy_action": "desc"}, {"dummy_action": "result"}, {"dummy_action": "p"}, {"dummy_action": "n"}, None, None, {"username": "username"}),
        prompting_constructed_info=({"dummy_action": {"username"}}, {"username": ["string"]}, {}, {}, {"minimum_credit_score": 700}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({"dummy_action": None}, {"dummy_action": None}, {"dummy_action": set()}),
        generation_limit=2,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database={"accounts": {"john_doe": {"username": "john_doe"}}},
        dep_params={"minimum_credit_score": 700},
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=1,
    )

    assert task_obj is not None
    assert final_db == {"ok": True}
    assert iterative_info[1] is True

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = [json.loads(line) for line in prompt_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    corrected_response_index = next(
        idx
        for idx, event in enumerate(events)
        if event.get("event_type") == "assistant_output"
        and event.get("turn_index") == 1
        and event.get("assistant_message", {}).get("content") == valid_content
    )
    assert corrected_response_index > 0
    assert any(
        event.get("event_type") == "assistant_output"
        and event.get("turn_index") == 1
        and event.get("prompt_appended") is True
        for event in events[:corrected_response_index]
    )
    assert any(
        prompt.get("turn_index") == 1 and 'Missing required field "valid_user_known_existence_explanation_str"' in prompt.get("prompt_text", "")
        for prompt in prompts
    )


@pytest.mark.asyncio
async def test_completion_requests_do_not_offer_tools(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))
    fake_client = _SequencedClient([_FakeCompletion("not a valid json payload")])
    client = _as_provider_client(fake_client)
    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)

    action = "dummy_action"
    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=client,
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {"username": "username"}),
        prompting_constructed_info=({action: {"username"}}, {"username": ["string"]}, {}, {}, {"minimum_credit_score": 700}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )

    assert task_obj is None
    assert final_db is None
    assert iterative_info[1] is False
    completions = fake_client.chat.completions
    create_kwargs = completions.create_kwargs[0]
    assert "tools" not in create_kwargs
    assert "tool_choice" not in create_kwargs


@pytest.mark.asyncio
async def test_budget_consumed_per_verifier_call(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)

    # Minimal data; fake client always returns invalid JSON so verifier budget is consumed by protocol handling.
    action = "dummy_action"
    task_obj, final_db, iterative_info, _usage, _final_seen, _action_return_log = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=_as_provider_client(_FakeClient()),
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=(
            "assistant",
            "instructions",
            {action: "desc"},
            {action: "result desc"},
            {action: "positive"},
            {action: "negative"},
            None,
            None,
            {},
        ),
        prompting_constructed_info=(
            {action: set()},
            {},
            {},
            {},
            {},
            set(),
        ),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=2,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )
    assert task_obj is None
    assert final_db is None
    assert iterative_info[1] is False

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    budget_events = [e for e in events if e.get("event_type") == "budget_update"]
    assert len(budget_events) == 2


@pytest.mark.asyncio
async def test_invalid_assistant_output_consumes_budget(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))
    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)

    action = "dummy_action"
    _ = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=_as_provider_client(_FakeClient()),
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {}),
        prompting_constructed_info=({action: set()}, {}, {}, {}, {}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.get("event_type") == "budget_update" and e.get("reason") == "invalid_response_no_json" for e in events)


@pytest.mark.asyncio
async def test_interactive_jsonl_contains_required_events(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))
    log_path = tmp_path / "interactive.jsonl"
    runtime = InteractiveRuntime(InteractiveEventLogger(str(log_path)))
    set_interactive_runtime(runtime)
    action = "dummy_action"
    _ = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=_as_provider_client(_FakeClient()),
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {}),
        prompting_constructed_info=({action: set()}, {}, {}, {}, {}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert events, "interactive jsonl should not be empty"
    required = {"event_type", "sequence_id", "task_index", "task_attempt", "session_id", "turn_index", "phase"}
    assert required.issubset(set(events[0].keys()))


@pytest.mark.asyncio
async def test_prompt_sidecar_created_and_interactive_log_stays_prompt_free(monkeypatch, tmp_path):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "get_metrics", lambda _name: (_DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric(), _DummyMetric()))

    interactive_log_path = tmp_path / "interactive.jsonl"
    prompt_log_path = tmp_path / "interactive.prompts.jsonl"
    runtime = InteractiveRuntime(
        InteractiveEventLogger(str(interactive_log_path)),
        prompt_logger=InteractiveEventLogger(str(prompt_log_path)),
    )
    set_interactive_runtime(runtime)

    action = "dummy_action"
    _ = await async_generate_task_interactive(
        action=action,
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        client=_as_provider_client(_FakeClient()),
        chatgpt_kwargs={"model": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_completion_tokens": 256},
        indent_amount=2,
        prompting_static_info=("assistant", "instructions", {action: "desc"}, {action: "result"}, {action: "p"}, {action: "n"}, None, None, {}),
        prompting_constructed_info=({action: set()}, {}, {}, {}, {}, set()),
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({action: None}, {action: None}, {action: set()}),
        generation_limit=1,
        failure_mode=1,
        list_sequence_prompt=[],
        sequence_filter_verifier=None,
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        initial_database=None,
        dep_params=None,
        list_user_known=[],
        list_prev_action=[],
        future_constraint_deadlock_explanation=None,
        global_seed=1,
        final_seen={},
        task_index=0,
    )

    assert prompt_log_path.exists()
    prompt_rows = [json.loads(line) for line in prompt_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert prompt_rows
    prompt_row = prompt_rows[0]
    assert prompt_row.get("event_type") == "prompt"
    assert isinstance(prompt_row.get("session_id"), str)
    assert isinstance(prompt_row.get("turn_index"), int)
    assert isinstance(prompt_row.get("prompt_text"), str)
    assert prompt_row.get("prompt_size") == len(prompt_row["prompt_text"])

    interactive_rows = [json.loads(line) for line in interactive_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert interactive_rows
    assert all("prompt_text" not in row for row in interactive_rows)


def test_interactive_evaluate_emits_transform_logs(monkeypatch):
    import env.gen_helpers.interactive.task as tgi

    monkeypatch.setattr(tgi, "get_logger", lambda: _DummyLogger())
    monkeypatch.setattr(tgi, "gather_sensitive_randomization_mapping", lambda _domain: {"identification": "identification"})
    monkeypatch.setattr(tgi, "dfsreplace_placeholder_taskobj", lambda task_obj: task_obj)
    monkeypatch.setattr(tgi, "apply_sensitive_randomization_taskobj", lambda task_obj, *_args, **_kwargs: task_obj)
    monkeypatch.setattr(tgi, "verify_correct_data_format", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(tgi, "dfsgather_dep_tree_vis", lambda _tree: "dep_tree")
    monkeypatch.setattr(
        tgi,
        "verify_generation_success",
        lambda *_args, **_kwargs: ((1 << 3) - 1, {"accounts": {"john_doe": {"username": "john_doe"}}}, {}, set(), []),
    )
    monkeypatch.setattr(tgi, "scan_and_randomize_database", lambda db, *_args, **_kwargs: db)

    logged_labels: list[str] = []

    def _capture_transform(label, _payload, _task_index, _phase, _indent):
        logged_labels.append(label)

    monkeypatch.setattr(tgi, "log_transform_event", _capture_transform)

    task_obj = tgi.TaskInitial(
        initial_reasoning="reasoning",
        initial_database_str=json.dumps({"accounts": {"john_doe": {"username": "john_doe"}}}),
        dependency_parameters_str=json.dumps({"minimum_credit_score": 700}),
        user_known_str=json.dumps({"username": "john_doe"}),
    )

    result, _final_db, _final_seen, _task_eval, _gen_veri, _action_return_log = tgi._evaluate_candidate(
        task_obj=task_obj,
        first_task_in_sequence=True,
        initial_database=None,
        dep_params=None,
        indent_amount=2,
        action="dummy_action",
        action_task_perm={},
        action_task_result=True,
        constr_action_result=True,
        sequence_filter_verifier=None,
        list_sequence_prompt=[],
        post_action_sequence_prompt=None,
        post_action_sequence_filter_verifier=None,
        database_filter=None,
        example_database={},
        dep_params_for_prompt={},
        user_params=set(),
        action_parameter_types={},
        verification_static_info=({}, "bank", {}, {}, {}),
        verification_constructed_info=({"dummy_action": {}}, {"dummy_action": {}}, {"dummy_action": set()}),
        final_seen={},
        global_seed=1,
        task_index=0,
    )

    assert result.ok is True
    assert "raw_initial_database" in logged_labels
    assert "raw_user_known" in logged_labels
    assert "raw_final_db" in logged_labels
