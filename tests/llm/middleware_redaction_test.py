from llm.helpers.middleware_redaction import build_default_redaction_policy, redact_llm_hook_event, redact_payload
from llm.helpers.types import LLMHookEvent, LLMRequest, RedactionPolicy
from llm.providers.provider_base import provider_api_key


def test_redact_payload_redacts_sensitive_keys_without_mutating_original():
    openai_key = provider_api_key("openai")
    payload = {
        openai_key: "sk-abcdefghijklmnopqrstuvwxyz",
        "nested": {"password": "secret-password"},
    }
    redacted, report = redact_payload(payload)
    assert payload[openai_key] == "sk-abcdefghijklmnopqrstuvwxyz"
    assert redacted[openai_key] == "[REDACTED]"
    assert redacted["nested"]["password"] == "[REDACTED]"
    assert report.redacted is True
    assert report.redaction_count == 2
    assert openai_key in report.redacted_paths
    assert "nested.password" in report.redacted_paths

def test_redact_payload_applies_string_patterns_and_preserves_shape():
    payload = {
        "messages": [
            {"role": "user", "content": "email me at user@example.com"},
            {"role": "user", "content": "ssn 123-45-6789 and token Bearer abcdefghijklmnop"},
        ]
    }
    redacted, report = redact_payload(payload)
    assert redacted["messages"][0]["role"] == "user"
    assert redacted["messages"][0]["content"] == "email me at [REDACTED]"
    assert redacted["messages"][1]["content"] == "ssn [REDACTED] and token [REDACTED]"
    assert report.redaction_count == 3

def test_redact_payload_applies_path_rules_with_wildcards():
    policy = build_default_redaction_policy(redacted_paths=[("messages", "*", "content")])
    payload = {
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "private prompt"},
        ],
        "safe": "visible",
    }
    redacted, report = redact_payload(payload, policy)
    assert redacted["messages"][0]["content"] == "[REDACTED]"
    assert redacted["messages"][1]["content"] == "[REDACTED]"
    assert redacted["safe"] == "visible"
    assert report.redaction_count == 2

def test_redact_payload_truncates_long_strings_after_redaction():
    policy = RedactionPolicy(max_string_length=10, string_patterns={"email": r"\b\S+@\S+\.\S+\b"})
    redacted, report = redact_payload({"content": "email user@example.com and lots more text"}, policy)
    assert redacted["content"] == "email [RED [truncated]"
    assert report.redaction_count == 1
    assert report.truncated_count == 1
    assert report.truncated_paths == ["content"]

def test_redact_llm_hook_event_redacts_dataclass_request_and_adds_metadata():
    event = LLMHookEvent(
        name="request_start",
        handler="handler",
        request=LLMRequest(
            messages=[{"role": "user", "content": "call me at 555-123-4567"}],
            params={"api_key": "sk-abcdefghijklmnopqrstuvwxyz"},
        ),
    )
    redacted, report = redact_llm_hook_event(event)
    event_request = event.request
    assert event_request is not None
    assert event_request.params["api_key"] == "sk-abcdefghijklmnopqrstuvwxyz"
    redacted_request = redacted.request
    assert redacted_request is not None
    assert redacted_request.params["api_key"] == "[REDACTED]"
    assert redacted_request.messages is not None
    assert redacted_request.messages[0]["content"] == "call me at [REDACTED]"
    assert redacted.metadata["redacted"] is True
    assert redacted.metadata["redaction_count"] == report.redaction_count
    assert "request.params.api_key" in redacted.metadata["redacted_paths"]
