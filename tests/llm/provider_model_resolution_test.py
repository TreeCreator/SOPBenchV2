from llm.providers.provider_base import (
    ProviderBackedHandler,
    provider_login_key,
)


def test_handler_resolves_api_model_info_with_login_values():
    handler = ProviderBackedHandler()
    handler._init_provider_state(
        "minimax-m2.5",
        logins={
            provider_login_key("fireworks"): {
                "account": "rlvr",
            },
        },
        serving_mode="deployment",
        api_model_info={"deployment_id": "jgp5sqs5"},
    )

    assert handler.api_model_name == "accounts/rlvr/deployments/jgp5sqs5"
    assert handler.model_name_huggingface == handler.api_model_name
