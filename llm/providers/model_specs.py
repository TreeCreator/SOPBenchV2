"""Model/provider specifications for the generic LLM handler."""

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from llm.providers.constants import (
    OPENAI_MODELS,
    ANTHROPIC_MODELS,
    GEMINI_MODELS,
    FIREWORKS_MODELS,
    FIREWORKS_MODELS_DEPLOYMENT,
    OSS_MODELS,
    FUNCTION_CALLING_MODELS,
)

ProviderName: TypeAlias = Literal["openai", "anthropic", "gemini", "fireworks", "vllm"]
ServingMode: TypeAlias = Literal["serverless", "deployment"]
InferenceMode: TypeAlias = Literal["chat", "reasoning", "text"]
CompletionMode: TypeAlias = Literal["auto", "chat", "reasoning", "text"]
ReasoningEffort: TypeAlias = Literal["low", "medium", "high"]
TokenParamName: TypeAlias = Literal["max_tokens", "max_completion_tokens"]
ThinkingContentParser: TypeAlias = Literal["think_tags"]

DEFAULT_PROVIDER: ProviderName = "openai"
OPENAI_COMPATIBLE_BACKENDS: frozenset[ProviderName] = frozenset({"openai", "fireworks", "vllm"})
EMULATED_BACKENDS: frozenset[ProviderName] = frozenset({"anthropic", "gemini"})
EMULATED_BACKENDS_WITH_INTERNAL_RETRY: frozenset[ProviderName] = frozenset({"anthropic", "gemini"})
CHAT_MESSAGE_CLEANUP_BACKENDS: frozenset[ProviderName] = frozenset({"openai", "gemini", "fireworks", "vllm"})
OPENAI_RESPONSES_MODEL_PREFIXES = ("o1", "o3", "o4")
REASONING_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})
_ANTHROPIC_THINKING_BUDGET_TOKENS = 10000


"""Model request policies"""

SystemMessagePolicy: TypeAlias = Literal["preserve", "convert_nonleading_to_user"]
_MISSING_USER_MESSAGE_CONTENT = "Please do as the system instructs."
_TERMINAL_USER_MESSAGE_CONTENT = (
    "Continue from the conversation state above. "
    "If you need to use a tool, call it. Otherwise, provide the next response."
)

def _message_role(message: Any) -> str | None:
    if isinstance(message, Mapping): return message.get("role")
    return getattr(message, "role", None)

def _set_message_role(message: Any, role: str) -> None:
    if isinstance(message, dict):
        message["role"] = role
        return
    if hasattr(message, "role"):
        message.role = role
        return
    raise ValueError(f"Cannot set a role on message type {type(message)}.")

@dataclass(frozen=True)
class RequestParamPolicy:
    """Immutable parameter mutations that can be composed without changing caller input."""
    forced_params: Mapping[str, Any] = field(default_factory=dict)
    omitted_params: frozenset[str] = frozenset()
    minimum_params: Mapping[str, int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        conflicting_params = (set(self.forced_params) | set(self.minimum_params)) & set(self.omitted_params)
        if conflicting_params: raise ValueError(f"Request parameters cannot be configured and omitted: {sorted(conflicting_params)}")

    def merge(self, override: "RequestParamPolicy") -> "RequestParamPolicy":
        forced_params = copy.deepcopy(dict(self.forced_params))
        forced_params.update(copy.deepcopy(dict(override.forced_params)))
        minimum_params = copy.deepcopy(dict(self.minimum_params))
        minimum_params.update(copy.deepcopy(dict(override.minimum_params)))
        omitted_params = set(self.omitted_params) | set(override.omitted_params)
        omitted_params.difference_update(override.forced_params)
        omitted_params.difference_update(override.minimum_params)
        for param_name in override.omitted_params:
            forced_params.pop(param_name, None)
            minimum_params.pop(param_name, None)
        return RequestParamPolicy(
            forced_params=forced_params,
            omitted_params=frozenset(omitted_params),
            minimum_params=minimum_params,
        )

    def apply_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
        configured_params = copy.deepcopy(dict(params))
        for param_name in self.omitted_params: configured_params.pop(param_name, None)
        for param_name, minimum_value in self.minimum_params.items():
            if configured_params.get(param_name) is None or configured_params[param_name] < minimum_value: configured_params[param_name] = minimum_value
        configured_params.update(copy.deepcopy(dict(self.forced_params)))
        return configured_params

    def parameter_names(self) -> frozenset[str]:
        return frozenset(set(self.forced_params) | set(self.minimum_params))

@dataclass(frozen=True)
class ModelRequestPolicy:
    """Model request rules with mode-specific parameter rules applied after common rules."""
    forced_params: Mapping[str, Any] = field(default_factory=dict)
    omitted_params: frozenset[str] = frozenset()
    minimum_params: Mapping[str, int | float] = field(default_factory=dict)
    params_by_mode: Mapping[InferenceMode, RequestParamPolicy] = field(default_factory=dict)
    system_messages: SystemMessagePolicy | None = None
    allowed_terminal_roles: frozenset[str] | None = None
    terminal_role_ignored_roles: frozenset[str] = frozenset()
    missing_user_content: str | None = None
    terminal_user_content: str | None = None
    removed_tool_function_fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        self._param_policy()
        if self.allowed_terminal_roles == frozenset(): raise ValueError("allowed_terminal_roles cannot be empty.")

    def _param_policy(self) -> RequestParamPolicy:
        return RequestParamPolicy(
            forced_params=self.forced_params,
            omitted_params=self.omitted_params,
            minimum_params=self.minimum_params,
        )

    def merge(self, override: "ModelRequestPolicy") -> "ModelRequestPolicy":
        param_policy = self._param_policy().merge(override._param_policy())
        params_by_mode = copy.deepcopy(dict(self.params_by_mode))
        for mode, mode_policy in override.params_by_mode.items():
            params_by_mode[mode] = params_by_mode.get(mode, RequestParamPolicy()).merge(mode_policy)
        return ModelRequestPolicy(
            forced_params=param_policy.forced_params,
            omitted_params=param_policy.omitted_params,
            minimum_params=param_policy.minimum_params,
            params_by_mode=params_by_mode,
            system_messages=override.system_messages if override.system_messages is not None else self.system_messages,
            allowed_terminal_roles=override.allowed_terminal_roles if override.allowed_terminal_roles is not None else self.allowed_terminal_roles,
            terminal_role_ignored_roles=self.terminal_role_ignored_roles | override.terminal_role_ignored_roles,
            missing_user_content=override.missing_user_content if override.missing_user_content is not None else self.missing_user_content,
            terminal_user_content=override.terminal_user_content if override.terminal_user_content is not None else self.terminal_user_content,
            removed_tool_function_fields=self.removed_tool_function_fields | override.removed_tool_function_fields,
        )

    def apply_params(self, params: Mapping[str, Any], *, mode: InferenceMode | None = None) -> dict[str, Any]:
        configured_params = self._param_policy().apply_params(params)
        if mode is not None and mode in self.params_by_mode: configured_params = self.params_by_mode[mode].apply_params(configured_params)
        return configured_params

    def parameter_names(self, *, mode: InferenceMode | None = None) -> frozenset[str]:
        parameter_names = set(self._param_policy().parameter_names())
        if mode is not None and mode in self.params_by_mode:
            mode_policy = self.params_by_mode[mode]
            parameter_names.difference_update(mode_policy.omitted_params)
            parameter_names.update(mode_policy.parameter_names())
        return frozenset(parameter_names)

    def apply_messages(self, messages: list[Any]) -> list[Any]:
        configured_messages = copy.deepcopy(messages)
        if self.system_messages == "convert_nonleading_to_user":
            for index, message in enumerate(configured_messages):
                if index > 0 and _message_role(message) == "system": _set_message_role(message, "user")
        terminal_message = next((
            message
            for message in reversed(configured_messages)
            if _message_role(message) not in self.terminal_role_ignored_roles
        ), None)
        if self.allowed_terminal_roles is not None and (terminal_message is None or _message_role(terminal_message) not in self.allowed_terminal_roles):
            has_user_message = any(_message_role(message) == "user" for message in configured_messages)
            content = self.terminal_user_content or _TERMINAL_USER_MESSAGE_CONTENT if has_user_message else self.missing_user_content or _MISSING_USER_MESSAGE_CONTENT
            configured_messages.append({"role": "user", "content": content})
        return configured_messages

    def apply_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if tools is None: return None
        configured_tools = copy.deepcopy(tools)
        for tool in configured_tools:
            function = tool.get("function")
            if not isinstance(function, dict): continue
            for field_name in self.removed_tool_function_fields: function.pop(field_name, None)
        return configured_tools

    def prepare_request(self, request: Mapping[str, Any], *, mode: InferenceMode) -> dict[str, Any]:
        configured_request = self.apply_params(request, mode=mode)
        if mode == "chat" and "messages" in configured_request: configured_request["messages"] = self.apply_messages(configured_request["messages"])
        if mode == "chat" and "tools" in configured_request: configured_request["tools"] = self.apply_tools(configured_request["tools"])
        return configured_request

DEFAULT_MODEL_REQUEST_POLICY = ModelRequestPolicy()
PROVIDER_REQUEST_POLICIES: dict[ProviderName, ModelRequestPolicy] = {
    "anthropic": ModelRequestPolicy(
        omitted_params=frozenset({"top_p"}),
        allowed_terminal_roles=frozenset({"user", "tool"}),
        terminal_role_ignored_roles=frozenset({"system"}),
    ),
    "fireworks": ModelRequestPolicy(removed_tool_function_fields=frozenset({"strict"})),
}
MODEL_REQUEST_POLICIES_BY_FAMILY: tuple[tuple[str, ModelRequestPolicy], ...] = (
    ("gpt-5", ModelRequestPolicy(forced_params={"temperature": 1.0}, omitted_params=frozenset({"top_p"}))),
    ("qwen*", ModelRequestPolicy(
        system_messages="convert_nonleading_to_user",
        allowed_terminal_roles=frozenset({"user", "tool"}),
    )),
)
MODEL_REQUEST_POLICIES_BY_EXACT_MODEL: dict[str, ModelRequestPolicy] = {}

def _is_model_family(model_name: str, family_name: str) -> bool:
    if family_name.endswith("*"): return model_name.startswith(family_name.removesuffix("*"))
    return model_name == family_name or model_name.startswith((f"{family_name}.", f"{family_name}-"))

def _reasoning_effort_for_model(model_name: str) -> ReasoningEffort:
    suffix = model_name.rpartition("-")[2]
    if suffix in REASONING_EFFORTS: return suffix # type: ignore[return-value]
    return "medium"

def _openai_responses_request_policy(model_name: str) -> ModelRequestPolicy:
    return ModelRequestPolicy(params_by_mode={
        "reasoning": RequestParamPolicy(
            forced_params={"reasoning_effort": _reasoning_effort_for_model(model_name)},
            minimum_params={"max_tokens": 2048},
        ),
    })

def _anthropic_thinking_request_policy() -> ModelRequestPolicy:
    return ModelRequestPolicy(forced_params={
        "temperature": 1.0,
        "reasoning_budget_tokens": _ANTHROPIC_THINKING_BUDGET_TOKENS,
    })

def get_model_request_policy(model_name: str, provider: ProviderName = DEFAULT_PROVIDER) -> ModelRequestPolicy:
    request_policy = DEFAULT_MODEL_REQUEST_POLICY.merge(PROVIDER_REQUEST_POLICIES.get(provider, DEFAULT_MODEL_REQUEST_POLICY))
    if provider == "openai" and uses_responses_api(model_name): request_policy = request_policy.merge(_openai_responses_request_policy(model_name))
    if provider == "anthropic" and model_name.endswith("-thinking"): request_policy = request_policy.merge(_anthropic_thinking_request_policy())
    matching_policies = [
        (family_name, family_policy)
        for family_name, family_policy in MODEL_REQUEST_POLICIES_BY_FAMILY
        if _is_model_family(model_name, family_name)
    ]
    if matching_policies: request_policy = request_policy.merge(max(matching_policies, key=lambda item: len(item[0].removesuffix("*")))[1])
    if model_name in MODEL_REQUEST_POLICIES_BY_EXACT_MODEL: request_policy = request_policy.merge(MODEL_REQUEST_POLICIES_BY_EXACT_MODEL[model_name])
    return request_policy


"""Model response policies"""

@dataclass(frozen=True)
class ModelResponsePolicy:
    """Model-specific normalization applied to provider completion content."""
    thinking_content_parser: ThinkingContentParser | None = None

DEFAULT_MODEL_RESPONSE_POLICY = ModelResponsePolicy()
MODEL_RESPONSE_POLICIES_BY_FAMILY: tuple[tuple[str, ModelResponsePolicy], ...] = (
    ("qwen3", ModelResponsePolicy(thinking_content_parser="think_tags")),
)
MODEL_RESPONSE_POLICIES_BY_EXACT_MODEL: dict[str, ModelResponsePolicy] = {
    "deepseek-r1": ModelResponsePolicy(thinking_content_parser="think_tags"),
}

def get_model_response_policy(model_name: str) -> ModelResponsePolicy:
    if model_name in MODEL_RESPONSE_POLICIES_BY_EXACT_MODEL: return MODEL_RESPONSE_POLICIES_BY_EXACT_MODEL[model_name]
    matching_policies = [
        (family_name, response_policy)
        for family_name, response_policy in MODEL_RESPONSE_POLICIES_BY_FAMILY
        if _is_model_family(model_name, family_name)
    ]
    if matching_policies: return max(matching_policies, key=lambda item: len(item[0]))[1]
    return DEFAULT_MODEL_RESPONSE_POLICY


"""Model specifications"""

@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    provider: ProviderName = "openai"
    api_model_name: str | None = None
    api_model_name_deployment: str | None = None
    api_version: str | None = None
    supports_responses_api: bool = False
    supports_native_tool_calling: bool | None = None
    supports_parallel_tool_calls: bool = False
    token_param_name: TokenParamName = "max_tokens"
    default_mode: InferenceMode = "chat"
    vllm_max_model_len: int | None = None
    request_policy: ModelRequestPolicy = DEFAULT_MODEL_REQUEST_POLICY
    response_policy: ModelResponsePolicy = DEFAULT_MODEL_RESPONSE_POLICY

    @property
    def resolved_api_model_name(self) -> str: return self.resolve_api_model_name()

    def prepare_request(self, request: Mapping[str, Any], *, mode: InferenceMode) -> dict[str, Any]:
        return self.request_policy.prepare_request(request, mode=mode)
    
    def resolve_api_model_name(
        self,
        serving_mode: ServingMode | str = "serverless",
        *,
        allow_serving_fallback: bool = False,
        model_values: Mapping[str, str] | None = None,
    ) -> str:
        """
        Handles the resolution of serverless and deployment API model names.
        Injects the model information directly into the API model name
        resolution in the case of a deployment.
        """
        # resolving the api model name
        if serving_mode == "serverless":
            preferred = self.api_model_name
            fallback = self.api_model_name_deployment
        elif serving_mode == "deployment":
            preferred = self.api_model_name_deployment
            fallback = self.api_model_name
        else:
            raise ValueError(f"invalid serving_mode: {serving_mode}")
        # fallback resolution
        resolved = preferred
        if resolved is None and allow_serving_fallback:
            resolved = fallback
        if resolved is None:
            target = "serverless" if serving_mode == "serverless" else "deployment"
            raise ValueError(f"{self.model_name} has no {target} target.")
        # provider information injection
        if model_values:
            resolved = resolved.format_map(model_values)
        elif "{" in resolved and "}" in resolved:
            raise ValueError(f"{self.model_name} requires model template values.")
        # return the api model name
        return resolved


def base_model_name(model_name: str) -> str:
    if model_name.endswith("-thinking"): return model_name.removesuffix("-thinking")
    base_name, _, suffix = model_name.rpartition("-")
    if base_name and suffix in REASONING_EFFORTS: return base_name
    return model_name


def uses_responses_api(model_name: str) -> bool:
    model_name = base_model_name(model_name)
    return any(_is_model_family(model_name, family_name) for family_name in OPENAI_RESPONSES_MODEL_PREFIXES)


def token_param_name_for_model(model_name: str) -> TokenParamName:
    return "max_completion_tokens" if _is_model_family(model_name, "gpt-5") else "max_tokens"


def default_model_spec(model_name: str) -> ModelSpec:
    """Default for unlisted models: OpenAI-compatible chat completions."""
    responses_api = uses_responses_api(model_name)
    return ModelSpec(
        model_name=model_name,
        provider=DEFAULT_PROVIDER,
        api_model_name=base_model_name(model_name) if responses_api else model_name,
        supports_responses_api=responses_api,
        supports_native_tool_calling=None,
        supports_parallel_tool_calls=not responses_api,
        token_param_name=token_param_name_for_model(model_name),
        default_mode="reasoning" if responses_api else "chat",
        request_policy=get_model_request_policy(model_name, DEFAULT_PROVIDER),
        response_policy=get_model_response_policy(model_name),
    )


def _known_native_tool_support(provider: ProviderName, model_name: str) -> bool:
    return base_model_name(model_name) in FUNCTION_CALLING_MODELS.get(provider, [])


def _openai_spec(model_name: str) -> ModelSpec:
    spec = default_model_spec(model_name)
    return ModelSpec(
        model_name=model_name,
        provider="openai",
        api_model_name=spec.api_model_name,
        supports_responses_api=spec.supports_responses_api,
        supports_native_tool_calling=_known_native_tool_support("openai", model_name),
        supports_parallel_tool_calls=spec.supports_parallel_tool_calls,
        token_param_name=spec.token_param_name,
        default_mode=spec.default_mode,
        request_policy=spec.request_policy,
        response_policy=spec.response_policy,
    )


def _provider_spec(
    *,
    model_name: str,
    provider: ProviderName,
    api_model_name: str | None = None,
    api_model_name_deployment: str | None = None,
    api_version: str | None = None,
    vllm_max_model_len: int | None = None,
) -> ModelSpec:
    return ModelSpec(
        model_name=model_name,
        provider=provider,
        api_model_name=api_model_name,
        api_model_name_deployment=api_model_name_deployment,
        api_version=api_version,
        supports_native_tool_calling=_known_native_tool_support(provider, model_name),
        supports_parallel_tool_calls=provider == "vllm",
        token_param_name=token_param_name_for_model(model_name),
        vllm_max_model_len=vllm_max_model_len,
        request_policy=get_model_request_policy(model_name, provider),
        response_policy=get_model_response_policy(model_name),
    )


def _build_model_specs() -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}

    def add(spec: ModelSpec) -> None:
        specs.setdefault(spec.model_name, spec)

    for model_name in OPENAI_MODELS:
        add(_openai_spec(model_name))
    for model_name in ANTHROPIC_MODELS:
        add(_provider_spec(
            model_name=model_name,
            provider="anthropic",
            api_model_name=base_model_name(model_name),
        ))
    for model_name in GEMINI_MODELS:
        add(_provider_spec(
            model_name=model_name,
            provider="gemini",
            api_model_name=model_name,
            api_version="v1beta",
        ))
    for model_name in sorted(set(FIREWORKS_MODELS) | set(FIREWORKS_MODELS_DEPLOYMENT)):
        add(_provider_spec(
            model_name=model_name,
            provider="fireworks",
            api_model_name=FIREWORKS_MODELS.get(model_name),
            api_model_name_deployment=FIREWORKS_MODELS_DEPLOYMENT.get(model_name),
        ))
    for model_name, registration in OSS_MODELS.items():
        add(_provider_spec(
            model_name=model_name,
            provider="vllm",
            api_model_name=registration.api_model_name,
            vllm_max_model_len=registration.vllm_max_model_len,
        ))
    return specs


MODEL_SPECS = _build_model_specs()


def get_model_spec(model_name: str) -> ModelSpec:
    """Return an explicit model spec, or the generic default for unlisted models."""
    return MODEL_SPECS.get(model_name, default_model_spec(model_name))
