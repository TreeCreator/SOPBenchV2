from llm.helpers.schema_keys import SWARM_KEYS
from llm.helpers.types import (
    Function,
    Choice,
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageToolCall,
    CompletionTokensDetails,
    PromptTokensDetails,
    CompletionUsage,
    LLMHookEvent,
    LLMRequest,
    LLMResult,
    LLMStructuredResult,
    StructuredOutputError,
    LLMStreamChunk,
    LLMStreamEvent,
    LLMMiddlewareHook,
    ProviderCapabilityError,
    ProviderCredentialError,
    ProviderRequestOptions,
    ProviderRequestError,
    ProviderResponseError,
)
from llm.helpers.util import ChatCompletionMessage_to_dict, _generate_random_id
from llm.providers.model_specs import (
    CHAT_MESSAGE_CLEANUP_BACKENDS,
    CompletionMode,
    EMULATED_BACKENDS_WITH_INTERNAL_RETRY,
    InferenceMode,
    ProviderName,
)
from llm.generation.adapters import LLMProviderAdapter, build_provider_adapter
from llm.helpers.memory_cache import (
    CACHE_MISS,
    GLOBAL_LOCAL_CACHE,
    GLOBAL_PROVIDER_RUNTIME_CACHE,
    LocalCache,
    ProviderRuntimeCache,
    apply_provider_prompt_cache,
    get_active_local_cache,
    local_response_cache_bypassed,
    get_active_provider_runtime_cache,
    get_provider_prompt_cache_options
)
from llm.providers.provider_base import (
    ProviderBackedHandler,
    BEDROCK_API_KEY,
    GLOBAL_LLM_RUNNER,
    build_llm_provider_clients,
    get_provider_prompt_cache_config,
    get_sdk_runtime_config,
    provider_api_key,
    validate_provider_feature
)
from llm.tool_calling.native import async_native_tool_calling
from llm.tool_calling.react import async_ReAct_tool_calling
from llm.external_references import get_logger

import atexit
import asyncio
import copy
import inspect
import json
import logging
import os
import random
import re
import requests
import signal
import subprocess
import threading
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Optional, TypeAlias

from openai import AsyncOpenAI
from openai.types.responses import (
    Response,
    ResponseInputParam,
    EasyInputMessageParam,
    FunctionToolParam
)

ToolCallMode: TypeAlias = Literal["fc", "prompt", "react", "act-only"]
_LOCAL_CACHE_HIT: ContextVar[bool] = ContextVar(
    "llm_handler_local_cache_hit",
    default=False,
)

class _PreparedTestEntry(dict[str, Any]):
    """Internal request marker preventing policy from being applied more than once."""
    def __init__(self, values: dict[str, Any], mode: InferenceMode):
        super().__init__(values)
        self.mode = mode

@dataclass(frozen=True)
class _ThinkTagParse:
    content: str
    thinking: str | None

_THINK_TAG_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)

def _parse_think_tag_content(content: str) -> _ThinkTagParse:
    """Parse complete or close-only thinking tags while preserving unparsed content exactly."""
    matches = _THINK_TAG_PATTERN.findall(content)
    if matches:
        return _ThinkTagParse(
            content=_THINK_TAG_PATTERN.sub("", content).strip(),
            thinking="\n".join(matches),
        )
    if "</think>" in content:
        parts = content.split("</think>")
        return _ThinkTagParse(content=parts[1].strip(), thinking=parts[0])
    return _ThinkTagParse(content=content, thinking=None)

class _ThinkTagStreamParser:
    """Buffer one streamed response so full and streamed tag parsing share exact semantics."""
    def __init__(self):
        self._content_parts: list[str] = []
        self._tool_chunks: list[LLMStreamChunk] = []
    def feed(self, text: str | None, *, final: bool = False) -> list[tuple[Literal["text", "thinking"], str]]:
        if text: self._content_parts.append(text)
        if not final: return []
        parsed = _parse_think_tag_content("".join(self._content_parts))
        self._content_parts = []
        segments: list[tuple[Literal["text", "thinking"], str]] = []
        if parsed.thinking is not None: segments.append(("thinking", parsed.thinking))
        if parsed.content: segments.append(("text", parsed.content))
        return segments
    def defer_tool_chunk(self, chunk: LLMStreamChunk) -> None:
        self._tool_chunks.append(chunk)
    def take_tool_chunks(self) -> list[LLMStreamChunk]:
        tool_chunks = self._tool_chunks
        self._tool_chunks = []
        return tool_chunks


def _create_openai_response_usage(response_usage: Any | None) -> CompletionUsage:
    """Normalize OpenAI Responses API usage into the shared completion shape."""
    if response_usage is None:
        return CompletionUsage(
            completion_tokens=0,
            prompt_tokens=0,
            total_tokens=0,
            completion_tokens_details=CompletionTokensDetails(),
            prompt_tokens_details=PromptTokensDetails(),
        )
    input_tokens_details = getattr(response_usage, "input_tokens_details", None)
    output_tokens_details = getattr(response_usage, "output_tokens_details", None)
    prompt_tokens = response_usage.input_tokens
    completion_tokens = response_usage.output_tokens
    return CompletionUsage(
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        completion_tokens_details=CompletionTokensDetails(
            reasoning_tokens=getattr(output_tokens_details, "reasoning_tokens", None),
        ),
        prompt_tokens_details=PromptTokensDetails(
            cached_tokens=getattr(input_tokens_details, "cached_tokens", None),
        ),
    )


"""Configuration"""

@dataclass
class LLMHandlerConfig:
    """Reusable initialization config for constructing an LLMHandler from application settings."""
    model_name: str
    serving_mode: str = "serverless"
    allow_serving_fallback: bool = False
    num_gpus: int = 1
    gpu_memory_utilization: float = 0.9
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 1024
    lora_path: str = ""
    tool_calling: bool = False
    dtype: str = "bfloat16"
    keys: dict[str, Any] | None = None
    logins: dict[str, Any] | None = None
    api_model_info: dict[str, str] | None = None
    logger: logging.Logger | None = None
    middleware_hooks: list[LLMMiddlewareHook] | None = None
    cache_enabled: bool = True
    cache: LocalCache | None = None
    cache_salt: str | None = None
    provider_cache_enabled: bool = True
    provider_cache_key: str | None = None
    provider_cache_ttl: str | None = None
    provider_cached_content: str | None = None
    provider_runtime_cache: ProviderRuntimeCache | None = None


# Global registry to keep track of all handler instances
_handler_instances = set()

def _cleanup_all_handlers():
    """Kill all registered handler processes."""
    for handler_ref in list(_handler_instances):
        handler = handler_ref()
        if handler is not None and handler.process is not None:
            try:
                handler.kill_process()
            except Exception as e:
                print(f"Error killing process: {e}")

# Register the cleanup function to be called when Python exits
atexit.register(_cleanup_all_handlers)

# Register signal handlers for common termination signals
def _signal_handler(sig, frame):
    print(f"\nReceived signal {sig}, cleaning up...")
    _cleanup_all_handlers()
    # Re-raise the signal after cleanup
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)

# Register handlers for common termination signals
signal.signal(signal.SIGINT, _signal_handler)   # Ctrl+C
signal.signal(signal.SIGTERM, _signal_handler)  # Termination request


class LLMHandler(ProviderBackedHandler):
    """
    Provider-neutral LLM handler with OpenAI-shaped completion results.
    This handler is largely async: call completion methods with `await` inside an async
    function, or use `asyncio.run(...)` from synchronous entry points.
    """
    async_client: AsyncOpenAI | None
    async_emul_client: Callable[..., Awaitable[Optional[ChatCompletion]]] | None
    backend: ProviderName
    provider: ProviderName
    adapter: LLMProviderAdapter


    """Initialization"""

    @classmethod
    def from_config(cls, config: LLMHandlerConfig) -> "LLMHandler":
        return cls(
            model_name=config.model_name,
            serving_mode=config.serving_mode,
            allow_serving_fallback=config.allow_serving_fallback,
            num_gpus=config.num_gpus,
            gpu_memory_utilization=config.gpu_memory_utilization,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            lora_path=config.lora_path,
            tool_calling=config.tool_calling,
            dtype=config.dtype,
            keys=config.keys,
            logins=config.logins,
            api_model_info=config.api_model_info,
            logger=config.logger,
            middleware_hooks=config.middleware_hooks,
            cache_enabled=config.cache_enabled,
            cache=config.cache,
            cache_salt=config.cache_salt,
            provider_cache_enabled=config.provider_cache_enabled,
            provider_cache_key=config.provider_cache_key,
            provider_cache_ttl=config.provider_cache_ttl,
            provider_cached_content=config.provider_cached_content,
            provider_runtime_cache=config.provider_runtime_cache,
        )

    def __init__(
        self,
        model_name: str,
        serving_mode: str = "serverless",
        allow_serving_fallback: bool = False,
        num_gpus: int = 1,
        gpu_memory_utilization: float = 0.9,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        lora_path: str = "",
        tool_calling: bool = False,
        dtype: str = "bfloat16",
        keys: dict[str, Any] | None = None,
        logins: dict[str, Any] | None = None,
        api_model_info: dict[str, str] | None = None,
        logger: logging.Logger | None = None,
        middleware_hooks: list[LLMMiddlewareHook] | None = None,
        cache_enabled: bool = True,
        cache: LocalCache | None = None,
        cache_salt: str | None = None,
        provider_cache_enabled: bool = True,
        provider_cache_key: str | None = None,
        provider_cache_ttl: str | None = None,
        provider_cached_content: str | None = None,
        provider_runtime_cache: ProviderRuntimeCache | None = None,
    ):
        """
        Initialize the LLM handler.
        Args:
            model_name: Name of the model to use
            serving_mode: Serving route for the model
            allow_serving_fallback: Enable model serving mode fallback between serverless and deployment
            num_gpus: Number of GPUs to use for VLLM
            gpu_memory_utilization: GPU memory utilization for VLLM
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            max_tokens: Maximum tokens to generate
            lora_path: Path to LoRA weights
            dtype: Data type for model weights
            keys: Optional API keys. Environment variables are used as fallback.
            logins: Optional provider login metadata.
        """
        self._init_provider_state(
            model_name,
            keys,
            logins,
            serving_mode=serving_mode,
            allow_serving_fallback=allow_serving_fallback,
            api_model_info=api_model_info
        )
        self.lora_path = lora_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.dtype = dtype
        self.tool_calling = tool_calling
        self.process = None
        self.async_client = None
        self.async_emul_client = None
        self.logger = logger or get_logger()
        self.middleware_hooks = list(middleware_hooks or [])
        self.cache_enabled = cache_enabled
        self.cache = cache or GLOBAL_LOCAL_CACHE
        self.cache_salt = cache_salt
        self.provider_cache_enabled = provider_cache_enabled
        self.provider_cache_key = provider_cache_key
        self.provider_cache_ttl = provider_cache_ttl
        self.provider_cached_content = provider_cached_content
        self.provider_runtime_cache = provider_runtime_cache or GLOBAL_PROVIDER_RUNTIME_CACHE
        self.retry_runner = GLOBAL_LLM_RUNNER
        self.retry_runner.logger = self.logger
        # Add this instance to the global registry
        _handler_instances.add(weakref.ref(self))
        self.logger.info(f"Using {self.backend} backend.")
        self._init_provider(num_gpus, gpu_memory_utilization)
        self.adapter = build_provider_adapter(self)
        self.logger.info(f"Initialized {self.backend} backend.")

    def _require_key(self, key: str) -> None:
        if not self._has_key(key):
            raise ProviderCredentialError(f"{self.backend} backend requires {key}.")

    def add_middleware_hook(self, hook: LLMMiddlewareHook) -> None:
        self.middleware_hooks.append(hook)

    def remove_middleware_hook(self, hook: LLMMiddlewareHook) -> None:
        self.middleware_hooks.remove(hook)

    async def _emit_hook(self, name: str, **kwargs) -> None:
        if not self.middleware_hooks: return
        event = LLMHookEvent(name=name, handler=self, **kwargs)
        for hook in tuple(self.middleware_hooks):
            result = hook(event)
            if inspect.isawaitable(result): await result

    def _unregister_handler(self) -> None:
        for handler_ref in list(_handler_instances):
            if handler_ref() is self:
                _handler_instances.remove(handler_ref)
                break

    async def close(self) -> None:
        async_client = self.async_client
        if async_client is not None:
            close = getattr(async_client, "close", None) or getattr(async_client, "aclose", None)
            if close is not None:
                result = close()
                if inspect.isawaitable(result): await result
        self.async_client = None
        self.kill_process()
        self._unregister_handler()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()

    def _require_anthropic_credentials(self) -> None:
        if self._has_key(provider_api_key("anthropic")) or self._has_key(BEDROCK_API_KEY):
            return
        raise ProviderCredentialError(f"anthropic backend requires {provider_api_key('anthropic')} or {BEDROCK_API_KEY}.")

    def _init_provider(self, num_gpus: int, gpu_memory_utilization: float) -> None:
        if self.backend == "openai":
            self._require_key(provider_api_key(self.backend))
            self._init_provider_client()
        elif self.backend == "anthropic":
            self._require_anthropic_credentials()
            self._init_provider_client()
        elif self.backend == "gemini":
            self._require_key(provider_api_key(self.backend))
            self._init_provider_client()
        elif self.backend == "fireworks":
            self._require_key(provider_api_key(self.backend))
            self._init_provider_client()
        elif self.backend == "vllm":
            self._init_vllm(num_gpus, gpu_memory_utilization)
        else:
            raise ProviderCapabilityError(f"Model {self.model_name} is not supported.")

    def supports_responses_api(self) -> bool:
        return self.model_spec.supports_responses_api

    def default_inference_mode(self) -> InferenceMode:
        return self.model_spec.default_mode

    def supports_native_tool_calling(self) -> bool:
        if self.model_spec.supports_native_tool_calling is None: return True
        return self.model_spec.supports_native_tool_calling

    def supports_parallel_tool_calls(self) -> bool:
        return self.model_spec.supports_parallel_tool_calls

    def supports(self, feature: str) -> bool:
        adapter = getattr(self, "adapter", None)
        if adapter is not None: return adapter.supports(feature)
        if feature == "chat": return True
        if feature == "text": return self.backend in ("openai", "fireworks", "vllm")
        if feature in ("reasoning", "responses_api"): return self.supports_responses_api()
        if feature == "tools": return self.supports_native_tool_calling()
        if feature == "parallel_tool_calls": return self.supports_parallel_tool_calls()
        if feature == "streaming": return self.backend in ("openai", "fireworks", "vllm")
        if feature == "json_schema": return True
        return False

    def capabilities(self) -> dict[str, bool]:
        adapter = getattr(self, "adapter", None)
        if adapter is not None: return adapter.capabilities()
        return {
            feature: self.supports(feature)
            for feature in ("chat", "text", "reasoning", "responses_api", "tools", "parallel_tool_calls", "streaming", "json_schema")
        }

    def __del__(self):
        """Destructor to ensure process is killed when object is garbage collected."""
        self.kill_process()
        self._unregister_handler()

    def _init_provider_client(self):
        clients = build_llm_provider_clients(self.backend, self.credentials, logger=self.logger)
        self.async_client = clients.async_client
        self.async_emul_client = clients.async_emul_client

    def _init_vllm(self, num_gpus: int, gpu_memory_utilization: float):
        """Initialize VLLM backend."""
        max_model_len = self.model_spec.vllm_max_model_len
        self.VLLM_PORT = random.randint(3000, 8000)
        runtime_config = get_sdk_runtime_config("vllm")
        self.async_client = AsyncOpenAI(
            base_url=f"http://localhost:{self.VLLM_PORT}/v1",
            api_key="EMPTY",
            timeout=runtime_config.timeout,
            max_retries=0,
        )
        # Prepare VLLM command
        vllm_cmd = [
            "vllm",
            "serve",
            str(self.model_name_huggingface),
            "--port", str(self.VLLM_PORT),
            "--dtype", str(self.dtype),
            "--tensor-parallel-size", str(num_gpus),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--trust-remote-code"
        ]
        if max_model_len is not None: vllm_cmd.extend(["--max-model-len", str(max_model_len)])
        # Check if LoRA is enabled  
        if self.lora_path:
            vllm_cmd.extend([
                "--enable-lora",
                "--lora-modules",
                f"sql-lora={self.lora_path}"
            ])
        # Start the server
        self.process = subprocess.Popen(
            vllm_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        # Wait for the server to start
        self._wait_for_server()


    """Process helpers"""

    def _wait_for_server(self, max_retries: int = 15, retry_delay: int = 30) -> None:
        """Wait for VLLM server to start."""
        stop_event = threading.Event()
        # Start logging threads
        if self.process:
            for pipe in [self.process.stdout, self.process.stderr]:
                thread = threading.Thread(
                    target=self._log_subprocess_output,
                    args=(pipe, stop_event)
                )
                thread.start()
        # Wait for server
        for retry in range(max_retries):
            try:
                response = requests.get(f"http://localhost:{self.VLLM_PORT}/v1/models")
                if response.status_code == 200:
                    self.logger.info("Server is ready!")
                    stop_event.set()
                    return
            except requests.exceptions.ConnectionError:
                self.logger.info(f"Server is not ready yet. Trying {retry+1} times...")
                time.sleep(retry_delay)
        raise ConnectionError(f"Server not ready after {max_retries} retries.")

    @staticmethod
    def _log_subprocess_output(pipe, stop_event):
        """Log subprocess output until stop event is set."""
        for line in iter(pipe.readline, ""):
            if stop_event.is_set():
                break
            print(line, end="")
        pipe.close()

    def kill_process(self):
        """
        Kill the server process.
        """
        process = getattr(self, "process", None)
        if process:
            try:
                process.terminate()
                # Give it a moment to terminate gracefully
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Force kill if it doesn't terminate gracefully
                    process.kill()
                    process.wait()
                self.logger.info(f"Server process for {self.model_name} terminated.")
            except Exception as e:
                self.logger.info(f"Error terminating process: {e}")
            finally:
                self.process = None


    """Completion transport and retry"""

    def _apply_provider_prompt_cache(self, params: dict[str, Any]) -> dict[str, Any]:
        config = get_provider_prompt_cache_config(self.provider)
        options = get_provider_prompt_cache_options(self, default_key=getattr(self, "cache_salt", None))
        runtime_cache = get_active_provider_runtime_cache(getattr(self, "provider_runtime_cache", None))
        if runtime_cache is not None and options.key and not options.cached_content:
            runtime_key = runtime_cache.make_key(provider=self.provider, model=self.model_name_huggingface, key=options.key)
            cached_options = runtime_cache.get(runtime_key)
            if cached_options is not CACHE_MISS:
                options = cached_options
        return apply_provider_prompt_cache(params, config, options)

    async def client_completion_no_retry(self, **chat_completion_params) -> ChatCompletion | None:
        """Single provider call, no retry. Retry is handled by client_completion."""
        chat_completion_params = self._apply_provider_prompt_cache(chat_completion_params)
        return await self.adapter.async_completion_no_retry(**chat_completion_params)

    async def client_completion(self, **chat_completion_params) -> ChatCompletion | None:
        retry_max_attempts = chat_completion_params.pop("retry_max_attempts", None)
        if self.backend in EMULATED_BACKENDS_WITH_INTERNAL_RETRY:
            return await self.retry_runner.async_limit_only(
                self.backend,
                lambda: self.client_completion_no_retry(**chat_completion_params),
            )
        return await self.retry_runner.async_call(
            self.backend,
            lambda: self.client_completion_no_retry(**chat_completion_params),
            retry_max_attempts=retry_max_attempts,
        )

    async def responses_create_no_retry(self, **kwargs):
        if self.async_client is None or not self.supports_responses_api():
            raise ProviderCapabilityError(f"{self.model_name} does not support the OpenAI Responses API path.")
        kwargs = self._apply_provider_prompt_cache(kwargs)
        return await self.async_client.responses.create(**kwargs)

    async def responses_create(self, **kwargs):
        retry_max_attempts = kwargs.pop("retry_max_attempts", None)
        return await self.retry_runner.async_call(
            self.backend,
            lambda: self.responses_create_no_retry(**kwargs),
            retry_max_attempts=retry_max_attempts,
        )


    """Completion request preparation"""

    def format_message(self, message) -> dict:
        """
        Format the message to the correct format for all chat completion API.
        """
        # convert the message to a dict
        if not isinstance(message, dict):
            message = ChatCompletionMessage_to_dict(message)
        else:
            message = copy.deepcopy(message)
        assert isinstance(message, dict), "Message must be a dict."
        # cache_control is only used in claude
        message.pop("cache_control", None)
        # remove thinking process used in claude
        message.pop("thinking", None)
        message.pop("thinking_signature", None)
        # openai format does not have tool_name
        if message[SWARM_KEYS.ROLE] == "tool":
            message.pop("tool_name", None)
        if message[SWARM_KEYS.ROLE] == "user":
            message.pop("sender", None)
            message.pop(SWARM_KEYS.TOOL_CALLS, None)
        # remove the sender field
        message.pop("sender", None)
        message.pop("response_id", None)
        # remove the unneeded fields for non-openai format messages
        if self.backend != "openai" and message[SWARM_KEYS.ROLE] == "assistant":
            message.pop("function_call", None)
            message.pop("refusal", None)
            message.pop("audio", None)
        return message

    def _coerce_completion_mode(self, mode: str) -> CompletionMode:
        if mode == "auto": return "auto"
        if mode == "chat": return "chat"
        if mode == "reasoning": return "reasoning"
        if mode == "text": return "text"
        raise ProviderRequestError(f"Mode {mode} is not supported.")

    def _coerce_tool_call_mode(self, tool_call_mode: str) -> ToolCallMode:
        if tool_call_mode == "fc": return "fc"
        if tool_call_mode == "prompt": return "prompt"
        if tool_call_mode == "react": return "react"
        if tool_call_mode == "act-only": return "act-only"
        raise ProviderRequestError(f"Tool call mode {tool_call_mode} is not supported.")

    def _validate_completion_request(
        self,
        request: LLMRequest,
        resolved_mode: CompletionMode,
        tool_call_mode: ToolCallMode,
    ) -> None:
        if resolved_mode == "chat":
            validate_provider_feature(self.supports, "chat", f"{self.model_name} chat completion")
        elif resolved_mode == "reasoning":
            validate_provider_feature(self.supports, "reasoning", f"{self.model_name} reasoning completion")
        elif resolved_mode == "text":
            validate_provider_feature(self.supports, "text", f"{self.model_name} text completion")
        if request.tools and tool_call_mode == "fc":
            validate_provider_feature(self.supports, "tools", f"{self.model_name} native tool call")

    def _prepare_test_entry(self, test_entry: dict, *, mode: InferenceMode) -> dict:
        """Return a copy normalized by model policy and backend cleanup before caching or dispatch."""
        if isinstance(test_entry, _PreparedTestEntry):
            if test_entry.mode != mode: raise ProviderRequestError(f"Prepared request mode {test_entry.mode} cannot be reused as {mode}.")
            return test_entry
        if mode == "reasoning": defaults = {"max_tokens": getattr(self, "max_tokens", 1024)}
        elif mode == "chat":
            defaults = {
                "temperature": getattr(self, "temperature", 1.0),
                "top_p": getattr(self, "top_p", 1.0),
                "max_tokens": getattr(self, "max_tokens", 1024),
                "n": 1,
                "logprobs": False,
                "stop": None,
            }
        else:
            defaults = {
                "temperature": getattr(self, "temperature", 1.0),
                "top_p": getattr(self, "top_p", 1.0),
                "max_tokens": getattr(self, "max_tokens", 1024),
                "n": 1,
                "logprobs": False,
            }
        test_entry = {**defaults, **test_entry}
        if mode == "chat" and test_entry.get("tools") and self.supports_parallel_tool_calls(): test_entry.setdefault("parallel_tool_calls", False)
        if self.model_spec.api_version is None: test_entry.pop("api_version", None)
        else: test_entry["api_version"] = self.model_spec.api_version
        configured_entry = self.model_spec.prepare_request(test_entry, mode=mode)
        if mode == "chat" and self.backend in CHAT_MESSAGE_CLEANUP_BACKENDS:
            configured_entry["messages"] = [self.format_message(message) for message in configured_entry["messages"]]
        return _PreparedTestEntry(configured_entry, mode)


    """Completion request serialization"""

    def _completion_request_params(
        self,
        test_entry: dict,
        *,
        mode: InferenceMode,
        standard_params: tuple[str, ...],
    ) -> dict[str, Any]:
        parameter_names = set(standard_params) | set(self.model_spec.request_policy.parameter_names(mode=mode))
        return {
            param_name: test_entry[param_name]
            for param_name in parameter_names
            if param_name in test_entry
        }

    @staticmethod
    def _translate_request_params(
        params: dict[str, Any],
        param_paths: dict[str, tuple[str, ...]],
    ) -> dict[str, Any]:
        """
        Translate canonical parameters to flat or nested wire paths without mutating input.

        Unmapped parameters pass through unchanged, absent mapped parameters are ignored,
        and mapped values are applied after passthrough values so canonical parameters can
        deterministically extend or replace an existing wire container.
        """
        translated = {
            param_name: copy.deepcopy(value)
            for param_name, value in params.items()
            if param_name not in param_paths
        }
        for param_name, path in param_paths.items():
            if param_name not in params: continue
            if not path: raise ValueError(f"Parameter path for {param_name} cannot be empty.")
            target = translated
            for field_name in path[:-1]:
                nested = target.get(field_name)
                if not isinstance(nested, dict):
                    nested = {}
                    target[field_name] = nested
                target = nested
            target[path[-1]] = copy.deepcopy(params[param_name])
        return translated

    @staticmethod
    def _provider_call_options(test_entry: dict) -> dict[str, Any]:
        return {
            key: test_entry[key]
            for key in ("timeout", "retry_max_attempts")
            if key in test_entry
        }

    def _chat_completion_params(self, test_entry: dict) -> dict:
        token_param_name = self.model_spec.token_param_name
        chat_completion_params = self._completion_request_params(
            test_entry,
            mode="chat",
            standard_params=("temperature", "n", "logprobs", "stop", "top_p", "max_tokens"),
        )
        chat_completion_params = self._translate_request_params(
            chat_completion_params,
            {"max_tokens": (token_param_name,)},
        )
        chat_completion_params.update(model=self.model_name_huggingface, messages=test_entry["messages"])
        if self.model_spec.api_version is not None: chat_completion_params["api_version"] = test_entry["api_version"]
        chat_completion_params.update(self._provider_call_options(test_entry))
        return chat_completion_params


    """Completion response normalization"""

    def _get_thinking_content_parser(self) -> Literal["think_tags"] | None:
        parser = self.model_spec.response_policy.thinking_content_parser
        if parser not in (None, "think_tags"): raise ProviderResponseError(f"Unknown thinking content parser {parser}.")
        return parser

    def _extract_thinking_from_content(self, completion: ChatCompletion) -> ChatCompletion:
        """Extract <think>xxx</think> content and store it in the thinking field of ChatCompletionMessage."""
        for choice in completion.choices:
            if choice.message.content:
                parsed = _parse_think_tag_content(choice.message.content)
                if parsed.thinking is not None:
                    choice.message.thinking = parsed.thinking
                    choice.message.content = parsed.content
        return completion

    def _apply_response_policy(
        self,
        completion: ChatCompletion,
        parser: Literal["think_tags"] | None,
    ) -> ChatCompletion:
        """Apply only the response normalization declared by the selected logical model."""
        if parser is None: return completion
        return self._extract_thinking_from_content(copy.deepcopy(completion))


    """Completion dispatch"""

    async def response_completion(self, test_entry: dict, include_debugging_log: bool, tool_call_mode: ToolCallMode = "fc"):
        """
        Response completion API from OpenAI o-series models
        Reference: https://platform.openai.com/docs/guides/reasoning
        """
        self._get_thinking_content_parser()
        validate_provider_feature(self.supports, "reasoning", f"{self.model_name} reasoning completion")
        if not self.supports_responses_api():
            raise ProviderCapabilityError(f"Model {self.model_name} does not use the reasoning completion path.")
        test_entry = self._prepare_test_entry(test_entry, mode="reasoning")
        def format_tools(tools: Optional[list[dict]]) -> list[FunctionToolParam]:
            """
            Format the tools for the response completion API.
            """
            if not tools: return []
            return [
                FunctionToolParam(**{
                    "type": "function",
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "parameters": tool["function"]["parameters"],
                })
                for tool in tools
            ]
        model_name = self.model_name_huggingface
        tools = test_entry.get("tools", None)
        formatted_tools = format_tools(tools)
        response_params = self._completion_request_params(
            test_entry,
            mode="reasoning",
            standard_params=("max_tokens", "reasoning_effort"),
        )
        response_params = self._translate_request_params(response_params, {
            "max_tokens": ("max_output_tokens",),
            "reasoning_effort": ("reasoning", "effort"),
        })
        response_params.update(self._provider_call_options(test_entry))
        response_params.update(model=model_name, tools=formatted_tools)
        # Format the messages into the correct format for all chat completion API
        norm_messages = copy.deepcopy(test_entry["messages"])        
        # First check if using previous_response_id
        last_response_id = None
        last_respond_turn = -1
        last_assistant_turn = -1
        for idx, message in enumerate(norm_messages):
            if message[SWARM_KEYS.ROLE] == "assistant":
                last_assistant_turn = idx
                if message.get("response_id", None):
                    last_response_id = message["response_id"]
                    last_respond_turn = idx
        # Then clean the messages after recording the last response ID
        norm_messages = [self.format_message(message) for message in norm_messages]
        if last_response_id:
            # put all the turns after the last response turn into the input
            # format the input messages
            input_messages = []
            for message in norm_messages[last_respond_turn+1:]:
                if message[SWARM_KEYS.ROLE] == "user":
                    input_messages.append({
                        SWARM_KEYS.ROLE: "user",
                        SWARM_KEYS.CONTENT: message[SWARM_KEYS.CONTENT]
                    })
                elif message.get("tool_call_id", None):
                    input_messages.append({
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": message[SWARM_KEYS.CONTENT]
                    })
                elif message[SWARM_KEYS.ROLE] == "assistant":
                    raise ProviderRequestError("Assistant message is not allowed in the input.")
            self.logger.warning("Using previous response ID in response API!")
            create_params = {**response_params, "input": input_messages, "previous_response_id": last_response_id}
            response = await self.responses_create(**create_params)
        elif last_assistant_turn == -1: # no previous assistant turn, so it is the first turn
            self.logger.warning("First turn without using previous response ID in response API!")
            # format the input messages
            input_messages: ResponseInputParam = [EasyInputMessageParam(**d) for d in norm_messages]
            create_params = {**response_params, "input": input_messages}
            response = await self.responses_create(**create_params)
        else:
            raise ProviderRequestError("Invalid test entry. Not the first turn and no response ID found.")
        # convert the response back to chat completion format
        response_id = response.id
        response_text = response.output_text
        output = response.output
        function_calls = []
        thinking = None
        thinking_signature = None
        for item in output:
            if item.type == "function_call":
                function_calls.append(
                    ChatCompletionMessageToolCall(
                        id=item.call_id,
                        type='function',
                        function=Function(
                            name=item.name,
                            arguments=item.arguments
                        )
                    )
                )
            elif item.type == "reasoning":
                thinking = '\n'.join([s.text for s in item.summary]) if item.summary else ""
                thinking_signature = item.id
        message = ChatCompletionMessage(
            role='assistant',
            content=response_text,
            thinking=thinking,
            thinking_signature=thinking_signature,
            response_id=response_id, # record the response id for the next turn
            tool_calls=function_calls if function_calls else None
        )
        # Create the choice
        def map_finish_reason(response: Response) -> str:
            if response.status == "incomplete" and response.incomplete_details:
                if response.incomplete_details.reason == "max_output_tokens":
                    return "length"
                if response.incomplete_details.reason == "content_filter":
                    return "content_filter"
            # If the response output contains tool/function-call items,
            # you may want to map that to "tool_calls".
            if any(getattr(item, "type", None) in {"function_call", "custom_tool_call", "web_search_call"} for item in response.output):
                return SWARM_KEYS.TOOL_CALLS
            return "stop"
        choice = Choice(
            finish_reason=map_finish_reason(response),
            index=0,
            logprobs=None,
            message=message
        )
        choices = [choice]
        usage = _create_openai_response_usage(getattr(response, "usage", None))
        # Create the complete ChatCompletion object
        completion = ChatCompletion(
            id=response.id,
            choices=choices,
            created=int(time.time()),
            model=response.model,
            object='chat.completion',
            system_fingerprint=f'fp_{_generate_random_id(8)}',
            usage=usage
        )
        return {"idx": test_entry.get("idx", 0), "completion": completion}

    async def chat_completion(self, test_entry: dict, include_debugging_log: bool, tool_call_mode: ToolCallMode = "fc"):
        """
        OSS models have a different inference method.
        They need to spin up a server first and then send requests to it.
        It is more efficient to spin up the server once for the whole batch, instead of for each individual entry.
        So we implement batch_inference method instead.
        """
        test_entry = self._prepare_test_entry(test_entry, mode="chat")
        response_parser = self._get_thinking_content_parser()
        chat_completion_params = self._chat_completion_params(test_entry)
        ######################################################################
        # TOOL CALLING: Different ways to call tools and take actions
        ######################################################################
        tools = test_entry.get("tools", None)
        if not tools:
            completion = await self.client_completion(**chat_completion_params)
        ######################################################################
        # FC or Prompt-based tool calling
        ######################################################################
        elif tool_call_mode == "fc":
            if not self.supports_native_tool_calling():
                raise ProviderCapabilityError(f"Model {self.model_name} is not supported for native tool calling.")
            completion = await async_native_tool_calling(
                chat_completion_func=self.client_completion,
                chat_completion_params=chat_completion_params,
                tools=tools,
                parallel_tool_calls=test_entry.get("parallel_tool_calls", False) if self.supports_parallel_tool_calls() else None,
            )
        # Prompt-based tool calling (react or act-only), 
        # Need input formatter and output parser, and change into FC format    
        elif tool_call_mode in ["react", "act-only"]:            
            chat_completion_params["tools"] = tools
            completion = await async_ReAct_tool_calling(
                chat_completion_func=self.client_completion,
                chat_completion_params=chat_completion_params,
                messages=test_entry["messages"],
                tools=tools,
                reasoning=tool_call_mode == "react",
            )
        else:
            raise ProviderRequestError(f"Tool call mode {tool_call_mode} is not supported.")
        if completion is not None: completion = self._apply_response_policy(completion, response_parser)
        return {"idx": test_entry.get("idx", 0), "completion": completion}

    async def text_completion(self, test_entry: dict, include_debugging_log: bool):
        """
        OSS models have a different inference method.
        They need to spin up a server first and then send requests to it.
        It is more efficient to spin up the server once for the whole batch, instead of for each individual entry.
        So we implement batch_inference method instead.
        """
        self._get_thinking_content_parser()
        async_client = self.async_client
        if async_client is None:
            raise ProviderRequestError(f"{self.backend} backend does not support text completions through this handler.")
        test_entry = self._prepare_test_entry(test_entry, mode="text")
        completion_params = self._completion_request_params(
            test_entry,
            mode="text",
            standard_params=("temperature", "n", "top_p", "max_tokens", "logprobs"),
        )
        completion_params.update(model=self.model_name_huggingface, prompt=test_entry["prompt"], echo=False)
        completion_params.update(self._provider_call_options(test_entry))
        retry_max_attempts = completion_params.pop("retry_max_attempts", None)
        completion = await self.retry_runner.async_call(
            self.backend,
            lambda: async_client.completions.create(**completion_params),
            retry_max_attempts=retry_max_attempts,
        )
        return {"idx": test_entry.get("idx", 0), "completion": completion}

    async def inference(
        self,
        test_entry: dict,
        include_debugging_log: bool,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc"
    ):
        if mode == "auto":
            mode = self.default_inference_mode()
        test_entry = self._prepare_test_entry(test_entry, mode=mode)
        if mode == "reasoning":
            validate_provider_feature(self.supports, "reasoning", f"{self.model_name} reasoning completion")
            return await self.response_completion(test_entry, include_debugging_log, tool_call_mode)
        elif mode == "chat":
            validate_provider_feature(self.supports, "chat", f"{self.model_name} chat completion")
            return await self.chat_completion(test_entry, include_debugging_log, tool_call_mode)
        elif mode == "text":
            validate_provider_feature(self.supports, "text", f"{self.model_name} text completion")
            return await self.text_completion(test_entry, include_debugging_log)
        else:
            raise ProviderRequestError(f"Mode {mode} is not supported.")

    async def batch_inference(
        self,
        test_entries: list[dict],
        include_debugging_log: bool,
        mode: CompletionMode = "auto",
        num_workers: int = 8,
        tool_call_mode: ToolCallMode = "fc",
    ) -> list[list[str]]:
        sem = asyncio.Semaphore(num_workers)
        async def run_one(idx: int, test_case: dict):
            async with sem:
                indexed_test_case = copy.deepcopy(test_case)
                indexed_test_case["idx"] = idx
                return await self.inference(
                    indexed_test_case,
                    include_debugging_log,
                    mode,
                    tool_call_mode,
                )
        results = await asyncio.gather(*[run_one(idx, test_case) for idx, test_case in enumerate(test_entries)])
        results = sorted(results, key=lambda x: x["idx"])
        results = [res["completion"] for res in results]
        return results


    """Completion API"""

    @staticmethod
    def _require_non_null_completion(completion: Any, *, source: str) -> Any:
        if completion is None: raise ProviderResponseError(f"{source} returned no completion.")
        return completion

    async def complete_request(self, request: LLMRequest) -> Any:
        metadata: dict[str, Any] = {}
        _LOCAL_CACHE_HIT.set(False)
        await self._emit_hook("request_start", request=request, metadata=metadata)
        try:
            test_entry = request.to_test_entry()
            mode = self._coerce_completion_mode(request.mode)
            tool_call_mode = self._coerce_tool_call_mode(request.tool_call_mode)
            if request.prompt is not None:
                resolved_mode: CompletionMode = "text" if mode == "auto" else mode
            else:
                if request.messages is None:
                    raise ProviderRequestError("complete requires messages for chat/reasoning mode or prompt for text mode.")
                resolved_mode = self.default_inference_mode() if mode == "auto" else mode
            metadata.update(mode=resolved_mode, tool_call_mode=tool_call_mode)
            self._validate_completion_request(request, resolved_mode, tool_call_mode)
            test_entry = self._prepare_test_entry(test_entry, mode=resolved_mode)
            cache_key = None
            cache = get_active_local_cache(getattr(self, "cache", None))
            if (
                getattr(self, "cache_enabled", False)
                and cache is not None
                and not local_response_cache_bypassed()
            ):
                cache_key = cache.make_key(
                    namespace="llm",
                    provider=self.provider,
                    model=self.model_name_huggingface,
                    operation=f"{resolved_mode}:{tool_call_mode}",
                    cache_salt=getattr(self, "cache_salt", None),
                    request={
                        "logical_model": self.model_name,
                        "response_policy": self.model_spec.response_policy,
                        "test_entry": test_entry,
                    },
                )
                cached_completion = cache.get(cache_key)
                if cached_completion is not CACHE_MISS:
                    metadata["cache_hit"] = True
                    cached_completion = self._require_non_null_completion(
                        cached_completion,
                        source=f"{self.provider} cache",
                    )
                    await self._emit_hook("request_end", request=request, completion=cached_completion, metadata=metadata)
                    _LOCAL_CACHE_HIT.set(True)
                    return cached_completion
            metadata["cache_hit"] = False
            response = await self.inference(
                test_entry,
                include_debugging_log=request.include_debugging_log,
                mode=resolved_mode,
                tool_call_mode=tool_call_mode,
            )
            completion = self._require_non_null_completion(
                response["completion"],
                source=self.provider,
            )
            if cache_key is not None and cache is not None:
                cache.set(cache_key, completion)
            await self._emit_hook("request_end", request=request, completion=completion, metadata=metadata)
            _LOCAL_CACHE_HIT.set(False)
            return completion
        except Exception as e:
            await self._emit_hook("request_error", request=request, error=e, metadata=metadata)
            raise

    async def complete(
        self,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        tools: list[dict] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ) -> Any:
        """
        Run a single provider-neutral completion request.
        Returns the full normalized provider response, not just message text, so
        callers can inspect usage, choices, finish reasons, tool calls, and IDs.
        """
        request = LLMRequest(
            messages=messages,
            prompt=prompt,
            tools=tools,
            mode=mode,
            tool_call_mode=tool_call_mode,
            include_debugging_log=include_debugging_log,
            options=options,
            params=params,
        )
        return await self.complete_request(request)

    async def complete_result(
        self,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        tools: list[dict] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ) -> LLMResult:
        cache_hit_token = _LOCAL_CACHE_HIT.set(False)
        try:
            completion = await self.complete(
                messages=messages,
                prompt=prompt,
                tools=tools,
                mode=mode,
                tool_call_mode=tool_call_mode,
                include_debugging_log=include_debugging_log,
                options=options,
                **params,
            )
            local_cache_hit = _LOCAL_CACHE_HIT.get()
        finally:
            _LOCAL_CACHE_HIT.reset(cache_hit_token)
        return LLMResult.from_completion(
            completion,
            provider=self.provider,
            local_cache_hit=local_cache_hit,
        )

    async def complete_text(
        self,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        tools: list[dict] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ) -> str | None:
        result = await self.complete_result(
            messages=messages,
            prompt=prompt,
            tools=tools,
            mode=mode,
            tool_call_mode=tool_call_mode,
            include_debugging_log=include_debugging_log,
            options=options,
            **params,
        )
        return result.text

    async def batch_complete(self, requests: list[LLMRequest], *, num_workers: int = 8) -> list[Any]:
        sem = asyncio.Semaphore(num_workers)
        async def run_one(idx: int, request: LLMRequest):
            async with sem:
                return idx, await self.complete_request(request)
        results = await asyncio.gather(*[run_one(idx, request) for idx, request in enumerate(requests)])
        return [completion for _idx, completion in sorted(results, key=lambda item: item[0])]


    """Structured completion"""

    @staticmethod
    def _add_json_instruction(
        *,
        messages: list[dict] | None,
        prompt: str | None,
        schema: dict[str, Any] | None,
    ) -> tuple[list[dict] | None, str | None]:
        schema_text = f" Match this JSON schema: {json.dumps(schema)}" if schema else ""
        instruction = f"Return only valid JSON with no markdown fences or surrounding prose.{schema_text}"
        if prompt is not None: return messages, f"{instruction}\n\n{prompt}"
        if messages is None: return messages, prompt
        norm_messages = copy.deepcopy(messages)
        if norm_messages and norm_messages[0].get("role") == "system":
            norm_messages[0]["content"] = f"{norm_messages[0].get('content', '')}\n{instruction}"
        else:
            norm_messages.insert(0, {"role": "system", "content": instruction})
        return norm_messages, prompt

    @staticmethod
    def _strip_json_fence(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```json"): return stripped.removeprefix("```json").removesuffix("```").strip()
        if stripped.startswith("```"): return stripped.removeprefix("```").removesuffix("```").strip()
        return stripped

    @classmethod
    def _parse_json_text(cls, text: str) -> Any:
        return json.loads(cls._strip_json_fence(text))

    @classmethod
    def _validate_json_schema(cls, value: Any, schema: dict[str, Any]) -> list[str]:
        """Small deterministic validator for the object/array schemas Forge emits."""
        if not isinstance(schema, dict):
            raise ValueError("Structured-output schema must be an object.")
        violations: list[str] = []
        def validate(item: Any, rule: dict[str, Any], path: str) -> None:
            expected = rule.get("type")
            type_ok = {
                "object": isinstance(item, dict), "array": isinstance(item, list),
                "string": isinstance(item, str), "boolean": isinstance(item, bool),
                "number": isinstance(item, (int, float)) and not isinstance(item, bool),
                "integer": isinstance(item, int) and not isinstance(item, bool),
            }
            if expected and not type_ok.get(expected, True):
                violations.append(f"{path}: expected {expected}")
                return
            if expected == "object" and isinstance(item, dict):
                for key in rule.get("required", []):
                    if key not in item: violations.append(f"{path}.{key}: missing required property")
                for key, child in rule.get("properties", {}).items():
                    if key in item and isinstance(child, dict): validate(item[key], child, f"{path}.{key}")
            elif expected == "array" and isinstance(item, list) and isinstance(rule.get("items"), dict):
                for index, child in enumerate(item): validate(child, rule["items"], f"{path}[{index}]")
        validate(value, schema, "$")
        return violations[:10]

    async def complete_structured(
        self,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        parser: Callable[[str], Any] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ) -> LLMStructuredResult:
        messages, prompt = self._add_json_instruction(messages=messages, prompt=prompt, schema=schema)
        result = await self.complete_result(
            messages=messages,
            prompt=prompt,
            mode=mode,
            tool_call_mode=tool_call_mode,
            include_debugging_log=include_debugging_log,
            options=options,
            **params,
        )
        if not result.text or not result.text.strip():
            raise StructuredOutputError("empty_response", result=result)
        parser = parser or self._parse_json_text
        try:
            data = parser(result.text)
        except json.JSONDecodeError as exc:
            kind = "truncated_response" if exc.pos >= max(0, len(result.text.rstrip()) - 1) else "invalid_json"
            raise StructuredOutputError(kind, result=result, line=exc.lineno, column=exc.colno) from exc
        except (TypeError, ValueError) as exc:
            raise StructuredOutputError("embedded_json_invalid", result=result, violations=[str(exc)]) from exc
        if schema is not None:
            violations = self._validate_json_schema(data, schema)
            if violations:
                raise StructuredOutputError("schema_mismatch", result=result, violations=violations)
        return LLMStructuredResult(data=data, result=result)

    async def complete_json(
        self,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        schema: dict[str, Any] | None = None,
        mode: CompletionMode = "auto",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ) -> Any:
        structured = await self.complete_structured(
            messages=messages,
            prompt=prompt,
            schema=schema,
            mode=mode,
            include_debugging_log=include_debugging_log,
            options=options,
            **params,
        )
        return structured.data


    """Streaming completion"""

    @staticmethod
    def _stream_chunk_from_provider_chunk(chunk: Any) -> LLMStreamChunk:
        choices = getattr(chunk, "choices", None) or []
        choice = choices[0] if choices else None
        delta = getattr(choice, "delta", None) if choice is not None else None
        return LLMStreamChunk(
            text=getattr(delta, "content", None) if delta is not None else None,
            delta=delta,
            finish_reason=getattr(choice, "finish_reason", None) if choice is not None else None,
            raw_chunk=chunk,
        )

    @staticmethod
    def _apply_stream_response_policy(
        chunk: LLMStreamChunk,
        parser: _ThinkTagStreamParser,
        *,
        final: bool,
    ) -> list[LLMStreamChunk]:
        segments = parser.feed(chunk.text, final=final)
        tool_calls = getattr(chunk.delta, "tool_calls", None) if chunk.delta is not None else None
        if tool_calls:
            parser.defer_tool_chunk(LLMStreamChunk(delta=chunk.delta, raw_chunk=chunk.raw_chunk))
        if not final:
            if chunk.text is not None or tool_calls: return []
            if chunk.delta is None and chunk.raw_chunk is None: return []
            return [LLMStreamChunk(delta=chunk.delta, raw_chunk=chunk.raw_chunk)]
        normalized_chunks = []
        for kind, value in segments:
            normalized_chunks.append(LLMStreamChunk(
                text=value if kind == "text" else None,
                raw_chunk=chunk.raw_chunk,
                thinking=value if kind == "thinking" else None,
            ))
        normalized_chunks.extend(parser.take_tool_chunks())
        if chunk.finish_reason is not None:
            normalized_chunks.append(LLMStreamChunk(
                delta=chunk.delta if not tool_calls else None,
                finish_reason=chunk.finish_reason,
                raw_chunk=chunk.raw_chunk,
            ))
        return normalized_chunks

    @staticmethod
    def _stream_events_from_chunk(chunk: LLMStreamChunk) -> list[LLMStreamEvent]:
        tool_calls = getattr(chunk.delta, "tool_calls", None) if chunk.delta is not None else None
        events: list[LLMStreamEvent] = []
        if chunk.thinking:
            events.append(LLMStreamEvent(type="thinking_delta", thinking=chunk.thinking, chunk=chunk, raw_chunk=chunk.raw_chunk))
        if chunk.text:
            events.append(LLMStreamEvent(type="text_delta", text=chunk.text, chunk=chunk, raw_chunk=chunk.raw_chunk))
        if tool_calls:
            events.append(LLMStreamEvent(type="tool_call_delta", tool_calls=tool_calls, chunk=chunk, raw_chunk=chunk.raw_chunk))
        if chunk.finish_reason:
            events.append(LLMStreamEvent(type="finish", finish_reason=chunk.finish_reason, chunk=chunk, raw_chunk=chunk.raw_chunk))
        if not events:
            events.append(LLMStreamEvent(type="raw", chunk=chunk, raw_chunk=chunk.raw_chunk))
        return events

    async def stream_request(self, request: LLMRequest):
        mode = self._coerce_completion_mode(request.mode)
        tool_call_mode = self._coerce_tool_call_mode(request.tool_call_mode)
        resolved_mode = self.default_inference_mode() if mode == "auto" else mode
        if resolved_mode != "chat":
            raise ProviderRequestError("stream currently supports chat mode only.")
        validate_provider_feature(self.supports, "streaming", f"{self.model_name} streaming")
        test_entry = self._prepare_test_entry(request.to_test_entry(), mode="chat")
        chat_completion_params = self._chat_completion_params(test_entry)
        tools = test_entry.get("tools", None)
        if tools:
            if tool_call_mode != "fc":
                raise ProviderRequestError("stream currently supports native tool calling only.")
            validate_provider_feature(self.supports, "tools", f"{self.model_name} streaming tool call")
            chat_completion_params["tools"] = tools
            if self.supports_parallel_tool_calls():
                chat_completion_params["parallel_tool_calls"] = test_entry.get("parallel_tool_calls", False)
        parser_name = self._get_thinking_content_parser()
        stream_parser = _ThinkTagStreamParser() if parser_name == "think_tags" else None
        stream = self.adapter.async_stream_no_retry(**chat_completion_params)
        if inspect.isawaitable(stream):
            stream = await stream
        async for chunk in stream:
            normalized_chunk = self._stream_chunk_from_provider_chunk(chunk)
            if stream_parser is None:
                yield normalized_chunk
                continue
            for policy_chunk in self._apply_stream_response_policy(normalized_chunk, stream_parser, final=normalized_chunk.finish_reason is not None):
                yield policy_chunk
        if stream_parser is not None:
            for policy_chunk in self._apply_stream_response_policy(LLMStreamChunk(), stream_parser, final=True):
                yield policy_chunk

    async def stream(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        **params,
    ):
        request = LLMRequest(
            messages=messages,
            tools=tools,
            mode=mode,
            tool_call_mode=tool_call_mode,
            include_debugging_log=include_debugging_log,
            options=options,
            params=params,
        )
        async for chunk in self.stream_request(request):
            yield chunk

    async def stream_event_request(
        self,
        request: LLMRequest,
        *,
        emit_error_events: bool = True,
        raise_errors: bool = True,
    ):
        try:
            async for chunk in self.stream_request(request):
                for event in self._stream_events_from_chunk(chunk):
                    yield event
        except Exception as e:
            if emit_error_events: yield LLMStreamEvent(type="error", error=e)
            if raise_errors: raise

    async def stream_events(
        self,
        *,
        messages: list[dict],
        tools: list[dict] | None = None,
        mode: CompletionMode = "auto",
        tool_call_mode: ToolCallMode = "fc",
        include_debugging_log: bool = False,
        options: ProviderRequestOptions | None = None,
        emit_error_events: bool = True,
        raise_errors: bool = True,
        **params,
    ):
        request = LLMRequest(
            messages=messages,
            tools=tools,
            mode=mode,
            tool_call_mode=tool_call_mode,
            include_debugging_log=include_debugging_log,
            options=options,
            params=params,
        )
        async for event in self.stream_event_request(request, emit_error_events=emit_error_events, raise_errors=raise_errors):
            yield event


OpenAIHandler = LLMHandler
