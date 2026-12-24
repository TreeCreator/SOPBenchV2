"""Types used in swarm"""

from llm.helpers.schema_keys import SWARM_KEYS

import copy
import inspect
import json
import types
from dataclasses import asdict, dataclass, field, fields, is_dataclass, MISSING
from functools import wraps
from typing import (
    Any,
    Annotated,
    Awaitable,
    Callable,
    ClassVar,
    Final,
    Generic,
    get_args,
    get_origin,
    get_type_hints,
    Literal,
    Protocol,
    runtime_checkable,
    TypeAlias,
    TypeVar,
    Union
)
from typing_extensions import TypeIs

U = TypeVar("U")


"""Basic types"""

class EmptyType:
    def __bool__(self) -> bool:
        return False
EMPTY: Final[EmptyType] = EmptyType()
def is_empty(ele: Any) -> TypeIs[EmptyType]: return isinstance(ele, EmptyType)

AgentFunction = Callable[..., Any] | dict[str, Any]

MessageRole: TypeAlias = Literal["system", "assistant", "user", "function", "tool", "developer"]
MESSAGE_ROLES = {"system", "assistant", "user", "function", "tool", "developer"}
VALID_ROLES = frozenset(MESSAGE_ROLES)
def is_message_role(value: str) -> TypeIs[MessageRole]: return value in VALID_ROLES

@dataclass
class HistoryMessageRole:
    """Conversation-history role plus optional visibility permissions for multi-agent views."""
    SEP: ClassVar[str] = " - "
    PERM_SEP: ClassVar[str] = ' '
    message_role: MessageRole # one of the pre-designated message roles
    permissions: set[str] = field(default_factory=set) # list of roles that can see this message, empty list means everyone can see
    def __str__(self) -> str:
        hist_msg_role_str = self.message_role
        if self.permissions: hist_msg_role_str += self.SEP + self.PERM_SEP.join(self.permissions)
        return hist_msg_role_str
    def check_permissions(self, role: str) -> bool: return bool(self.permissions) and role in self.permissions


"""Message"""

def should_include_value(value: Any) -> bool:
    if value is None: return False
    # Keep booleans and numbers even when falsy
    if isinstance(value, (bool, int, float, complex)): return True
    # Drop empty containers
    if isinstance(value, (list, tuple, dict, set, frozenset)): return len(value) > 0
    # Drop empty strings
    if isinstance(value, str): return len(value) > 0
    return True

@runtime_checkable
class SupportsToDict(Protocol):
    def to_dict(self) -> dict[str, Any]: ...

def to_dict(obj, *, exclude_none: bool = False) -> dict[str, Any]:
    def serialize(value: Any) -> Any:
        if value is None: return None
        if is_dataclass(value) and not isinstance(value, type):
            return {
                k: serialize(v)
                for k, v in asdict(value).items()
                if not exclude_none or v is not None
            }
        if isinstance(value, list):
            res = [serialize(item) for item in value]
            return None if exclude_none and not res else res
        if isinstance(value, dict):
            res = {
                k: serialize(v)
                for k, v in value.items()
                if not exclude_none or v is not None
            }
            return None if exclude_none and not res else res
        if isinstance(value, SupportsToDict):
            return serialize(value.to_dict())
        return copy.deepcopy(value)
    res = {f.name: serialize(getattr(obj, f.name)) for f in fields(obj)}
    if exclude_none: res = {k: v for k, v in res.items() if v is not None}
    return res

def model_dump_json(message):
    message_raw = {
        'content': message.content,
        'thinking': message.thinking,
        'thinking_signature': message.thinking_signature,
        'role': message.role,
        'tool_calls': [
            {
                'function': {
                    'name': tool.function.name,
                    'arguments': tool.function.arguments
                },
                'id': tool.id,
                'type': tool.type
            } for tool in (message.tool_calls or [])
        ]
    }
    return json.dumps(message_raw)

RoleT = TypeVar("RoleT")

@dataclass
class BaseMessage(Generic[RoleT]):
    """Base serializable message shape shared by live chat messages and persisted history."""
    # base attributes
    role: RoleT
    content: str | None
    # classification attributes
    exposed_attrs: ClassVar[frozenset[str]] = frozenset({SWARM_KEYS.ROLE, SWARM_KEYS.CONTENT}) # attributes always visible
    hidden_attrs: ClassVar[frozenset[str]] = frozenset({"exposed_attrs", "hidden_attrs"}) # attributes that are hidden
    # helpers
    def to_dict(self) -> dict[str, Any]:
        self_dict = to_dict(self)
        self_dict = {
            key: value
            for key, value in self_dict.items()
            if key in self.exposed_attrs or key not in self.hidden_attrs and should_include_value(value)
        }
        return self_dict
    def model_dump_json(self) -> str: return model_dump_json(self)


"""Chat completion"""

@dataclass
class Function:
    """OpenAI-style function call payload with a function name and JSON argument string."""
    arguments: str
    name: str
    def to_dict(self):
        return {
            "arguments": self.arguments,
            "name": self.name
        }

@dataclass
class ChatCompletionMessageToolCall:
    """OpenAI-style tool call attached to an assistant completion message."""
    id: str
    function: Function
    type: str
    def to_dict(self):
        return {
            "id": self.id,
            "function": self.function.to_dict(),
            "type": self.type
        }

@dataclass
class BaseCompletionMessage(BaseMessage[RoleT]):
    """Assistant-capable message shape with optional thinking, tool call, and response metadata."""
    thinking: str | None = None
    thinking_signature: str | None = None
    tool_calls: list[ChatCompletionMessageToolCall] | None = None
    function_call: Any | None = None
    refusal: Any | None = None
    audio: Any | None = None
    response_id: str | None = None
    annotations: list | None = None
    exposed_attrs: ClassVar[frozenset[str]] = frozenset({SWARM_KEYS.ROLE, SWARM_KEYS.CONTENT, SWARM_KEYS.TOOL_CALLS})

@dataclass
class ChatCompletionMessage(BaseCompletionMessage[MessageRole]):
    """Provider-normalized chat completion message used by the LLM layer."""
    pass


"""Usage"""

@dataclass
class Choice:
    """Single model choice in an OpenAI-shaped chat completion response."""
    finish_reason: str
    index: int
    logprobs: dict | None
    message: ChatCompletionMessage

class _TokensDetails:
    """Provider-neutral token details with explicitly additive fields."""
    additional_token_fields: ClassVar[tuple[str, ...]] = ()
    def get_total_tokens(self, reported_tokens: int | None) -> int:
        return (reported_tokens or 0) + sum(
            getattr(self, field_name) or 0
            for field_name in self.additional_token_fields
        )

@dataclass
class CompletionTokensDetails(_TokensDetails):
    """Breakdown of generated-token categories when the provider reports them."""
    accepted_prediction_tokens: int | None = None
    audio_tokens: int | None = None
    reasoning_tokens: int | None = None
    rejected_prediction_tokens: int | None = None

@dataclass
class PromptTokensDetails(_TokensDetails):
    """Breakdown of prompt-token categories when the provider reports them."""
    audio_tokens: int | None = None
    cached_tokens: int | None = None

@dataclass
class CompletionUsage:
    """Token usage summary normalized across provider completion responses."""
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    completion_tokens_details: CompletionTokensDetails
    prompt_tokens_details: PromptTokensDetails

@dataclass
class ChatCompletion:
    """Provider-normalized OpenAI-shaped chat completion object used throughout swarm."""
    id: str
    choices: list[Choice]
    created: int
    model: str
    object: str
    system_fingerprint: str
    usage: CompletionUsage
    service_tier: Any | None = None

@dataclass(frozen=True)
class LLMUsage:
    """Provider-normalized usage and model context for one LLM call."""
    model: str
    provider: str | None
    usage: CompletionUsage
    requested_model: str | None = None
    local_cache_hit: bool = False


"""History message"""

@dataclass
class HistorySimpleMessage(BaseMessage[HistoryMessageRole]):
    """Plain persisted history message without assistant-only completion metadata."""
    pass

@dataclass
class HistoryCompletionMessage(BaseCompletionMessage[HistoryMessageRole]):
    """Persisted assistant-style history message, including tool calls when present."""
    pass

@dataclass
class HistoryToolMessage(BaseMessage[HistoryMessageRole]):
    """Persisted tool response message linked to the tool call it answers."""
    tool_call_id: str
    tool_name: str
    exposed_attrs: ClassVar[frozenset[str]] = frozenset({SWARM_KEYS.ROLE, SWARM_KEYS.CONTENT, "tool_name", "tool_call_id"})

HistoryMessage: TypeAlias = HistorySimpleMessage | HistoryCompletionMessage | HistoryToolMessage


"""Provider specific types"""

@dataclass
class GeminiChatCompletionMessageToolCall(ChatCompletionMessageToolCall):
    """Gemini-specific tool call extension preserving thought signatures for follow-up turns."""
    thoughtSignature: str | None = None


"""LLM inference process types"""

@dataclass
class ProviderRequestOptions:
    """Reusable request options that map onto provider parameters for LLM calls."""
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    retry_max_attempts: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    def to_params(self) -> dict[str, Any]:
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "retry_max_attempts": self.retry_max_attempts,
        }
        return {
            **{key: value for key, value in options.items() if value is not None},
            **copy.deepcopy(self.params),
        }

@dataclass
class LLMRequest:
    """Provider-neutral completion request accepted by LLMHandler and swarm runtime code."""
    messages: list[dict[str, Any]] | None = None
    prompt: str | None = None
    tools: list[dict[str, Any]] | None = None
    mode: str = "auto"
    tool_call_mode: str = "fc"
    include_debugging_log: bool = False
    options: ProviderRequestOptions | None = None
    params: dict[str, Any] = field(default_factory=dict)
    def to_test_entry(self) -> dict[str, Any]:
        test_entry = self.options.to_params() if self.options is not None else {}
        test_entry.update(copy.deepcopy(self.params))
        if self.prompt is not None: test_entry["prompt"] = self.prompt
        if self.messages is not None: test_entry["messages"] = copy.deepcopy(self.messages)
        if self.tools: test_entry["tools"] = copy.deepcopy(self.tools)
        return test_entry

@dataclass
class LLMHookEvent:
    """Middleware event emitted around LLM requests for logging, tracing, mutation, or metrics."""
    name: str
    handler: Any
    request: LLMRequest | None = None
    completion: Any | None = None
    result: Any | None = None
    error: BaseException | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

LLMMiddlewareHook: TypeAlias = Callable[[LLMHookEvent], Any | Awaitable[Any]]

RedactionPathPart: TypeAlias = str | int
RedactionPath: TypeAlias = tuple[RedactionPathPart, ...]

@dataclass
class RedactionPolicy:
    """Configuration for copy-based recursive redaction before logging or tracing LLM data."""
    replacement: str = "[REDACTED]"
    sensitive_keys: set[str] = field(default_factory=set)
    string_patterns: dict[str, str] = field(default_factory=dict)
    redacted_paths: list[RedactionPath] = field(default_factory=list)
    max_string_length: int | None = None
    truncate_replacement: str = "[truncated]"

@dataclass
class RedactionReport:
    """Summary of redaction actions applied to a copied payload."""
    redacted: bool = False
    redaction_count: int = 0
    truncated_count: int = 0
    redacted_paths: list[str] = field(default_factory=list)
    truncated_paths: list[str] = field(default_factory=list)

@dataclass
class LLMResult:
    """Convenience view over a completion with commonly used text, usage, and metadata fields."""
    completion: Any
    text: str | None = None
    message: Any | None = None
    usage: Any | None = None
    id: str | None = None
    model: str | None = None
    provider: str | None = None
    created: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    tool_calls: Any | None = None
    response_id: str | None = None
    raw_completion: Any | None = None
    local_cache_hit: bool = False
    @classmethod
    def from_completion(
        cls,
        completion: Any,
        *,
        provider: str | None = None,
        local_cache_hit: bool = False,
    ) -> "LLMResult":
        choices = getattr(completion, "choices", None) or []
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None) if choice is not None else None
        usage = getattr(completion, "usage", None)
        text = getattr(message, "content", None) if message is not None else None
        if text is None and choice is not None: text = getattr(choice, "text", None)
        return cls(
            completion=completion,
            text=text,
            message=message,
            usage=usage,
            id=getattr(completion, "id", None),
            model=getattr(completion, "model", None),
            provider=provider,
            created=getattr(completion, "created", None),
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage is not None else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage is not None else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage is not None else None,
            finish_reason=getattr(choice, "finish_reason", None) if choice is not None else None,
            tool_calls=getattr(message, "tool_calls", None) if message is not None else None,
            response_id=getattr(message, "response_id", None) if message is not None else None,
            raw_completion=completion,
            local_cache_hit=local_cache_hit,
        )

@dataclass
class LLMStructuredResult:
    """Parsed structured output paired with the original normalized LLM result metadata."""
    data: Any
    result: LLMResult
    @property
    def completion(self) -> Any:
        return self.result.completion
    @property
    def text(self) -> str | None:
        return self.result.text
    @property
    def usage(self) -> Any | None:
        return self.result.usage


class StructuredOutputError(ValueError):
    """A completed model response could not satisfy a structured-output contract."""

    def __init__(
        self,
        failure_kind: str,
        *,
        result: LLMResult,
        operation: str | None = None,
        role: str | None = None,
        line: int | None = None,
        column: int | None = None,
        violations: list[str] | None = None,
    ):
        self.failure_kind = failure_kind
        self.result = result
        self.operation = operation
        self.role = role
        self.line = line
        self.column = column
        self.violations = list(violations or [])[:10]
        self.response_length = len(result.text or "")
        self.response_hash = __import__("hashlib").sha256((result.text or "").encode("utf-8")).hexdigest()
        super().__init__(f"Structured output {failure_kind}.")

@dataclass
class LLMStreamChunk:
    """Provider-neutral streaming chunk containing normalized response deltas and raw provider data."""
    text: str | None = None
    delta: Any | None = None
    finish_reason: str | None = None
    raw_chunk: Any | None = None
    thinking: str | None = None

LLMStreamEventType: TypeAlias = Literal["text_delta", "thinking_delta", "tool_call_delta", "finish", "error", "raw"]

@dataclass
class LLMStreamEvent:
    """Semantic streaming event for provider-neutral response, tool, finish, and error handling."""
    type: LLMStreamEventType
    text: str | None = None
    tool_calls: Any | None = None
    finish_reason: str | None = None
    error: BaseException | None = None
    chunk: LLMStreamChunk | None = None
    raw_chunk: Any | None = None
    thinking: str | None = None


"""Provider errors"""

class ProviderError(Exception): pass

class ProviderCredentialError(ProviderError): pass

class ProviderCapabilityError(ProviderError): pass

class ProviderRequestError(ProviderError): pass

class ProviderResponseError(ProviderError): pass


"""Generic dict to class conversion"""

class ConversionError(TypeError): pass

def _unwrap_alias(tp: Any) -> Any:
    """
    Unwrap PEP 695 runtime aliases (TypeAliasType) if present.
    Classic TypeAlias assignments usually already evaluate to the underlying type.
    """
    seen: set[int] = set()
    cur = tp
    while hasattr(cur, "__value__") and id(cur) not in seen:
        seen.add(id(cur))
        cur = cur.__value__
    return cur

def _is_union_type(tp: Any) -> bool:
    origin = get_origin(tp)
    return origin is Union or origin is types.UnionType

def _strip_annotated(tp: Any) -> Any:
    tp = _unwrap_alias(tp)
    if get_origin(tp) is Annotated: return get_args(tp)[0]
    return tp

def _convert_primitive(value: Any, tp: type, path: str) -> Any:
    if value is None:
        raise ConversionError(f"{path}: expected {tp.__name__}, got None")
    if isinstance(value, tp): return copy.deepcopy(value)
    try: return tp(value)
    except Exception as e:
        raise ConversionError(
            f"{path}: could not convert {value!r} to {tp.__name__}"
        ) from e

def _convert_union(value: Any, union_tp: Any, path: str) -> Any:
    errors: list[str] = []
    for option in get_args(union_tp):
        try: return convert_to_type(value, option, path=path)
        except Exception as e: errors.append(str(e))
    raise ConversionError(
        f"{path}: value {value!r} did not match any union option.\n"
        + "\n".join(f"  - {err}" for err in errors)
    )

def _convert_list(value: Any, tp: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ConversionError(f"{path}: expected list, got {type(value).__name__}")
    (item_tp,) = get_args(tp) or (Any,)
    return [convert_to_type(item, item_tp, path=f"{path}[{i}]") for i, item in enumerate(value)]

def _convert_set(value: Any, tp: Any, path: str) -> set[Any]:
    if not isinstance(value, (list, set, tuple)):
        raise ConversionError(f"{path}: expected set-compatible sequence, got {type(value).__name__}")
    (item_tp,) = get_args(tp) or (Any,)
    return {convert_to_type(item, item_tp, path=f"{path}{{item}}") for item in value}

def _convert_tuple(value: Any, tp: Any, path: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ConversionError(f"{path}: expected tuple-compatible sequence, got {type(value).__name__}")
    args = get_args(tp)
    if not args: return tuple(value)
    if len(args) == 2 and args[1] is Ellipsis:
        item_tp = args[0]
        return tuple(convert_to_type(item, item_tp, path=f"{path}[{i}]") for i, item in enumerate(value))
    if len(value) != len(args):
        raise ConversionError(f"{path}: expected tuple of length {len(args)}, got {len(value)}")
    return tuple(
        convert_to_type(item, item_tp, path=f"{path}[{i}]")
        for i, (item, item_tp) in enumerate(zip(value, args))
    )

def _convert_dict(value: Any, tp: Any, path: str) -> dict[Any, Any]:
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: expected dict, got {type(value).__name__}")
    key_tp, val_tp = get_args(tp) or (Any, Any)
    return {
        convert_to_type(k, key_tp, path=f"{path}.<key>"): convert_to_type(v, val_tp, path=f"{path}[{k!r}]")
        for k, v in value.items()
    }

def _convert_dataclass(value: Any, cls: type, path: str) -> Any:
    if isinstance(value, cls): return copy.deepcopy(value)
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: expected dict for {cls.__name__}, got {type(value).__name__}")
    hints = get_type_hints(cls, include_extras=True)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if not f.init: continue
        field_name = f.name
        field_tp = hints.get(field_name, f.type)
        is_required = f.default is MISSING and f.default_factory is MISSING
        if field_name not in value:
            if is_required:
                raise KeyError(f"{path}: missing required field '{field_name}' for {cls.__name__}")
            continue
        kwargs[field_name] = convert_to_type(
            value[field_name],
            field_tp,
            path=f"{path}.{field_name}",
        )
    return cls(**kwargs)

def _convert_class_from_init(value: Any, cls: type, path: str) -> Any:
    if isinstance(value, cls): return copy.deepcopy(value)
    if not isinstance(value, dict):
        raise ConversionError(f"{path}: expected dict for {cls.__name__}, got {type(value).__name__}")
    sig = inspect.signature(cls)
    hints = get_type_hints(cls.__init__, include_extras=True)
    kwargs: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name == "self": continue
        if param.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            continue
        param_tp = hints.get(name, Any)
        required = param.default is inspect.Parameter.empty
        if name not in value:
            if required:
                raise KeyError(f"{path}: missing required argument '{name}' for {cls.__name__}")
            continue
        kwargs[name] = convert_to_type(value[name], param_tp, path=f"{path}.{name}")
    return cls(**kwargs)

def convert_to_type(value: Any, target_type: Any, *, path: str = "$") -> Any:
    """
    Recursively convert a possibly nested dict/list structure into `target_type`.
    Any `value` input into any `target_type`, recursively. recursive value → target type expression.
    Returns an object with copied attributes.
    Supports:
    - dataclasses
    - regular classes with typed __init__
    - list/set/tuple/dict generics
    - Optional / Union
    - Annotated
    - runtime type aliases that expose __value__ (PEP 695)
    """
    tp = _strip_annotated(target_type)
    origin = get_origin(tp)
    if tp is Any: return copy.deepcopy(value)
    if tp is None or tp is type(None):
        if value is not None:
            raise ConversionError(f"{path}: expected None, got {value!r}")
        return None
    if _is_union_type(tp):
        return _convert_union(value, tp, path)
    if origin is list:
        return _convert_list(value, tp, path)
    if origin is set:
        return _convert_set(value, tp, path)
    if origin is tuple:
        return _convert_tuple(value, tp, path)
    if origin is dict:
        return _convert_dict(value, tp, path)
    if inspect.isclass(tp):
        if is_dataclass(tp):
            return _convert_dataclass(value, tp, path)
        if tp in (str, int, float, bool):
            return _convert_primitive(value, tp, path)
        # fallback: regular class with annotated __init__
        return _convert_class_from_init(value, tp, path)
    # last resort: if typing metadata left something non-class-like
    return value

@wraps(convert_to_type)
def convert_to_type_checked(value: Any, target_type: type[U], *, path: str = "$") -> U:
    """Adds a type checker after the operation."""
    result = convert_to_type(value, target_type, path=path)
    if not isinstance(result, target_type):
        raise ConversionError(f"Expected {target_type.__name__}, got {type(result).__name__}")
    return result

def _surface_attrs(obj: Any) -> dict[str, Any]:
    """
    Shallow attribute extraction.
    Supports:
    - dict
    - dataclass instance
    - normal object with __dict__
    - object with __slots__
    """
    if isinstance(obj, dict):
        return copy.deepcopy(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: copy.deepcopy(getattr(obj, f.name))
            for f in fields(obj)
        }
    if hasattr(obj, "__dict__"):
        return {
            key: copy.deepcopy(value)
            for key, value in vars(obj).items()
        }
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str): slots = (slots,)
    result: dict[str, Any] = {}
    for name in slots:
        if hasattr(obj, name):
            result[name] = copy.deepcopy(getattr(obj, name))
    return result

def convert_to_class(
    source: Any,
    target_cls: type[U],
    *,
    overrides: dict[str, Any] | None = None,
) -> U:
    """
    Convert a source object into an instance of target_cls using only surface-level attributes.
    A source object into a concrete class type using the shallow attributes. shallow source object → target class with overrides.
    Returns an object with copied attributes.
    Precedence:
    1. overrides
    2. source attributes
    3. target defaults
    Raises:
    - KeyError for missing required target fields/params
    - ConversionError for unsupported targets
    """
    source_values = _surface_attrs(source)
    if overrides:
        source_values.update(copy.deepcopy(overrides))
    # Dataclass target
    if is_dataclass(target_cls):
        _ = get_type_hints(target_cls, include_extras=True)  # optional, useful if you later validate types
        kwargs: dict[str, Any] = {}
        for f in fields(target_cls):
            if not f.init: continue
            if f.name in source_values:
                kwargs[f.name] = source_values[f.name]
            elif f.default is MISSING and f.default_factory is MISSING:
                raise KeyError(f"Missing required field '{f.name}' for {target_cls.__name__}")
        return target_cls(**kwargs)
    # Regular class target
    if inspect.isclass(target_cls):
        sig = inspect.signature(target_cls)
        _ = get_type_hints(target_cls.__init__, include_extras=True)  # optional
        kwargs: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name == "self": continue
            if param.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ): continue
            if name in source_values:
                kwargs[name] = source_values[name]
            elif param.default is inspect.Parameter.empty:
                raise KeyError(f"Missing required constructor argument '{name}' for {target_cls.__name__}")
        return target_cls(**kwargs)
    raise ConversionError(f"Unsupported target type: {target_cls!r}")


"""Message type conversions"""

def str_to_history_message_role(s: str) -> HistoryMessageRole | None:
    if s.count(HistoryMessageRole.SEP) > 1: return None
    left, _, right = s.partition(HistoryMessageRole.SEP)
    message_role = left.strip()
    if not is_message_role(message_role): return None
    permissions = set(right.split(HistoryMessageRole.PERM_SEP))
    return HistoryMessageRole(message_role=message_role, permissions=permissions)

def dict_to_chat_completion_message_tool_call(d: dict[str, Any]) -> ChatCompletionMessageToolCall:
    msg = convert_to_type(d, ChatCompletionMessageToolCall)
    if not isinstance(msg, ChatCompletionMessageToolCall):
        raise ConversionError(f"Expected ChatCompletionMessageToolCall, got {type(msg).__name__}")
    return msg

def dict_to_history_tool_message(data: dict[str, Any]) -> HistoryToolMessage:
    """
    Convert a dictionary into a HistoryToolMessage.
    Required keys:
        - role
        - content
        - tool_call_id
        - tool_name

    Accepted role formats:
        1. HistoryMessageRole instance
        2. MessageRole string, e.g. "tool"
        3. dict with:
            - "message_role": MessageRole
            - optional "permissions": iterable[str]
    Raises:
        KeyError: if any required key is missing
        TypeError: if the input or role shape is invalid
        ValueError: if role values are invalid
    """
    # basic checks
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict, got {type(data).__name__}")
    required_keys = {SWARM_KEYS.ROLE, SWARM_KEYS.CONTENT, "tool_call_id", "tool_name"}
    missing_keys = required_keys - data.keys()
    if missing_keys:
        missing_list = ", ".join(sorted(missing_keys))
        raise KeyError(f"Missing required key(s): {missing_list}")
    # resolving the role
    raw_role = data[SWARM_KEYS.ROLE]
    if isinstance(raw_role, HistoryMessageRole):
        role = copy.deepcopy(raw_role)
    elif isinstance(raw_role, str):
        hmr = str_to_history_message_role(raw_role)
        if hmr is None:
            raise ValueError(f"Invalid message role string: {raw_role!r}")
        role = hmr
    elif isinstance(raw_role, dict):
        if "message_role" not in raw_role:
            raise KeyError("Missing required key in role dict: message_role")
        message_role = raw_role["message_role"]
        if not isinstance(message_role, str) or not is_message_role(message_role):
            raise ValueError(f"Invalid role['message_role']: {message_role!r}")
        permissions_raw = raw_role.get("permissions", set())
        if permissions_raw is None: permissions = set()
        else:
            try: permissions = set(permissions_raw)
            except TypeError as e:
                raise TypeError("role['permissions'] must be iterable[str]") from e
            if not all(isinstance(p, str) for p in permissions):
                raise TypeError("role['permissions'] must contain only strings")
        role = HistoryMessageRole(
            message_role=message_role,
            permissions=permissions,
        )
    else:
        raise TypeError(
            "role must be a HistoryMessageRole, a valid message-role string, "
            "or a dict with 'message_role' and optional 'permissions'"
        )
    # checking the other fields
    content = data[SWARM_KEYS.CONTENT]
    if content is not None and not isinstance(content, str):
        raise TypeError(f"content must be str | None, got {type(content).__name__}")
    tool_call_id = data["tool_call_id"]
    if not isinstance(tool_call_id, str):
        raise TypeError(f"tool_call_id must be str, got {type(tool_call_id).__name__}")
    tool_name = data["tool_name"]
    if not isinstance(tool_name, str):
        raise TypeError(f"tool_name must be str, got {type(tool_name).__name__}")
    # returning the history tool message
    return HistoryToolMessage(
        role=role,
        content=copy.deepcopy(content),
        tool_call_id=copy.deepcopy(tool_call_id),
        tool_name=copy.deepcopy(tool_name),
    )

def dict_to_history_message(d: dict[str, Any]) -> HistoryMessage:
    msg = convert_to_type(d, HistoryMessage)
    if not isinstance(msg, HistoryMessage):
        raise ConversionError(f"Expected HistoryMessage, got {type(msg).__name__}")
    return msg

def chat_completion_message_to_history_completion_message(
    message: ChatCompletionMessage,
    *,
    active_agent_role: MessageRole,
    permissions: set[str] | None = None,
    force_active_role: bool = True,
) -> HistoryCompletionMessage:
    """
    Convert a ChatCompletionMessage into a HistoryCompletionMessage.
    Args:
        message: The chat-completion message to convert.
        active_agent_role: The simulated role of the speaking agent.
        permissions: Optional visibility permissions for the history role.
        force_active_role: If True, use active_agent_role as the history message_role.
            This is useful when provider outputs always label messages as "assistant"
            even when the simulated speaker is the user.
    Returns:
        HistoryCompletionMessage
    """
    if message.content is None and not message.tool_calls:
        raise ValueError(
            "Invalid assistant message: no content and no tool_calls. "
            "Tool-only messages may have empty content, but a message with no text and no tools is invalid."
        )
    history_role = HistoryMessageRole(
        message_role=active_agent_role if force_active_role else message.role,
        permissions=set() if permissions is None else set(permissions),
    )
    history_msg = convert_to_class(
        message,
        HistoryCompletionMessage,
        overrides={
            SWARM_KEYS.ROLE: history_role,
            SWARM_KEYS.CONTENT: "" if message.content is None else message.content,
        },
    )
    return history_msg
