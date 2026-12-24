"""Agent definition"""

from llm.helpers.types import MessageRole
from llm.generation.handler import LLMHandler
# python imports
from collections.abc import Callable
from typing import Any, Literal
# Third-party imports
from pydantic import BaseModel, Field

class Agent(BaseModel):
    """
    Defines the specifications of an agent.
    
    Attributes:
        agent_model_name (Optional[str]): same as model_name in the handler
        testing_responses (Optional[list[str]]): pre-defined responses used for testing agent workflows
    """
    model_config = {"arbitrary_types_allowed": True}
    name: str = "Agent"
    role: MessageRole = "assistant"
    client: LLMHandler | None = None
    agent_model_name: str | None = None
    instructions: str = "You are a helpful agent."
    system: BaseModel | None = None
    functions: list[Callable[..., Any] | dict[str, Any]] = Field(default_factory=list)
    parallel_tool_calls: bool = False
    tool_call_mode: Literal["fc", "react", "act-only"] = "fc"
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 512
    default_response: str = ""
    response_repeat: bool = True
    testing_responses: list[str] | None = None
    @property
    def id(self) -> str: return f"{self.role} ({self.name})"


class Response(BaseModel):
    messages: list[dict] = Field(default_factory=list)
    agent: Agent | None = None
    context_variables: dict = Field(default_factory=dict)


class Result(BaseModel):
    """
    Encapsulates the possible return values for an agent function.

    Attributes:
        value (str): The result value as a string.
        agent (Agent): The agent instance, if applicable.
        context_variables (dict): A dictionary of context variables.
    """
    value: str = ""
    agent: Agent | None = None
    context_variables: dict = Field(default_factory=dict)
