"""Native provider tool-calling strategy."""

import copy


async def async_native_tool_calling(
    chat_completion_func,
    chat_completion_params,
    tools,
    *,
    parallel_tool_calls: bool | None = None,
):
    """
    Call a provider's native tool-calling API using OpenAI-shaped tool specs.
    """
    native_params = copy.deepcopy(chat_completion_params)
    native_params["tools"] = copy.deepcopy(tools)
    if parallel_tool_calls is not None:
        native_params["parallel_tool_calls"] = parallel_tool_calls
    return await chat_completion_func(**native_params)
