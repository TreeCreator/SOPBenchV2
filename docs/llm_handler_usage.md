# LLM Handler Usage

The reusable LLM entry point is `LLMHandler`. Application code should prefer the public methods below instead of reaching into provider clients, adapters, or `inference()`.

## Integration Dependencies

For text generation in another application, bring over `llm/generation/`, `llm/providers/`, `llm/helpers/`, and `llm/tool_calling/`. The generation handler imports the tool-calling helpers even for text-only requests. Include `llm/embeddings/` if the application also uses the embedding handler. The project's Python dependencies are listed in [`pyproject.toml`](../pyproject.toml).

The generation handler imports `get_logger()` from `env.misc_helpers.logs_and_metrics`. When porting the LLM layer, bring over the logging helper and its dependencies or adapt that import to your application's logger. The benchmark's conversation orchestration lives in `llm/agent.py`, `llm/core.py`, `env/simulation.py`, and `env/sim_helpers/`.

## Text Completion

```python
import asyncio
import os

from llm.generation import LLMHandler
from llm.helpers.types import ProviderRequestOptions


async def main():
    keys = {"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]}
    async with LLMHandler("gpt-4o-mini", keys=keys) as llm:
        answer = await llm.complete_text(
            messages=[{"role": "user", "content": "Summarize this document."}],
            options=ProviderRequestOptions(max_tokens=500, temperature=0.2),
        )
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
```

The context manager closes the provider client when the block exits. Run the remaining snippets inside that block with the same `llm` instance.

## Result Metadata

Use `complete_result()` when the caller needs normalized metadata for logging, RAG traces, token accounting, or tool calls.

```python
result = await llm.complete_result(
    messages=[{"role": "user", "content": "Answer from the retrieved context."}],
)

print(result.text)
print(result.provider)
print(result.model)
print(result.total_tokens)
print(result.finish_reason)
```

## Streaming

```python
async for chunk in llm.stream(messages=[{"role": "user", "content": "Draft a short answer."}]):
    print(chunk.text or "", end="")
```

## JSON Output

```python
data = await llm.complete_json(
    messages=[{"role": "user", "content": "Extract the invoice fields."}],
    schema={
        "type": "object",
        "properties": {
            "invoice_id": {"type": "string"},
            "total": {"type": "number"},
        },
    },
)
```

## Per-Request Options

`ProviderRequestOptions` is for provider-neutral call options. Provider-specific extras can go in `params`.

```python
options = ProviderRequestOptions(
    temperature=0.0,
    top_p=1.0,
    max_tokens=800,
    timeout=30.0,
    retry_max_attempts=3,
)

result = await llm.complete_result(
    messages=[{"role": "user", "content": "Use the retrieved passages only."}],
    options=options,
)
```
