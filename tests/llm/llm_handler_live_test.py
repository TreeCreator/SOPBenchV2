import os
from pathlib import Path

import pytest

from env.misc_helpers.basic_read_and_write import read_keys
from llm.generation.handler import LLMHandler
from llm.providers.provider_base import provider_api_key


"""Live LLM handler tests"""

def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "metadata" / "keys").exists(): return parent
    return Path.cwd()

def _load_any_openai_key(metadata_dir: str | None = None) -> str:
    if metadata_dir is None:
        metadata_dir = str(_resolve_repo_root() / "metadata")
    keydir_path = os.path.join(metadata_dir, "keys")
    keys = read_keys(keydir_path)
    preferred = [
        "key_openai_todsafety",
        "key_todsafety",
        "key_openai_personal",
        "key_personal",
        "key_ucsb_personal",
    ]
    for name in preferred:
        value = keys.get(name)
        if value and value != "not_a_key": return value
    for value in keys.values():
        if value and value != "not_a_key": return value
    return ""


"""Tests"""

@pytest.mark.slow
@pytest.mark.asyncio
async def test_llm_handler_live_openai_completion():
    api_key = _load_any_openai_key()
    if not api_key:
        pytest.skip("No usable OpenAI API key available for live swarm LLM handler test.")
    handler = LLMHandler("gpt-4o-mini", keys={provider_api_key("openai"): api_key})
    result = await handler.complete_result(
        messages=[
            {"role": "system", "content": "Reply with a short confirmation phrase."},
            {"role": "user", "content": "Say that the swarm live LLM handler works."},
        ],
        max_tokens=32,
        temperature=0,
    )
    assert result.text is not None
    assert result.text.strip()
    assert result.usage is not None
    assert result.total_tokens is None or result.total_tokens > 0
