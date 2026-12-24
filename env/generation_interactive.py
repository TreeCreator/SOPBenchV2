"""
Interactive generation handler.

This module keeps env.generation intact by temporarily patching baseline async
task generation with an interactive variant.
"""

from __future__ import annotations

import os
from typing import Callable

from env import generation as generation_module
from env import generation_baseline as generation_baseline_module
from env.gen_helpers.interactive.runtime import (
    InteractiveEventLogger,
    InteractiveRuntime,
    set_interactive_runtime,
)
from env.gen_helpers.interactive.task import (
    async_generate_task_interactive,
)
from env.gen_helpers.generation_diagnostics import resolve_generation_diagnostics_identity
from env.gen_helpers.generation_model_policy import require_model_execution_allowed


def _build_interactive_log_paths(stem_identity: str, args) -> tuple[str, str]:
    stem = f"generation_interactive_{stem_identity}"
    interactive_filename = f"{stem}.jsonl"
    prompt_filename = f"{stem}.prompts.jsonl"
    interactive_log_path = os.path.join(args.diagnostics_dir, "interactive_logs", interactive_filename)
    prompt_log_path = os.path.join(args.diagnostics_dir, "interactive_prompts", prompt_filename)
    return interactive_log_path, prompt_log_path


async def _async_generation_handler_interactive_impl(args, parser, arg_groups, sensitive_information: list[str]):
    require_model_execution_allowed(args, purpose="ordinary generation")
    encoded_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    diagnostics_identity = resolve_generation_diagnostics_identity(
        args,
        parser,
        encoded_arg_keys,
        hidden_arg_keys,
        exposed_arg_keys,
    )
    interactive_log_path, prompt_log_path = _build_interactive_log_paths(diagnostics_identity, args)
    runtime = InteractiveRuntime(
        InteractiveEventLogger(interactive_log_path),
        prompt_logger=InteractiveEventLogger(prompt_log_path),
    )
    original_baseline_async_generate_task: Callable = generation_baseline_module.async_generate_task
    generation_baseline_module.async_generate_task = async_generate_task_interactive  # type: ignore[assignment]
    set_interactive_runtime(runtime)
    try:
        return await generation_module.async_generation_handler(args, parser, arg_groups, sensitive_information)
    finally:
        generation_baseline_module.async_generate_task = original_baseline_async_generate_task  # type: ignore[assignment]
        set_interactive_runtime(None)


async def async_generation_handler_interactive(args, parser, arg_groups, sensitive_information: list[str]):
    return await _async_generation_handler_interactive_impl(args, parser, arg_groups, sensitive_information)
