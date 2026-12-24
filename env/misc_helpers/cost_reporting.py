from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.misc_helpers.gen_cost_tracking import (
    GenerationCostTracker,
    render_generation_cost_summary,
    summarize_usage_entries,
)
from llm.helpers.types import LLMUsage

from dataclasses import replace
import logging
import os
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from env.gen_helpers.task_generation import GenerationLLMUsage


"""Cost calculations"""

def _get_llm_usage_for_cost_reporting(usage: LLMUsage, default_model: str | None) -> LLMUsage:
    """Use the logical model's estimate when a provider reports a deployment target."""
    pricing_model = usage.requested_model or default_model
    if not pricing_model or "/deployments/" not in usage.model: return usage
    return replace(usage, model=pricing_model, requested_model=None)

def _summarize_usage(
    all_usage: list[LLMUsage] | list["GenerationLLMUsage"],
    model: str | None,
) -> dict[str, Any]:
    if not all_usage: return summarize_usage_entries(all_usage, default_model=model)
    def _is_llm_usage_list(usages: list[LLMUsage] | list["GenerationLLMUsage"]) -> TypeGuard[list[LLMUsage]]:
        return all(type(usage) is LLMUsage for usage in usages)
    if _is_llm_usage_list(all_usage):
        pricing_usage = [
            _get_llm_usage_for_cost_reporting(usage, model)
            for usage in all_usage
        ]
        return summarize_usage_entries(pricing_usage)
    from env.gen_helpers.task_generation import GenerationLLMUsage
    if not all(type(usage) is GenerationLLMUsage for usage in all_usage):
        raise TypeError(
            "all_usage must contain only LLMUsage or only GenerationLLMUsage records"
        )
    tracker = GenerationCostTracker(default_model=model)
    tracker.extend(all_usage)
    summary = tracker.summarize()
    return {
        "prompt_tokens": summary.prompt_tokens,
        "completion_tokens": summary.completion_tokens,
        "total_cost_usd": summary.total_cost_usd,
        "cost_unavailable": summary.cost_unavailable,
    }

def calc_and_record_usage_cost(
    all_usage: list[LLMUsage] | list["GenerationLLMUsage"],
    cost_dir: str,
    cost_file: str,
    model: str | None = None,
    logger: logging.Logger | None = None
) -> dict:
    "Calculates experiment cost from homogeneous simulation or generation usage."
    summary = _summarize_usage(all_usage, model)
    total_usage = {
        "prompt_tokens": summary["prompt_tokens"],
        "completion_tokens": summary["completion_tokens"],
    }
    total_cost = round(summary["total_cost_usd"], 5)
    # writing the cost
    if total_cost > 0 and not summary["cost_unavailable"]:
        write_data_file(str(total_cost) + '\n', cost_dir, cost_file, option='a')
    cost_list_str = read_data_file(cost_dir, cost_file, parse_json=False) if os.path.exists(os.path.join(cost_dir, cost_file)) else "0\n"
    cost_lines = [line for line in cost_list_str.splitlines() if line.strip()]
    all_exper_cost = sum(list(map(float, cost_lines))) if cost_lines else 0.0
    return {
        "Total Tokens": (
            None
            if total_usage["prompt_tokens"] is None or total_usage["completion_tokens"] is None
            else total_usage["prompt_tokens"] + total_usage["completion_tokens"]
        ),
        "Prompt Tokens": total_usage['prompt_tokens'],
        "Completion Tokens": total_usage['completion_tokens'],
        "Total Cost (USD)": total_cost,
        "All Experiment Cost (USD)": round(all_exper_cost, 5),
        "Cost Status": "unavailable" if summary["cost_unavailable"] else "available",
    }

def get_all_usage_str(all_usage_cost: dict) -> str:
    "returns the string representation of the sum usage cost"
    return render_generation_cost_summary(all_usage_cost)
