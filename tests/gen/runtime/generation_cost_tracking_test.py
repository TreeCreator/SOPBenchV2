import json
import threading
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import pytest

import env.gen_helpers.generation_costs as generation_costs
import env.misc_helpers.cost_reporting as cost_reporting
from env.misc_helpers.cost_reporting import calc_and_record_usage_cost
import env.misc_helpers.gen_cost_tracking as gen_cost_tracking
from env.misc_helpers.cost_reporting import get_all_usage_str
from env.misc_helpers.gen_cost_tracking import (
    GenerationCostSummary,
    build_model_display,
    calculate_run_cost,
    refresh_cost_markdown,
    render_cost_markdown,
    render_generation_cost_summary,
    read_cost_run_jsons,
    write_cost_run_json,
    summarize_usage_entries,
)

def _use_test_runtime_registry(
    monkeypatch: pytest.MonkeyPatch,
    project_root: Path,
) -> None:
    import env.misc_helpers.lock_manager as lock_module

    actual_dir_lock = lock_module.dir_lock

    def test_dir_lock(*args, **kwargs):
        kwargs.setdefault("project_root", project_root)
        return actual_dir_lock(*args, **kwargs)

    monkeypatch.setattr(lock_module, "dir_lock", test_dir_lock)

def _usage(
    prompt_tokens: int,
    completion_tokens: int,
    model: str = "gpt-5-mini",
    *,
    provider: str = "test-provider",
    metadata: dict | None = None,
    requested_model: str | None = None,
    local_cache_hit: bool = False,
):
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    total_tokens = prompt_tokens + completion_tokens
    payload: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if metadata is not None:
        payload["metadata"] = metadata
    return _normalize_generation_usage_semantics(
        SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        payload,
        model=model,
        provider=provider,
        local_cache_hit=local_cache_hit,
        **(
            {"requested_model": requested_model}
            if requested_model is not None
            else {}
        ),
    )


def _canonical_source_run_identity(
    *,
    seed: int = 42,
    digest_override: str | None = None,
    generation_model: str = "model",
    planner_model: str = "planner",
    critic_model: str = "critic",
) -> dict[str, Any]:
    from env.gen_helpers.generation_run_index import (
        build_generation_run_identity_key,
    )

    run_args: dict[str, Any] = {
        "domain": "abcd",
        "dependency_option": "full",
        "num_tasks_in_single_sequence": 1,
        "num_sequences": 10,
        "prop_succ_goals": 0.5,
        "goal_selection_exponent": 1.0,
        "goal_selection_dep_weight": 0.5,
        "repla_goal_selection": False,
        "generation_limit_task": 5,
        "generation_limit_taskseq": 5,
        "failure_mode": 0,
        "min_taskseq_gensuccprop": 0.0,
        "generation_model": generation_model,
        "temperature": 0.7,
        "top_p": 1.0,
        "max_completion_tokens": 1000,
        "manual_task_input": False,
        "manual_task_dir": "",
        "manual_task_file": "",
        "seed": seed,
        "generation_type": "future_aware",
        "enforce_semantic_constraint_groups": True,
        "planner_model": planner_model,
        "critic_model": critic_model,
        "planner_max_retries": 3,
    }
    identity = build_generation_run_identity_key(run_args)
    return {
        "digest": identity.digest if digest_override is None else digest_override,
        **identity.payload,
    }


def _diagnostic_attempt(
    *,
    attempt: int,
    disposition: str,
    usage_entries: tuple[Any, ...] = (),
) -> dict[str, Any]:
    return {
        "phase": "realization",
        "attempt": attempt,
        "disposition": disposition,
        "rationale": "",
        "planning_result": None,
        "validation_errors": (),
        "diagnostics": (),
        "usage_entries": usage_entries,
    }


def test_single_model_completed_run_summary():
    summary = summarize_usage_entries([_usage(120, 30)])

    assert summary["prompt_tokens"] == 120
    assert summary["completion_tokens"] == 30
    assert summary["total_tokens"] == 150
    assert summary["cost_unavailable"] is False
    assert summary["models_used"] == ["gpt-5-mini"]
    assert calculate_run_cost([_usage(120, 30)]) == pytest.approx(
        (0.25 * 120 + 2.0 * 30) / 1_000_000
    )

    rendered = render_generation_cost_summary(summary)
    assert "Total Experiment Cost" in rendered
    assert "gpt-5-mini" in rendered
    assert "$" in rendered
    assert "model_display" not in rendered
    assert "primary_model" not in rendered
    assert "planner_model" not in rendered
    assert "critic_model" not in rendered


def test_mapping_based_rendered_summary_has_expected_visible_keys():
    summary = summarize_usage_entries(
        [_usage(120, 30)],
        primary_model="gpt-5-mini",
    )
    rendered = render_generation_cost_summary(summary)
    visible_keys = {
        line.split()[0]
        for line in rendered.splitlines()
        if line and not line.startswith("-")
    }

    assert "All" not in rendered
    assert visible_keys == {
        "Completion",
        "Cost",
        "Model",
        "Models",
        "Prompt",
        "Total",
    }


def test_single_model_no_role_summary_does_not_leak_internal_fields():
    summary = summarize_usage_entries([_usage(12, 8)])

    rendered = render_generation_cost_summary(summary)

    assert "gpt-5-mini" in rendered
    assert "model_display" not in rendered
    assert "primary_model" not in rendered
    assert "planner_model" not in rendered
    assert "critic_model" not in rendered


def test_mixed_model_run_explicitly_tags_planner_and_critic_usage():
    entries = [
        _usage(80, 20, "gpt-5-mini"),
        _usage(15, 5, "o3"),
        _usage(25, 10, "claude-sonnet-4-6"),
    ]

    summary = summarize_usage_entries(
        entries,
        primary_model="gpt-5-mini",
        planner_model="o3",
        critic_model="claude-sonnet-4-6",
    )

    assert summary["prompt_tokens"] == 120
    assert summary["completion_tokens"] == 35
    assert summary["models_used"] == ["claude-sonnet-4-6", "gpt-5-mini", "o3"]
    assert summary["model_display"] == "primary=gpt-5-mini; planner=o3; critic=claude-sonnet-4-6"

    rendered = render_generation_cost_summary(summary)
    assert "Model Display" in rendered
    assert "primary=gpt-5-mini" in rendered
    assert "planner=o3" in rendered
    assert "critic=claude-sonnet-4-6" in rendered
    assert "model_display" not in rendered
    assert "primary_model" not in rendered
    assert "planner_model" not in rendered
    assert "critic_model" not in rendered


def test_normal_run_prices_distinct_canonical_requested_models_and_persists_reported_models():
    from env.gen_helpers.generation_costs import setup_generation_cost_tracking
    from env.gen_helpers.planner.service import _build_usage_entry
    from env.gen_helpers.planner.types import BlueprintAdmissibilityDecision
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    requested_models = {
        "primary": "gpt-5-nano",
        "planner": "deepseek-v4-pro",
        "critic": "claude-sonnet-4-6",
    }
    reported_models = {
        "primary": "gpt-5-nano-2025-08-07",
        "planner": "accounts/fireworks/models/deepseek-v4-pro",
        "critic": "claude-sonnet-4-6-2026-01-01",
    }

    def canonical(role: str):
        return _normalize_generation_usage_semantics(
            SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            model=reported_models[role],
            provider="test-provider",
            requested_model=requested_models[role],
        )

    primary_usage = canonical("primary")
    planner_source = canonical("planner")
    critic_source = canonical("critic")
    planner_usage = _build_usage_entry(
        requested_models["planner"], planner_source
    )
    critic_usage = _build_usage_entry(
        requested_models["critic"], critic_source
    )
    admission = BlueprintAdmissibilityDecision(
        admitted=True,
        usage_entries=[planner_usage],
    )
    assert admission.usage_entries[0] is planner_source
    assert planner_usage is planner_source
    assert critic_usage is critic_source

    args = SimpleNamespace(
        diagnostics_dir="unused-v16-cost-dir",
        domain="bank",
        num_tasks_in_single_sequence=1,
        generation_model=requested_models["primary"],
        planner_model=requested_models["planner"],
        critic_model=requested_models["critic"],
    )
    _costs_dir, tracker = setup_generation_cost_tracking(
        args=args,
        timestamp="20260719-000000",
        requested_task_sequences=1,
        start_time=1.0,
    )
    tracker.extend(admission.usage_entries)
    tracker.extend([critic_usage, primary_usage])

    summary = tracker.summarize()
    assert set(summary.models_used) == set(requested_models.values())
    assert len(summary.usage_entries) == 3
    entries_by_reported_model = {
        entry.to_dict()["model"]: entry for entry in summary.usage_entries
    }
    for role, reported_model in reported_models.items():
        entry = entries_by_reported_model[reported_model]
        assert entry.model == requested_models[role]
        assert entry.cost_available is True
        assert entry.cost_usd > 0
        assert any(
            entry.canonical_usage is usage
            for usage in (primary_usage, planner_source, critic_source)
        )

    sidecar = summary.to_dict()
    persisted_by_reported_model = {
        entry["model"]: entry for entry in sidecar["usage_entries"]
    }
    for role, reported_model in reported_models.items():
        persisted = persisted_by_reported_model[reported_model]
        assert persisted["requested_model"] == requested_models[role]

    reloaded = GenerationCostSummary.from_mapping(sidecar)
    assert set(reloaded.models_used) == set(requested_models.values())
    assert all(entry.cost_available for entry in reloaded.usage_entries)
    assert all(entry.cost_usd > 0 for entry in reloaded.usage_entries)
    assert {
        entry.to_dict()["model"] for entry in reloaded.usage_entries
    } == set(reported_models.values())


def test_planner_bridge_rejects_contradictory_requested_model_context():
    from env.gen_helpers.planner.service import _build_usage_entry
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    canonical = _normalize_generation_usage_semantics(
        SimpleNamespace(
            prompt_tokens=2,
            completion_tokens=3,
            total_tokens=5,
        ),
        {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        model="gpt-5-nano",
        provider="openai",
    )

    with pytest.raises(ValueError, match="requested model context"):
        _build_usage_entry("o3", canonical)


def test_provider_ingress_rejects_malformed_requested_model_context():
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    with pytest.raises(ValueError, match="requested model"):
        _normalize_generation_usage_semantics(
            SimpleNamespace(
                prompt_tokens=2,
                completion_tokens=3,
                total_tokens=5,
            ),
            {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            model="gpt-5-nano-2025-08-07",
            provider="openai",
            requested_model="",
        )


def test_zero_usage_run_returns_zeroed_summary_and_terminal_text(tmp_path):
    summary = summarize_usage_entries([])

    assert summary["prompt_tokens"] == 0
    assert summary["completion_tokens"] == 0
    assert summary["total_tokens"] == 0
    assert summary["total_cost_usd"] == 0
    assert summary["cost_unavailable"] is False

    cost_summary = calc_and_record_usage_cost([], str(tmp_path), "cost.txt", model="gpt-5-mini")
    assert cost_summary == {
        "Total Tokens": 0,
        "Prompt Tokens": 0,
        "Completion Tokens": 0,
        "Total Cost (USD)": 0.0,
        "All Experiment Cost (USD)": 0.0,
        "Cost Status": "available",
    }
    rendered = get_all_usage_str(cost_summary)
    assert "Total Experiment Cost" in rendered
    assert "model_display" not in rendered
    assert "primary_model" not in rendered
    assert "planner_model" not in rendered
    assert "critic_model" not in rendered


def test_calc_and_record_usage_cost_accepts_llm_usage_without_tracker(tmp_path, monkeypatch):
    from llm.helpers.types import (
        CompletionTokensDetails,
        CompletionUsage,
        LLMUsage,
        PromptTokensDetails,
    )

    usage = LLMUsage(
        model="gpt-5-mini",
        provider="openai",
        requested_model="gpt-5-mini",
        usage=CompletionUsage(
            completion_tokens=1_000_000,
            prompt_tokens=1_000_000,
            total_tokens=2_000_000,
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=100),
            prompt_tokens_details=PromptTokensDetails(cached_tokens=200),
        ),
    )
    monkeypatch.setattr(
        cost_reporting,
        "GenerationCostTracker",
        lambda **_kwargs: pytest.fail("simulation usage must not construct GenerationCostTracker"),
    )
    summary = calc_and_record_usage_cost(
        [usage],
        str(tmp_path),
        "cost.txt",
    )

    assert summary == {
        "Total Tokens": 2_000_000,
        "Prompt Tokens": 1_000_000,
        "Completion Tokens": 1_000_000,
        "Total Cost (USD)": 2.25,
        "All Experiment Cost (USD)": 2.25,
        "Cost Status": "available",
    }


def test_llm_usage_deployment_uses_requested_model_cost_estimate(tmp_path):
    from llm.helpers.types import (
        CompletionTokensDetails,
        CompletionUsage,
        LLMUsage,
        PromptTokensDetails,
    )

    deployment_model = "accounts/example/deployments/jgp5sqs5"
    usage = LLMUsage(
        model=deployment_model,
        provider="fireworks",
        requested_model="minimax-m2.5",
        usage=CompletionUsage(
            completion_tokens=1_000_000,
            prompt_tokens=1_000_000,
            total_tokens=2_000_000,
            completion_tokens_details=CompletionTokensDetails(),
            prompt_tokens_details=PromptTokensDetails(),
        ),
    )

    summary = calc_and_record_usage_cost([usage], str(tmp_path), "cost.txt")

    assert usage.model == deployment_model
    assert usage.requested_model == "minimax-m2.5"
    assert summary["Total Cost (USD)"] == 1.5
    assert summary["Cost Status"] == "available"


def test_generation_usage_deployment_uses_logical_model_estimate_and_round_trips(tmp_path):
    from env.gen_helpers.task_generation import _normalize_generation_usage
    from llm.helpers.types import LLMResult
    from openai.types import CompletionUsage

    deployment_model = "accounts/example/deployments/jgp5sqs5"
    requested_model = "minimax-m2.5"
    raw_response = SimpleNamespace(
        choices=[],
        model=deployment_model,
        usage=CompletionUsage(
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            total_tokens=2_000_000,
        ),
    )
    result = LLMResult.from_completion(raw_response, provider="fireworks")
    handler = SimpleNamespace(
        model_name=requested_model,
        provider="fireworks",
    )
    usage = _normalize_generation_usage(
        result,
        handler,
        requested_model=requested_model,
    )
    tracker = gen_cost_tracking.GenerationCostTracker(
        run_id="deployment-cost-round-trip",
        primary_model=requested_model,
        default_model=requested_model,
    )

    entry = tracker.record_usage(usage)
    summary = tracker.summarize()
    costs_gen_dir = tmp_path / "costs" / "gen"
    output_path = Path(tracker.write_run_json(costs_gen_dir))
    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    [reloaded] = read_cost_run_jsons(costs_gen_dir)
    reloaded_entry = reloaded.usage_entries[0]

    assert usage.model == deployment_model
    assert usage.requested_model == requested_model
    assert summary.models_used == (requested_model,)
    assert summary.total_cost_usd == 1.5
    assert entry.model == requested_model
    assert entry.source_model == deployment_model
    assert entry.canonical_usage is usage
    assert output_path == (
        costs_gen_dir / "records" / "deployment-cost-round-trip.json"
    )
    assert persisted["usage_entries"][0]["model"] == deployment_model
    assert persisted["usage_entries"][0]["requested_model"] == requested_model
    assert reloaded.models_used == (requested_model,)
    assert reloaded.total_cost_usd == 1.5
    assert reloaded_entry.model == requested_model
    assert reloaded_entry.source_model == deployment_model
    assert reloaded_entry.requested_model == requested_model


def test_calc_and_record_usage_cost_accepts_generation_usage(tmp_path):
    summary = calc_and_record_usage_cost(
        [_usage(1_000_000, 1_000_000)],
        str(tmp_path),
        "cost.txt",
    )

    assert summary == {
        "Total Tokens": 2_000_000,
        "Prompt Tokens": 1_000_000,
        "Completion Tokens": 1_000_000,
        "Total Cost (USD)": 2.25,
        "All Experiment Cost (USD)": 2.25,
        "Cost Status": "available",
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_calc_and_record_usage_cost_rejects_mixed_usage(tmp_path, reverse):
    from llm.helpers.types import (
        CompletionTokensDetails,
        CompletionUsage,
        LLMUsage,
        PromptTokensDetails,
    )

    simulation_usage = LLMUsage(
        model="gpt-5-mini",
        provider="openai",
        requested_model="gpt-5-mini",
        usage=CompletionUsage(
            completion_tokens=1,
            prompt_tokens=1,
            total_tokens=2,
            completion_tokens_details=CompletionTokensDetails(),
            prompt_tokens_details=PromptTokensDetails(),
        ),
    )
    generation_usage = _usage(1, 1)
    all_usage = [simulation_usage, generation_usage]
    if reverse:
        all_usage.reverse()

    with pytest.raises(TypeError, match="only LLMUsage or only GenerationLLMUsage"):
        calc_and_record_usage_cost(all_usage, str(tmp_path), "cost.txt")
    assert not (tmp_path / "cost.txt").exists()


def test_empty_run_id_sidecar_round_trips_without_overwrite(tmp_path):
    costs_gen_dir = tmp_path / "costs" / "gen"
    first = GenerationCostSummary(
        run_id="",
        domain="bank",
        status="completed",
        requested_sequences=1,
        completed_sequences=1,
        prompt_tokens=10,
        completion_tokens=5,
        total_cost_usd=0.001,
    )
    second = GenerationCostSummary(
        run_id="",
        domain="bank",
        status="completed",
        requested_sequences=1,
        completed_sequences=1,
        prompt_tokens=20,
        completion_tokens=10,
        total_cost_usd=0.002,
    )

    first_path = Path(write_cost_run_json(costs_gen_dir, first))
    second_path = Path(write_cost_run_json(costs_gen_dir, second))
    round_tripped = read_cost_run_jsons(costs_gen_dir)

    assert first_path.parent == costs_gen_dir / "records"
    assert second_path.parent == costs_gen_dir / "records"
    assert not list(costs_gen_dir.glob("*.json"))
    assert first_path.name != "run.json"
    assert second_path.name != "run.json"
    assert first_path.name != second_path.name
    assert {summary.run_id for summary in round_tripped} == {first_path.stem, second_path.stem}
    prompt_token_counts = [summary.prompt_tokens for summary in round_tripped]
    assert all(count is not None for count in prompt_token_counts)
    assert sorted(count for count in prompt_token_counts if count is not None) == [10, 20]


def test_unsupported_model_with_none_pricing_marks_cost_unavailable():
    summary = summarize_usage_entries(
        [_usage(10, 5, "unsupported-model-without-pricing")]
    )

    assert summary["prompt_tokens"] == 10
    assert summary["completion_tokens"] == 5
    assert summary["total_cost_usd"] == 0
    assert summary["cost_unavailable"] is True
    assert "unavailable" in render_generation_cost_summary(summary).lower()


def test_provider_neutral_usage_records_provider_model_and_raw_usage():
    usage = _usage(
        10,
        5,
        "unpriced-provider-model",
        provider="anthropic",
        metadata={"service_tier": "priority"},
    )

    entry = gen_cost_tracking.normalize_usage_entry(usage)

    assert entry.provider == "anthropic"
    assert entry.model == "unpriced-provider-model"
    assert entry.prompt_tokens == 10
    assert entry.completion_tokens == 5
    assert entry.total_tokens == 15
    assert entry.raw_usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "metadata": {"service_tier": "priority"},
    }
    assert entry.cost_available is False


def test_local_cache_replay_retains_logical_usage_with_zero_billable_cost():
    replay = _usage(
        7,
        3,
        "gpt-5-mini",
        provider="openai",
        local_cache_hit=True,
    )

    entry = gen_cost_tracking.normalize_usage_entry(replay)
    summary = summarize_usage_entries([replay])

    assert entry.local_cache_hit is True
    assert entry.prompt_tokens == 7
    assert entry.completion_tokens == 3
    assert entry.total_tokens == 10
    assert entry.cost_available is True
    assert entry.cost_usd == 0.0
    assert entry.to_dict()["local_cache_hit"] is True
    assert summary["prompt_tokens"] == 7
    assert summary["completion_tokens"] == 3
    assert summary["total_tokens"] == 10
    assert summary["total_cost_usd"] == 0.0


def test_persisted_local_cache_replay_is_repriced_to_zero() -> None:
    summary = GenerationCostSummary.from_mapping(
        {
            "run_id": "cache-replay-run",
            "primary_model": "gpt-5-mini",
            "usage_entries": [
                {
                    "model": "gpt-5-mini",
                    "provider": "openai",
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "total_tokens": 10,
                    "cost_usd": 999.0,
                    "cost_available": True,
                    "local_cache_hit": True,
                }
            ],
        }
    )

    assert summary.prompt_tokens == 7
    assert summary.completion_tokens == 3
    assert summary.total_tokens == 10
    assert summary.total_cost_usd == 0.0
    assert summary.usage_entries[0].local_cache_hit is True
    assert summary.usage_entries[0].cost_usd == 0.0


@pytest.mark.parametrize(
    ("reported_model", "requested_model"),
    [
        ("accounts/fireworks/models/deepseek-v4-pro", "deepseek-v4-pro"),
        ("gpt-5-nano-2025-08-07", "gpt-5-nano"),
    ],
)
def test_provider_reported_model_alias_is_canonicalized_before_pricing(
    reported_model, requested_model
):
    entry = gen_cost_tracking.normalize_usage_entry(
        _usage(
            10,
            5,
            reported_model,
            requested_model=requested_model,
        ),
        default_model=requested_model,
    )

    assert entry.model == requested_model
    assert entry.canonical_usage is not None
    assert entry.canonical_usage.model == reported_model
    assert entry.to_dict()["model"] == reported_model
    assert entry.cost_available is True
    assert entry.cost_usd > 0


def test_historical_provider_alias_is_repriced_and_rendered_with_short_model_name():
    summary = GenerationCostSummary.from_mapping(
        {
            "run_id": "dmv-run",
            "domain": "dmv",
            "primary_model": "deepseek-v4-pro",
            "planner_model": "deepseek-v4-pro",
            "critic_model": "deepseek-v4-pro",
            "requested_sequences": 3,
            "completed_sequences": 3,
            "models_used": [
                "deepseek-v4-pro",
                "accounts/fireworks/models/deepseek-v4-pro",
            ],
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_cost_usd": 0,
            "cost_unavailable": True,
            "unavailable_models": ["accounts/fireworks/models/deepseek-v4-pro"],
            "usage_entries": [
                {
                    "model": "accounts/fireworks/models/deepseek-v4-pro",
                    "provider": "fireworks",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost_usd": 0,
                    "cost_available": False,
                }
            ],
        }
    )

    markdown = render_cost_markdown([summary])

    assert summary.models_used == ("deepseek-v4-pro",)
    assert summary.cost_unavailable is False
    assert summary.total_cost_usd > 0
    assert "| deepseek-v4-pro |" in markdown
    assert "accounts/fireworks/models" not in markdown
    assert "unavailable" not in markdown


def test_historical_usage_deserialization_seals_valid_exact_builtin_record():
    summary = GenerationCostSummary.from_mapping(
        {
            "run_id": "historical-run",
            "primary_model": "gpt-5-mini",
            "usage_entries": [
                {
                    "model": "gpt-5-mini",
                    "provider": "openai",
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "raw_usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                    },
                    "cost_usd": 0.0,
                    "cost_available": False,
                }
            ],
        }
    )

    persisted = summary.usage_entries[0]
    assert gen_cost_tracking.normalize_usage_entry(persisted) is persisted
    assert persisted.provider == "openai"
    assert persisted.total_tokens == 5
    assert persisted.raw_usage == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
        "total_tokens": 5,
    }


@pytest.mark.parametrize(
    "raw_usage",
    [
        {"input_tokens": 2, "output_tokens": 3},
        {"metadata": {"legacy_tier": "batch", "replayed": True}},
    ],
)
def test_historical_usage_deserialization_accepts_legacy_json_raw_shapes(
    raw_usage,
):
    summary = GenerationCostSummary.from_mapping(
        {
            "run_id": "legacy-raw-run",
            "primary_model": "gpt-5-mini",
            "usage_entries": [
                {
                    "model": "gpt-5-mini",
                    "provider": "openai",
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "raw_usage": raw_usage,
                    "cost_usd": 0.0,
                    "cost_available": False,
                }
            ],
        }
    )

    persisted = summary.usage_entries[0]
    assert persisted.raw_usage == raw_usage
    persisted_raw_usage = persisted.raw_usage
    assert persisted_raw_usage is not None
    with pytest.raises(TypeError):
        persisted_raw_usage["mutation"] = True


@pytest.mark.parametrize(
    "entry",
    [
        {
            "model": "gpt-5-mini",
            "prompt_tokens": True,
            "completion_tokens": 3,
            "total_tokens": 4,
            "cost_usd": 0.0,
            "cost_available": True,
        },
        {
            "model": "gpt-5-mini",
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 99,
            "cost_usd": 0.0,
            "cost_available": True,
        },
        {
            "model": "gpt-5-mini",
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
            "raw_usage": object(),
            "cost_usd": 0.0,
            "cost_available": True,
        },
    ],
)
def test_historical_usage_deserialization_rejects_malformed_records(entry):
    with pytest.raises(ValueError, match="persisted usage"):
        GenerationCostSummary.from_mapping(
            {
                "run_id": "historical-run",
                "primary_model": "gpt-5-mini",
                "usage_entries": [entry],
            }
        )


def test_historical_usage_deserialization_rejects_mapping_subclass():
    class _UsageDict(dict):
        pass

    with pytest.raises(ValueError, match="exact built-in dict"):
        GenerationCostSummary.from_mapping(
            {
                "run_id": "historical-run",
                "primary_model": "gpt-5-mini",
                "usage_entries": [
                    _UsageDict(
                        model="gpt-5-mini",
                        prompt_tokens=2,
                        completion_tokens=3,
                        total_tokens=5,
                        cost_usd=0.0,
                        cost_available=True,
                    )
                ],
            }
        )


def test_historical_usage_deserialization_rejects_raw_cycle():
    raw_usage: dict[str, Any] = {}
    raw_usage["cycle"] = raw_usage

    with pytest.raises(ValueError, match="persisted usage.*cycle"):
        GenerationCostSummary.from_mapping(
            {
                "run_id": "historical-run",
                "primary_model": "gpt-5-mini",
                "usage_entries": [
                    {
                        "model": "gpt-5-mini",
                        "prompt_tokens": 2,
                        "completion_tokens": 3,
                        "total_tokens": 5,
                        "raw_usage": raw_usage,
                        "cost_usd": 0.0,
                        "cost_available": True,
                    }
                ],
            }
        )


def test_provider_usage_object_is_json_safe_in_cost_sidecar():
    usage = _usage(
        10,
        5,
        "gpt-5-nano",
        provider="openai",
        metadata={"nested": {"cached_tokens": 2}},
    )

    entry = gen_cost_tracking.normalize_usage_entry(usage)

    assert entry.raw_usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "metadata": {"nested": {"cached_tokens": 2}},
    }
    json.dumps(entry.to_dict())


def test_provider_usage_cycle_is_replaced_with_json_safe_sentinel():
    from env.gen_helpers.task_generation import (
        _normalize_generation_usage_semantics,
    )

    raw_usage: dict[str, object] = {"prompt_tokens": 10}
    raw_usage["self"] = raw_usage
    raw_usage["completion_tokens"] = 5
    raw_usage["total_tokens"] = 15

    with pytest.raises(ValueError, match="cycle"):
        _normalize_generation_usage_semantics(
            SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
            raw_usage,
            model="gpt-5-nano",
            provider="openai",
        )


def test_missing_usage_tokens_are_recorded_as_incomplete_not_zeroed():
    historical = GenerationCostSummary.from_mapping(
        {
            "run_id": "incomplete-historical-run",
            "primary_model": "gemini-2.0-flash-001",
            "usage_entries": [
                {
                    "model": "gemini-2.0-flash-001",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "cost_usd": 0.0,
                    "cost_available": False,
                }
            ],
        }
    )

    summary = summarize_usage_entries(historical.usage_entries)

    assert summary["prompt_tokens"] is None
    assert summary["completion_tokens"] is None
    assert summary["total_tokens"] is None
    assert summary["cost_unavailable"] is True
    assert summary["usage_entries"][0].provider is None
    assert summary["usage_entries"][0].prompt_tokens is None
    assert summary["usage_entries"][0].completion_tokens is None


def test_merging_cost_summaries_preserves_incomplete_per_model_usage():
    baseline = GenerationCostSummary(
        models_used=("gemini-2.0-flash-001",),
        prompt_tokens=None,
        completion_tokens=None,
        cost_unavailable=True,
        per_model={
            "gemini-2.0-flash-001": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "cost_usd": 0.0,
                "cost_available": False,
            }
        },
    )
    current = GenerationCostSummary(
        models_used=("gemini-2.0-flash-001",),
        prompt_tokens=10,
        completion_tokens=5,
        cost_unavailable=False,
        per_model={
            "gemini-2.0-flash-001": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost_usd": 0.0,
                "cost_available": True,
            }
        },
    )

    merged = generation_costs._merge_generation_cost_summaries(baseline, current)

    assert merged.prompt_tokens is None
    assert merged.completion_tokens is None
    assert merged.per_model["gemini-2.0-flash-001"]["prompt_tokens"] is None
    assert merged.per_model["gemini-2.0-flash-001"]["completion_tokens"] is None
    assert merged.per_model["gemini-2.0-flash-001"]["total_tokens"] is None


def test_render_cost_markdown_overall_then_per_domain_sections():
    summaries = [
        GenerationCostSummary(
            run_id="run-bank",
            domain="bank",
            status="completed",
            requested_sequences=2,
            completed_sequences=2,
            num_tasks_in_single_sequence=10,
            models_used=("gpt-5-mini",),
            prompt_tokens=100,
            completion_tokens=50,
            total_cost_usd=0.0125,
        ),
        GenerationCostSummary(
            run_id="run-library",
            domain="library",
            status="failed",
            requested_sequences=4,
            completed_sequences=1,
            num_tasks_in_single_sequence=8,
            models_used=("o3", "claude-sonnet-4-6"),
            prompt_tokens=150,
            completion_tokens=60,
            total_cost_usd=0.031,
        ),
    ]

    markdown = render_cost_markdown(summaries)

    assert "## Overall cost summary" in markdown
    overall_section = markdown.split("## Bank", 1)[0]
    assert "|" not in overall_section
    assert "- Total tokens used across all domains: 360" in overall_section
    assert "- Bank: 150 tokens, $0.01250" in overall_section
    assert "- Library: 210 tokens, $0.03100" in overall_section
    assert "## Bank" in markdown
    assert "## Library" in markdown
    assert markdown.index("## Overall cost summary") < markdown.index("## Bank") < markdown.index("## Library")


def test_render_cost_markdown_uses_num_tasks_in_single_sequence_for_task_seq():
    summaries = [
        GenerationCostSummary(
            run_id="run-bank",
            domain="bank",
            status="completed",
            requested_sequences=5,
            completed_sequences=1,
            num_tasks_in_single_sequence=3,
            models_used=("gpt-5-mini",),
            prompt_tokens=100,
            completion_tokens=50,
            total_cost_usd=0.0125,
        )
    ]

    markdown = render_cost_markdown(summaries)

    assert "| 3 | 1 / 5 |" in markdown
    assert "| 5 | 1 / 5 |" not in markdown
    assert "(incomplete)" not in markdown


def test_generation_cost_helper_merges_resume_sidecar_totals():
    from env.gen_helpers.generation_costs import _merge_generation_cost_summaries

    baseline = GenerationCostSummary(
        run_id="persisted-run",
        domain="bank",
        status="failed",
        status_reason="GenerationFailureException: previous failure",
        num_tasks_in_single_sequence=1,
        requested_sequences=2,
        completed_sequences=1,
        primary_model="gpt-4.1-mini",
        models_used=("unknown-model",),
        prompt_tokens=10,
        completion_tokens=5,
        total_cost_usd=123.45,
        cost_unavailable=True,
        unavailable_models=("unknown-model",),
        per_model={
            "unknown-model": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cost_usd": 123.45,
                "cost_available": False,
            }
        },
    )
    current = GenerationCostSummary(
        run_id="new-run",
        domain="bank",
        status="completed",
        num_tasks_in_single_sequence=1,
        requested_sequences=2,
        completed_sequences=2,
        primary_model="gpt-4.1-mini",
        models_used=("gpt-4.1-mini",),
        prompt_tokens=4,
        completion_tokens=6,
        total_cost_usd=0.01,
        per_model={
            "gpt-4.1-mini": {
                "prompt_tokens": 4,
                "completion_tokens": 6,
                "total_tokens": 10,
                "cost_usd": 0.01,
                "cost_available": True,
            }
        },
    )

    merged = _merge_generation_cost_summaries(baseline, current)

    assert merged.run_id == "persisted-run"
    assert merged.status == "completed"
    assert merged.status_reason is None
    assert merged.prompt_tokens == 14
    assert merged.completion_tokens == 11
    assert merged.total_cost_usd == 123.46
    assert merged.cost_unavailable is True
    assert merged.per_model["unknown-model"]["cost_available"] is False
    assert merged.per_model["gpt-4.1-mini"]["completion_tokens"] == 6


def test_refresh_cost_markdown_renders_from_sidecar_jsons(tmp_path, monkeypatch):
    _use_test_runtime_registry(monkeypatch, tmp_path)
    costs_gen_dir = tmp_path / "costs" / "gen"
    write_cost_run_json(
        costs_gen_dir,
        GenerationCostSummary(
            run_id="bank-run",
            domain="bank",
            status="completed",
            num_tasks_in_single_sequence=1,
            requested_sequences=1,
            completed_sequences=1,
            prompt_tokens=10,
            completion_tokens=5,
            total_cost_usd=0.001,
        ),
    )

    output_path = refresh_cost_markdown(costs_gen_dir)
    markdown = Path(output_path).read_text(encoding="utf-8")

    assert output_path.endswith("cost.md")
    assert not list(costs_gen_dir.glob("*.json"))
    assert len(list((costs_gen_dir / "records").glob("*.json"))) == 1
    assert "## Overall cost summary" in markdown
    assert "## Bank" in markdown
    assert "| 1 | 1 / 1 |" in markdown
    locks_root = tmp_path / ".runtime" / "run-locks"
    assert locks_root.joinpath("registry.mutex").is_file()
    assert not tuple(locks_root.joinpath("invocations").glob("*.json"))
    assert not tuple(locks_root.joinpath("sessions").glob("*.json"))
    assert not tuple(locks_root.joinpath("resources").rglob("lock.json"))


def test_refresh_cost_markdown_serializes_concurrent_refreshes(tmp_path, monkeypatch):
    _use_test_runtime_registry(monkeypatch, tmp_path)
    costs_gen_dir = tmp_path / "costs" / "gen"
    write_cost_run_json(
        costs_gen_dir,
        GenerationCostSummary(
            run_id="bank-run",
            domain="bank",
            status="completed",
            num_tasks_in_single_sequence=1,
            requested_sequences=1,
            completed_sequences=1,
            prompt_tokens=10,
            completion_tokens=5,
            total_cost_usd=0.001,
        ),
    )
    write_cost_run_json(
        costs_gen_dir,
        GenerationCostSummary(
            run_id="dmv-run",
            domain="dmv",
            status="completed",
            num_tasks_in_single_sequence=2,
            requested_sequences=1,
            completed_sequences=1,
            prompt_tokens=20,
            completion_tokens=10,
            total_cost_usd=0.002,
        ),
    )

    entered = threading.Event()
    release = threading.Event()
    original_write = gen_cost_tracking._atomic_write_text
    markdown_writes = {"count": 0}

    def _slow_atomic_write(path, text):
        path_obj = Path(path)
        if path_obj.name == "cost.md":
            markdown_writes["count"] += 1
            if markdown_writes["count"] == 1:
                entered.set()
                assert release.wait(timeout=5)
        return original_write(path_obj, text)

    monkeypatch.setattr(gen_cost_tracking, "_atomic_write_text", _slow_atomic_write)

    first = threading.Thread(target=refresh_cost_markdown, args=(costs_gen_dir,))
    second = threading.Thread(target=refresh_cost_markdown, args=(costs_gen_dir,))
    first.start()
    assert entered.wait(timeout=5)
    second.start()
    release.set()
    first.join()
    second.join()

    markdown = (costs_gen_dir / "cost.md").read_text(encoding="utf-8")
    assert "## Bank" in markdown
    assert "## DMV" in markdown
    assert "| 1 | 1 / 1 | unknown |" in markdown
    assert "| 2 | 1 / 1 | unknown |" in markdown


def test_targeted_regeneration_operation_evidence_is_immutable_and_costed_once(
    tmp_path,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
        write_targeted_regeneration_diagnostics,
    )
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )

    first_usage = _usage(10, 4)
    discarded_usage = _usage(7, 3)
    sequence_attempts = {
        "2": (
            _diagnostic_attempt(
                attempt=1,
                disposition="COMPLETE_VALIDATOR_RETRY",
                usage_entries=(discarded_usage,),
            ),
            _diagnostic_attempt(
                attempt=2,
                disposition="ACCEPTED",
                usage_entries=(first_usage,),
            ),
        )
    }
    diagnostic = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-1",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts=sequence_attempts,
        final_disposition="COMMITTED",
        committed_transaction_identity="transaction-digest",
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-1",
        source_diagnostics=(diagnostic,),
        primary_model="gpt-5-mini",
    )

    assert operation.requested_replacements == 1
    assert operation.accepted_replacements == 1
    assert operation.usage_entries == (discarded_usage, first_usage)
    assert operation.summary.prompt_tokens == 17
    assert operation.summary.completion_tokens == 7
    mutable_statuses: Any = diagnostic.sequence_statuses
    mutable_attempt: Any = diagnostic.sequence_attempts["2"][0]
    with pytest.raises(TypeError):
        mutable_statuses["2"] = "changed"
    with pytest.raises(TypeError):
        mutable_attempt["disposition"] = "changed"

    diagnostics_path = write_targeted_regeneration_diagnostics(
        tmp_path, diagnostic
    )
    cost_path = write_targeted_regeneration_cost_operation(tmp_path, operation)
    with pytest.raises(ValueError, match="exclusively"):
        write_targeted_regeneration_diagnostics(tmp_path, diagnostic)
    with pytest.raises(ValueError, match="exclusively"):
        write_targeted_regeneration_cost_operation(tmp_path, operation)
    assert Path(diagnostics_path).read_text(encoding="utf-8")
    persisted_cost = json.loads(Path(cost_path).read_text(encoding="utf-8"))
    assert persisted_cost["operation_type"] == "targeted_regeneration"
    assert persisted_cost["requested_replacements"] == 1
    assert persisted_cost["accepted_replacements"] == 1
    assert len(persisted_cost["usage_entries"]) == 2


def test_targeted_regeneration_evidence_rejects_untrusted_usage():
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    with pytest.raises(ValueError, match="trusted canonical"):
        build_targeted_regeneration_diagnostics(
            operation_id="repair-operation-unsafe",
            source_run_identity=_canonical_source_run_identity(),
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
            sequence_attempts={
                "2": (
                    _diagnostic_attempt(
                        attempt=1,
                        disposition="REALIZATION_RETRY",
                        usage_entries=({"prompt_tokens": 1},),
                    ),
                )
            },
            final_disposition="NO_COMMIT",
        )


@pytest.mark.parametrize(
    ("mutation", "invalid_value"),
    (
        ("phase", "bogus"),
        ("phase", []),
        ("rationale", 1),
        ("planning_result", []),
        ("validation_errors", 1),
        ("diagnostics", "malformed"),
        ("missing-key", None),
        ("extra-key", None),
    ),
)
def test_targeted_regeneration_diagnostics_rejects_malformed_attempt_schema(
    mutation,
    invalid_value,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    attempt = {
        "phase": "realization",
        "attempt": 1,
        "disposition": "REALIZATION_RETRY",
        "rationale": "retry",
        "planning_result": None,
        "validation_errors": (),
        "diagnostics": (),
        "usage_entries": (),
    }
    if mutation == "missing-key":
        del attempt["rationale"]
    elif mutation == "extra-key":
        attempt["unexpected"] = None
    else:
        attempt[mutation] = invalid_value

    with pytest.raises(ValueError, match="attempt"):
        build_targeted_regeneration_diagnostics(
            operation_id="repair-operation-malformed-attempt",
            source_run_identity=_canonical_source_run_identity(),
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
            sequence_attempts={"2": (attempt,)},
            final_disposition="NO_COMMIT",
        )


_TARGETED_REGENERATION_STATUS_SHAPES = (
    ("all-regenerated", {"2": "REGENERATED", "3": "REGENERATED"}),
    ("mixed", {"2": "REGENERATED", "3": "REGENERATION_EXHAUSTED"}),
    (
        "none-regenerated",
        {"2": "REGENERATION_EXHAUSTED", "3": "CANCELLED"},
    ),
)


_INVALID_TARGETED_REGENERATION_DISPOSITIONS = tuple(
    pytest.param(
        disposition,
        transaction_identity,
        statuses,
        id=f"{disposition}-{transaction_label}-{status_label}",
    )
    for disposition in (
        "NO_COMMIT",
        "COMMITTED",
        "COMMITTED_PARTIAL_SUCCESS",
        "ARBITRARY",
    )
    for transaction_label, transaction_identity in (
        ("without-transaction", None),
        ("with-transaction", "actual-transaction-id"),
    )
    for status_label, statuses in _TARGETED_REGENERATION_STATUS_SHAPES
    if not (
        (disposition == "NO_COMMIT" and transaction_identity is None)
        or (
            disposition == "COMMITTED"
            and transaction_identity is not None
            and all(status == "REGENERATED" for status in statuses.values())
        )
        or (
            disposition == "COMMITTED_PARTIAL_SUCCESS"
            and transaction_identity is not None
            and any(status == "REGENERATED" for status in statuses.values())
            and any(status != "REGENERATED" for status in statuses.values())
        )
    )
)


@pytest.mark.parametrize(
    ("final_disposition", "transaction_identity", "sequence_statuses"),
    _INVALID_TARGETED_REGENERATION_DISPOSITIONS
    + (
        pytest.param(
            "NO_COMMIT",
            None,
            {"2": "ARBITRARY", "3": "CANCELLED"},
            id="arbitrary-sequence-status",
        ),
    ),
)
def test_targeted_regeneration_diagnostics_rejects_contradictory_disposition(
    final_disposition,
    transaction_identity,
    sequence_statuses,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    with pytest.raises(ValueError, match="disposition|status"):
        build_targeted_regeneration_diagnostics(
            operation_id="repair-operation-contract-invalid",
            source_run_identity=_canonical_source_run_identity(),
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2", "3"),
            sequence_statuses=sequence_statuses,
            sequence_attempts={"2": (), "3": ()},
            final_disposition=final_disposition,
            committed_transaction_identity=transaction_identity,
        )


def test_targeted_regeneration_diagnostics_rejects_direct_construction():
    from env.gen_helpers.generation_diagnostics import (
        TargetedRegenerationDiagnostics,
    )

    diagnostics_constructor: Any = TargetedRegenerationDiagnostics
    with pytest.raises((TypeError, ValueError)):
        diagnostics_constructor(
            operation_id="repair-operation-direct",
            operation_type="targeted_regeneration",
            source_run_identity={"digest": "source-digest", "domain": "abcd"},
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATED"},
            sequence_attempts={"2": ()},
            final_disposition="COMMITTED",
            committed_transaction_identity=None,
        )


def _targeted_regeneration_diagnostics_test_record():
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    return build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-diagnostics-path",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
        sequence_attempts={"2": ()},
        final_disposition="NO_COMMIT",
    )


@pytest.mark.parametrize(
    "operation_id",
    ("../escaped", "nested/escaped", ".", "..", "white space"),
)
def test_targeted_regeneration_diagnostics_builder_rejects_unsafe_operation_id(
    operation_id,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    with pytest.raises(ValueError, match="operation ID"):
        build_targeted_regeneration_diagnostics(
            operation_id=operation_id,
            source_run_identity=_canonical_source_run_identity(),
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
            sequence_attempts={"2": ()},
            final_disposition="NO_COMMIT",
        )


def test_targeted_regeneration_diagnostics_writer_rejects_traversal_before_write(
    tmp_path,
):
    import hashlib

    from env.gen_helpers.generation_diagnostics import (
        write_targeted_regeneration_diagnostics,
    )

    diagnostics = _targeted_regeneration_diagnostics_test_record()
    object.__setattr__(diagnostics, "operation_id", "../../../escaped")
    diagnostics_dir = tmp_path / "diagnostics"
    escaped_dir = tmp_path / "escaped"
    source_hash = hashlib.sha256(
        json.dumps(
            dict(diagnostics.source_run_identity),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    escaped_path = escaped_dir / f"{source_hash}.json"

    try:
        with pytest.raises(ValueError, match="operation ID"):
            write_targeted_regeneration_diagnostics(diagnostics_dir, diagnostics)
        assert not escaped_dir.exists()
        assert not (diagnostics_dir / "targeted_regeneration").exists()
    finally:
        escaped_path.unlink(missing_ok=True)
        if escaped_dir.exists():
            escaped_dir.rmdir()


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "error_pattern"),
    (
        ("source_run_label", "", "source label"),
        ("committed_transaction_identity", 123, "transaction identity"),
        (
            "source_run_identity",
            {"digest": "source-digest", "domain": "abcd"},
            "source run identity",
        ),
        ("target_sequence_ids", ("2", "2"), "sequence IDs"),
        ("sequence_statuses", {"2": "REGENERATED"}, "sequence evidence"),
        ("sequence_attempts", {"2": ()}, "sequence evidence"),
    ),
)
@pytest.mark.parametrize(
    "consumer",
    ("diagnostics_writer", "cost_builder", "cost_writer"),
)
def test_targeted_regeneration_consumers_revalidate_complete_sealed_diagnostics(
    tmp_path,
    field_name,
    invalid_value,
    error_pattern,
    consumer,
):
    import shutil

    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
        write_targeted_regeneration_diagnostics,
    )

    diagnostics = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-diagnostics-revalidation",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts={"2": ()},
        final_disposition="COMMITTED",
        committed_transaction_identity="actual-transaction-id",
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-diagnostics-revalidation",
        source_diagnostics=(diagnostics,),
        primary_model="gpt-5-mini",
    )
    object.__setattr__(diagnostics, field_name, invalid_value)
    artifact_root = tmp_path / "targeted_regeneration"

    try:
        with pytest.raises(ValueError, match=error_pattern):
            if consumer == "diagnostics_writer":
                write_targeted_regeneration_diagnostics(tmp_path, diagnostics)
            elif consumer == "cost_builder":
                build_targeted_regeneration_cost_operation(
                    operation_id="repair-operation-diagnostics-revalidation",
                    source_diagnostics=(diagnostics,),
                    primary_model="gpt-5-mini",
                )
            else:
                write_targeted_regeneration_cost_operation(tmp_path, operation)
        assert not artifact_root.exists()
    finally:
        if artifact_root.exists():
            shutil.rmtree(artifact_root)


@pytest.mark.parametrize("consumer", ("cost", "writer"))
def test_targeted_regeneration_evidence_rejects_low_level_fabrication(
    tmp_path,
    consumer,
):
    from env.gen_helpers.generation_diagnostics import (
        TargetedRegenerationDiagnostics,
        write_targeted_regeneration_diagnostics,
    )

    forged = object.__new__(TargetedRegenerationDiagnostics)
    object.__setattr__(forged, "operation_id", "repair-operation-forged")
    object.__setattr__(forged, "operation_type", "targeted_regeneration")
    object.__setattr__(
        forged,
        "source_run_identity",
        {"digest": "source-digest", "domain": "abcd"},
    )
    object.__setattr__(forged, "source_run_label", "abcd l1-n10")
    object.__setattr__(forged, "target_sequence_ids", ("2",))
    object.__setattr__(forged, "sequence_statuses", {"2": "REGENERATED"})
    object.__setattr__(forged, "sequence_attempts", {"2": ()})
    object.__setattr__(forged, "final_disposition", "COMMITTED")
    object.__setattr__(forged, "committed_transaction_identity", None)

    with pytest.raises(ValueError, match="trusted|untrusted"):
        if consumer == "cost":
            from env.gen_helpers.generation_costs import (
                build_targeted_regeneration_cost_operation,
            )

            build_targeted_regeneration_cost_operation(
                operation_id="repair-operation-forged",
                source_diagnostics=(forged,),
                primary_model="gpt-5-mini",
            )
        else:
            write_targeted_regeneration_diagnostics(tmp_path, forged)


def _targeted_regeneration_cost_test_operation():
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    diagnostics = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-cost-seal",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts={"2": ()},
        final_disposition="COMMITTED",
        committed_transaction_identity="actual-transaction-id",
    )
    return build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-cost-seal",
        source_diagnostics=(diagnostics,),
        primary_model="gpt-5-mini",
    )


def _targeted_regeneration_multi_source_diagnostic(
    *,
    source_seed: int,
    source_label,
    target_sequence_ids,
    sequence_statuses,
    final_disposition,
    usage,
    generation_model: str = "model",
    planner_model: str = "planner",
    critic_model: str = "critic",
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    sequence_attempts: dict[str, tuple[dict[str, Any], ...]] = {
        sequence_id: () for sequence_id in target_sequence_ids
    }
    if usage is not None:
        sequence_attempts[target_sequence_ids[0]] = (
            _diagnostic_attempt(
                attempt=1,
                disposition="ACCEPTED",
                usage_entries=(usage,),
            ),
        )
    return build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-multi-source",
        source_run_identity=_canonical_source_run_identity(
            seed=source_seed,
            generation_model=generation_model,
            planner_model=planner_model,
            critic_model=critic_model,
        ),
        source_run_label=source_label,
        target_sequence_ids=target_sequence_ids,
        sequence_statuses=sequence_statuses,
        sequence_attempts=sequence_attempts,
        final_disposition=final_disposition,
        committed_transaction_identity=(
            None if final_disposition == "NO_COMMIT" else f"tx-{source_seed}"
        ),
    )


def _mixed_targeted_regeneration_cost_mapping() -> dict[str, Any]:
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )

    common_model = "gpt-5.4-mini"
    source_a = _targeted_regeneration_multi_source_diagnostic(
        source_seed=101,
        source_label="abcd mixed source A",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=_usage(2, 1, common_model, requested_model=common_model),
        generation_model=common_model,
        planner_model=common_model,
        critic_model=common_model,
    )
    source_b = _targeted_regeneration_multi_source_diagnostic(
        source_seed=202,
        source_label="abcd mixed source B",
        target_sequence_ids=("3",),
        sequence_statuses={"3": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=_usage(5, 2, "gpt-5.4", requested_model="gpt-5.4"),
        generation_model="gpt-5.4",
        planner_model=common_model,
        critic_model=common_model,
    )
    return build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-multi-source",
        source_diagnostics=(source_a, source_b),
        primary_model=None,
        planner_model=common_model,
        critic_model=common_model,
    ).to_dict()


def _mixed_targeted_regeneration_cost_mapping_with_empty_source_models(
) -> dict[str, Any]:
    from env.gen_helpers.generation_run_index import (
        PERSISTED_GENERATION_IDENTITY_KEYS,
        build_generation_run_identity_key,
    )

    payload = _mixed_targeted_regeneration_cost_mapping()
    payload["primary_model"] = None
    payload["planner_model"] = None
    payload["critic_model"] = None
    for source_run in payload["source_runs"]:
        identity = source_run["source_run_identity"]
        identity["generation_model"] = ""
        identity["planner_model"] = ""
        identity["critic_model"] = ""
        identity_payload = {
            key: identity[key] for key in PERSISTED_GENERATION_IDENTITY_KEYS
        }
        identity["digest"] = build_generation_run_identity_key(
            identity_payload
        ).digest
    return payload


@pytest.mark.parametrize(
    ("mutation", "invalid_value"),
    (("missing", None), ("empty", ""), ("malformed", 17)),
)
def test_targeted_mixed_model_reload_requires_requested_model(
    mutation: str,
    invalid_value: Any,
):
    payload = _mixed_targeted_regeneration_cost_mapping()
    usage = payload["usage_entries"][1]
    if mutation == "missing":
        del usage["requested_model"]
    else:
        usage["requested_model"] = invalid_value

    with pytest.raises(ValueError, match="requested_model"):
        GenerationCostSummary.from_mapping(payload)


@pytest.mark.parametrize(
    ("mutation", "invalid_value"),
    (("missing", None), ("empty", ""), ("malformed", 17)),
)
def test_targeted_empty_source_model_roles_require_requested_model(
    mutation: str,
    invalid_value: Any,
):
    payload = _mixed_targeted_regeneration_cost_mapping_with_empty_source_models()
    usage = payload["usage_entries"][1]
    if mutation == "missing":
        del usage["requested_model"]
    else:
        usage["requested_model"] = invalid_value

    with pytest.raises(ValueError, match="requested_model"):
        GenerationCostSummary.from_mapping(payload)


def test_targeted_empty_source_model_roles_reload_with_explicit_requested_models():
    payload = _mixed_targeted_regeneration_cost_mapping_with_empty_source_models()

    summary = GenerationCostSummary.from_mapping(payload)

    assert [entry.requested_model for entry in summary.usage_entries] == [
        "gpt-5.4-mini",
        "gpt-5.4",
    ]


@pytest.mark.parametrize("discriminator", ("missing", "unrelated"))
@pytest.mark.parametrize(
    "corruption",
    (
        "missing-requested-model",
        "empty-requested-model",
        "malformed-requested-model",
        "forged-source-digest",
        "duplicate-source",
        "malformed-source-row",
        "contradictory-operation-id",
    ),
)
def test_targeted_markers_cannot_downgrade_to_legacy_parsing(
    discriminator: str,
    corruption: str,
):
    payload = _mixed_targeted_regeneration_cost_mapping()
    if discriminator == "missing":
        del payload["operation_type"]
    else:
        payload["operation_type"] = "unrelated"

    second_usage = payload["usage_entries"][1]
    if corruption == "missing-requested-model":
        del second_usage["requested_model"]
    elif corruption == "empty-requested-model":
        second_usage["requested_model"] = ""
    elif corruption == "malformed-requested-model":
        second_usage["requested_model"] = 17
    else:
        payload["primary_model"] = "gpt-5.4"
        if corruption == "forged-source-digest":
            payload["source_runs"][1]["source_run_identity"]["digest"] = "forged"
        elif corruption == "duplicate-source":
            payload["source_runs"].append(
                json.loads(json.dumps(payload["source_runs"][0]))
            )
        elif corruption == "malformed-source-row":
            payload["source_runs"][1]["unexpected"] = True
        else:
            payload["source_runs"][1]["operation_id"] = "contradictory"

    with pytest.raises(ValueError):
        GenerationCostSummary.from_mapping(payload)


def test_legacy_single_model_reload_without_requested_model_is_unchanged():
    summary = GenerationCostSummary.from_mapping(
        {
            "run_id": "legacy-single-model",
            "primary_model": "gpt-5-mini",
            "usage_entries": [
                {
                    "model": "gpt-5-mini",
                    "provider": "openai",
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                    "cost_usd": 0.0,
                    "cost_available": False,
                }
            ],
        }
    )

    assert summary.primary_model == "gpt-5-mini"
    assert summary.prompt_tokens == 2
    assert summary.completion_tokens == 3
    assert summary.usage_entries[0].requested_model == "gpt-5-mini"


@pytest.mark.parametrize(
    "mutation",
    (
        "missing-digest",
        "missing-persisted-field",
        "extra-field",
        "empty-digest",
        "non-string-digest",
        "noncanonical-field",
    ),
)
def test_targeted_regeneration_diagnostics_requires_canonical_source_digest(
    mutation,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    source_run_identity = _canonical_source_run_identity()
    if mutation == "missing-digest":
        del source_run_identity["digest"]
    elif mutation == "missing-persisted-field":
        del source_run_identity["seed"]
    elif mutation == "extra-field":
        source_run_identity["alternate_identity"] = "forged"
    elif mutation == "empty-digest":
        source_run_identity["digest"] = ""
    elif mutation == "non-string-digest":
        source_run_identity["digest"] = 123
    else:
        source_run_identity["temperature"] = 1

    with pytest.raises(ValueError, match="source run identity|digest|canonical"):
        build_targeted_regeneration_diagnostics(
            operation_id="repair-operation-source-digest",
            source_run_identity=source_run_identity,
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
            sequence_attempts={"2": ()},
            final_disposition="NO_COMMIT",
        )


@pytest.mark.parametrize("forged_digest", ("forged-a", "forged-b"))
def test_targeted_regeneration_diagnostics_rejects_forged_source_digest(
    forged_digest,
):
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    with pytest.raises(ValueError, match="source run identity digest"):
        build_targeted_regeneration_diagnostics(
            operation_id="repair-operation-forged-source-digest",
            source_run_identity=_canonical_source_run_identity(
                digest_override=forged_digest
            ),
            source_run_label="abcd l1-n10",
            target_sequence_ids=("2",),
            sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
            sequence_attempts={"2": ()},
            final_disposition="NO_COMMIT",
        )


@pytest.mark.parametrize(
    ("mutation", "error_pattern"),
    (
        ("digest", "source run identity digest"),
        ("payload", "source run identity digest"),
        ("missing-field", "source run identity.*schema"),
        ("extra-field", "source run identity.*schema"),
        ("noncanonical-field", "source run identity payload.*canonical"),
    ),
)
@pytest.mark.parametrize(
    "consumer", ("diagnostics_writer", "cost_builder", "cost_writer")
)
def test_targeted_regeneration_consumers_reject_mutated_source_identity(
    tmp_path,
    mutation,
    error_pattern,
    consumer,
):
    import shutil
    from types import MappingProxyType

    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
        write_targeted_regeneration_diagnostics,
    )

    diagnostics = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-mutated-source-identity",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATION_EXHAUSTED"},
        sequence_attempts={"2": ()},
        final_disposition="NO_COMMIT",
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-mutated-source-identity",
        source_diagnostics=(diagnostics,),
        primary_model="gpt-5-mini",
    )
    source_run_identity = dict(diagnostics.source_run_identity)
    if mutation == "digest":
        source_run_identity["digest"] = "forged-after-seal"
    elif mutation == "payload":
        source_run_identity["seed"] += 1
    elif mutation == "missing-field":
        del source_run_identity["seed"]
    elif mutation == "extra-field":
        source_run_identity["alternate_identity"] = "forged-after-seal"
    else:
        source_run_identity["temperature"] = 1
    object.__setattr__(
        diagnostics,
        "source_run_identity",
        MappingProxyType(source_run_identity),
    )
    artifact_root = tmp_path / "targeted_regeneration"

    try:
        with pytest.raises(ValueError, match=error_pattern):
            if consumer == "diagnostics_writer":
                write_targeted_regeneration_diagnostics(tmp_path, diagnostics)
            elif consumer == "cost_builder":
                build_targeted_regeneration_cost_operation(
                    operation_id="repair-operation-mutated-source-identity",
                    source_diagnostics=(diagnostics,),
                    primary_model="gpt-5-mini",
                )
            else:
                write_targeted_regeneration_cost_operation(tmp_path, operation)
        assert not artifact_root.exists()
    finally:
        if artifact_root.exists():
            shutil.rmtree(artifact_root)


@pytest.mark.parametrize("duplicate_kind", ("same-row", "separate-row"))
def test_targeted_regeneration_cost_rejects_duplicate_source_runs(duplicate_kind):
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )

    first = _targeted_regeneration_multi_source_diagnostic(
        source_seed=101,
        source_label="abcd source A",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=_usage(2, 1),
    )
    duplicate = first
    if duplicate_kind == "separate-row":
        duplicate = _targeted_regeneration_multi_source_diagnostic(
            source_seed=101,
            source_label="different label for source A",
            target_sequence_ids=("3",),
            sequence_statuses={"3": "REGENERATION_EXHAUSTED"},
            final_disposition="NO_COMMIT",
            usage=None,
        )

    with pytest.raises(ValueError, match="duplicate source run"):
        build_targeted_regeneration_cost_operation(
            operation_id="repair-operation-multi-source",
            source_diagnostics=(first, duplicate),
            primary_model="gpt-5-mini",
        )


def test_targeted_regeneration_cost_aggregates_distinct_source_runs_once():
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )

    usage_a = _usage(2, 1)
    usage_b = _usage(5, 2)
    source_a = _targeted_regeneration_multi_source_diagnostic(
        source_seed=101,
        source_label="abcd source A",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=usage_a,
    )
    source_b = _targeted_regeneration_multi_source_diagnostic(
        source_seed=202,
        source_label="abcd source B",
        target_sequence_ids=("3", "4"),
        sequence_statuses={"3": "REGENERATED", "4": "REGENERATION_EXHAUSTED"},
        final_disposition="COMMITTED_PARTIAL_SUCCESS",
        usage=usage_b,
    )

    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-multi-source",
        source_diagnostics=(source_a, source_b),
        primary_model="gpt-5-mini",
    )

    assert operation.requested_replacements == 3
    assert operation.accepted_replacements == 2
    assert operation.usage_entries == (usage_a, usage_b)
    assert operation.summary.prompt_tokens == 7
    assert operation.summary.completion_tokens == 3


def test_targeted_regeneration_cost_writer_rejects_mutated_duplicate_source(
    tmp_path,
):
    import shutil

    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )

    source_a = _targeted_regeneration_multi_source_diagnostic(
        source_seed=101,
        source_label="abcd source A",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=_usage(2, 1),
    )
    source_b = _targeted_regeneration_multi_source_diagnostic(
        source_seed=202,
        source_label="abcd source B",
        target_sequence_ids=("3",),
        sequence_statuses={"3": "REGENERATED"},
        final_disposition="COMMITTED",
        usage=_usage(5, 2),
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-multi-source",
        source_diagnostics=(source_a, source_b),
        primary_model="gpt-5-mini",
    )
    object.__setattr__(
        source_b, "source_run_identity", source_a.source_run_identity
    )
    artifact_root = tmp_path / "targeted_regeneration"

    try:
        with pytest.raises(ValueError, match="duplicate source run"):
            write_targeted_regeneration_cost_operation(tmp_path, operation)
        assert not artifact_root.exists()
    finally:
        if artifact_root.exists():
            shutil.rmtree(artifact_root)


def test_targeted_regeneration_cost_operation_rejects_direct_construction():
    from env.gen_helpers.generation_costs import TargetedRegenerationCostOperation

    valid = _targeted_regeneration_cost_test_operation()
    operation_constructor: Any = TargetedRegenerationCostOperation

    with pytest.raises((TypeError, ValueError)):
        operation_constructor(
            operation_id="../../../../escaped",
            operation_type="not_targeted",
            source_diagnostics=(),
            requested_replacements=1,
            accepted_replacements=99,
            usage_entries=(),
            summary=valid.summary,
        )


@pytest.mark.parametrize("consumer", ("to_dict", "writer"))
def test_targeted_regeneration_cost_operation_rejects_low_level_fabrication(
    tmp_path,
    consumer,
):
    from env.gen_helpers.generation_costs import (
        TargetedRegenerationCostOperation,
        write_targeted_regeneration_cost_operation,
    )

    valid = _targeted_regeneration_cost_test_operation()
    forged = object.__new__(TargetedRegenerationCostOperation)
    object.__setattr__(forged, "operation_id", "repair-operation-cost-forged")
    object.__setattr__(forged, "operation_type", "not_targeted")
    object.__setattr__(forged, "source_diagnostics", ())
    object.__setattr__(forged, "requested_replacements", 1)
    object.__setattr__(forged, "accepted_replacements", 99)
    object.__setattr__(forged, "usage_entries", ())
    object.__setattr__(forged, "summary", valid.summary)

    with pytest.raises(ValueError, match="trusted|untrusted"):
        if consumer == "to_dict":
            forged.to_dict()
        else:
            write_targeted_regeneration_cost_operation(tmp_path, forged)


def test_targeted_regeneration_cost_writer_rejects_traversal_before_write(tmp_path):
    from env.gen_helpers.generation_costs import (
        write_targeted_regeneration_cost_operation,
    )

    operation = _targeted_regeneration_cost_test_operation()
    object.__setattr__(operation, "operation_id", "../../../../escaped")
    diagnostics_dir = tmp_path / "diagnostics"
    escaped_path = tmp_path / "escaped.json"

    try:
        with pytest.raises(ValueError, match="operation ID"):
            write_targeted_regeneration_cost_operation(diagnostics_dir, operation)
        assert not escaped_path.exists()
        assert not (diagnostics_dir / "targeted_regeneration").exists()
    finally:
        escaped_path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "error_pattern"),
    (
        ("operation_type", "not_targeted", "operation type"),
        ("requested_replacements", 99, "counts"),
        ("accepted_replacements", 99, "counts"),
    ),
)
def test_targeted_regeneration_cost_writer_revalidates_sealed_envelope(
    tmp_path,
    field_name,
    invalid_value,
    error_pattern,
):
    from env.gen_helpers.generation_costs import (
        write_targeted_regeneration_cost_operation,
    )

    operation = _targeted_regeneration_cost_test_operation()
    object.__setattr__(operation, field_name, invalid_value)

    with pytest.raises(ValueError, match=error_pattern):
        write_targeted_regeneration_cost_operation(tmp_path, operation)
    assert not (tmp_path / "targeted_regeneration").exists()


@pytest.mark.parametrize(
    ("mutation", "error_pattern"),
    (
        ("embedded_usage_trust", "trusted canonical"),
        ("summary_bool_requested", "summary"),
        ("summary_model", "summary"),
    ),
)
@pytest.mark.parametrize("consumer", ("to_dict", "writer"))
def test_targeted_regeneration_cost_consumers_preflight_summary_canonically(
    tmp_path,
    mutation,
    error_pattern,
    consumer,
):
    import shutil

    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
        write_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    usage = _usage(1, 1)
    diagnostics = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-summary-preflight",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts={
            "2": (
                _diagnostic_attempt(
                    attempt=1,
                    disposition="ACCEPTED",
                    usage_entries=(usage,),
                ),
            )
        },
        final_disposition="COMMITTED",
        committed_transaction_identity="actual-transaction-id",
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-summary-preflight",
        source_diagnostics=(diagnostics,),
        primary_model="gpt-5-mini",
    )
    if mutation == "embedded_usage_trust":
        embedded_usage = operation.summary.usage_entries[0]
        object.__setattr__(embedded_usage, "_trust", None)
    elif mutation == "summary_bool_requested":
        object.__setattr__(operation.summary, "requested_sequences", True)
    else:
        object.__setattr__(operation.summary, "primary_model", "changed-model")
    artifact_root = tmp_path / "targeted_regeneration"

    try:
        with pytest.raises(ValueError, match=error_pattern):
            if consumer == "to_dict":
                operation.to_dict()
            else:
                write_targeted_regeneration_cost_operation(tmp_path, operation)
        assert not artifact_root.exists()
    finally:
        if artifact_root.exists():
            shutil.rmtree(artifact_root)


@pytest.mark.parametrize(
    "operation_id",
    ("../escaped", "nested/escaped", ".", "..", "white space"),
)
def test_targeted_regeneration_cost_builder_rejects_unsafe_operation_id(
    operation_id,
):
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )

    valid = _targeted_regeneration_cost_test_operation()
    with pytest.raises(ValueError, match="operation ID"):
        build_targeted_regeneration_cost_operation(
            operation_id=operation_id,
            source_diagnostics=valid.source_diagnostics,
            primary_model="gpt-5-mini",
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    (
        ("primary_model", ""),
        ("primary_model", 123),
        ("planner_model", ""),
        ("planner_model", 123),
        ("critic_model", ""),
        ("critic_model", 123),
    ),
)
def test_targeted_regeneration_cost_builder_rejects_malformed_model_context(
    field_name,
    invalid_value,
):
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )

    valid = _targeted_regeneration_cost_test_operation()
    model_context: dict[str, Any] = {
        "primary_model": "gpt-5-mini",
        "planner_model": "gpt-5-mini",
        "critic_model": "gpt-5-mini",
    }
    model_context[field_name] = invalid_value

    with pytest.raises(ValueError, match="model"):
        build_targeted_regeneration_cost_operation(
            operation_id=valid.operation_id,
            source_diagnostics=valid.source_diagnostics,
            **model_context,
        )


@pytest.mark.parametrize(
    (
        "final_disposition",
        "transaction_identity",
        "sequence_statuses",
        "accepted_replacements",
    ),
    (
        pytest.param(
            "NO_COMMIT",
            None,
            {"2": "REGENERATED", "3": "REGENERATED"},
            0,
            id="no-commit-all-in-memory-candidates",
        ),
        pytest.param(
            "NO_COMMIT",
            None,
            {"2": "REGENERATED", "3": "CANCELLED"},
            0,
            id="no-commit-mixed",
        ),
        pytest.param(
            "NO_COMMIT",
            None,
            {"2": "REGENERATION_EXHAUSTED", "3": "CANCELLED"},
            0,
            id="no-commit-no-candidates",
        ),
        pytest.param(
            "COMMITTED",
            "actual-transaction-id",
            {"2": "REGENERATED", "3": "REGENERATED"},
            2,
            id="committed-all",
        ),
        pytest.param(
            "COMMITTED_PARTIAL_SUCCESS",
            "actual-transaction-id",
            {"2": "REGENERATED", "3": "REGENERATION_EXHAUSTED"},
            1,
            id="committed-partial-success",
        ),
    ),
)
def test_targeted_regeneration_cost_counts_validated_dispositions(
    final_disposition,
    transaction_identity,
    sequence_statuses,
    accepted_replacements,
):
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    diagnostic = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-contract-valid",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2", "3"),
        sequence_statuses=sequence_statuses,
        sequence_attempts={"2": (), "3": ()},
        final_disposition=final_disposition,
        committed_transaction_identity=transaction_identity,
    )

    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-contract-valid",
        source_diagnostics=(diagnostic,),
        primary_model="gpt-5-mini",
    )

    assert operation.accepted_replacements == accepted_replacements
    assert operation.summary.completed_sequences == accepted_replacements


def test_targeted_regeneration_cost_counts_only_durably_committed_replacements():
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    diagnostic = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-no-commit",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts={"2": ()},
        final_disposition="NO_COMMIT",
    )

    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-no-commit",
        source_diagnostics=(diagnostic,),
        primary_model="gpt-5-mini",
    )

    assert operation.accepted_replacements == 0
    assert operation.summary.completed_sequences == 0
    assert operation.to_dict()["accepted_replacements"] == 0


def test_targeted_regeneration_cost_snapshot_is_deeply_immutable():
    from env.gen_helpers.generation_costs import (
        build_targeted_regeneration_cost_operation,
    )
    from env.gen_helpers.generation_diagnostics import (
        build_targeted_regeneration_diagnostics,
    )

    diagnostic = build_targeted_regeneration_diagnostics(
        operation_id="repair-operation-immutable",
        source_run_identity=_canonical_source_run_identity(),
        source_run_label="abcd l1-n10",
        target_sequence_ids=("2",),
        sequence_statuses={"2": "REGENERATED"},
        sequence_attempts={
            "2": (
                _diagnostic_attempt(
                    attempt=1,
                    disposition="ACCEPTED",
                    usage_entries=(_usage(3, 2),),
                ),
            )
        },
        final_disposition="COMMITTED",
        committed_transaction_identity="actual-transaction-id",
    )
    operation = build_targeted_regeneration_cost_operation(
        operation_id="repair-operation-immutable",
        source_diagnostics=(diagnostic,),
        primary_model="gpt-5-mini",
    )
    before = operation.to_dict()
    mutable_summary: Any = operation.summary
    mutable_per_model: Any = operation.summary.per_model

    with pytest.raises((AttributeError, TypeError)):
        mutable_summary.prompt_tokens = 99
    with pytest.raises(TypeError):
        mutable_per_model["mutated"] = {"prompt_tokens": 99}

    assert operation.to_dict() == before


def test_targeted_regeneration_cost_snapshot_recursively_freezes_containers():
    from env.gen_helpers.generation_costs import ImmutableGenerationCostSummary
    from env.misc_helpers.gen_cost_tracking import GenerationCostSummary

    snapshot = ImmutableGenerationCostSummary.from_summary(
        GenerationCostSummary(
            per_model={
                "gpt-5-mini": {
                    "nested": [{"token_groups": [1, 2]}],
                }
            }
        )
    )
    nested: Any = snapshot.per_model["gpt-5-mini"]["nested"]

    assert type(nested) is tuple
    assert type(nested[0]["token_groups"]) is tuple
    with pytest.raises(TypeError):
        nested[0]["token_groups"][0] = 99
