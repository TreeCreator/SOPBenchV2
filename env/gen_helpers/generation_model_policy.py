from __future__ import annotations

from argparse import Namespace


MODEL_REGENERATION_CAPABILITIES: frozenset[str] = frozenset({"future_aware"})


class ModelExecutionDisabled(RuntimeError):
    pass


def require_model_execution_allowed(
    args: Namespace,
    *,
    purpose: str,
) -> None:
    if not bool(getattr(args, "allow_model_execution", False)):
        raise ModelExecutionDisabled(
            f"MODEL_EXECUTION_DISABLED: {purpose} requires explicit authorization"
        )
