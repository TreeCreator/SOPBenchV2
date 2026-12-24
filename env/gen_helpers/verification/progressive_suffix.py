from __future__ import annotations

from typing import Any, Optional

from env.gen_helpers import (
    GenerationFailureException,
    SequenceFilterVerifier,
    TaskSequenceFilter,
    rewrite_sequence_prompt_for_post_action_state,
)


class ProgressiveSuffixStaticRejected(GenerationFailureException):
    """Expected static rejection while constructing a progressive suffix."""

    def __init__(self, next_action_index: int, failed_filters: list[str]) -> None:
        self.next_action_index = next_action_index
        self.failed_filters = tuple(failed_filters)
        failed_filters_str = ", ".join(failed_filters)
        super().__init__(
            "Progressive suffix static filter rejected an already-admitted suffix at "
            f"index {next_action_index}: {failed_filters_str}"
        )


def build_progressive_suffix_check(
    sequence_filter: Optional[TaskSequenceFilter],
    actions: list[str],
    action_task_perms: list[dict[tuple, int]],
    action_task_results: list[int],
    constr_action_results: list[int],
    next_action_index: int,
) -> tuple[list[str], Optional[SequenceFilterVerifier]]:
    """Build the suffix verifier for actions starting at next_action_index."""
    if sequence_filter is None or next_action_index >= len(actions):
        return [], None
    seq_valid, list_seq_prompt, sequence_filter_verifier, failed_filters = sequence_filter.filter_task_sequence(
        actions[next_action_index:],
        action_task_perms[next_action_index:],
        action_task_results[next_action_index:],
        constr_action_results[next_action_index:],
    )
    if not seq_valid:
        raise ProgressiveSuffixStaticRejected(
            next_action_index,
            failed_filters,
        )
    if sequence_filter_verifier is not None:
        sequence_filter_verifier.remaining_actions = list(actions[next_action_index:])
        sequence_filter_verifier.next_action_index = next_action_index
    return list_seq_prompt, sequence_filter_verifier


def build_progressive_suffix_retry_prompts(
    failed_prompts: list[str],
    fallback_prompts: list[str],
) -> list[str]:
    prompts = failed_prompts if failed_prompts else fallback_prompts
    return [rewrite_sequence_prompt_for_post_action_state(prompt) for prompt in prompts if prompt]


def log_progressive_suffix_failure_event(
    runtime: Any,
    task_index: int,
    phase: str,
    failed_verifiers: list[str],
    failed_prompts: list[str],
    remaining_actions: list[str],
    accepted_database: Any,
    rejected_database: Any,
    retry_instruction: str,
):
    if runtime is None:
        return
    session = runtime.sessions.get(task_index)
    if session is None:
        return
    runtime.event_logger.write(
        {
            "event_type": "progressive_suffix_failure",
            "sequence_id": session.sequence_id,
            "task_index": task_index,
            "task_attempt": session.task_attempt,
            "session_id": session.session_id,
            "turn_index": session.turn_index,
            "phase": phase,
            "failure_stage": "progressive_suffix_sequence_filter",
            "failed_sequence_verifiers": failed_verifiers,
            "failed_sequence_prompts": failed_prompts,
            "remaining_actions": remaining_actions,
            "accepted_database": accepted_database,
            "rejected_database": rejected_database,
            "retry_instruction": retry_instruction,
        }
    )
