from __future__ import annotations

import argparse
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from typing import Any

from env.gen_helpers.generation_dry_run import (
    GenerationArgGroups,
    GenerationRunIdentity,
    build_generation_run_identity,
)
from run_generation import build_generation_parser, parse_generation_args


def _actions_by_dest(parser: ArgumentParser) -> dict[str, argparse.Action]:
    return {action.dest: action for action in parser._actions if action.dest != "help"}


def _preferred_option(action: argparse.Action, *, value: Any = None) -> str:
    if isinstance(action, argparse.BooleanOptionalAction):
        if value is False:
            for option in action.option_strings:
                if option.startswith("--no-"):
                    return option
        for option in action.option_strings:
            if option.startswith("--") and not option.startswith("--no-"):
                return option
    for option in action.option_strings:
        if option.startswith("--"):
            return option
    raise ValueError(f"no long option found for argument {action.dest!r}")


def build_generation_cli_args_from_row(row: Mapping[str, Any]) -> list[str]:
    parser = build_generation_parser()
    actions = _actions_by_dest(parser)
    cli_args: list[str] = []
    for dest, value in row.items():
        if dest not in actions:
            raise ValueError(f"unknown generation argument {dest!r}")
        if value is None:
            continue
        action = actions[dest]
        option = _preferred_option(action, value=value)
        if isinstance(action, argparse.BooleanOptionalAction):
            cli_args.append(option)
        elif type(action).__name__ == "_StoreTrueAction":
            if bool(value):
                cli_args.append(option)
        elif type(action).__name__ == "_StoreFalseAction":
            if value is False:
                cli_args.append(option)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            cli_args.append(option)
            cli_args.extend(str(item) for item in value)
        else:
            cli_args.extend([option, str(value)])
    return cli_args


def build_generation_stage_args_from_row(
    row: Mapping[str, Any],
) -> tuple[Namespace, ArgumentParser, tuple[list[str], list[str], list[str]], list[str]]:
    return parse_generation_args(build_generation_cli_args_from_row(row))


def build_generation_run_identities(
    jobs: Sequence[tuple[Namespace, ArgumentParser, GenerationArgGroups, list[str]]],
) -> list[GenerationRunIdentity]:
    """Build planned identities and reject pipeline jobs targeting the same pair."""
    identities: list[GenerationRunIdentity] = []
    ordinal_by_scope: dict[str, int] = {}
    for ordinal, (args, parser, arg_groups, _sensitive_information) in enumerate(jobs):
        identity = build_generation_run_identity(args, parser, arg_groups)
        previous_ordinal = ordinal_by_scope.get(identity.scope_id)
        if previous_ordinal is not None:
            raise ValueError(
                "duplicate generation jobs target the same run pair: "
                f"jobs {previous_ordinal} and {ordinal} "
                f"({identity.run_dir}, identity {identity.identity.digest})"
            )
        ordinal_by_scope[identity.scope_id] = ordinal
        identities.append(identity)
    return identities
