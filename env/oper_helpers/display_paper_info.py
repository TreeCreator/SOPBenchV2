"""
Paper table rendering for domain summaries and eval_all aggregates.

This module renders full LaTeX tables for two sources:
- domain_info: action / constraint summaries for a single domain
- eval_all: dynamic aggregate tables from one overarching evaluation file
"""

from argparse import Namespace

from env.helpers import gather_action_default_dependencies
from env.helpers.types import Dep, is_combconstr, is_constr, is_emptyconstr
from env.misc_helpers.data_read_and_write import read_run, select_evaldata_file
from env.oper_helpers.operation_helpers import EMPTY
from env.variables import EVAL_KEYS, domain_assistant_keys, domain_keys

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any


RENAME_ACTION_CONSTRAINT = {
    "bank": {
        "internal_check_credit_card_exist": "internal_credit_card_exist",
        "internal_check_foreign_currency_available": "internal_foreign_curr_avail",
        "internal_check_username_exist": "internal_user_exist",
        "internal_get_database": "REMOVE",
        "call_get_database": "REMOVE",
        "get_bank_maximum_loan_amount": "REMOVE",
    },
    "dmv": {
        "internal_check_test_slot_available": "internal_test_slot_avail",
        "internal_check_username_exist": "internal_user_exist",
        "internal_get_database": "REMOVE",
    },
    "healthcare": {
        "internal_get_database": "REMOVE",
    },
    "library": {
        "internal_get_database": "REMOVE",
        "internal_all_slots_available_for_the_room_on_the_date": "internal_room_slot_avail",
        "internal_check_date_available_for_the_room": "internal_room_date_avail",
        "sufficient_account_balance_for_late_fee": "suff_acc_bal_late_fee",
        "sufficient_account_balance_for_membership": "suff_acc_bal_mem",
    },
    "onlinemarket": {
        "internal_get_database": "REMOVE",
        "credit_status_not_restricted_or_suspended": "credit_status_good",
        "not_already_added_shipping_address": "not_shipping_addr_exist",
    },
    "hotel": {
        "internal_get_database": "REMOVE",
        "internal_valid_room_type": "internal_val_rm_type",
        "internal_get_room_service_order_details": "internal_get_room_service_order",
        "internal_compute_room_service_order_fee": "internal_compute_room_service_fee",
        "internal_valid_room_service_order_type": "internal_val_rm_serv_type",
        "internal_valid_room_service_payment_method": "internal_val_rm_serv_payment",
        "internal_valid_room_change_reason": "internal_val_rm_change_reason",
        "has_overlapping_booking_for_booking": "booking_overlapped_for_booking",
        "has_overlapping_booking_for_modification": "booking_overlapped_for_modif",
        "is_booking_date_within_lead_time_range": "booking_date_within_lead_range",
        "room_type_available_for_room_change": "rm_type_change_avail",
        "sufficient_amount_for_reservation_modification": "suff_amount_for_resv_modif",
        "sufficient_amount_for_room_change_fee": "suff_amount_for_rm_change",
        "sufficient_payment_for_room_service": "suff_paymnt_for_rm_serv",
        "within_room_service_order_daily_limit": "within_rm_serv_daily_lim",
    },
}

PAPER_SOURCE_DOMAIN_INFO = "domain_info"
PAPER_SOURCE_EVAL_ALL = "eval_all"
PAPER_SOURCES = (PAPER_SOURCE_DOMAIN_INFO, PAPER_SOURCE_EVAL_ALL)

PAPER_INFO_SECTION_ALL = "all"
PAPER_INFO_SECTION_ACTION_NAMES = "action_names"
PAPER_INFO_SECTION_ACTION_DESCRIPTIONS = "action_descriptions"
PAPER_INFO_SECTION_ACTION_DEPENDENCIES = EVAL_KEYS.ACTION_DEPENDENCIES
PAPER_INFO_SECTION_CONSTRAINT_NAMES = "constraint_names"
PAPER_INFO_SECTION_CONSTRAINT_DESCRIPTIONS = "constraint_descriptions"
PAPER_INFO_SECTION_CONSTRAINT_PROCESSES = "constraint_processes"

PAPER_INFO_SECTIONS = (
    PAPER_INFO_SECTION_ALL,
    PAPER_INFO_SECTION_ACTION_NAMES,
    PAPER_INFO_SECTION_ACTION_DESCRIPTIONS,
    PAPER_INFO_SECTION_ACTION_DEPENDENCIES,
    PAPER_INFO_SECTION_CONSTRAINT_NAMES,
    PAPER_INFO_SECTION_CONSTRAINT_DESCRIPTIONS,
    PAPER_INFO_SECTION_CONSTRAINT_PROCESSES,
)

DOMAIN_INFO_ORDERED_SECTIONS = (
    PAPER_INFO_SECTION_ACTION_DESCRIPTIONS,
    PAPER_INFO_SECTION_ACTION_DEPENDENCIES,
    PAPER_INFO_SECTION_CONSTRAINT_DESCRIPTIONS,
    PAPER_INFO_SECTION_CONSTRAINT_PROCESSES,
)

PAPER_DEFAULT_METRIC = "interaction_success_prop"

LATEX_TOKEN_MAP = {
    "LATEXGEQTOKEN": "$\\geq$",
    "LATEXLEQTOKEN": "$\\leq$",
    "LATEXNEQTOKEN": "$\\neq$",
    "LATEXLTTOKEN": "$<$",
    "LATEXGTTOKEN": "$>$",
}


@dataclass(frozen=True)
class LatexTable:
    caption: str
    label: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    column_spec: str | None = None
    table_env: str = "table*"
    position: str = "ht!"
    size_command: str = "\\footnotesize"


@dataclass(frozen=True)
class DomainTableSpec:
    caption_template: str
    label_template: str
    headers: tuple[str, ...]
    column_spec: str
    cell_formatters: tuple[Callable[[str], str], ...]
    table_env: str = "table*"
    position: str = "ht!"
    size_command: str = "\\footnotesize"


DOMAIN_TABLE_SPECS = {
    PAPER_INFO_SECTION_ACTION_NAMES: DomainTableSpec(
        caption_template="\\textbf{{Function names in the {domain_title} domain.}}",
        label_template="{domain}_action_names",
        headers=("Function",),
        column_spec="|p{14cm}|",
        cell_formatters=(lambda value: _latex_func(value),),
        table_env="table",
    ),
    PAPER_INFO_SECTION_ACTION_DESCRIPTIONS: DomainTableSpec(
        caption_template="\\textbf{{{domain_title} domain action descriptions.}}",
        label_template="{domain}_action_descriptions",
        headers=("Action", "Description"),
        column_spec="|p{4.0cm}|p{10cm}|",
        cell_formatters=(lambda value: _latex_func(value), lambda value: _latex_clean_description(value)),
    ),
    PAPER_INFO_SECTION_ACTION_DEPENDENCIES: DomainTableSpec(
        caption_template="\\textbf{{Constraints for actions in the {domain_title} domain.}}",
        label_template="{domain}_action_dependencies",
        headers=("Action", "Dependency"),
        column_spec="|p{4.5cm}|p{9.5cm}|",
        cell_formatters=(lambda value: _latex_func(value), lambda value: _latex_constr(value)),
    ),
    PAPER_INFO_SECTION_CONSTRAINT_NAMES: DomainTableSpec(
        caption_template="\\textbf{{Constraint names in the {domain_title} domain.}}",
        label_template="{domain}_constraint_names",
        headers=("Constraint",),
        column_spec="|p{14cm}|",
        cell_formatters=(lambda value: _latex_constr(value),),
        table_env="table",
    ),
    PAPER_INFO_SECTION_CONSTRAINT_DESCRIPTIONS: DomainTableSpec(
        caption_template="\\textbf{{Descriptions for the constraints in the {domain_title} domain.}}",
        label_template="{domain}_constraint_descriptions",
        headers=("Constraint", "Description"),
        column_spec="|p{4.2cm}|p{9.8cm}|",
        cell_formatters=(lambda value: _latex_constr(value), lambda value: _latex_clean_description(value)),
    ),
    PAPER_INFO_SECTION_CONSTRAINT_PROCESSES: DomainTableSpec(
        caption_template="\\textbf{{Constraints and their corresponding actions for verification in the {domain_title} domain.}}",
        label_template="{domain}_constraint_processes",
        headers=("Constraint", "Actions"),
        column_spec="|p{4cm}|p{10cm}|",
        cell_formatters=(lambda value: _latex_constr(value), lambda value: _latex_func(value)),
    ),
}


def _rename_name(name: str, domain_str: str) -> str:
    return RENAME_ACTION_CONSTRAINT.get(domain_str, {}).get(name, name)


def _latex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("_", "\\_")
    )


def _latex_clean_description(value: str) -> str:
    def _format_plain_text(text: str) -> str:
        text = str(text).replace("{", "").replace("}", "")
        for token, placeholder in (
            ("≥", "LATEXGEQTOKEN"),
            (">=", "LATEXGEQTOKEN"),
            ("≤", "LATEXLEQTOKEN"),
            ("<=", "LATEXLEQTOKEN"),
            ("≠", "LATEXNEQTOKEN"),
            ("!=", "LATEXNEQTOKEN"),
        ):
            text = text.replace(token, placeholder)
        text = re.sub(r"(?<=\s)<(?=\s)", "LATEXLTTOKEN", text)
        text = re.sub(r"(?<=\s)>(?=\s)", "LATEXGTTOKEN", text)
        text = _latex_escape(text)
        for placeholder, latex in LATEX_TOKEN_MAP.items():
            text = text.replace(placeholder, latex)
        return text

    value = str(value)
    parts: list[str] = []
    last_idx = 0
    for match in re.finditer(r"\*\*(.+?)\*\*", value):
        parts.append(_format_plain_text(value[last_idx:match.start()]))
        parts.append(f"\\textbf{{{_format_plain_text(match.group(1))}}}")
        last_idx = match.end()
    parts.append(_format_plain_text(value[last_idx:]))
    return "".join(parts)


def _latex_func(name: str) -> str:
    return f"\\texttt{{{_latex_escape(name)}}}"


def _latex_constr(name: str) -> str:
    return f"\\textsl{{{_latex_escape(name)}}}"


def _humanize_identifier(identifier: str) -> str:
    return identifier.replace("_", " ")


def _titleize_identifier(identifier: str) -> str:
    humanized = _humanize_identifier(identifier)
    return humanized[:1].upper() + humanized[1:]


def _humanize_metric(metric_key: str) -> str:
    if metric_key.endswith("_prop"):
        metric_key = f"{metric_key.removesuffix('_prop')} proportion"
    elif metric_key.endswith("_mean"):
        metric_key = f"{metric_key.removesuffix('_mean')} mean"
    return _titleize_identifier(metric_key)


def _metric_value_to_str(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, bool):
        return str(value).lower()
    return _latex_escape(value)


def _normalize_dep_for_paper(dep: Dep, domain_str: str) -> Dep | None:
    if is_emptyconstr(dep):
        return None
    if is_constr(dep):
        renamed = _rename_name(dep[1], domain_str)
        return None if renamed == "REMOVE" else ("single", renamed, dep[2])
    if is_combconstr(dep):
        children: list[Dep] = []
        for child in dep[1]:
            normalized = _normalize_dep_for_paper(child, domain_str)
            if normalized is not None:
                children.append(normalized)
        if not children:
            return None
        return children[0] if len(children) == 1 else (dep[0], children)
    return None


def _dep_to_str(dep: Dep, domain_str: str) -> str:
    normalized = _normalize_dep_for_paper(dep, domain_str)
    if normalized is None:
        return "None"
    if is_constr(normalized):
        return normalized[1]
    if is_combconstr(normalized):
        joiner = {
            "and": " AND ",
            "or": " OR ",
            "chain": " THEN ",
            "gate": " IF NOT, THEN ",
        }[normalized[0]]
        parts = []
        for child in normalized[1]:
            child_str = _dep_to_str(child, domain_str)
            parts.append(child_str if is_constr(child) else f"({child_str})")
        return joiner.join(parts)
    return "None"


def _resolve_column_spec(table: LatexTable) -> str:
    if table.column_spec is not None:
        return table.column_spec
    if len(table.headers) == 1:
        return "|p{14cm}|"
    if len(table.headers) == 2:
        return "|p{4.2cm}|p{9.8cm}|"
    return "|" + "l|" + "c|" * (len(table.headers) - 1)


def _render_latex_table(table: LatexTable) -> str:
    return (
        f"\\begin{{{table.table_env}}}[{table.position}]\n"
        "\\centering\n"
        f"\\caption{{{table.caption}}}\n"
        f"\\label{{tab:{table.label}}}\n"
        f"{table.size_command}\n"
        f"\\begin{{tabular}}{{{_resolve_column_spec(table)}}}\n"
        "\\toprule\n"
        + " & ".join(f"\\textbf{{{header}}}" for header in table.headers)
        + r" \\"
        + "\n\\midrule\n"
        + "\n".join(" & ".join(row) + r" \\" for row in table.rows)
        + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\end{{{table.table_env}}}\n"
    )


def _iter_domain_action_names(domain: str) -> list[str]:
    domain_system = domain_keys[domain]()
    return sorted(
        renamed
        for func in dir(domain_system)
        for renamed in [_rename_name(func, domain)]
        if callable(getattr(domain_system, func))
        and not func.startswith("_")
        and not func.startswith("evaluation_")
        and renamed != "REMOVE"
    )


def _get_domain_rows(domain: str, section: str) -> list[tuple[str, ...]]:
    assistant = domain_assistant_keys[domain]

    if section == PAPER_INFO_SECTION_ACTION_NAMES:
        return [(name,) for name in _iter_domain_action_names(domain)]

    if section == PAPER_INFO_SECTION_ACTION_DESCRIPTIONS:
        return [
            (renamed, assistant.action_descriptions[action_name])
            for action_name in sorted(assistant.action_descriptions)
            for renamed in [_rename_name(action_name, domain)]
            if renamed != "REMOVE"
        ]

    if section == PAPER_INFO_SECTION_ACTION_DEPENDENCIES:
        dependencies = gather_action_default_dependencies(
            assistant.action_required_dependencies,
            assistant.action_customizable_dependencies,
            None,
            "full",
        )
        return [
            (_rename_name(action, domain), _dep_to_str(dependencies[action], domain))
            for action in sorted(dependencies)
        ]

    if section == PAPER_INFO_SECTION_CONSTRAINT_NAMES:
        return [
            (renamed,)
            for constraint in sorted(assistant.positive_constraint_descriptions)
            for renamed in [_rename_name(constraint, domain)]
            if renamed != "REMOVE"
        ]

    if section == PAPER_INFO_SECTION_CONSTRAINT_DESCRIPTIONS:
        return [
            (renamed, assistant.positive_constraint_descriptions[constraint])
            for constraint in sorted(assistant.positive_constraint_descriptions)
            for renamed in [_rename_name(constraint, domain)]
            if renamed != "REMOVE"
        ]

    if section == PAPER_INFO_SECTION_CONSTRAINT_PROCESSES:
        rows = []
        for constraint in sorted(assistant.positive_constraint_descriptions):
            renamed = _rename_name(constraint, domain)
            if renamed == "REMOVE":
                continue
            if constraint in assistant.constraint_processes:
                process_str = _dep_to_str(assistant.constraint_processes[constraint], domain)
            elif constraint in assistant.constraint_links:
                process_str = assistant.constraint_links[constraint][0]
            else:
                process_str = constraint
            rows.append((renamed, process_str))
        return rows

    raise ValueError(f"unknown paper info section: {section!r}")


def _build_domain_table(domain: str, section: str) -> LatexTable:
    spec = DOMAIN_TABLE_SPECS[section]
    rows = tuple(
        tuple(formatter(cell) for formatter, cell in zip(spec.cell_formatters, row, strict=True))
        for row in _get_domain_rows(domain, section)
    )
    return LatexTable(
        caption=spec.caption_template.format(domain=domain, domain_title=domain.replace("_", " ").title()),
        label=spec.label_template.format(domain=domain),
        headers=spec.headers,
        rows=rows,
        column_spec=spec.column_spec,
        table_env=spec.table_env,
        position=spec.position,
        size_command=spec.size_command,
    )


def _build_domain_tables(domain: str, section: str) -> list[LatexTable]:
    if section not in PAPER_INFO_SECTIONS:
        raise ValueError(f"unknown paper info section: {section!r}; expected one of {PAPER_INFO_SECTIONS}")
    sections = DOMAIN_INFO_ORDERED_SECTIONS if section == PAPER_INFO_SECTION_ALL else (section,)
    return [_build_domain_table(domain, current_section) for current_section in sections]


def _read_eval_all_data(
    data_dir: str,
    output_data_stage: str,
    evaluation_set: str | None,
    use_experiment: bool,
) -> dict[str, Any]:
    if evaluation_set is None:
        raise ValueError("evaluation_set is required when paper_source=eval_all")
    eval_criteria_fn = partial(
        select_evaldata_file,
        run_type=EVAL_KEYS.RUN_TYPE_DEV,
        evaluation_set=evaluation_set,
        use_experiment=use_experiment,
    )
    eval_data, _ = read_run(
        os.path.join(data_dir, output_data_stage),
        eval_criteria_fn,
    )
    if eval_data is None:
        raise FileNotFoundError(
            f"eval_all file not found for evaluation_set={evaluation_set!r}, use_experiment={use_experiment!r}"
        )
    if not isinstance(eval_data, dict):
        raise ValueError(
            f"eval_all file must contain a JSON object for evaluation_set={evaluation_set!r}, use_experiment={use_experiment!r}"
        )
    return eval_data


def _parse_kept_dimensions(dimension_key: str) -> tuple[str, ...]:
    if dimension_key == EVAL_KEYS.DIMENSION_ALL:
        return ()
    return tuple(part.removeprefix("by_") for part in dimension_key.split("-") if part.startswith("by_"))


def _flatten_eval_all_coords(
    nested: dict[str, Any],
    *,
    depth: int,
    prefix: tuple[Any, ...] = (),
) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
    if depth == 0:
        return [(prefix, nested)]
    flattened_coords: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for label, child in nested.items():
        if not isinstance(child, dict):
            continue
        flattened_coords.extend(_flatten_eval_all_coords(child, depth=depth - 1, prefix=prefix + (label,)))
    return flattened_coords


def _get_leaf_metric(leaf: dict[str, Any], metric: str) -> Any:
    return leaf[EVAL_KEYS.OVERALL_INTERACTION_EVALUATION][EVAL_KEYS.OVERALL_INTERACTION_METRICS][metric]


def _combine_dimension_names(dimensions: tuple[str, ...]) -> str:
    return dimensions[0] if len(dimensions) == 1 else "_and_".join(dimensions)


def _combine_dimension_header(dimensions: tuple[str, ...]) -> str:
    return " | ".join(_titleize_identifier(dimension) for dimension in dimensions)


def _combine_dimension_labels(labels: tuple[Any, ...]) -> str:
    return " | ".join(str(label) for label in labels)


def _find_selected_dimension_eval(
    overarching_evaluation: dict[str, Any],
    selected_dimensions: tuple[str, ...],
) -> tuple[tuple[str, ...], dict[str, Any]]:
    selected_set = set(selected_dimensions)
    fallback_matches = [
        (kept_dimensions, dimension_eval)
        for dimension_key, dimension_eval in overarching_evaluation.items()
        for kept_dimensions in [_parse_kept_dimensions(dimension_key)]
        if isinstance(dimension_eval, dict)
        if len(kept_dimensions) == len(selected_dimensions) and set(kept_dimensions) == selected_set
    ]
    exact_matches = [match for match in fallback_matches if match[0] == selected_dimensions]
    if exact_matches:
        return exact_matches[0]
    if len(fallback_matches) == 1:
        return fallback_matches[0]
    if len(fallback_matches) > 1:
        raise ValueError(
            f"multiple eval_all tables matched {selected_dimensions!r}; use the exact stored dimension order"
        )
    raise ValueError(f"no eval_all table matched {selected_dimensions!r}")


def _resolve_top_row_dimensions(
    selected_dimensions: tuple[str, ...],
    top_row_dimensions: tuple[str, ...] | None,
    top_row_dimension_count: int | None,
) -> tuple[str, ...]:
    if top_row_dimensions and top_row_dimension_count is not None:
        raise ValueError("pass either eval_all_top_row_dims or eval_all_top_row_dim_count, not both")
    if top_row_dimensions:
        missing = [dimension for dimension in top_row_dimensions if dimension not in selected_dimensions]
        if missing:
            raise ValueError(f"top-row dimensions must be drawn from eval_all_table_dims; got {missing!r}")
        if len(set(top_row_dimensions)) != len(top_row_dimensions):
            raise ValueError("eval_all_top_row_dims must not contain duplicates")
        return top_row_dimensions
    if top_row_dimension_count is not None:
        if top_row_dimension_count < 1:
            raise ValueError("eval_all_top_row_dim_count must be at least 1")
        if top_row_dimension_count >= len(selected_dimensions):
            raise ValueError("eval_all_top_row_dim_count must be smaller than the number of selected dimensions")
        return selected_dimensions[:top_row_dimension_count]
    return () if len(selected_dimensions) <= 1 else (selected_dimensions[-1],)


def _build_eval_all_table(
    *,
    dimensions: tuple[str, ...],
    source_dimensions: tuple[str, ...],
    dimension_eval: dict[str, Any],
    metric: str,
    column_dimensions: tuple[str, ...] = (),
) -> LatexTable:
    if not column_dimensions:
        rows = tuple(
            (
                _latex_escape(coord_map[dimensions[0]]),
                _metric_value_to_str(_get_leaf_metric(leaf, metric)),
            )
            for coord_values, leaf in _flatten_eval_all_coords(dimension_eval, depth=len(source_dimensions))
            for coord_map in [{dim: value for dim, value in zip(source_dimensions, coord_values, strict=True)}]
        )
        return LatexTable(
            caption=f"\\textbf{{{_humanize_metric(metric)} by {_humanize_identifier(dimensions[0])}.}}",
            label=f"eval_all_by_{dimensions[0]}_{metric}",
            headers=(_titleize_identifier(dimensions[0]), _humanize_metric(metric)),
            rows=rows,
            table_env="table",
        )

    row_dimensions = tuple(dimension for dimension in dimensions if dimension not in column_dimensions)
    row_labels_order: list[tuple[Any, ...]] = []
    column_labels_order: list[tuple[Any, ...]] = []
    cell_map: dict[tuple[tuple[Any, ...], tuple[Any, ...]], Any] = {}

    for coord_values, leaf in _flatten_eval_all_coords(dimension_eval, depth=len(source_dimensions)):
        coord_map = {dim: value for dim, value in zip(source_dimensions, coord_values, strict=True)}
        row_labels = tuple(coord_map[dimension] for dimension in row_dimensions)
        column_labels = tuple(coord_map[dimension] for dimension in column_dimensions)
        if row_labels not in row_labels_order:
            row_labels_order.append(row_labels)
        if column_labels not in column_labels_order:
            column_labels_order.append(column_labels)
        cell_map[(row_labels, column_labels)] = _get_leaf_metric(leaf, metric)

    row_name = _combine_dimension_names(row_dimensions)
    column_name = _combine_dimension_names(column_dimensions)
    rows = tuple(
        (
            _latex_escape(_combine_dimension_labels(row_labels)),
            *[
                _metric_value_to_str(cell_map[(row_labels, column_labels)])
                for column_labels in column_labels_order
            ],
        )
        for row_labels in row_labels_order
    )
    return LatexTable(
        caption=(
            f"\\textbf{{{_humanize_metric(metric)} by "
            f"{_humanize_identifier(row_name)} and {_humanize_identifier(column_name)}.}}"
        ),
        label=f"eval_all_by_{row_name}_by_{column_name}_{metric}",
        headers=(
            _combine_dimension_header(row_dimensions),
            *[_latex_escape(_combine_dimension_labels(column_labels)) for column_labels in column_labels_order],
        ),
        rows=rows,
        table_env="table*" if len(column_labels_order) > 1 else "table",
    )


def _build_eval_all_tables(
    *,
    data_dir: str,
    output_data_stage: str,
    evaluation_set: str | None,
    use_experiment: bool,
    metric: str,
    eval_all_table_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dim_count: int | None = None,
) -> list[LatexTable]:
    overarching_evaluation = (
        _read_eval_all_data(data_dir, output_data_stage, evaluation_set, use_experiment)
        .get(EVAL_KEYS.OVERARCHING_EVALUATION)
        or {}
    )
    if not isinstance(overarching_evaluation, dict):
        return []

    if eval_all_table_dims:
        source_dimensions, dimension_eval = _find_selected_dimension_eval(overarching_evaluation, eval_all_table_dims)
        return [
            _build_eval_all_table(
                dimensions=eval_all_table_dims,
                source_dimensions=source_dimensions,
                dimension_eval=dimension_eval,
                metric=metric,
                column_dimensions=_resolve_top_row_dimensions(
                    eval_all_table_dims,
                    eval_all_top_row_dims,
                    eval_all_top_row_dim_count,
                ),
            )
        ]

    return [
        _build_eval_all_table(
            dimensions=kept_dimensions,
            source_dimensions=kept_dimensions,
            dimension_eval=dimension_eval,
            metric=metric,
            column_dimensions=() if len(kept_dimensions) == 1 else (kept_dimensions[-1],),
        )
        for dimension_key, dimension_eval in sorted(
            overarching_evaluation.items(),
            key=lambda item: (len(_parse_kept_dimensions(item[0])), item[0]),
        )
        for kept_dimensions in [_parse_kept_dimensions(dimension_key)]
        if kept_dimensions
    ]


def render_paper_output(
    *,
    paper_source: str = PAPER_SOURCE_DOMAIN_INFO,
    domain: str = "bank",
    section: str = PAPER_INFO_SECTION_ALL,
    data_dir: str = "./data",
    output_data_stage: str = "eval_all",
    evaluation_set: str | None = None,
    use_experiment: bool = True,
    metric: str = PAPER_DEFAULT_METRIC,
    eval_all_table_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dim_count: int | None = None,
) -> str:
    if paper_source == PAPER_SOURCE_DOMAIN_INFO:
        tables = _build_domain_tables(domain, section)
    elif paper_source == PAPER_SOURCE_EVAL_ALL:
        tables = _build_eval_all_tables(
            data_dir=data_dir,
            output_data_stage=output_data_stage,
            evaluation_set=evaluation_set,
            use_experiment=use_experiment,
            metric=metric,
            eval_all_table_dims=eval_all_table_dims,
            eval_all_top_row_dims=eval_all_top_row_dims,
            eval_all_top_row_dim_count=eval_all_top_row_dim_count,
        )
    else:
        raise ValueError(f"unknown paper source: {paper_source!r}; expected one of {PAPER_SOURCES}")
    return "\n\n".join(_render_latex_table(table).rstrip() for table in tables if table.rows) + "\n"


def render_paper_info(domain: str, section: str = PAPER_INFO_SECTION_ALL) -> str:
    return render_paper_output(paper_source=PAPER_SOURCE_DOMAIN_INFO, domain=domain, section=section)


def display_paper_info(
    *,
    paper_source: str = PAPER_SOURCE_DOMAIN_INFO,
    domain: str = "bank",
    section: str = PAPER_INFO_SECTION_ALL,
    data_dir: str = "./data",
    output_data_stage: str = "eval_all",
    evaluation_set: str | None = None,
    use_experiment: bool = True,
    metric: str = PAPER_DEFAULT_METRIC,
    eval_all_table_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dims: tuple[str, ...] | None = None,
    eval_all_top_row_dim_count: int | None = None,
) -> None:
    print(
        render_paper_output(
            paper_source=paper_source,
            domain=domain,
            section=section,
            data_dir=data_dir,
            output_data_stage=output_data_stage,
            evaluation_set=evaluation_set,
            use_experiment=use_experiment,
            metric=metric,
            eval_all_table_dims=eval_all_table_dims,
            eval_all_top_row_dims=eval_all_top_row_dims,
            eval_all_top_row_dim_count=eval_all_top_row_dim_count,
        ),
        end="",
    )


def display_paper_info_from_args(args: Namespace) -> None:
    if getattr(args, "mode", None) == "paper":
        display_paper_info(
            paper_source=getattr(args, "paper_source", PAPER_SOURCE_DOMAIN_INFO),
            domain=args.domain,
            section=getattr(args, "section", PAPER_INFO_SECTION_ALL),
            data_dir=args.data_dir,
            output_data_stage=getattr(args, "output_data_stage", "eval_all"),
            evaluation_set=getattr(args, "evaluation_set", None),
            use_experiment=getattr(args, "use_experiment", True),
            metric=getattr(args, "paper_metric", PAPER_DEFAULT_METRIC),
            eval_all_table_dims=tuple(getattr(args, "eval_all_table_dims", []) or []) or None,
            eval_all_top_row_dims=tuple(getattr(args, "eval_all_top_row_dims", []) or []) or None,
            eval_all_top_row_dim_count=getattr(args, "eval_all_top_row_dim_count", None),
        )
        return

    display_paper_info(
        paper_source=PAPER_SOURCE_DOMAIN_INFO,
        domain=args.domain,
        section=PAPER_INFO_SECTION_ALL if args.arg_value is EMPTY else args.arg_value,
        data_dir=args.data_dir,
    )
