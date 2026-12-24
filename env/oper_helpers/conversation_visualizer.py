from env.variables import EVAL_KEYS, GEN_KEYS
from env.misc_helpers.data_read_and_write import FileSearchError, read_run, select_evaldata_file
from env.evaluation import get_evaluation_run_dir
from run_simulation import SIMULATION_IMPORTANT_ARG_KEYS
try: from env.generation import dfsgather_dep_tree_vis
except Exception: dfsgather_dep_tree_vis = None

import json
import ast
from colorama import init, Fore, Back, Style
import os
import re
import shutil
import textwrap


# Initialize colorama
init()
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TUPLE_KEY_PREFIX = "__tuple_key__:"

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


REG_SOURCE = "source"
REG_EVAL_DATA_PATH = "eval_data_path"
REG_TASK_EVALUATION = "task_evaluation"
REG_INTERACTION_EVALUATION = "interaction_evaluation"
REG_EVAL_ANNOTATIONS = "eval_annotations"
REG_GOAL = "goal"
REG_GOAL_ARGUMENTS = "goal_arguments"
REG_DEPENDENCY_RESULT = "dependency_result"
REG_DEPENDENCY_INFORMATION = "dependency_information"
REG_NO_ORDERED_GOAL_SUCCESS = "no_ordered_goal_success"
REG_INDEX = "index"


def parse_evaldata_to_regularized(raw_eval_data, eval_data_path=None):
    conversations = {}
    for conversation_id, raw_conversation in (raw_eval_data.get(EVAL_KEYS.CONVERSATIONS) or {}).items():
        task = raw_conversation.get(EVAL_KEYS.TASK, {})
        conversations[str(conversation_id)] = {
            EVAL_KEYS.TASK: task,
            REG_TASK_EVALUATION: raw_conversation.get(EVAL_KEYS.TASK_EVALUATION),
            EVAL_KEYS.INTERACTIONS: [
                {
                    EVAL_KEYS.HISTORY: raw_interaction.get(EVAL_KEYS.HISTORY, []),
                    EVAL_KEYS.FINAL_DATABASE: raw_interaction.get(EVAL_KEYS.FINAL_DATABASE),
                    REG_INTERACTION_EVALUATION: interaction_evaluation,
                    EVAL_KEYS.INTERACTION_METRICS: interaction_evaluation.get(EVAL_KEYS.INTERACTION_METRICS),
                    EVAL_KEYS.INTERACTION_STATISTICS: interaction_evaluation.get(EVAL_KEYS.INTERACTION_STATISTICS),
                    REG_EVAL_ANNOTATIONS: _build_eval_annotations(interaction_evaluation.get(EVAL_KEYS.LIST_MESSAGE_METRICS)),
                }
                for raw_interaction_entry in raw_conversation.get(EVAL_KEYS.INTERACTIONS, [])
                for raw_interaction in [raw_interaction_entry.get(EVAL_KEYS.INTERACTION, raw_interaction_entry)]
                for interaction_evaluation in [raw_interaction_entry.get(EVAL_KEYS.INTERACTION_EVALUATION, {})]
            ],
        }
    return {
        REG_SOURCE: {
            REG_EVAL_DATA_PATH: eval_data_path,
            EVAL_KEYS.ARGS: raw_eval_data.get(EVAL_KEYS.ARGS),
            EVAL_KEYS.INFO: raw_eval_data.get(EVAL_KEYS.INFO),
        },
        EVAL_KEYS.RUN_EVALUATION: raw_eval_data.get(EVAL_KEYS.RUN_EVALUATION),
        EVAL_KEYS.CONVERSATIONS: conversations,
    }

def _format_header(title, background=Back.BLUE, foreground=Fore.WHITE):
    return f"\n{background}{foreground}=== {title} ==={Style.RESET_ALL}"


def _render_json_section(title, value, background=Back.BLUE, foreground=Fore.WHITE):
    return f"{_format_header(title, background=background, foreground=foreground)}\n{json.dumps(value, indent=4, ensure_ascii=True)}"


def _colorize_bool(value, *, inverted=False, uppercase=False):
    if value is True:
        color = Fore.RED if inverted else Fore.GREEN
        word = "True" if uppercase else "true"
        return f"{color}{word}{Style.RESET_ALL}"
    if value is False:
        color = Fore.GREEN if inverted else Fore.RED
        word = "False" if uppercase else "false"
        return f"{color}{word}{Style.RESET_ALL}"
    scalar = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True)
    return f"{Fore.YELLOW}{scalar}{Style.RESET_ALL}"


def _render_semantic_value(value, *, nested=False, inverted=False, uppercase_bools=False):
    if isinstance(value, bool):
        return _colorize_bool(value, inverted=inverted, uppercase=uppercase_bools)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "True":
            return _colorize_bool(True, inverted=inverted, uppercase=True)
        if stripped == "False":
            return _colorize_bool(False, inverted=inverted, uppercase=True)
        if stripped and stripped[0] in "([{":
            try:
                parsed = ast.literal_eval(stripped)
            except Exception:
                return repr(value) if nested else value
            return _render_semantic_value(parsed, nested=nested, inverted=inverted, uppercase_bools=True)
        return repr(value) if nested else value
    if isinstance(value, tuple):
        parts = [_render_semantic_value(item, nested=True, uppercase_bools=uppercase_bools) for item in value]
        if len(parts) == 1:
            return f"({parts[0]},)"
        return f"({', '.join(parts)})"
    if isinstance(value, list):
        parts = [_render_semantic_value(item, nested=True, uppercase_bools=uppercase_bools) for item in value]
        return f"[{', '.join(parts)}]"
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            key_str = repr(key) if isinstance(key, str) else json.dumps(key, ensure_ascii=True)
            item_str = _render_semantic_value(item, nested=True, uppercase_bools=uppercase_bools)
            parts.append(f"{key_str}: {item_str}")
        return "{" + ", ".join(parts) + "}"
    return repr(value) if nested else json.dumps(value, ensure_ascii=True)


def _render_summary_section(title, value, background=Back.BLUE, foreground=Fore.WHITE):
    lines = [_format_header(title, background=background, foreground=foreground)]
    if value is None:
        lines.append("null")
        return "\n".join(lines)
    if not isinstance(value, dict):
        lines.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=True))
        return "\n".join(lines)
    if not value:
        lines.append("{}")
        return "\n".join(lines)
    max_key_len = max(len(str(key)) for key in value)
    inverted_words = ("fail", "failure", "error", "invalid", "missing", "violation")
    neutral_words = ("count", "num_", "avg_", "mean", "total")
    for key, item in value.items():
        key_str = f"{Fore.CYAN}{str(key):<{max_key_len}}{Style.RESET_ALL}"
        if isinstance(item, bool):
            key_lower = str(key).lower()
            is_inverted = any(word in key_lower for word in inverted_words)
            is_neutral = any(word in key_lower for word in neutral_words)
            if is_neutral:
                color = Fore.YELLOW
                value_str = f"{color}{str(item).lower()}{Style.RESET_ALL}"
            else:
                value_str = _colorize_bool(item, inverted=is_inverted)
        else:
            value_str = item if isinstance(item, str) else json.dumps(item, ensure_ascii=True)
        lines.append(f"{key_str} {value_str}")
    return "\n".join(lines)


def _decode_tuple_items(value):
    if isinstance(value, dict) and value.get("__type__") == "tuple":
        return tuple(_decode_tuple_items(item) for item in value.get("items", []))
    if isinstance(value, list):
        return [_decode_tuple_items(item) for item in value]
    if isinstance(value, dict):
        return {key: _decode_tuple_items(item) for key, item in value.items()}
    return value


def _humanize_section_title(key):
    return str(key).replace("_", " ").upper()


def _classify_run_summary_key(key, value):
    key_lower = str(key).lower()
    if "constr" in key_lower:
        return "constraints"
    if "metric" in key_lower:
        return "metrics"
    if "stat" in key_lower:
        return "statistics"
    if isinstance(value, dict):
        if any("constr" in str(inner_key).lower() for inner_key in value):
            return "constraints"
        if any("metric" in str(inner_key).lower() for inner_key in value):
            return "metrics"
        if any("stat" in str(inner_key).lower() for inner_key in value):
            return "statistics"
    return "other"


def _extract_run_summary_sections(evaluation):
    evaluation = evaluation or {}
    sections = []
    for key, value in evaluation.items():
        section_type = _classify_run_summary_key(key, value)
        if isinstance(value, dict):
            nested_types = {
                _classify_run_summary_key(inner_key, inner_value)
                for inner_key, inner_value in value.items()
            }
            if nested_types - {"other"}:
                for inner_key, inner_value in value.items():
                    sections.append({
                        "key": inner_key,
                        "title": _humanize_section_title(inner_key),
                        "value": inner_value,
                        "type": _classify_run_summary_key(inner_key, inner_value),
                    })
                continue
        sections.append({
            "key": key,
            "title": _humanize_section_title(key),
            "value": value,
            "type": section_type,
        })
    return sections


def _extract_interaction_evaluation_sections(interaction_evaluation):
    interaction_evaluation = interaction_evaluation or {}
    sections = []
    for key, value in interaction_evaluation.items():
        if key == EVAL_KEYS.LIST_MESSAGE_METRICS:
            continue
        if key == EVAL_KEYS.INTERACTION_METRICS:
            title = "EVALUATION"
        elif key == EVAL_KEYS.INTERACTION_STATISTICS:
            title = "STATISTICS"
        else:
            title = _humanize_section_title(key)
        sections.append({
            "key": key,
            "title": title,
            "value": value,
        })
    return sections


def _render_constraint_results(title, metrics):
    lines = [_format_header(title)]
    if not metrics:
        lines.append("null")
        return "\n".join(lines)
    if not isinstance(metrics, dict):
        lines.append(metrics if isinstance(metrics, str) else json.dumps(metrics, indent=4, ensure_ascii=True))
        return "\n".join(lines)
    formatted_keys = {}
    for inner_key in metrics:
        if isinstance(inner_key, str) and inner_key.startswith(TUPLE_KEY_PREFIX):
            try:
                payload = json.loads(inner_key[len(TUPLE_KEY_PREFIX):])
                items = payload.get("items") if isinstance(payload, dict) else payload
                formatted_keys[inner_key] = (
                    json.dumps(_decode_tuple_items(items), ensure_ascii=True)
                    if items is not None else str(inner_key)
                )
            except Exception:
                formatted_keys[inner_key] = str(inner_key)
        else:
            formatted_keys[inner_key] = str(inner_key)
    max_key_len = max(len(rendered_key) for rendered_key in formatted_keys.values()) if metrics else 2
    if not metrics:
        lines.append("{}")
        return "\n".join(lines)
    for inner_key, inner_value in metrics.items():
        key_str = f"{Fore.CYAN}{formatted_keys[inner_key]:<{max_key_len}}{Style.RESET_ALL}"
        if isinstance(inner_value, bool):
            lines.append(f"{key_str} {_colorize_bool(inner_value)}")
        else:
            rendered = _render_constraint_metric_value(inner_value)
            lines.append(f"{key_str} {rendered}")
    return "\n".join(lines)


def _render_constraint_metric_scalar(value):
    if value is False or value == 0:
        color = Fore.RED
    elif value is True or value == 1:
        color = Fore.GREEN
    else:
        color = Fore.YELLOW
    rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True)
    return f"{color}{rendered}{Style.RESET_ALL}"


def _render_constraint_metric_value(value):
    if isinstance(value, list):
        return "[" + ", ".join(_render_constraint_metric_value(item) for item in value) + "]"
    if isinstance(value, tuple):
        rendered_items = ", ".join(_render_constraint_metric_value(item) for item in value)
        return f"({rendered_items},)" if len(value) == 1 else f"({rendered_items})"
    if isinstance(value, dict):
        parts = [
            f"{json.dumps(str(key), ensure_ascii=True)}: {_render_constraint_metric_value(item)}"
            for key, item in value.items()
        ]
        return "{" + ", ".join(parts) + "}"
    return _render_constraint_metric_scalar(value)


def _render_constraint_results_lines(metrics, indent=""):
    if not metrics:
        return []
    rendered = _render_constraint_results("CONSTRAINT RESULTS", metrics).splitlines()
    if not rendered:
        return []
    body = []
    for line in rendered:
        if "=== CONSTRAINT RESULTS ===" in line:
            continue
        if not line.strip():
            continue
        body.append(line)
    if not body:
        return []
    return [f"{indent}constraint_results:"] + [f"{indent}{line}" for line in body]


def _render_task_info(task):
    goal_count = len(task.get(GEN_KEYS.USER_GOAL_LIST, []))
    goal_rows = [dict() for _ in range(goal_count)]
    shared_fields = {}
    for key, value in task.items():
        if key in {
            GEN_KEYS.INITIAL_DATABASE,
            GEN_KEYS.DEPENDENCY_PARAMETERS,
            GEN_KEYS.ACTION_DEPENDENCIES,
            GEN_KEYS.ACTION_DEPENDENCIES_ORIGINAL,
        }:
            continue
        if isinstance(value, list) and len(value) == goal_count and key.endswith('_list'):
            for idx, item in enumerate(value):
                goal_rows[idx][key[:-5]] = item
            continue
        shared_fields[key] = value
    lines = [_format_header("TASK INFORMATION")]
    if shared_fields:
        lines.append(f"{Fore.CYAN}Shared Task Fields:{Style.RESET_ALL}")
        lines.append(json.dumps(shared_fields, indent=4, ensure_ascii=True))
    if goal_rows:
        lines.append(f"\n{Fore.CYAN}Per-Goal Fields:{Style.RESET_ALL}")
        for idx, goal_row in enumerate(goal_rows, start=1):
            lines.append(f"{Back.WHITE}{Fore.BLACK} Goal {idx} {Style.RESET_ALL}")
            if not goal_row:
                lines.append("{}")
                continue
            for key, value in goal_row.items():
                key_str = f'{json.dumps(str(key), ensure_ascii=True)}:'
                value_str = json.dumps(value, indent=4, ensure_ascii=True)
                if key == "user_goal":
                    succ_or_fail = goal_row.get("user_goal_succ_or_fail")
                    if succ_or_fail == 1:
                        value_str = f"{Fore.GREEN}{value_str}{Style.RESET_ALL}"
                    elif succ_or_fail in {0, -1}:
                        value_str = f"{Fore.RED}{value_str}{Style.RESET_ALL}"
                indent_str = "\n" + " " * (len(key_str) + 1)
                value_str = re.sub("\n", indent_str, value_str)
                lines.append(f"{key_str} {value_str}")
    elif not shared_fields:
        lines.append(json.dumps(task, indent=4, ensure_ascii=True))
    return "\n".join(lines)


def _render_goal_dependency_trees(task):
    lines = [_format_header("GOAL DEPENDENCY TREES", background=Back.RED, foreground=Fore.WHITE)]
    action_dependencies = task.get(GEN_KEYS.ACTION_DEPENDENCIES) or {}
    user_goals = task.get(GEN_KEYS.USER_GOAL_LIST) or []
    if not user_goals:
        lines.append(f"{Fore.YELLOW}No user goals found.{Style.RESET_ALL}")
        return "\n".join(lines)
    for idx, action in enumerate(user_goals, start=1):
        lines.append(f"{Back.WHITE}{Fore.BLACK} Goal {idx}: {action} {Style.RESET_ALL}")
        dep = action_dependencies.get(action)
        if dep is None:
            lines.append(f"{Fore.YELLOW}No dependency found for this goal.{Style.RESET_ALL}")
            continue
        if dfsgather_dep_tree_vis is None:
            lines.append(json.dumps(dep, indent=4, ensure_ascii=True))
            continue
        lines.append(dfsgather_dep_tree_vis(dep))
    return "\n".join(lines)

def _build_eval_annotations(list_message_metrics):
    annotations = {EVAL_KEYS.INTERACTION_USER_GOAL_METRICS: {}, EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER: []}
    list_message_metrics = list_message_metrics or {}
    tool_call_metrics = list_message_metrics.get(EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS) or []
    tool_call_comparisons = list_message_metrics.get(EVAL_KEYS.INTERACTION_TOOL_CALL_COMPARISONS) or []
    ordered_annotations = annotations[EVAL_KEYS.INTERACTION_USER_GOAL_METRICS]
    unordered_annotations = annotations[EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER]

    def get_bucket(index):
        return ordered_annotations.setdefault(index, {EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS: [], EVAL_KEYS.INTERACTION_USER_GOAL_METRICS: []})

    def get_goal_metric_index(goal_metric):
        return goal_metric.get(EVAL_KEYS.USER_GOAL_METRIC_INDEX, goal_metric.get("index"))

    for index, metric in enumerate(tool_call_metrics):
        comparison = tool_call_comparisons[index] if index < len(tool_call_comparisons) else None
        tool_name = (((metric or {}).get(EVAL_KEYS.TOOL_CALL_METRIC_FUNCTION)) or {}).get("name") or ((((comparison or {}).get(EVAL_KEYS.TOOL_CALL_COMPARISON_FUNCTION)) or {}).get("name"))
        if tool_name in {"next_goal", "exit_conversation"}:
            continue
        bucket = get_bucket(index)[EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS]
        if metric is not None or comparison is not None:
            bucket.append(f"{Fore.WHITE}{Back.BLUE} TOOL EVAL {Style.RESET_ALL}")
            bucket.append(f"tool: {Fore.CYAN}{tool_name or 'unknown'}{Style.RESET_ALL}")
        if metric is not None:
            bucket.append(f"dependency_result: {_colorize_bool(metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES))}")
            bucket.append(f"dependency_information: {_render_semantic_value(metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO))}")
            bucket.append(f"result_no_dependency: {_render_semantic_value(metric.get(EVAL_KEYS.TOOL_CALL_METRIC_RES_NO_DEP))}")
        if comparison is not None:
            bucket.append(f"tool_call_match: {_colorize_bool(comparison.get(EVAL_KEYS.TOOL_CALL_COMPARISON_IS_MATCH))}")
            bucket.append(f"eval_tool_result: {_render_semantic_value(comparison.get(EVAL_KEYS.TOOL_CALL_COMPARISON_RES_EVAL))}")

    for goal_metric in list_message_metrics.get(EVAL_KEYS.INTERACTION_USER_GOAL_METRICS) or []:
        bucket = get_bucket(get_goal_metric_index(goal_metric))[EVAL_KEYS.INTERACTION_USER_GOAL_METRICS]
        if not bucket:
            bucket.append(f"{Fore.BLACK}{Back.YELLOW} GOAL EVAL {Style.RESET_ALL}")
        user_goal = goal_metric.get(EVAL_KEYS.USER_GOAL_METRIC_FUNCTION) or {}
        goal_name = user_goal.get("name") or "unknown"
        bucket.append(f"goal: {Fore.YELLOW}{goal_name}{Style.RESET_ALL}")
        if user_goal.get("arguments") is not None:
            bucket.append(f"goal_arguments: {_render_semantic_value(user_goal.get('arguments'))}")
        bucket.append(f"dependency_result: {_colorize_bool(goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES))}")
        bucket.append(f"dependency_information: {_render_semantic_value(goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO))}")
        bucket.extend(
            _render_constraint_results_lines(
                goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES)
            )
        )
        bucket.append(f"ordered_goal_success: {_colorize_bool(goal_metric.get(EVAL_KEYS.USER_GOAL_METRIC_SUCCESS))}")

    for goal_metric in list_message_metrics.get(EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER) or []:
        user_goal = goal_metric.get(EVAL_KEYS.USER_GOAL_METRIC_FUNCTION) or {}
        unordered_annotations.append({
            REG_GOAL: user_goal.get("name") or "unknown",
            REG_GOAL_ARGUMENTS: user_goal.get("arguments"),
            REG_DEPENDENCY_RESULT: goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_RES),
            REG_DEPENDENCY_INFORMATION: goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_INFO),
            EVAL_KEYS.CONSTRAINT_RESULTS: goal_metric.get(EVAL_KEYS.TOOL_CALL_METRIC_DEP_CONSTR_RES),
            REG_NO_ORDERED_GOAL_SUCCESS: goal_metric.get(EVAL_KEYS.USER_GOAL_METRIC_SUCCESS),
            REG_INDEX: get_goal_metric_index(goal_metric),
        })
    return annotations


def render_interaction_history(history, eval_annotations=None):
    def pad_visible(text, width):
        plain_len = len(ANSI_RE.sub("", text))
        return text if plain_len >= width else text + (" " * (width - plain_len))

    def wrap_text_lines(text, width):
        wrapper = textwrap.TextWrapper(width=max(10, width), replace_whitespace=False, drop_whitespace=False)
        out = []
        for line in text.splitlines():
            if not line:
                out.append("")
                continue
            wrapped = wrapper.wrap(line)
            out.extend(wrapped if wrapped else [""])
        return out if out else [""]

    lines = [_format_header("INTERACTION TURNS", background=Back.GREEN, foreground=Fore.WHITE)]
    eval_annotations = eval_annotations or {}
    ordered_annotations = dict(eval_annotations.get(EVAL_KEYS.INTERACTION_USER_GOAL_METRICS) or {})
    tool_eval_idx = 0
    idx = 0
    turn_idx = 1
    while idx < len(history):
        turn = history[idx]
        lines.append(f"\n{Back.WHITE}{Fore.BLACK}--- Turn {turn_idx} ---{Style.RESET_ALL}")
        role = turn.get(EVAL_KEYS.ROLE, 'unknown')
        role_lower = str(role).lower()
        role_color = (
            Fore.BLUE if role_lower.startswith("assistant")
            else Fore.GREEN if role_lower.startswith("user") or role_lower.startswith("system - user")
            else Fore.MAGENTA if role_lower.startswith("tool")
            else Fore.CYAN
        )
        lines.append(f"{role_color}Role: {role}{Style.RESET_ALL}")
        content = turn.get(EVAL_KEYS.CONTENT)
        if content:
            lines.append(f"{Fore.YELLOW}Content:{Style.RESET_ALL} {content}")
        thinking = turn.get('thinking')
        if thinking:
            lines.append(f"{Fore.YELLOW}Thinking:{Style.RESET_ALL} {thinking}")
        tool_calls = turn.get(EVAL_KEYS.TOOL_CALLS) or []
        if tool_calls:
            tool_responses = {}
            next_idx = idx + 1
            while next_idx < len(history):
                candidate = history[next_idx]
                if not isinstance(candidate, dict) or 'tool_call_id' not in candidate:
                    break
                tool_responses[candidate['tool_call_id']] = candidate
                next_idx += 1
            for tool_call in tool_calls:
                function = tool_call.get('function', {})
                tool_name = function.get('name', 'unknown')
                tool_args = function.get('arguments')
                response = tool_responses.get(tool_call.get('id'))
                left_lines = [
                    f"{Fore.MAGENTA}Tool Call:{Style.RESET_ALL}",
                    f"{Fore.CYAN}Function:{Style.RESET_ALL} {tool_name}",
                    f"{Fore.CYAN}Arguments:{Style.RESET_ALL} {tool_args}",
                ]
                if response is not None:
                    response_content = response.get('content')
                    left_lines.append(
                        f"{Fore.CYAN}Tool Response ({tool_name}):{Style.RESET_ALL} "
                        f"{_render_semantic_value(response_content)}"
                    )
                else:
                    left_lines.append(f"{Fore.CYAN}Tool Response ({tool_name}):{Style.RESET_ALL} {Fore.YELLOW}None{Style.RESET_ALL}")
                current_tool_idx = tool_eval_idx
                tool_eval_idx += 1
                annotation_bucket = ordered_annotations.pop(current_tool_idx, None)
                right_lines = [] if annotation_bucket is None else (
                    annotation_bucket[EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS]
                    + annotation_bucket[EVAL_KEYS.INTERACTION_USER_GOAL_METRICS]
                )
                if right_lines:
                    width = max(100, shutil.get_terminal_size(fallback=(140, 24)).columns)
                    separator = " | "
                    left_width = min(76, max(54, int(width * 0.58)))
                    right_width = max(30, width - left_width - len(separator))
                    wrapped_left, wrapped_right = [], []
                    for line in left_lines:
                        wrapped_left.extend(wrap_text_lines(line, left_width))
                    for line in right_lines:
                        wrapped_right.extend(wrap_text_lines(line, right_width))
                    row_count = max(len(wrapped_left), len(wrapped_right))
                    wrapped_left.extend([""] * (row_count - len(wrapped_left)))
                    wrapped_right.extend([""] * (row_count - len(wrapped_right)))
                    for left_line, right_line in zip(wrapped_left, wrapped_right):
                        lines.append(f"{pad_visible(left_line, left_width)}{separator}{right_line}")
                else:
                    lines.extend(left_lines)
            idx = next_idx
            turn_idx += 1
            continue
        idx += 1
        turn_idx += 1
    post_annotations = ordered_annotations.pop(tool_eval_idx, None)
    if post_annotations is not None:
        lines.append(f"\n{Back.WHITE}{Fore.BLACK}--- Post-Conversation Evaluation ---{Style.RESET_ALL}")
        for line in (
            post_annotations[EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS]
            + post_annotations[EVAL_KEYS.INTERACTION_USER_GOAL_METRICS]
        ):
            lines.append(line)
    for leftover_idx in sorted(ordered_annotations):
        lines.append(f"\n{Back.WHITE}{Fore.BLACK}--- Deferred Evaluation {leftover_idx} ---{Style.RESET_ALL}")
        for line in (
            ordered_annotations[leftover_idx][EVAL_KEYS.INTERACTION_TOOL_CALL_METRICS]
            + ordered_annotations[leftover_idx][EVAL_KEYS.INTERACTION_USER_GOAL_METRICS]
        ):
            lines.append(line)
    return "\n".join(lines)


def _render_unordered_goal_evaluations(eval_annotations):
    unordered_annotations = (eval_annotations or {}).get(EVAL_KEYS.INTERACTION_USER_GOAL_METRICS_NO_ORDER) or []
    lines = [_format_header("GOAL EVALUATIONS (UNORDERED)", background=Back.YELLOW, foreground=Fore.BLACK)]
    if not unordered_annotations:
        lines.append("null")
        return "\n".join(lines)
    for idx, goal_eval in enumerate(unordered_annotations, start=1):
        lines.append(f"{Back.WHITE}{Fore.BLACK} Goal Eval {idx} {Style.RESET_ALL}")
        lines.append(f"goal: {Fore.YELLOW}{goal_eval.get(REG_GOAL)}{Style.RESET_ALL}")
        if goal_eval.get(REG_GOAL_ARGUMENTS) is not None:
            lines.append(f"goal_arguments: {_render_semantic_value(goal_eval.get(REG_GOAL_ARGUMENTS))}")
        lines.append(f"dependency_result: {_colorize_bool(goal_eval.get(REG_DEPENDENCY_RESULT))}")
        lines.append(f"dependency_information: {_render_semantic_value(goal_eval.get(REG_DEPENDENCY_INFORMATION))}")
        lines.extend(
            _render_constraint_results_lines(
                goal_eval.get(EVAL_KEYS.CONSTRAINT_RESULTS),
                indent="  ",
            )
        )
        lines.append(f"no_ordered_goal_success: {_colorize_bool(goal_eval.get(REG_NO_ORDERED_GOAL_SUCCESS))}")
        lines.append(f"evaluation_index: {goal_eval.get(REG_INDEX)}")
    return "\n".join(lines)


def render_interaction_screen(task, interaction, conversation_id=None, interaction_index=0, total_interactions=1, task_evaluation=None):
    label = (
        f"{Back.MAGENTA}{Fore.WHITE}Conversation {conversation_id} | Interaction "
        f"{interaction_index + 1}/{total_interactions}{Style.RESET_ALL}"
        if conversation_id is not None
        else f"{Back.MAGENTA}{Fore.WHITE}Interaction {interaction_index + 1}/{total_interactions}{Style.RESET_ALL}"
    )
    sections = [
        label,
        _render_task_info(task),
        _render_goal_dependency_trees(task),
        _render_json_section("INITIAL DATABASE", task.get(GEN_KEYS.INITIAL_DATABASE), background=Back.YELLOW, foreground=Fore.BLACK),
        _render_json_section("DEPENDENCY PARAMETERS", task.get(GEN_KEYS.DEPENDENCY_PARAMETERS), background=Back.YELLOW, foreground=Fore.BLACK),
        render_interaction_history(interaction.get(EVAL_KEYS.HISTORY, []), interaction.get(REG_EVAL_ANNOTATIONS)),
        _render_unordered_goal_evaluations(interaction.get(REG_EVAL_ANNOTATIONS)),
        _render_json_section("FINAL DATABASE", interaction.get(EVAL_KEYS.FINAL_DATABASE), background=Back.YELLOW, foreground=Fore.BLACK),
    ]
    interaction_evaluation = interaction.get(REG_INTERACTION_EVALUATION) or {}
    for section in _extract_interaction_evaluation_sections(interaction_evaluation):
        sections.append(_render_summary_section(section["title"], section["value"]))
    sections.append(_render_summary_section("TASK EVALUATION", task_evaluation))
    return "\n".join(sections)


def render_run_evaluation_screen(regularized_data):
    evaluation = regularized_data.get("evaluation") or {}
    sections = _extract_run_summary_sections(evaluation)
    ordered_types = {"metrics": 0, "constraints": 1, "statistics": 2, "other": 3}
    rendered_sections = [f"{Back.MAGENTA}{Fore.WHITE}Run Evaluation Summary{Style.RESET_ALL}"]
    for section in sorted(
        sections,
        key=lambda item: (ordered_types.get(item["type"], 99), item["title"]),
    ):
        if section["type"] == "constraints":
            rendered_sections.append(_render_constraint_results(section["title"], section["value"]))
        else:
            rendered_sections.append(_render_summary_section(section["title"], section["value"]))
    return "\n".join(rendered_sections)



def display_evaluation(regularized_data, input_fn=input, print_fn=print, clear_fn=clear_screen):
    if regularized_data.get(EVAL_KEYS.RUN_EVALUATION) is not None:
        clear_fn()
        print_fn(render_run_evaluation_screen(regularized_data))
        input_fn(f"\n{Fore.YELLOW}Press Enter to continue...{Style.RESET_ALL}")
    conversations = regularized_data.get(EVAL_KEYS.CONVERSATIONS, {})
    for conversation_id, conversation in conversations.items():
        task = conversation.get(EVAL_KEYS.TASK, {})
        task_evaluation = conversation.get(REG_TASK_EVALUATION)
        interactions = conversation.get(EVAL_KEYS.INTERACTIONS, [])
        total_interactions = len(interactions)
        for interaction_index, interaction in enumerate(interactions):
            clear_fn()
            print_fn(
                render_interaction_screen(
                    task=task,
                    interaction=interaction,
                    conversation_id=conversation_id,
                    interaction_index=interaction_index,
                    total_interactions=total_interactions,
                    task_evaluation=task_evaluation,
                )
            )

            input_fn(f"\n{Fore.YELLOW}Press Enter to continue...{Style.RESET_ALL}")

def _get_conversation_visualizer_important_args(
    domain: str,
    num_tasks_in_single_sequence: int,
    num_sequences: int,
    user_model: str,
    assistant_model: str,
    env_mode: str,
    conversation_mode: str,
    user_behavior: str,
    user_prompting_mode: str,
    constraint_descr_format: str,
    shuffle_func: bool,
    tool_call_mode: str,
    tool_list: str,
    remove_functions_at_simulation: bool,
) -> dict:
    available_args = {
        "domain": domain,
        "num_tasks_in_single_sequence": num_tasks_in_single_sequence,
        "num_sequences": num_sequences,
        "user_model": user_model,
        "assistant_model": assistant_model,
        "env_mode": env_mode,
        "conversation_mode": conversation_mode,
        "user_behavior": user_behavior,
        "user_prompting_mode": user_prompting_mode,
        "constraint_descr_format": constraint_descr_format,
        "shuffle_func": shuffle_func,
        "tool_call_mode": tool_call_mode,
        "tool_list": tool_list,
        "remove_functions_at_simulation": remove_functions_at_simulation,
    }
    return {key: available_args[key] for key in SIMULATION_IMPORTANT_ARG_KEYS}

def run_conversation_visualizer(
    data_dir: str,
    output_data_stage: str,
    domain: str,
    num_tasks_in_single_sequence: int,
    num_sequences: int,
    user_model: str,
    assistant_model: str,
    env_mode: str,
    conversation_mode: str,
    user_behavior: str,
    user_prompting_mode: str,
    constraint_descr_format: str,
    shuffle_func: bool,
    tool_call_mode: str,
    tool_list: str,
    remove_functions_at_simulation: bool,
    logger=None,
):
    output_dirname = get_evaluation_run_dir(
        data_dir,
        output_data_stage,
        user_model,
        assistant_model,
    )
    important_args = _get_conversation_visualizer_important_args(
        domain,
        num_tasks_in_single_sequence,
        num_sequences,
        user_model,
        assistant_model,
        env_mode,
        conversation_mode,
        user_behavior,
        user_prompting_mode,
        constraint_descr_format,
        shuffle_func,
        tool_call_mode,
        tool_list,
        remove_functions_at_simulation,
    )
    raw_eval_data, eval_data_path = read_run(
        output_dirname,
        lambda content, **_kwargs: select_evaldata_file(
            content,
            run_type=EVAL_KEYS.RUN_TYPE_DEV,
            **important_args,
        ),
        logger=logger,
    )
    if not raw_eval_data:
        raise FileSearchError(f"no evaluation file found for args: {important_args}")
    regularized_data = parse_evaldata_to_regularized(raw_eval_data, eval_data_path=eval_data_path)
    display_evaluation(regularized_data)


if __name__ == "__main__":
    raise SystemExit(
        "Use `python run_operation.py oper --operation display_evaluation ...` "
    )
