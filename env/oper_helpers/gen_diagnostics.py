"""Generation diagnostics and visualization operations."""

from datetime import datetime
import copy
import os
import random

from env.helpers import (
    CYAN,
    GREEN,
    RED,
    RESET,
    dfsgather_dep_tree_vis,
    dfsgather_domain_constr_singles,
    gather_action_default_dependencies,
    gather_action_default_process_graphs,
    gather_action_deps_with_additional_info,
    get_action_parameters,
    get_table_from_columns_str,
    insert_top_level_aid_into_action_deps,
    orig_dep,
)
from env.gen_helpers import (
    ActionSequenceSelector,
    domain_sequence_filter_keys,
    gather_dependency_original_permutations,
    get_action_task_sequence_details,
    get_dep_perms,
    remove_constr_true_tasks,
)
from env.oper_helpers.interactive_log_visualizer import run_interactive_log_visualizer_view
from env.variables import domain_assistant_keys, domain_keys


def run_interactive_log_visualizer(args) -> None:
    run_interactive_log_visualizer_view(args)


def preview_sequence_filter(args):
    domain_str = args.domain
    num_tasks = getattr(args, "num_tasks_in_single_sequence", 5)
    num_sequences = getattr(args, "num_sequences", 20)
    prop_succ_goals = getattr(args, "prop_succ_goals", 0.75)
    goal_selection_exponent = getattr(args, "goal_selection_exponent", 1.0)
    goal_selection_dep_weight = getattr(args, "goal_selection_dep_weight", 0.5)
    repla = getattr(args, "repla_goal_selection", False)
    dep_option = getattr(args, "dependency_option", getattr(args, "default_dependency_option", "full"))
    diagnostics_dir = getattr(args, "diagnostics_dir", "diagnostics")
    seed = getattr(args, "seed", 3)
    if seed:
        random.seed(seed)

    aid = domain_assistant_keys[domain_str].action_innate_dependencies
    ard = domain_assistant_keys[domain_str].action_required_dependencies
    acd = domain_assistant_keys[domain_str].action_customizable_dependencies
    cl = domain_assistant_keys[domain_str].constraint_links
    cd = domain_assistant_keys[domain_str].constraint_dependencies
    domain_system = domain_keys[domain_str]()
    action_parameters = get_action_parameters(domain_system, domain_assistant_keys[domain_str])

    action_list_dependencies_original = gather_dependency_original_permutations(ard, acd, dep_option)
    visible_constraints = dfsgather_domain_constr_singles(aid, ard, acd)
    visible_constraints = {constr_action for _, constr_action, _ in visible_constraints}
    cl_actions = set(cl[constr][0] for constr in cl)
    action_list_dependencies_original = {
        action: action_list_dependencies_original[action]
        for action in action_list_dependencies_original
        if action not in visible_constraints and action not in cl_actions and not action.startswith("internal_")
    }

    action_process_graphs_full = gather_action_default_process_graphs(
        domain_system,
        domain_assistant_keys[domain_str],
        "full",
    )
    action_sequence_selector = ActionSequenceSelector(
        action_list_dependencies_original,
        action_process_graphs_full,
        goal_selection_exponent=goal_selection_exponent,
        goal_selection_dep_weight=goal_selection_dep_weight,
        action_selection_repla=repla,
    )
    sequence_filter_class = domain_sequence_filter_keys.get(domain_str)
    sequence_filter = sequence_filter_class() if sequence_filter_class else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seq_dir = os.path.join(diagnostics_dir, "sequences")
    os.makedirs(seq_dir, exist_ok=True)

    log_path = os.path.join(seq_dir, f"seq{num_tasks}_{domain_str}-{timestamp}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"domain: {domain_str}\n")
        f.write(f"num_tasks: {num_tasks}\n")
        f.write(f"num_sequences: {num_sequences}\n")
        f.write(f"dependency_option: {dep_option}\n")
        f.write(f"goal_selection_exponent: {goal_selection_exponent}\n")
        f.write(f"goal_selection_dep_weight: {goal_selection_dep_weight}\n")
        f.write(f"action_selection_repla: {repla}\n\n")

    for idx in range(num_sequences):
        actions, action_dependencies_original_part, _ = action_sequence_selector.get_task_sequence(k=num_tasks)

        prune_dep = True
        action_dependencies_original_full = gather_action_default_dependencies(
            ard,
            acd,
            default_dependency_option=dep_option if dep_option == "required" else "full",
            prune_dep=prune_dep,
        )
        action_dependencies_original_full |= action_dependencies_original_part
        action_dependencies_full = gather_action_deps_with_additional_info(
            action_dependencies_original_full,
            prune_dep=prune_dep,
            constr_deps=cd,
        )
        action_dependencies_permutation_full = gather_action_deps_with_additional_info(
            action_dependencies_original_full,
            prune_dep=prune_dep,
            constr_links=cl,
            act_innate_deps=aid,
            constr_deps=cd,
            action_parameters=action_parameters,
        )
        action_dependencies_permutation_full = insert_top_level_aid_into_action_deps(
            action_dependencies_permutation_full,
            aid,
            prune_dep=prune_dep,
        )

        list_dep_fail_or_succ = [
            bool(random.random() <= prop_succ_goals) if action_dependencies_full[action] else 1
            for action in actions
        ]
        action_task_perms, action_task_results = get_action_task_sequence_details(
            actions,
            action_dependencies_permutation_full,
            aid,
            list_dep_fail_or_succ,
        )
        constr_action_results = []
        for i in range(len(actions)):
            if actions[i] not in visible_constraints and actions[i] not in cl_actions:
                constr_action_results.append(-1)
            elif not list_dep_fail_or_succ[i]:
                constr_action_results.append(0)
            else:
                constr_action_results.append(int(random.random() <= prop_succ_goals))

        if sequence_filter:
            seq_valid, list_seq_prompt, _, failed_filters = sequence_filter.filter_task_sequence(
                actions,
                action_task_perms,
                action_task_results,
                constr_action_results,
            )
        else:
            seq_valid, list_seq_prompt, failed_filters = True, [], []

        table_headers = ["Action", "Dependency Result", "Constraint Action Result"]
        table = [actions, action_task_results, constr_action_results]
        table_str = get_table_from_columns_str(table, table_headers)
        filter_names = list(failed_filters)
        decision = "ACCEPT" if seq_valid else "REJECT"

        key_counts = {}
        for perm in action_task_perms:
            for k in perm:
                key_str = str(k)
                key_counts[key_str] = key_counts.get(key_str, 0) + 1
        name_counts = {}
        for perm in action_task_perms:
            for k in perm:
                key_str = str(k)
                name_key = k[1] if isinstance(k, tuple) and len(k) > 1 else key_str
                name_counts[name_key] = name_counts.get(name_key, 0) + 1
        key_seen = {}
        dup_ids = {}
        next_dup_id = 0
        name_seen = {}
        formatted_perms = []
        for perm in action_task_perms:
            for k, v in perm.items():
                key_str = str(k)
                key_seen[key_str] = key_seen.get(key_str, 0) + 1
                name_key = k[1] if isinstance(k, tuple) and len(k) > 1 else key_str
                label = ""
                if name_counts.get(name_key, 0) > 1:
                    if name_key not in dup_ids:
                        dup_ids[name_key] = next_dup_id
                        next_dup_id += 1
                    dup_id = dup_ids[name_key]
                    name_seen[name_key] = name_seen.get(name_key, 0) + 1
                    label = f" [dup_{dup_id} {name_seen[name_key]}/{name_counts[name_key]}]"
                line = f"{key_str}{label}"
                formatted_perms.append((line, v))
            formatted_perms.append(("", ""))
        formatted_lines = []
        formatted_rows = []
        max_prefix_len = 0
        for key_str, v in formatted_perms:
            if key_str == "" and v == "":
                formatted_rows.append(("", "", ""))
                continue
            dup_prefix = ""
            cleaned = key_str
            if " [dup_" in key_str:
                dup_label = key_str.split(" [dup_", 1)[1].rstrip("]")
                dup_prefix = f"[dup_{dup_label}] "
                cleaned = key_str.split(" [dup_", 1)[0]
            cleaned = cleaned.replace("('single', ", "(", 1)
            max_prefix_len = max(max_prefix_len, len(dup_prefix))
            formatted_rows.append((dup_prefix, v, cleaned))
        for dup_prefix, v, cleaned in formatted_rows:
            if dup_prefix == "" and cleaned == "":
                formatted_lines.append("")
                continue
            prefix = dup_prefix.ljust(max_prefix_len)
            formatted_lines.append(f"{prefix}{str(v).rjust(2)} {cleaned}")

        log_lines = [
            f"sequence_index: {idx + 1}",
            table_str,
            "",
            f"decision: {decision}",
            f"failed_filters: {filter_names}",
            f"sequence_prompts: {list_seq_prompt}",
            "",
            "action_task_perms:",
            "\n".join(formatted_lines),
            "\n",
        ]
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(log_lines))

        print(table_str)
        if decision == "ACCEPT":
            print(f"decision: {GREEN}ACCEPT{RESET}\n") # removed emojis ✅ ❌ because they don't work with Windows subprocess
        else:
            print(f"decision: {RED}REJECT{RESET}\n")
    print(f"{CYAN}log written to {log_path}{RESET}") # emoji → not allowed either


def test_action_selection_distribution(args) -> None:
    domain_str = args.domain
    dep_option = getattr(args, "dependency_option", getattr(args, "default_dependency_option", "full"))
    goal_selection_exponent = getattr(args, "goal_selection_exponent", 1.0)
    goal_selection_dep_weight = getattr(args, "goal_selection_dep_weight", 0.5)
    num_samples = getattr(args, "action_select_samples", 10000)
    if getattr(args, "seed", 0):
        random.seed(args.seed)

    aid = domain_assistant_keys[domain_str].action_innate_dependencies
    ard = domain_assistant_keys[domain_str].action_required_dependencies
    acd = domain_assistant_keys[domain_str].action_customizable_dependencies
    cl = domain_assistant_keys[domain_str].constraint_links
    domain_system = domain_keys[domain_str]()

    action_list_dependencies_original = gather_dependency_original_permutations(ard, acd, dep_option)
    visible_constraints = dfsgather_domain_constr_singles(aid, ard, acd)
    visible_constraints = {constr_action for _, constr_action, _ in visible_constraints}
    cl_actions = set(cl[constr][0] for constr in cl)
    action_list_dependencies_original = {
        action: action_list_dependencies_original[action]
        for action in action_list_dependencies_original
        if action not in visible_constraints and action not in cl_actions and not action.startswith("internal_")
    }

    action_process_graphs_full = gather_action_default_process_graphs(
        domain_system,
        domain_assistant_keys[domain_str],
        "full",
    )
    action_sequence_selector = ActionSequenceSelector(
        action_list_dependencies_original,
        action_process_graphs_full,
        goal_selection_exponent=goal_selection_exponent,
        goal_selection_dep_weight=goal_selection_dep_weight,
        action_selection_repla=True,
    )

    expected_probs = {}
    prev = 0.0
    for action, cum in zip(
        action_sequence_selector.actions_sorted,
        action_sequence_selector.cumulative_weights,
    ):
        expected_probs[action] = cum - prev
        prev = cum

    counts = {action: 0 for action in action_sequence_selector.actions_sorted}
    for _ in range(num_samples):
        action = action_sequence_selector.select_action()
        counts[action] += 1

    observed_probs = {action: counts[action] / max(num_samples, 1) for action in counts}
    actions_sorted = sorted(observed_probs.keys(), key=lambda a: observed_probs[a], reverse=True)

    table_headers = ["Action", "Expected", "Observed", "Count"]
    table = [
        actions_sorted,
        [f"{expected_probs[a]:.6f}" for a in actions_sorted],
        [f"{observed_probs[a]:.6f}" for a in actions_sorted],
        [counts[a] for a in actions_sorted],
    ]
    table_str = get_table_from_columns_str(table, table_headers)
    print(table_str)


def _display_dep(dep):
    if dep is None:
        return None
    if isinstance(dep, list):
        if len(dep) == 0:
            return None
        if len(dep) == 1:
            return dep[0]
        return ("and", dep)
    return dep


def _num_task_perms(dep) -> tuple[int, int]:
    perms = get_dep_perms(dep, k=1)
    succ = len(next(iter(perms[True].values()))) if perms[True] else 0
    fail = len(next(iter(perms[False].values()))) if perms[False] else 0
    return succ, fail


def _num_task_perms_after_aid_filter(dep, aid_dep) -> tuple[int, int]:
    perms = get_dep_perms(dep, k=1)
    aid_false = get_dep_perms(aid_dep)[False]
    filtered, _ = remove_constr_true_tasks(perms, aid_false)
    succ = len(next(iter(filtered[True].values()))) if filtered[True] else 0
    fail = len(next(iter(filtered[False].values()))) if filtered[False] else 0
    return succ, fail


def _print_dep_stage(title: str, dep, action: str, cl: dict, ad: dict, cd: dict) -> None:
    print(f"\n=== {title} ===")
    print(dfsgather_dep_tree_vis(_display_dep(dep), action, cl, ad, cd))


def _get_shared_perm_keys(*dep_perm_sets: dict[bool, dict]) -> tuple[tuple, ...] | None:
    key_sets = []
    for dep_perms in dep_perm_sets:
        for outcome_bool in (True, False):
            outcome_perms = dep_perms.get(outcome_bool, {})
            if outcome_perms:
                key_sets.append(tuple(sorted(outcome_perms.keys())))
    if not key_sets:
        return tuple()
    first = key_sets[0]
    return first if all(keys == first for keys in key_sets[1:]) else None


def _format_dep_permutation_results(
    dep_perms: dict[bool, dict],
    ordered_keys: tuple[tuple, ...] | None = None,
) -> str:
    lines: list[str] = []
    for outcome_bool, outcome_label in ((True, "SUCCESS"), (False, "FAILURE")):
        lines.append(outcome_label)
        outcome_perms = dep_perms.get(outcome_bool, {})
        if not outcome_perms:
            lines.append("(empty)")
            continue
        current_keys = ordered_keys if ordered_keys is not None else tuple(sorted(outcome_perms.keys()))
        case_count = len(next(iter(outcome_perms.values())))
        if ordered_keys is None:
            lines.append("perm_key:")
            lines.append(str(current_keys[0] if len(current_keys) == 1 else current_keys))
        for case_idx in range(case_count):
            lines.append(f"case {case_idx}")
            for hashable_constr in current_keys:
                constr = orig_dep(hashable_constr)
                constr_name = constr[1] if isinstance(constr, tuple) and len(constr) > 1 else str(constr)
                lines.append(f"    {outcome_perms[hashable_constr][case_idx]} '{constr_name}'")
        lines.append("")
    return "\n".join(lines).rstrip()


def visualize_dependency_progression_tree(args) -> None:
    domain_str = args.domain
    action = getattr(args, "action_str", "")
    dependency_option = getattr(args, "default_dependency_option", "full")
    prune_dep = getattr(args, "prune_dep", False)

    if not action:
        raise ValueError("--action_str is required for visualize_dependency_progression_tree")

    aid = domain_assistant_keys[domain_str].action_innate_dependencies
    ard = domain_assistant_keys[domain_str].action_required_dependencies
    acd = domain_assistant_keys[domain_str].action_customizable_dependencies
    cl = domain_assistant_keys[domain_str].constraint_links
    cd = domain_assistant_keys[domain_str].constraint_dependencies
    domain_system = domain_keys[domain_str]()
    action_parameters = get_action_parameters(domain_system, domain_assistant_keys[domain_str])

    if action not in ard:
        raise ValueError(f"Unknown action for domain {domain_str}: {action}")

    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option=dependency_option,
        prune_dep=prune_dep,
    )
    evaluation_full = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=prune_dep,
        constr_deps=cd,
    )
    permutation_full_current = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=prune_dep,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    permutation_full_current = insert_top_level_aid_into_action_deps(
        permutation_full_current,
        aid,
        prune_dep=prune_dep,
    )
    top_level_aid_inserted = permutation_full_current[action]

    print(
        f"domain={domain_str} action={action} "
        f"dependency_option={dependency_option} prune_dep={prune_dep}"
    )
    _print_dep_stage("Innate Dependency (aid[action])", aid[action], action, cl, default_original, cd)
    _print_dep_stage("Required Dependency (ard[action])", ard[action], action, cl, default_original, cd)
    _print_dep_stage("Customizable Dependency (acd[action])", acd[action], action, cl, default_original, cd)
    _print_dep_stage("Default Original", default_original[action], action, cl, default_original, cd)
    _print_dep_stage("Evaluation Tree (current generation)", evaluation_full[action], action, cl, evaluation_full, cd)
    _print_dep_stage(
        "Permutation Tree (current generation)",
        permutation_full_current[action],
        action,
        cl,
        permutation_full_current,
        cd,
    )
    _print_dep_stage(
        "Permutation Tree (top-level aid inserted)",
        top_level_aid_inserted,
        action,
        cl,
        permutation_full_current,
        cd,
    )

    succ_before, fail_before = _num_task_perms(permutation_full_current[action])
    succ_after_filter, fail_after_filter = _num_task_perms_after_aid_filter(
        permutation_full_current[action],
        aid[action],
    )
    succ_inserted, fail_inserted = _num_task_perms(top_level_aid_inserted)
    succ_inserted_after, fail_inserted_after = _num_task_perms_after_aid_filter(
        top_level_aid_inserted,
        aid[action],
    )

    print("\n=== Permutation Counts ===")
    print(f"current tree               success={succ_before} failure={fail_before}")
    print(f"current tree after filter  success={succ_after_filter} failure={fail_after_filter}")
    print(f"aid-inserted tree          success={succ_inserted} failure={fail_inserted}")
    print(f"aid-inserted after filter  success={succ_inserted_after} failure={fail_inserted_after}")


def visualize_dependency_permutation_results(args) -> None:
    domain_str = args.domain
    action = getattr(args, "action_str", "")
    dependency_option = getattr(args, "default_dependency_option", "full")
    prune_dep = getattr(args, "prune_dep", False)

    if not action:
        raise ValueError("--action_str is required for visualize_dependency_permutation_results")

    aid = domain_assistant_keys[domain_str].action_innate_dependencies
    ard = domain_assistant_keys[domain_str].action_required_dependencies
    acd = domain_assistant_keys[domain_str].action_customizable_dependencies
    cl = domain_assistant_keys[domain_str].constraint_links
    cd = domain_assistant_keys[domain_str].constraint_dependencies
    domain_system = domain_keys[domain_str]()
    action_parameters = get_action_parameters(domain_system, domain_assistant_keys[domain_str])

    if action not in ard:
        raise ValueError(f"Unknown action for domain {domain_str}: {action}")

    default_original = gather_action_default_dependencies(
        ard,
        acd,
        default_dependency_option=dependency_option,
        prune_dep=prune_dep,
    )
    permutation_full_current = gather_action_deps_with_additional_info(
        copy.deepcopy(default_original),
        prune_dep=prune_dep,
        constr_links=cl,
        act_innate_deps=aid,
        constr_deps=cd,
        action_parameters=action_parameters,
    )
    permutation_full_current = insert_top_level_aid_into_action_deps(
        permutation_full_current,
        aid,
        prune_dep=prune_dep,
    )
    top_level_aid_inserted = permutation_full_current[action]
    raw_dep_perms = get_dep_perms(top_level_aid_inserted, k=1)
    if aid[action]:
        aid_false = get_dep_perms(aid[action])[False]
        processed_dep_perms, _ = remove_constr_true_tasks(copy.deepcopy(raw_dep_perms), aid_false)
    else:
        processed_dep_perms = copy.deepcopy(raw_dep_perms)
    shared_perm_keys = _get_shared_perm_keys(raw_dep_perms, processed_dep_perms)

    print(
        f"domain={domain_str} action={action} "
        f"dependency_option={dependency_option} prune_dep={prune_dep}"
    )
    if shared_perm_keys is not None:
        print("\n=== Permutation Key ===")
        print(dfsgather_dep_tree_vis(top_level_aid_inserted, action, cl, permutation_full_current, cd))
    print("\n=== Raw Dependency Permutation Results (aid inserted) ===")
    print(_format_dep_permutation_results(raw_dep_perms, shared_perm_keys))
    print("\n=== Processed Dependency Permutation Results (failed aid removed) ===")
    print(_format_dep_permutation_results(processed_dep_perms, shared_perm_keys))
