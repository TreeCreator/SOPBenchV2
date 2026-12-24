"""
Manual operations for the simulation stage.
"""

from env.variables import KEYS, GEN_KEYS, SIM_KEYS
from env.misc_helpers.basic_read_and_write import read_data_file, write_data_file
from env.misc_helpers.data_read_and_write import FileSearchError, get_run_json_files_paths, select_gendata_file
from env.helpers.basic_operation import call_safely, tuple_to_dict
from env.helpers.display_info import get_dict_str, get_json_str
from env.oper_helpers.operation_helpers import EMPTY, read_operation_write, get_args_hits
from env.oper_helpers.manual_menu import ManualMenu, build_menu_tree_for_data
from env.misc_helpers.util import DirectFilename

from env.simulation import SIM_COST_KEYS, direct_run_file_path, get_generation_run_dir, read_generation_run
from llm.providers.constants import MODEL_COST_PER_1M_TOKENS
from run_pipeline import parse_args, simulation_args_specs, simulation_orchestration

import copy
import os
from collections.abc import Callable, Mapping
from functools import partial, wraps
from pathlib import Path
from statistics import mean
from typing import Any


"""display the simulated data"""

def sim_read_operation_write(operation: Callable):
    """
    Read, operation, and write wrapper for the simulation functions.
    
    Kind of reintroducing the same functionality of `find_file_paths_by_content` (file path discovery and filter)
    and `read_run` for reading the run. However, the paths of files that failed the args filter will not be shown.
    
    Wrapper input args: data_dir, data_subdir (optional), indent_amount (optional), filter_args (key), and *args
    Wrapped input args: list_args, list_path_args, list_path_noargs (key, optional), and *args
    """
    # adapted operation, isolated the desired data
    @wraps(operation)
    def adapted_operation(
        list_data: list[Any],
        filter_args: dict[str, Any],
        *args,
        list_path: list[str],
        verify_direct_data_file: bool = False,
        **kwargs
    ) -> list[Any] | None:
        def update_filter(filter1: list[bool], filter2: list[bool]) -> list[bool]:
            """
            Incorporates the results from filter2 into filter1.
            Elements referenced in filter2 are a subset of the elements referenced in filter1.
            """
            filter1 = copy.deepcopy(filter1)
            assert sum(filter1) == len(filter2)
            filter2_counter = 0
            for i in range(len(filter1)):
                if filter2_counter >= len(filter2): break
                if not filter1[i]: continue
                if filter1[i] != filter2[filter2_counter]: filter1[i] = filter2[filter2_counter]
                filter2_counter += 1
            return filter1
        def convert_dict_to_keyvaluepairs(d: dict[str, Any]) -> str:
            return ",".join(f"{key}={value!r}" for key, value in d.items())
        def display_sim_args_filter_error(list_path: list[str], list_data_filter: list[bool]):
            filter_args_str = get_dict_str(filter_args)
            paths_found = [list_path[i] for i in range(len(list_path)) if list_data_filter[i]]
            if paths_found:
                print("Given the following arguments, multiple runs were found.")
                print(filter_args_str)
                paths_found = [list_path[i] for i in range(len(list_path)) if list_data_filter[i]]
                print("These are the paths that were found:")
                for p in paths_found: print(p)
            else:
                print("Given the following arguments, no runs were found.")
                print(filter_args_str)
            print("Use the following key value pairs with display_data_args to see more details.")
            print(convert_dict_to_keyvaluepairs(filter_args))
        # filter the paths
        list_data_filter = [bool(isinstance(data, dict) and KEYS.ARGS in data) for data in list_data]
        list_args = [list_data[i][KEYS.ARGS] for i in range(len(list_data)) if list_data_filter[i]]
        list_args_filter = get_args_hits(list_args, filter_args)
        list_data_filter = update_filter(list_data_filter, list_args_filter)
        if sum(list_data_filter) != 1:
            display_sim_args_filter_error(list_path, list_data_filter)
            if verify_direct_data_file:
                raise FileSearchError(
                    "direct simulation file does not match the requested arguments"
                    f"\n{get_dict_str(filter_args)}"
                )
            return
        pos = list_data_filter.index(True)
        # call the operation
        res = call_safely(operation, list_data[pos], list_path[pos], *args, filter_args=filter_args, **kwargs)
        if not res: return
        # add the data back
        list_new_data = copy.deepcopy(list_data)
        list_new_data[pos] = res
        return list_new_data
    # overall wrapper, discovers paths
    @wraps(operation)
    def wrapper(
        data_dir: str,
        data_subdir: str | None = None,
        indent_amount: int = 2,
        *args,
        direct_data_filename: DirectFilename = EMPTY,
        verify_direct_data_file: bool = False,
        write_fn: Callable[[Any, str | Path], None] | None = None,
        read_fn: Callable[[str | Path], Any] | None = None,
        **kwargs
    ):
        run_dir = data_dir if not data_subdir else os.path.join(data_dir, data_subdir)
        direct_data_path = direct_run_file_path(run_dir, direct_data_filename)
        if direct_data_path is not None and not direct_data_path.is_file():
            raise FileNotFoundError(f"direct simulation file does not exist: {direct_data_path}")
        list_path = [direct_data_path] if direct_data_path is not None else get_run_json_files_paths(run_dir)
        if write_fn is None:
            def default_write_fn(data: Any, data_dir: str | Path):
                write_data_file(data, data_dir, indent=indent_amount)
            write_fn = default_write_fn
        read_operation_write(adapted_operation)(
            list_path,
            *args,
            write_fn=write_fn,
            read_fn=read_fn,
            verify_direct_data_file=verify_direct_data_file,
            **kwargs,
        )
    return wrapper

def get_interaction_str_simple(interaction: list[dict]) -> str:
    from env.helpers.display_info import get_dict_json_str
    return '\n\n'.join([get_dict_json_str(msg) for msg in interaction])

def get_interaction_str() -> str:
    return ""

def display_interaction(interaction: list[dict]):
    print(get_interaction_str_simple(interaction))

def display_database(db: dict): print(get_json_str(db))

def build_menu_tree_for_sim_data(
    data: Any,
    prompt: str = "These are the options:"
) -> ManualMenu:
    leaf_key = {"history": display_interaction, "final_database": display_database}
    manual_menu = build_menu_tree_for_data(data, [leaf_key], prompt)
    return manual_menu

@sim_read_operation_write
def display_conversation(data: dict, path: str):
    print("Displaying data at", path)
    manual_menu = build_menu_tree_for_sim_data(data)
    manual_menu.run()


"""Overriding the data from gen to sim"""

def _get_task_refresh_ids(
    conversations: dict[str, Any],
    gen_tasks: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Return missing task IDs and task IDs whose embedded task payload would change."""
    missing_task_ids, refresh_task_ids = [], []
    for task_id, conversation in conversations.items():
        if task_id not in gen_tasks:
            missing_task_ids.append(task_id)
            continue
        if not isinstance(conversation, dict) or conversation.get(SIM_KEYS.TASK) != gen_tasks[task_id]:
            refresh_task_ids.append(task_id)
    return missing_task_ids, refresh_task_ids

def _display_task_refresh_summary(
    sim_path: str,
    gen_path: str,
    num_conversations: int,
    num_refreshes: int,
    dry_run: bool,
):
    print("Refreshing simulation task data from generation data.")
    print(f"Simulation path: {sim_path}")
    print(f"Generation path: {gen_path}")
    print(f"Task conversations checked: {num_conversations}")
    print(f"Task payloads {'that would be refreshed' if dry_run else 'refreshed'}: {num_refreshes}")

def _get_generation_filter_args(sim_filter_args: dict[str, Any]) -> dict[str, Any]:
    """Build generation lookup args from the simulation lookup args."""
    keys = ("domain", "num_tasks_in_single_sequence", "num_sequences")
    missing_keys = [key for key in keys if key not in sim_filter_args]
    if missing_keys:
        raise ValueError(f"simulation filter is missing generation lookup keys: {missing_keys}")
    return {key: sim_filter_args[key] for key in keys}

@sim_read_operation_write
def refresh_sim_tasks_from_generation(
    sim_data: dict,
    sim_path: str,
    gen_data_dir: str,
    input_data_stage: str,
    direct_input_filename: str = "",
    verify_direct_file: bool = False,
    dry_run: bool = False,
    *,
    filter_args: dict[str, Any],
):
    """Replace embedded simulation task payloads with the matching generation task payloads."""
    target_kwargs = _get_generation_filter_args(filter_args)
    generation_run_dir = get_generation_run_dir(
        gen_data_dir,
        input_data_stage,
        target_kwargs["num_tasks_in_single_sequence"],
        target_kwargs["num_sequences"],
    )
    gen_criteria_fn = partial(select_gendata_file, run_type=SIM_KEYS.RUN_TYPE_TASKS, **target_kwargs)
    gen_data, gen_path = read_generation_run(
        generation_run_dir,
        target_kwargs,
        direct_input_filename,
        gen_criteria_fn,
        verify_direct_file=verify_direct_file,
    )
    if not gen_data or gen_path is None:
        raise FileSearchError(f"no generation task file found with these specifications\n{get_dict_str(target_kwargs)}")
    gen_tasks = gen_data.get(GEN_KEYS.TASKS)
    conversations = sim_data.get(SIM_KEYS.CONVERSATIONS)
    if not isinstance(gen_tasks, dict):
        raise ValueError("generation data must contain a tasks dictionary")
    if not isinstance(conversations, dict):
        raise ValueError("simulation data must contain a conversations dictionary")
    missing_task_ids, refresh_task_ids = _get_task_refresh_ids(conversations, gen_tasks)
    if missing_task_ids:
        raise ValueError(f"generation data is missing simulation task IDs: {missing_task_ids}")
    _display_task_refresh_summary(
        sim_path,
        gen_path,
        len(conversations),
        len(refresh_task_ids),
        dry_run,
    )
    if dry_run or not refresh_task_ids:
        return
    sim_data_refreshed = copy.deepcopy(sim_data)
    for task_id in refresh_task_ids:
        sim_data_refreshed[SIM_KEYS.CONVERSATIONS][task_id][SIM_KEYS.TASK] = copy.deepcopy(gen_tasks[task_id])
    return sim_data_refreshed


"""Estimate the experiment cost"""

def _get_cost_per_token(
    model_costs: Mapping[str, Mapping[str, float | None]],
    model: str,
) -> tuple[float, float]:
    """
    Returns:
        input_cost_per_token, output_cost_per_token

    MODEL_COST_PER_1M_TOKENS stores prices per 1M tokens, so divide by 1_000_000.
    """
    if model not in model_costs:
        raise KeyError(f"Missing pricing for model: {model!r}")
    input_cost = model_costs[model]["input"]
    output_cost = model_costs[model]["output"]
    if input_cost is None or output_cost is None:
        raise ValueError(f"Model has no concrete API pricing: {model!r}")
    return input_cost / 1_000_000, output_cost / 1_000_000

def _cost_per_user_prompt_token(
    *,
    user_model: str,
    assistant_model: str,
    model_costs: Mapping[str, Mapping[str, float | None]],
    user_to_assistant_token_ratio: float = 1 / 2,
    prompt_to_completion_token_ratio: float = 10 / 1,
) -> float:
    """
    Computes total cost per one user prompt token.

    Let:
        upt = user prompt tokens

    Assumptions:
        user_tokens / assistant_tokens = 1 / 2
        prompt_tokens / completion_tokens = 10 / 1

    Therefore:
        user_prompt_tokens = upt
        user_completion_tokens = upt / ptctr
        assistant_prompt_tokens = upt / utatr
        assistant_completion_tokens = upt / (ptctr * utatr)

    Cost:
        c1 * upt
        + c2 * upt / ptctr
        + c3 * upt / utatr
        + c4 * upt / (ptctr * utatr)
    """
    c1, c2 = _get_cost_per_token(model_costs, user_model)
    c3, c4 = _get_cost_per_token(model_costs, assistant_model)
    utatr = user_to_assistant_token_ratio
    ptctr = prompt_to_completion_token_ratio
    return (
        c1
        + c2 / ptctr
        + c3 / utatr
        + c4 / (ptctr * utatr)
    )

def _work_units(attrs: dict[str, Any]) -> float:
    """
    Linear workload approximation.

    You described cost as scaling roughly with:
        task sequence length * interactions per task
    """
    return (
        attrs["num_tasks_in_single_sequence"]
        * attrs["num_interactions_per_task"]
    )

def _similarity_key(
    target_attrs: dict[str, Any],
    historical_attrs: dict[str, Any],
    attr_priority: tuple[str, ...],
) -> tuple[Any, ...]:
    """
    No attribute weights.

    Priority:
    1. More matched attributes.
    2. Tie-break by attr_priority order.

    Example:
        If attr_priority starts with "domain", then matching domain wins ties
        against a candidate that only matches a later attribute.
    """
    matches = tuple(
        target_attrs.get(attr) == historical_attrs.get(attr)
        for attr in attr_priority
    )
    return (sum(matches), *matches)

def _estimate_cost_from_one_historical_run(
    *,
    historical_cost: float,
    historical_attrs: dict[str, Any],
    target_attrs: dict[str, Any],
    model_costs: Mapping[str, Mapping[str, float | None]],
    user_to_assistant_token_ratio: float,
    prompt_to_completion_token_ratio: float,
) -> float:
    """
    Convert historical observed cost -> inferred token workload -> target cost.
    """
    historical_cost_per_upt = _cost_per_user_prompt_token(
        user_model=historical_attrs["user_model"],
        assistant_model=historical_attrs["assistant_model"],
        model_costs=model_costs,
        user_to_assistant_token_ratio=user_to_assistant_token_ratio,
        prompt_to_completion_token_ratio=prompt_to_completion_token_ratio,
    )
    target_cost_per_upt = _cost_per_user_prompt_token(
        user_model=target_attrs["user_model"],
        assistant_model=target_attrs["assistant_model"],
        model_costs=model_costs,
        user_to_assistant_token_ratio=user_to_assistant_token_ratio,
        prompt_to_completion_token_ratio=prompt_to_completion_token_ratio,
    )
    historical_upt = historical_cost / historical_cost_per_upt
    historical_upt_per_work_unit = historical_upt / _work_units(historical_attrs)
    target_upt = historical_upt_per_work_unit * _work_units(target_attrs)
    return target_upt * target_cost_per_upt

def calc_sim_cost_estimates(
    target_experiment: dict[str, Any],
    *,
    sim_cost_records_path: str | Path,
    model_costs: Mapping[str, Mapping[str, float | None]] = MODEL_COST_PER_1M_TOKENS,
    attr_priority: tuple[str, ...] = SIM_COST_KEYS,
    user_to_assistant_token_ratio: float = 1 / 2,
    prompt_to_completion_token_ratio: float = 10 / 1,
    display: bool = False,
) -> dict[str, Any]:
    """
    Displays a cost estimate for one target experiment by finding the most similar
    historical experiments and re-pricing inferred token usage.

    No attribute weights are used.

    Model constants:
        c1 = user model input cost per token
        c2 = user model output cost per token
        c3 = assistant model input cost per token
        c4 = assistant model output cost per token

    Cost equation:
        cost =
            c1 * upt
            + c2 * upt / ptctr
            + c3 * upt / utatr
            + c4 * upt / (ptctr * utatr)

    Estimation:
        1. Find historical records with the best non-weighted similarity key.
        2. Convert each historical cost into inferred user prompt tokens.
        3. Normalize by historical work units.
        4. Scale to target work units.
        5. Re-price using the target models.
        6. Average the resulting estimates.
    """
    # load the historical records
    historical_records = read_data_file(sim_cost_records_path)
    candidates: list[dict[str, Any]] = []
    for historical_attrs, historical_costs in historical_records.items():
        historical_attrs = tuple_to_dict(eval(historical_attrs))
        if historical_attrs is None: continue
        similarity_key = _similarity_key(
            target_attrs=target_experiment,
            historical_attrs=historical_attrs,
            attr_priority=attr_priority,
        )
        estimated_costs = [
            _estimate_cost_from_one_historical_run(
                historical_cost=historical_cost,
                historical_attrs=historical_attrs,
                target_attrs=target_experiment,
                model_costs=model_costs,
                user_to_assistant_token_ratio=user_to_assistant_token_ratio,
                prompt_to_completion_token_ratio=prompt_to_completion_token_ratio,
            )
            for historical_cost in historical_costs
        ]
        candidates.append(
            {
                "similarity_key": similarity_key,
                "historical_attrs": historical_attrs,
                "estimated_costs": estimated_costs,
                "num_samples": len(historical_costs),
            }
        )
    if not candidates:
        raise ValueError("No historical cost records found.")
    # calculate the best estimates
    best_similarity_key = max(
        candidate["similarity_key"]
        for candidate in candidates
    )
    best_candidates = [
        candidate
        for candidate in candidates
        if candidate["similarity_key"] == best_similarity_key
    ]
    all_best_estimates = [
        estimated_cost
        for candidate in best_candidates
        for estimated_cost in candidate["estimated_costs"]
    ]
    estimated_cost: float = mean(all_best_estimates)
    result = {
        "target_attrs": dict(target_experiment),
        "estimated_cost": estimated_cost,
        "similarity_key": best_similarity_key,
        "num_source_experiments": len(best_candidates),
        "num_source_samples": len(all_best_estimates),
        "source_attrs": [
            candidate["historical_attrs"]
            for candidate in best_candidates
        ],
    }
    if display:
        print("=" * 80)
        print("Target experiment:")
        for key, value in target_experiment.items():
            print(f"  {key}: {value}")
        print(f"\nEstimated cost: ${estimated_cost:.5f}")
        print(f"Similarity key: {best_similarity_key}")
        print(f"Source experiments: {len(best_candidates)}")
        print(f"Source samples: {len(all_best_estimates)}")
    return result

@wraps(calc_sim_cost_estimates)
def display_sim_cost_estimates(
    diagnostics_dir: str,
    cost_dir: str,
    sim_cost_records: str
):
    """Displays the cost estimates for all experiments in the simulation stage."""
    keyed_attributes = SIM_COST_KEYS
    sim_cost_records_path = Path(diagnostics_dir).joinpath(cost_dir, f"{sim_cost_records}.json")
    # retrieve the experiments
    default_args = parse_args(["sim"])
    experiment_keys = list(simulation_args_specs.keys())
    experiment_costs: dict[str, float] = {}
    for experiment_key in experiment_keys:
        default_args.experiment = experiment_key
        list_sim_args, _ = simulation_orchestration(default_args)
        # calculate the costs
        experiment_cost = 0
        for sim_args, _, _, _ in list_sim_args:
            target_experiment = {key: getattr(sim_args, key) for key in keyed_attributes}
            res = calc_sim_cost_estimates(
                target_experiment,
                sim_cost_records_path=sim_cost_records_path
            )
            experiment_cost += res["estimated_cost"]
        experiment_costs[experiment_key] = round(experiment_cost, 5)
    # display the results
    print(get_dict_str(experiment_costs))
