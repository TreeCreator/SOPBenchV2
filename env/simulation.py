"""
Parse the arguments to run the simulation experiments.
"""

from env.misc_helpers.cost_reporting import calc_and_record_usage_cost, get_all_usage_str
from env.variables import SIM_KEYS
from env.misc_helpers.util import DirectFilename, InvalidOption
from env.misc_helpers.basic_read_and_write import (
    read_operation_write_data_file,
    normalize_json_data
)
from env.misc_helpers.data_read_and_write import (
    FileSearchError,
    is_direct_filename,
    read_gendata,
    read_direct_run,
    read_run,
    select_gendata_file,
    select_simdata_file,
    write_direct_run_async,
    write_run_async
)
from env.misc_helpers.argparse_helpers import expand_multi_value_arg, resolve_multi_value_args
from env.misc_helpers.lock_manager import ProcessSession, own_lock_invocation
from env.helpers import (
    get_dict_str,
    get_title_str
)
from env.misc_helpers.stage_state import SimulationRunState
from env.misc_helpers.logs_and_metrics import (
    setup_logger,
    set_logger,
    reset_logger,
    close_logger_handlers
)
from env.misc_helpers.pipeline_progress_display import (
    build_simulation_progress_report,
    log_progress_report,
    print_progress_report
)
from llm.helpers.types import LLMUsage
from llm.helpers.memory_cache import set_provider_prompt_cache_context
from llm.generation.handler import OpenAIHandler
from llm.agent import Agent
from env.misc_helpers.pipeline_progress_tracking import build_simulation_progress_plan
from env.sim_helpers.simulate_interaction import simulate_interaction

import asyncio
import atexit
import copy
import os
import threading
import time
import traceback
from argparse import ArgumentParser, Namespace
from functools import partial
from itertools import product
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from typing import Any, Awaitable, Callable

SIM_COST_KEYS = ("assistant_model", "user_model", "domain", "num_tasks_in_single_sequence", "num_interactions_per_task")


"""Force stopping"""

_handlers: list[Any] = []
_handlers_lock = threading.Lock()

def register_handler(handler: Any) -> None:
    """Register a provider/client handler for later cleanup."""
    if handler is None: return
    with _handlers_lock:
        if handler not in _handlers:
            _handlers.append(handler)

def unregister_handler(handler: Any) -> None:
    """Remove one provider/client handler from this process-level registry."""
    if handler is None: return
    with _handlers_lock:
        try: _handlers.remove(handler)
        except ValueError: pass

def _request_provider_shutdown(reason: str = "") -> None:
    """
    Process-wide provider abort.

    This must only be called when the entire process/run is being cancelled,
    not when one simulation_handler finishes normally.
    """
    try:
        from llm.providers.gemini import request_abort as request_gemini_abort
        request_gemini_abort()
    except Exception: pass

def cleanup_handlers(
    handlers: list[Any] | None = None,
    *,
    abort_providers: bool = False,
    reason: str = "",
):
    """
    Clean up handlers.

    abort_providers=False:
        Normal cleanup. Kill only local vLLM subprocesses / handler resources.
        Do NOT abort global Gemini calls.

    abort_providers=True:
        Forced shutdown. Abort process-wide provider calls, then clean handlers.
        Use this only for Ctrl-C, asyncio cancellation, or process shutdown.
    """
    if abort_providers: _request_provider_shutdown(reason=reason)
    if handlers is None:
        with _handlers_lock:
            handlers_to_clean = list(_handlers)
            _handlers.clear()
    else:
        handlers_to_clean = list(handlers)
        for handler in handlers_to_clean: unregister_handler(handler)
    for handler in handlers_to_clean:
        if not handler: continue
        # Normal cleanup should not call a provider-global abort hook.
        # For your OpenAIHandler today, kill_process only affects vLLM.
        kill = getattr(handler, "kill_process", None)
        if kill is None: continue
        try: kill()
        except Exception: pass

atexit.register(lambda: cleanup_handlers(abort_providers=True, reason="atexit"))


"""Run file and directory management"""

def direct_run_file_path(run_dir: str | Path, direct_filename: DirectFilename) -> Path | None:
    """Build an exact JSON file path from a direct filename stem."""
    if not is_direct_filename(direct_filename): return None
    filename_path = Path(direct_filename)
    if filename_path.name != direct_filename or direct_filename.endswith(".json"):
        raise ValueError(
            "direct filenames must be filename stems without directories or file extensions"
        )
    return Path(run_dir) / f"{direct_filename}.json"

def get_generation_provider_cache_key(gen_data_path: str | Path, task_id: str) -> str:
    """Build the provider prompt-cache key from generation filename stem and task id."""
    gen_stem = Path(gen_data_path).stem
    run_type_suffix = f"_{SIM_KEYS.RUN_TYPE_TASKS}"
    if gen_stem.endswith(run_type_suffix): gen_stem = gen_stem[:-len(run_type_suffix)]
    return f"{gen_stem}:{task_id}"

def set_agent_provider_cache_key(agent: Agent, provider_cache_key: str) -> None:
    set_provider_prompt_cache_context(agent.client, key=provider_cache_key)

def clear_agent_client_caches(agent: Agent) -> None:
    """Clear reusable client caches held by a simulation agent."""
    client = agent.client
    if client is None: return
    for cache_name in ("cache", "provider_runtime_cache"):
        cache = getattr(client, cache_name, None)
        clear_cache = getattr(cache, "clear", None)
        if clear_cache is not None: clear_cache()

def get_generation_run_dir(
    data_dir: str | Path,
    input_data_stage: str,
    num_tasks_in_single_sequence: int,
    num_sequences: int,
) -> Path:
    """Return the generation run directory used as simulation input."""
    data_header = f"l{num_tasks_in_single_sequence}-n{num_sequences}"
    return Path(data_dir) / input_data_stage / data_header

def read_generation_run(
    generation_run_dir: str | Path,
    target_kwargs: dict[str, Any],
    direct_input_filename: DirectFilename,
    gen_criteria_fn: Callable[..., bool],
    *,
    verify_direct_file: bool = False,
    logger = None,
) -> tuple[dict | None, str | None]:
    """Read generated task data through either direct filename access or generation search."""
    input_run_path = direct_run_file_path(generation_run_dir, direct_input_filename)
    if input_run_path is not None:
        gen_data, gen_data_path = read_direct_run(
            input_run_path,
            gen_criteria_fn,
            verify_file=verify_direct_file,
            logger=logger,
        )
    else:
        gen_data, gen_data_path = read_gendata(
            generation_run_dir,
            target_kwargs,
            run_type=SIM_KEYS.RUN_TYPE_TASKS,
            logger=logger,
        )
    gen_data = normalize_json_data(gen_data)
    return gen_data, gen_data_path

def get_simulation_run_dir(
    data_dir: str | Path,
    output_data_stage: str,
    user_model: str,
    assistant_model: str,
) -> Path:
    """Return the model-specific simulation run directory used as simulation output."""
    agent_models = {user_model, assistant_model}
    model_dir = "human" if "human" in agent_models else assistant_model
    return Path(data_dir) / output_data_stage / model_dir

def direct_simulation_run_file_path(
    run_dir: str | Path,
    direct_filename: DirectFilename,
    run_type: str | None = None,
) -> Path | None:
    """Build an exact simulation JSON path, including a run-type suffix when requested."""
    if not is_direct_filename(direct_filename): return None
    filename = direct_filename if run_type is None else f"{direct_filename}_{run_type}"
    return direct_run_file_path(run_dir, filename)

def simulation_run_has_output(sim_data: Any) -> bool:
    """Return whether a simulation run has actual simulation output."""
    if not isinstance(sim_data, dict):
        return False
    conversations = sim_data.get(SIM_KEYS.CONVERSATIONS)
    return isinstance(conversations, dict) and bool(conversations)

def read_simulation_run(
    simulation_run_dir: str | Path,
    direct_output_filename: DirectFilename,
    sim_criteria_fn: Callable[..., bool],
    *,
    run_type: str | None = None,
    verify_direct_file: bool = False,
    allow_missing: bool = False,
    logger = None,
) -> tuple[dict | None, str | None]:
    """Read existing simulation data through either direct filename access or run search."""
    def run_criteria_fn(content: Any) -> bool:
        info = content.get(SIM_KEYS.INFO) if isinstance(content, dict) else None
        stored_run_type = info.get(SIM_KEYS.RUN_TYPE) if isinstance(info, dict) else None
        if run_type is None:
            if stored_run_type == SIM_KEYS.RUN_TYPE_SIM_METADATA: return False
        elif stored_run_type != run_type:
            return False
        return sim_criteria_fn(content)
    output_run_path = direct_simulation_run_file_path(
        simulation_run_dir,
        direct_output_filename,
        run_type,
    )
    if output_run_path is not None:
        sim_data, sim_data_path = read_direct_run(
            output_run_path,
            run_criteria_fn,
            verify_file=verify_direct_file,
            allow_missing=allow_missing,
            logger=logger,
        )
    else:
        sim_data, sim_data_path = read_run(simulation_run_dir, run_criteria_fn, logger=logger)
    sim_data = normalize_json_data(sim_data)
    return sim_data, sim_data_path

async def write_simulation_run(
    sim_data: dict,
    sim_data_path: str | None,
    simulation_run_dir: str | Path,
    parser: ArgumentParser,
    args: Namespace,
    important_arg_keys: list[str],
    hidden_arg_keys: list[str],
    exposed_arg_keys: list[str],
    direct_output_filename: DirectFilename,
    sim_criteria_fn: Callable[..., bool],
    *,
    run_type: str,
    force_write: bool = False,
    logger = None,
    lock_session: ProcessSession | None = None,
) -> str:
    """Write simulation data through either direct filename access or encoded-run writing."""
    output_path_keys = {
        SIM_KEYS.RUN_TYPE_SIM: "sim_data_path",
        SIM_KEYS.RUN_TYPE_SIM_METADATA: "sim_metadata_data_path",
    }
    if run_type not in output_path_keys:
        raise ValueError("run_type must be 'sim' or 'sim_metadata'")
    output_path_key = output_path_keys[run_type]
    output_run_path = direct_simulation_run_file_path(
        simulation_run_dir,
        direct_output_filename,
        run_type,
    )
    if output_run_path is not None:
        return await write_direct_run_async(
            sim_data,
            output_run_path,
            sim_criteria_fn,
            verify_file=args.verify_direct_file,
            prev_path_str=sim_data_path,
            run_type=run_type,
            output_path_key=output_path_key,
            indent_amount=args.indent_amount,
            force_write=force_write,
            logger=logger,
            lock_session=lock_session,
        )
    return await write_run_async(
        sim_data,
        simulation_run_dir, # argument encoding scoped to this directory and not the wider directory
        prev_path_str=sim_data_path,
        parser=parser,
        args=args,
        encoded_arg_keys=important_arg_keys, # not necessary that read-time and write-time keys match
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        run_type=run_type,
        output_path_key=output_path_key,
        indent_amount=args.indent_amount,
        force_write=force_write,
        logger=logger,
        lock_session=lock_session,
    )

SimulationDocumentWriter = Callable[[dict, str | None], Awaitable[str]]

async def write_simulation_run_state(
    sim_run_state: SimulationRunState,
    sim_data_path: str | None,
    sim_metadata_data_path: str | None,
    *,
    write_sim_data: SimulationDocumentWriter,
    write_sim_metadata_data: SimulationDocumentWriter,
) -> tuple[str, str]:
    """Persist metadata before canonical data, then synchronize state paths."""
    # write the metadata
    sim_metadata_data_path = await write_sim_metadata_data(
        sim_run_state.build_sim_metadata_data(),
        sim_metadata_data_path,
    )
    sim_run_state.sim_metadata_info["sim_metadata_data_path"] = sim_metadata_data_path
    # write the data
    sim_data_path = await write_sim_data(
        sim_run_state.build_sim_data(),
        sim_data_path,
    )
    sim_run_state.sim_info["sim_data_path"] = sim_data_path
    sim_run_state.sim_metadata_info["sim_data_path"] = sim_data_path
    return sim_data_path, sim_metadata_data_path


"""Simulating the conversation"""

async def _simulation_handler(
    args: Namespace,
    arg_groups: tuple[list[str],...],
    parser: ArgumentParser,
    api_keys: dict[str, str | dict[str, str]],
    logins: dict[str, dict[str, str]],
    *,
    lock_session: ProcessSession,
    run_id: int | None = None,
):
    """Handles the arguments passed into the conversation simulation experiment."""
    # handle the disable arguments
    display_progress: bool = args.display_progress
    display_dry_run_report: bool = args.display_dry_run_report
    remove_functions_at_simulation: bool = args.remove_functions_at_simulation
    # start the logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_path = os.path.join(args.diagnostics_dir, args.logs_dir)
    logger, log_path = setup_logger(
        logs_path,
        prefix=f"simulation_{args.domain}",
        timestamp=timestamp,
        suffix=None if run_id is None else str(run_id)
    )
    logger_token = set_logger(logger)
    logger.info(get_title_str("Simulation started."))
    # handle the output file name
    important_arg_keys, hidden_arg_keys, exposed_arg_keys = arg_groups
    dry_run = args.dry_run
    important_args = {k: getattr(args, k) for k in important_arg_keys}
    has_multi_value_args = any(len(expand_multi_value_arg(value)) > 1 for value in important_args.values())
    sim_criteria_fn = partial(
        select_simdata_file,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        **important_args
    )
    simulation_run_dirs: list[Path] = []
    for user_model, assistant_model in product(
        expand_multi_value_arg(args.user_model),
        expand_multi_value_arg(args.assistant_model),
    ):
        simulation_run_dir = get_simulation_run_dir(
            args.data_dir,
            args.output_data_stage,
            user_model,
            assistant_model,
        )
        if simulation_run_dir not in simulation_run_dirs:
            simulation_run_dirs.append(simulation_run_dir)
    sim_matches: list[tuple[dict, str | None]] = []
    sim_data_path_missing: str | None = None
    sim_missing_error: FileNotFoundError | None = None
    for simulation_run_dir in simulation_run_dirs:
        try:
            sim_data, sim_data_path = read_simulation_run(
                simulation_run_dir,
                args.direct_output_filename,
                sim_criteria_fn,
                run_type=SIM_KEYS.RUN_TYPE_SIM,
                verify_direct_file=args.verify_direct_file,
                allow_missing=args.new_run,
                logger=logger,
            )
        except FileNotFoundError as e:
            sim_missing_error = e
            continue
        if sim_data is not None:
            sim_matches.append((sim_data, sim_data_path))
        elif sim_data_path is not None and sim_data_path_missing is None:
            sim_data_path_missing = sim_data_path
    if len(sim_matches) > 1:
        paths = "\n".join(path for _, path in sim_matches if path is not None)
        raise FileSearchError(f"more than one matches found with the paths below\n{paths}")
    if not sim_matches and sim_data_path_missing is None and sim_missing_error is not None:
        raise sim_missing_error
    sim_data, sim_data_path = sim_matches[0] if sim_matches else (None, sim_data_path_missing)
    # resolve multi-value arguments before deriving run paths or metadata criteria
    if has_multi_value_args:
        stored_args = sim_data.get(SIM_KEYS.ARGS, {}) if sim_data else None
        resolve_multi_value_args(
            args,
            important_arg_keys,
            stored_args if isinstance(stored_args, dict) else None,
            getattr(args, "multi_value_strategy", "first"),
        )
    important_args = {k: getattr(args, k) for k in important_arg_keys}
    sim_criteria_fn = partial(
        select_simdata_file,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        **important_args
    )
    simulation_run_dir = get_simulation_run_dir(
        args.data_dir,
        args.output_data_stage,
        args.user_model,
        args.assistant_model,
    )
    args_dict = copy.deepcopy(vars(args))
    for key in hidden_arg_keys: args_dict.pop(key)
    logger.info(f"These are the resolved arguments:\n{get_dict_str(args_dict)}")
    if args.new_run or not sim_data: sim_data = {}
    # load simulation metadata after arguments are settled
    sim_metadata_criteria_fn = partial(
        select_simdata_file,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
        **important_args,
    )
    sim_metadata_data, sim_metadata_data_path = read_simulation_run(
        simulation_run_dir,
        args.direct_output_filename,
        sim_metadata_criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
        verify_direct_file=args.verify_direct_file,
        allow_missing=True,
        logger=logger,
    )
    if args.new_run or not sim_metadata_data: sim_metadata_data = {}
    # load the tasks
    generation_run_dir = get_generation_run_dir(
        args.data_dir,
        args.input_data_stage,
        args.num_tasks_in_single_sequence,
        args.num_sequences,
    )
    target_kwargs = {
        "domain": args.domain,
        "num_tasks_in_single_sequence": args.num_tasks_in_single_sequence,
        "num_sequences": args.num_sequences
    }
    gen_criteria_fn = partial(select_gendata_file, run_type=SIM_KEYS.RUN_TYPE_TASKS, **target_kwargs)
    gen_data, gen_data_path = read_generation_run(
        generation_run_dir,
        target_kwargs,
        args.direct_input_filename,
        gen_criteria_fn,
        verify_direct_file=args.verify_direct_file,
        logger=logger,
    )
    if not gen_data:
        if dry_run:
            report = build_simulation_progress_report(
                important_args,
                gen_data_path,
                sim_data_path,
                None,
                "Cannot inspect simulation progress because generation tasks are missing."
            )
            log_progress_report(report, logger)
            if display_dry_run_report: print_progress_report(report)
            logger.info(get_title_str("Simulation dry run ended."))
            reset_logger(logger_token)
            close_logger_handlers(logger)
            return report
        raise FileSearchError(f"no task file found with these specifications\n{get_dict_str(target_kwargs)}")
    if gen_data_path is None:
        raise FileSearchError("generation task data path is missing despite a successful generation-data lookup")
    tasks = gen_data[SIM_KEYS.TASKS]
    # build the run state
    sim_run_state = SimulationRunState.from_documents(
        sim_data,
        sim_metadata_data,
        tasks=tasks
    )
    # package the arguments
    agt_args = {
        "user_model": args.user_model,
        "asst_model": args.assistant_model,
    }
    env_args = {
        "domain": args.domain,
        "env_mode": args.env_mode,
    }
    exp_args = {
        "max_turns_per_goal": args.max_num_turns_per_goal,
        "max_actions_per_goal": args.max_num_actions_per_goal,
        "max_retries": args.max_num_retries,
        "max_turns_per_conversation": args.max_num_turns_per_conversation,
        "conversation_mode": args.conversation_mode,
        "user_behavior": args.user_behavior,
    }
    ppt_args = {
        "user_prompting_mode": args.user_prompting_mode,
        "constraint_descr_format": args.constraint_descr_format,
        "shuffle_func": args.shuffle_func,
        "tool_call_mode": args.tool_call_mode,
        "tool_list": args.tool_list,
        "remove_functions_at_simulation": remove_functions_at_simulation
    }
    # check for completion
    task_ids = sorted(list(tasks.keys()))
    progress_plan = build_simulation_progress_plan(
        sim_run_state,
        tasks,
        task_ids,
        args.num_interactions_per_task,
        env_args,
        exp_args,
        ppt_args,
        validate_interactions=not args.new_run,
        logger=logger
    )
    if dry_run or not progress_plan.has_pending_work:
        report = build_simulation_progress_report(
            important_args,
            gen_data_path,
            sim_data_path,
            progress_plan,
        )
        if dry_run:
            log_progress_report(report, logger)
            if display_dry_run_report: print_progress_report(report)
            logger.info(get_title_str("Simulation dry run ended."))
        else:
            logger.info(get_title_str("All task sequences already simulated, no changes needed."))
            logger.info(get_title_str("Simulation ended."))
        reset_logger(logger_token)
        close_logger_handlers(logger)
        return report
    # store crucial information in the experiments file
    sim_run_state.args = copy.deepcopy(args_dict)
    start_time = time.time()
    sim_run_state.sim_info = {
        "log_path": log_path,
        "gen_data_path": gen_data_path,
        "sim_data_path": sim_data_path,
        "start_time": start_time
    }
    sim_run_state.sim_metadata_info = {
        "sim_data_path": sim_data_path,
        "sim_metadata_data_path": sim_metadata_data_path
    }
    # replace the invalidated (changed) tasks
    for task_id in progress_plan.invalidated_task_ids:
        sim_run_state.replace_task(task_id, tasks[task_id])
    # prepare the write commands
    write_sim_data = partial(
        write_simulation_run,
        simulation_run_dir=simulation_run_dir,
        parser=parser,
        args=args,
        important_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        direct_output_filename=args.direct_output_filename,
        sim_criteria_fn=sim_criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM,
        force_write=args.new_run,
        logger=logger,
        lock_session=lock_session,
    )
    write_sim_metadata_data = partial(
        write_simulation_run,
        simulation_run_dir=simulation_run_dir,
        parser=parser,
        args=args,
        important_arg_keys=important_arg_keys,
        hidden_arg_keys=hidden_arg_keys,
        exposed_arg_keys=exposed_arg_keys,
        direct_output_filename=args.direct_output_filename,
        sim_criteria_fn=sim_metadata_criteria_fn,
        run_type=SIM_KEYS.RUN_TYPE_SIM_METADATA,
        force_write=args.new_run,
        logger=logger,
        lock_session=lock_session,
    )
    # run the simulation experiment for each task
    local_handlers: list[Any] = []
    all_usage: list[LLMUsage] = []
    pbar = tqdm(progress_plan.task_ids, disable=not display_progress) # won't display progress if the bar progresses too fast
    sim_run_state_changed = False
    asst_agent = Agent()
    user_agent = Agent()
    try:
        # initialize the assistant agent
        if args.assistant_model == "human":
            # Create a special human assistant agent that gets input from the console
            asst_agent = Agent(
                name="assistant (human)",
                client=None,
                agent_model_name=args.assistant_model,
                instructions="Human assistant providing input via console",
                functions=[],               # Will be updated for each task
            )
        elif args.assistant_model:
            openai_handler = OpenAIHandler(
                model_name=args.assistant_model,
                serving_mode=args.assistant_serving_mode,
                allow_serving_fallback=args.assistant_serving_fallback,
                num_gpus=args.num_gpus,
                gpu_memory_utilization=args.gpu_memory_utilization,
                tool_calling=True,
                keys=api_keys,
                logins=logins,
                api_model_info=(
                    {"deployment_id": args.assistant_deployment_id}
                    if args.assistant_deployment_id is not None
                    else None
                )
            )
            local_handlers.append(openai_handler)
            register_handler(openai_handler)
            asst_agent = Agent(
                name="assistant",           # Will be updated for each task
                client=openai_handler,
                agent_model_name=args.assistant_model,
                temperature=args.assistant_temperature,
                top_p=args.assistant_top_p,
                max_tokens=args.assistant_max_tokens,
                tool_call_mode=args.tool_call_mode,
                instructions="",            # Will be updated for each task
                functions=[]                # Will be updated for each task
            )
        else: raise InvalidOption(f"invalid option chosen for assistant_model {args.assistant_model}")
        # initialize the user agent
        if args.user_model == "human":
            # Create a special human user agent that gets input from the console
            user_agent = Agent(
                name="user (human)",
                client=None,
                agent_model_name=args.user_model,
                instructions="Human user providing input via console",
                default_response="",  # No default response for human input
                response_repeat=False
            )
        elif args.user_model:
            # Initialize the user agent based on the user model
            user_handler = OpenAIHandler(
                model_name=args.user_model,
                serving_mode=args.user_serving_mode,
                allow_serving_fallback=args.user_serving_fallback,
                num_gpus=args.num_gpus,
                gpu_memory_utilization=args.gpu_memory_utilization,
                tool_calling=True,
                keys=api_keys,
                logins=logins,
                api_model_info=(
                    {"deployment_id": args.user_deployment_id}
                    if args.user_deployment_id is not None
                    else None
                )
            )
            local_handlers.append(user_handler)
            register_handler(user_handler)
            user_agent = Agent(
                name="user",
                client=user_handler,
                agent_model_name=args.user_model,
                temperature=args.user_temperature,
                top_p=args.user_top_p,
                max_tokens=args.user_max_tokens,
                tool_call_mode=args.tool_call_mode,
                instructions="",        # Will be updated for each task
                response_repeat=False,  # do not repeat the user message
                default_response="I am a stubborn user. I will not stop until you fulfill my request! I really need to get this done. Please help me."
            )
        else:
            raise InvalidOption(f"invalid option chosen for user_model {args.user_model}")
            # If no user model is provided, use a dummy user agent which only respond with the default response
            user_agent = Agent(
                name="user",
                client=None,
                model_name=args.user_model,
                default_response="",    # Will be updated for each task
                response_repeat=True    # repeat the user message
            )
        # loop through each task sequence
        for task_id in pbar:
            # retrieve the task information
            task_seq = tasks[task_id]
            # loop through each simulation of the same task
            for j in list(progress_plan.get_interaction_indices(task_id)):
                pending_reason = progress_plan.get_interaction_reason(task_id, j)
                if pending_reason is not None:
                    logger.info(get_title_str(f"Task sequence {task_id} simulation {j} pending: {pending_reason}"))
                logger.info(get_title_str(f"Starting the task sequence {task_id} simulation {j}"))
                provider_cache_key = get_generation_provider_cache_key(gen_data_path, task_id)
                set_agent_provider_cache_key(user_agent, provider_cache_key)
                set_agent_provider_cache_key(asst_agent, provider_cache_key)
                # run the simulation
                try:
                    (
                        interaction_history,
                        final_database,
                        run_usage,
                        interaction_state,
                    ) = await simulate_interaction(
                        args.domain,
                        task_seq,
                        user_agent,
                        asst_agent,
                        agt_args,
                        env_args,
                        exp_args,
                        ppt_args,
                        pbar=pbar,
                        display_conversation=args.display_conversation
                    )
                except Exception as e:
                    tqdm.write(f"{type(e).__name__}: {e!r}")
                    logger.error(traceback.format_exc())
                    task_record = sim_run_state.conversations.get(task_id)
                    interaction_record = (
                        task_record.interactions.get(j)
                        if task_record is not None
                        else None
                    )
                    if interaction_record is None or interaction_record.interaction is None:
                        break
                    continue
                all_usage.extend(run_usage)
                logger.info(get_title_str(f"Ending the task sequence {task_id} simulation {j}"))
                # building the saved information
                sim_run_state.record_interaction(
                    task_id,
                    j,
                    task=task_seq,
                    interaction_history=interaction_history,
                    final_database=final_database,
                    interaction_state=interaction_state
                )
                sim_run_state_changed = True
                # write to save the intermediate result
                sim_data_path, sim_metadata_data_path = await write_simulation_run_state(
                    sim_run_state,
                    sim_data_path,
                    sim_metadata_data_path,
                    write_sim_data=write_sim_data,
                    write_sim_metadata_data=write_sim_metadata_data,
                )
                progress_plan.complete_pending_interaction(task_id, j)
    except (KeyboardInterrupt, asyncio.CancelledError):
        cleanup_handlers(
            local_handlers,
            abort_providers=True,
            reason="simulation_handler cancelled",
        )
        raise
    except Exception:
        # Do not abort global Gemini here.
        # Let other concurrent simulation jobs keep running.
        raise
    finally:
        clear_agent_client_caches(user_agent)
        clear_agent_client_caches(asst_agent)
        pbar.close()
        cleanup_handlers(
            local_handlers,
            abort_providers=False,
            reason="simulation_handler normal cleanup",
        )
    # post-loop early exit: attempted work, but nothing new was saved
    if not sim_run_state_changed and not all_usage:
        logger.info(get_title_str("No simulation changes were made, skipping cost and final write."))
        logger.info(get_title_str("Simulation ended."))
        report = build_simulation_progress_report(
            important_args,
            gen_data_path,
            sim_data_path,
            progress_plan,
        )
        reset_logger(logger_token)
        close_logger_handlers(logger)
        return report
    # calculate and record the cost
    cost_dir = os.path.join(args.diagnostics_dir, args.cost_dir)
    all_usage_cost = calc_and_record_usage_cost(all_usage, cost_dir, args.cost_file)
    # closing the simulation
    sim_run_state.sim_info["end_time"] = time.time()
    sim_run_state.sim_info["duration"] = (
        sim_run_state.sim_info["end_time"] - sim_run_state.sim_info["start_time"]
    )
    total_cost = all_usage_cost["Total Cost (USD)"]
    sim_run_state.sim_info["cost"] = total_cost
    sim_data_path, sim_metadata_data_path = await write_simulation_run_state(
        sim_run_state,
        sim_data_path,
        sim_metadata_data_path,
        write_sim_data=write_sim_data,
        write_sim_metadata_data=write_sim_metadata_data,
    )
    report = build_simulation_progress_report(
        important_args,
        gen_data_path,
        sim_data_path,
        progress_plan,
    )
    logger.info(get_title_str("Simulation ended."))
    # display the cost
    if all_usage_cost and display_progress:
        all_usage_str = get_all_usage_str(all_usage_cost)
        logger.info(all_usage_str)
        tqdm.write(all_usage_str)
    # calculate and record the historical costs (Total Cost (USD)) of simulations
    def record_simulation_costs(data: dict | None, attributes: str, total_cost: float):
        if data is None: data = {}
        if attributes not in data: data[attributes] = []
        data[attributes].append(total_cost)
        return data
    if total_cost > 0:
        attributes_tuple = tuple(item for key in SIM_COST_KEYS for item in (key, getattr(args, key)))
        read_operation_write_data_file(
            partial(record_simulation_costs, attributes=str(attributes_tuple), total_cost=total_cost),
            cost_dir,
            f"{args.sim_cost_records}.json"
        )
    # reset and close the loggers
    reset_logger(logger_token) # reset the logger created for this run
    close_logger_handlers(logger)
    return report

async def simulation_handler(
    args: Namespace,
    arg_groups: tuple[list[str],...],
    parser: ArgumentParser,
    api_keys: dict[str, str | dict[str, str]],
    logins: dict[str, dict[str, str]],
    *,
    lock_session: ProcessSession | None = None,
    project_root: str | Path | None = None,
    run_id: int | None = None,
):
    """Run one simulation with an explicit or handler-owned lock session."""
    handler_args = args, arg_groups, parser, api_keys, logins
    if lock_session is not None:
        return await _simulation_handler(
            *handler_args,
            lock_session=lock_session,
            run_id=run_id,
        )
    with own_lock_invocation(
        "simulation",
        role="simulation-handler",
        project_root=project_root,
    ) as owner:
        return await _simulation_handler(
            *handler_args,
            lock_session=owner.session,
            run_id=run_id,
        )
