"""
This file is for manual operations, manually editting data or manually performing some action.
"""

from argparse import Namespace

from env.misc_helpers.cost_reporting import calc_and_record_usage_cost
from llm.helpers.util import CompletionUsage

from env.gen_helpers.generation_run_index import GENERATION_RUN_INDEX_FILENAME
from env.misc_helpers.cost_reporting import get_all_usage_str
from env.oper_helpers import (
    backfill_generation_run_index,
    display_conversation,
    display_sim_cost_estimates,
    display_data_args,
    edit_data_args,
    migrate_generated_action_dependencies,
    preview_generation_run_index_backfill,
    preview_sequence_filter,
    rename_run_files_by_arg_encoding,
    run_conversation_visualizer,
    run_interactive_log_visualizer,
    test_action_selection_distribution,
    visualize_dependency_permutation_results,
    visualize_dependency_progression_tree,
)
from env.oper_helpers.display_paper_info import display_paper_info_from_args
from env.oper_helpers.pipe_operations import (
    apply_sim_filter_operation,
    pipeline_refresh_sim_tasks_from_generation,
)
from env.oper_helpers.sim_operations import refresh_sim_tasks_from_generation


"""list of all manual operation options"""


def operation_handler(args: Namespace, api_keys: dict[str, str | dict[str, str]]):
    del api_keys
    all_run_usage: list[tuple[str, dict | CompletionUsage] | dict | CompletionUsage] = []
    match args.operation:
        
        # general operations
        case "display_data_args":
            display_data_args(
                args.data_dir,
                args.data_subdir,
                args.indent_amount,
                args.arg_key,
                args.arg_value,
                args.arg_key_value_pairs,
            )
        case "edit_data_args":
            edit_data_args(
                args.data_dir,
                args.data_subdir,
                args.indent_amount,
                args.arg_key,
                args.arg_value,
                args.arg_key_value_pairs,
                args.arg_new_key,
                args.arg_new_value,
                args.arg_new_key_value_pairs,
                args.use_custom_update_args,
                args_stage=args.args_stage,
                args_str=args.args_str,
            )
        case "rename_run_files_by_arg_encoding":
            rename_run_files_by_arg_encoding(
                args.data_dir,
                args.data_subdir,
                args.args_stage,
                args.args_str,
                args.indent_amount,
                args.dry_run,
            )

        # generation operations
        case "migrate_generated_action_dependencies":
            migrate_generated_action_dependencies(
                args.data_dir,
                args.indent_amount,
                apply=args.apply_migration,
                backup_dir=args.migration_backup_dir,
            )
        case "backfill_generation_run_index":
            if not args.generation_output_dir:
                raise ValueError(
                    "--generation_output_dir is required for "
                    "backfill_generation_run_index"
                )
            if args.apply_backfill:
                published_path = backfill_generation_run_index(
                    args.generation_output_dir
                )
                print(f"mode=apply published_index_path={published_path}")
            else:
                preview = preview_generation_run_index_backfill(
                    args.generation_output_dir
                )
                print(f"mode=preview output_dir={preview.output_dir}")
                print(f"validated_pair_count={preview.pair_count}")
                print(
                    "intended_index_path="
                    f"{preview.output_dir / GENERATION_RUN_INDEX_FILENAME}"
                )
        case "preview_sequence_filter":
            preview_sequence_filter(args)
        case "test_action_selection_distribution":
            test_action_selection_distribution(args)
        case "run_interactive_log_visualizer":
            run_interactive_log_visualizer(args)
        case "visualize_dependency_progression_tree":
            visualize_dependency_progression_tree(args)
        case "visualize_dependency_permutation_results":
            visualize_dependency_permutation_results(args)

        # simulation operations
        case "display_conversation":
            apply_sim_filter_operation(args, display_conversation)
        case "display_sim_cost_estimates":
            display_sim_cost_estimates(
                args.diagnostics_dir,
                args.cost_dir,
                args.sim_cost_records
            )
        case "refresh_sim_tasks_from_generation":
            apply_sim_filter_operation(
                args,
                refresh_sim_tasks_from_generation,
                args.data_dir,
                args.input_data_stage,
                args.direct_input_filename,
                args.verify_direct_file,
                args.dry_run,
            )

        # evaluation operations
        case "display_conversation_visualizer":
            run_conversation_visualizer(
                args.data_dir,
                args.output_data_stage,
                args.domain,
                args.num_tasks_in_single_sequence,
                args.num_sequences,
                args.user_model,
                args.assistant_model,
                args.env_mode,
                args.conversation_mode,
                args.user_behavior,
                args.user_prompting_mode,
                args.constraint_descr_format,
                args.shuffle_func,
                args.tool_call_mode,
                args.tool_list,
                args.remove_functions_at_simulation,
            )
        
        # pipeline operations
        case "pipeline_refresh_sim_tasks_from_generation":
            pipeline_refresh_sim_tasks_from_generation(
                args.experiment,
                data_dir=args.data_dir,
                data_subdir=args.data_subdir,
                input_data_stage=args.input_data_stage,
                indent_amount=args.indent_amount,
                dry_run=args.dry_run,
                run_indicies=args.run_indicies,
                max_concurrent=args.max_concurrent,
                ignore_concurrent_limits=args.ignore_concurrent_limits,
                direct_file_access=args.direct_file_access,
                display_progress=args.display_progress,
            )
        
        # paper operations        
        case "display_paper_info":
            display_paper_info_from_args(args)

        # miscellaneous cases
        case "":
            pass
        case _:
            raise RuntimeError(f"no valid options were chosen for {args.operation=}")

    if all_run_usage:
        all_usage_cost = calc_and_record_usage_cost(
            all_run_usage,
            args.metadata_dir,
            args.cost_file,
            args.llm_model,
        )
        all_usage_str = get_all_usage_str(all_usage_cost)
        print(all_usage_str)
