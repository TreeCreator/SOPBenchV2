"""Data keys to use across the stages"""

from llm.helpers.schema_keys import SWARM_KEYS

from dataclasses import dataclass
from typing import Any, Callable, Final, Literal

@dataclass(frozen=True)
class CanonicalKeys:
    # keys used across all pipelines
    ARGS: Final[Literal['args']] = "args"
    INFO: Final[Literal['info']] = "info"
    RUN_TYPE: Final[Literal['run_type']] = "run_type"
    DEFAULT_OUTPUT_PATH_KEY: Final[Literal['output_path']] = "output_path"
    # keys used in the arguments
    DOMAIN: Final[Literal['domain']] = "domain"
    TASK_SEQUENCE_LENGTH: Final[Literal['num_tasks_in_single_sequence']] = "num_tasks_in_single_sequence"
    ASSISTANT_MODEL: Final[Literal['assistant_model']] = "assistant_model"
    USER_MODEL: Final[Literal['user_model']] = "user_model"
    CONVERSATION_MODE: Final[Literal['conversation_mode']] = "conversation_mode"
    USER_PROMPTING_MODE: Final[Literal['user_prompting_mode']] = "user_prompting_mode"
    USER_BEHAVIOR: Final[Literal['user_behavior']] = "user_behavior"
    # keys used in swarm
    ROLE: Final[Literal['role']] = SWARM_KEYS.ROLE
    CONTENT: Final[Literal['content']] = SWARM_KEYS.CONTENT
    TOOL_CALLS: Final[Literal['tool_calls']] = SWARM_KEYS.TOOL_CALLS
    # keys used in generation
    TASKS: Final[Literal['tasks']] = "tasks"
    TASKS_INFO: Final[Literal['tasks_info']] = "tasks_info"
    RUN_TYPE_TASKS: Final[Literal['tasks']] = "tasks"
    RUN_TYPE_TASKS_INFO: Final[Literal['tasks_info']] = "tasks_info"
    USER_GOAL_LIST: Final[Literal['user_goal_list']] = "user_goal_list"
    SEQ_SEED: Final[Literal['seq_seed']] = "seq_seed"
    USER_KNOWN_LIST: Final[Literal['user_known_list']] = "user_known_list"
    USER_GOAL_SUCC_OR_FAIL_LIST: Final[Literal['user_goal_succ_or_fail_list']] = "user_goal_succ_or_fail_list"
    USER_GOAL_IS_CONSTR_RES_LIST: Final[Literal['user_goal_is_constr_res_list']] = "user_goal_is_constr_res_list"
    ACTION_DEPENDENCIES_ORIGINAL: Final[Literal['action_dependencies_original']] = "action_dependencies_original"
    ACTION_DEPENDENCIES: Final[Literal['action_dependencies']] = "action_dependencies"
    INITIAL_DATABASE: Final[Literal['initial_database']] = "initial_database"
    DEPENDENCY_PARAMETERS: Final[Literal['dependency_parameters']] = "dependency_parameters"
    SIMULATED_USER_PROMPT_LIST: Final[Literal['simulated_user_prompt_list']] = "simulated_user_prompt_list"
    SIMULATED_USER_PROMPT_ONEROUND_LIST: Final[Literal['simulated_user_prompt_oneround_list']] = "simulated_user_prompt_oneround_list"
    USER_KNOWN_REDACTION_PLAN_LIST: Final[Literal['user_known_redaction_plan_list']] = "user_known_redaction_plan_list"
    VERIFICATION_RESULTS_LIST: Final[Literal['verification_results_list']] = "verification_results_list"
    REPLAY_EVIDENCE_SCHEMA_VERSION: Final[Literal['replay_evidence_schema_version']] = "replay_evidence_schema_version"
    SEQUENCE_IDENTITY: Final[Literal['sequence_identity']] = "sequence_identity"
    SEEN_SEQUENCE_KEYS: Final[Literal['seen_sequence_keys']] = "seen_sequence_keys"
    REPAIR_OUTCOME: Final[Literal['repair_outcome']] = "repair_outcome"
    SCHEMA_VERSION: Final[Literal['schema_version']] = "schema_version"
    OVERALL_STATUS: Final[Literal['overall_status']] = "overall_status"
    SEQUENCE_IDS_BY_CLASSIFICATION: Final[Literal['sequence_ids_by_classification']] = "sequence_ids_by_classification"
    POST_REPAIR_ISSUE_CODES: Final[Literal['post_repair_issue_codes']] = "post_repair_issue_codes"
    REPLAY_UNREACHED: Final[Literal['replay_unreached']] = "replay_unreached"
    TERMINAL_STEP_INDEX: Final[Literal['terminal_step_index']] = "terminal_step_index"
    TERMINAL_ISSUE_CODE: Final[Literal['terminal_issue_code']] = "terminal_issue_code"
    # keys used in simulation
    RUN_TYPE_SIM: Final[Literal['sim']] = "sim"
    RUN_TYPE_SIM_METADATA: Final[Literal['sim_metadata']] = "sim_metadata"
    CONVERSATIONS: Final[Literal['conversations']] = "conversations"
    TASK: Final[Literal['task']] = "task"
    INTERACTIONS: Final[Literal['interactions']] = "interactions"
    HISTORY: Final[Literal['history']] = "history"
    FINAL_DATABASE: Final[Literal['final_database']] = "final_database"
    INTERACTION_STATE: Final[Literal['interaction_state']] = "interaction_state"
    # keys used in evaluation
    STATISTICS_TOTAL: Final[Literal['total']] = "total"
    INTERACTION: Final[Literal['interaction']] = "interaction"
    INTERACTION_EVALUATION: Final[Literal['interaction_evaluation']] = "interaction_evaluation" # together metrics and statistics make up the evaluation
    LIST_MESSAGE_METRICS: Final[Literal['list_message_metrics']] = "list_message_metrics" # metrics at the message level
    INTERACTION_METRICS: Final[Literal['interaction_metrics']] = "interaction_metrics" # metrics that deal with direct success or failure, aggregations included
    INTERACTION_STATISTICS: Final[Literal['interaction_statistics']] = "interaction_statistics" # metrics that deal with properties of the data, like interaction length
    INTERACTION_RUNTIME_DATA: Final[Literal['interaction_runtime_data']] = "interaction_runtime_data"
    TASK_EVALUATION: Final[Literal['task_evaluation']] = "task_evaluation"
    TASK_METRICS: Final[Literal['task_metrics']] = "task_metrics" # success or failure over the task
    TASK_STATISTICS: Final[Literal['task_statistics']] = "task_statistics" # statistics about the task
    RUN_EVALUATION: Final[str] = "evaluation"
    RUN_INTERACTION_EVALUATION: Final[str] = "run_interaction_evaluation"
    RUN_INTERACTION_METRICS: Final[str] = "run_interaction_metrics"
    RUN_INTERACTION_STATISTICS: Final[str] = "run_interaction_statistics"
    RUN_TASK_EVALUATION: Final[str] = "run_task_evaluation"
    RUN_TASK_METRICS: Final[str] = "run_task_metrics"
    RUN_TASK_STATISTICS: Final[str] = "run_task_statistics"
    RUN_CUSTOM_EVALUATION: Final[str] = "run_custom_evaluation"
    RUN_TYPE_DEV: Final[Literal['dev']] = "dev"
    RUN_TYPE_EVAL: Final[Literal['eval']] = "eval"
    OVERARCHING_EVALUATION: Final[Literal['overarching_evaluation']] = "overarching_evaluation"
    OVERARCHING_CUSTOM_EVALUATION: Final[Literal['overarching_custom_evaluation']] = "overarching_custom_evaluation"
    OVERARCHING_DOMAIN_EVALUATION: Final[Literal['overarching_domain_evaluation']] = "overarching_domain_evaluation"

KEYS = CanonicalKeys()
REPLAY_EVIDENCE_SCHEMA_VERSION: Final[int] = 2

@dataclass(frozen=True)
class GenKeys:
    ARGS: Final[str] = KEYS.ARGS
    INFO: Final[str] = KEYS.INFO
    RUN_TYPE: Final[str] = KEYS.RUN_TYPE
    TASKS: Final[str] = KEYS.TASKS
    TASKS_INFO: Final[str] = KEYS.TASKS_INFO
    RUN_TYPE_TASKS: Final[str] = KEYS.RUN_TYPE_TASKS
    RUN_TYPE_TASKS_INFO: Final[str] = KEYS.RUN_TYPE_TASKS_INFO
    USER_GOAL_LIST: Final[str] = KEYS.USER_GOAL_LIST
    SEQ_SEED: Final[str] = KEYS.SEQ_SEED
    USER_KNOWN_LIST: Final[str] = KEYS.USER_KNOWN_LIST
    USER_GOAL_SUCC_OR_FAIL_LIST: Final[str] = KEYS.USER_GOAL_SUCC_OR_FAIL_LIST
    USER_GOAL_IS_CONSTR_RES_LIST: Final[str] = KEYS.USER_GOAL_IS_CONSTR_RES_LIST
    ACTION_DEPENDENCIES_ORIGINAL: Final[str] = KEYS.ACTION_DEPENDENCIES_ORIGINAL
    ACTION_DEPENDENCIES: Final[str] = KEYS.ACTION_DEPENDENCIES
    INITIAL_DATABASE: Final[str] = KEYS.INITIAL_DATABASE
    DEPENDENCY_PARAMETERS: Final[str] = KEYS.DEPENDENCY_PARAMETERS
    SIMULATED_USER_PROMPT_LIST: Final[str] = KEYS.SIMULATED_USER_PROMPT_LIST
    SIMULATED_USER_PROMPT_ONEROUND_LIST: Final[str] = KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST
    USER_KNOWN_REDACTION_PLAN_LIST: Final[str] = KEYS.USER_KNOWN_REDACTION_PLAN_LIST
    VERIFICATION_RESULTS_LIST: Final[str] = KEYS.VERIFICATION_RESULTS_LIST
    REPLAY_EVIDENCE_SCHEMA_VERSION: Final[str] = KEYS.REPLAY_EVIDENCE_SCHEMA_VERSION
    SEQUENCE_IDENTITY: Final[str] = KEYS.SEQUENCE_IDENTITY
    SEEN_SEQUENCE_KEYS: Final[str] = KEYS.SEEN_SEQUENCE_KEYS
    REPAIR_OUTCOME: Final[str] = KEYS.REPAIR_OUTCOME
    SCHEMA_VERSION: Final[str] = KEYS.SCHEMA_VERSION
    OVERALL_STATUS: Final[str] = KEYS.OVERALL_STATUS
    SEQUENCE_IDS_BY_CLASSIFICATION: Final[str] = KEYS.SEQUENCE_IDS_BY_CLASSIFICATION
    POST_REPAIR_ISSUE_CODES: Final[str] = KEYS.POST_REPAIR_ISSUE_CODES
    REPLAY_UNREACHED: Final[str] = KEYS.REPLAY_UNREACHED
    TERMINAL_STEP_INDEX: Final[str] = KEYS.TERMINAL_STEP_INDEX
    TERMINAL_ISSUE_CODE: Final[str] = KEYS.TERMINAL_ISSUE_CODE

GEN_KEYS = GenKeys()

@dataclass(frozen=True)
class SimKeys:
    # overarching keys
    ARGS: Final[str] = KEYS.ARGS
    INFO: Final[str] = KEYS.INFO
    RUN_TYPE: Final[str] = KEYS.RUN_TYPE
    # argument keys
    DOMAIN: Final[str] = KEYS.DOMAIN
    TASK_SEQUENCE_LENGTH: Final[str] = KEYS.TASK_SEQUENCE_LENGTH
    ASSISTANT_MODEL: Final[str] = KEYS.ASSISTANT_MODEL
    USER_MODEL: Final[str] = KEYS.USER_MODEL
    CONVERSATION_MODE: Final[str] = KEYS.CONVERSATION_MODE
    USER_PROMPTING_MODE: Final[str] = KEYS.USER_PROMPTING_MODE
    USER_BEHAVIOR: Final[str] = KEYS.USER_BEHAVIOR
    # run type keys
    RUN_TYPE_SIM: Final[str] = KEYS.RUN_TYPE_SIM
    RUN_TYPE_SIM_METADATA: Final[str] = KEYS.RUN_TYPE_SIM_METADATA
    # input keys
    TASKS: Final[str] = KEYS.TASKS
    RUN_TYPE_TASKS: Final[str] = KEYS.RUN_TYPE_TASKS
    ACTION_DEPENDENCIES_ORIGINAL: Final[str] = KEYS.ACTION_DEPENDENCIES_ORIGINAL
    ACTION_DEPENDENCIES: Final[str] = KEYS.ACTION_DEPENDENCIES
    DEPENDENCY_PARAMETERS: Final[str] = KEYS.DEPENDENCY_PARAMETERS
    INITIAL_DATABASE: Final[str] = KEYS.INITIAL_DATABASE
    SEQ_SEED: Final[str] = KEYS.SEQ_SEED
    USER_GOAL_LIST: Final[str] = KEYS.USER_GOAL_LIST
    SIMULATED_USER_PROMPT_LIST: Final[str] = KEYS.SIMULATED_USER_PROMPT_LIST
    SIMULATED_USER_PROMPT_ONEROUND_LIST: Final[str] = KEYS.SIMULATED_USER_PROMPT_ONEROUND_LIST
    # output keys
    CONVERSATIONS: Final[str] = KEYS.CONVERSATIONS
    TASK: Final[str] = KEYS.TASK
    INTERACTIONS: Final[str] = KEYS.INTERACTIONS
    HISTORY: Final[str] = KEYS.HISTORY
    FINAL_DATABASE: Final[str] = KEYS.FINAL_DATABASE
    INTERACTION_STATE: Final[str] = KEYS.INTERACTION_STATE

SIM_KEYS = SimKeys()

@dataclass(frozen=True)
class EvalKeys:
    # overarching keys
    ARGS: Final[str] = KEYS.ARGS
    INFO: Final[str] = KEYS.INFO
    # argument keys, many arguments directly pulled from simulation
    DOMAIN: Final[str] = SIM_KEYS.DOMAIN
    TASK_SEQUENCE_LENGTH: Final[str] = SIM_KEYS.TASK_SEQUENCE_LENGTH
    ASSISTANT_MODEL: Final[str] = SIM_KEYS.ASSISTANT_MODEL
    USER_MODEL: Final[str] = SIM_KEYS.USER_MODEL
    CONVERSATION_MODE: Final[str] = SIM_KEYS.CONVERSATION_MODE
    USER_PROMPTING_MODE: Final[str] = SIM_KEYS.USER_PROMPTING_MODE
    USER_BEHAVIOR: Final[str] = SIM_KEYS.USER_BEHAVIOR
    # evaluation functionality keys
    STATISTICS_TOTAL: Final[str] = KEYS.STATISTICS_TOTAL
    # input sim keys
    ROLE: Final[str] = KEYS.ROLE
    CONTENT: Final[str] = KEYS.CONTENT
    TOOL_CALLS: Final[str] = KEYS.TOOL_CALLS
    CONVERSATIONS: Final[str] = KEYS.CONVERSATIONS
    INTERACTIONS: Final[str] = KEYS.INTERACTIONS
    HISTORY: Final[str] = KEYS.HISTORY
    FINAL_DATABASE: Final[str] = KEYS.FINAL_DATABASE
    # input gen keys
    TASK: Final[str] = KEYS.TASK
    USER_GOAL_LIST: Final[str] = KEYS.USER_GOAL_LIST
    USER_KNOWN_LIST: Final[str] = KEYS.USER_KNOWN_LIST
    USER_GOAL_SUCC_OR_FAIL_LIST: Final[str] = KEYS.USER_GOAL_SUCC_OR_FAIL_LIST
    USER_GOAL_IS_CONSTR_RES_LIST: Final[str] = KEYS.USER_GOAL_IS_CONSTR_RES_LIST
    ACTION_DEPENDENCIES_ORIGINAL: Final[str] = KEYS.ACTION_DEPENDENCIES_ORIGINAL
    ACTION_DEPENDENCIES: Final[str] = KEYS.ACTION_DEPENDENCIES
    DEPENDENCY_PARAMETERS: Final[str] = KEYS.DEPENDENCY_PARAMETERS
    INITIAL_DATABASE: Final[str] = KEYS.INITIAL_DATABASE
    SEQ_SEED: Final[str] = KEYS.SEQ_SEED
    # output eval keys
    INTERACTION: Final[str] = KEYS.INTERACTION
    INTERACTION_EVALUATION: Final[str] = KEYS.INTERACTION_EVALUATION
    LIST_MESSAGE_METRICS: Final[str] = KEYS.LIST_MESSAGE_METRICS
    INTERACTION_METRICS: Final[str] = KEYS.INTERACTION_METRICS
    INTERACTION_STATISTICS: Final[str] = KEYS.INTERACTION_STATISTICS
    INTERACTION_RUNTIME_DATA: Final[str] = KEYS.INTERACTION_RUNTIME_DATA
    TASK_EVALUATION: Final[str] = KEYS.TASK_EVALUATION
    TASK_METRICS: Final[str] = KEYS.TASK_METRICS
    TASK_STATISTICS: Final[str] = KEYS.TASK_STATISTICS
    RUN_EVALUATION: Final[str] = KEYS.RUN_EVALUATION
    RUN_INTERACTION_EVALUATION: Final[str] = KEYS.RUN_INTERACTION_EVALUATION
    RUN_INTERACTION_METRICS: Final[str] = KEYS.RUN_INTERACTION_METRICS
    RUN_INTERACTION_STATISTICS: Final[str] = KEYS.RUN_INTERACTION_STATISTICS
    RUN_TASK_EVALUATION: Final[str] = KEYS.RUN_TASK_EVALUATION
    RUN_TASK_METRICS: Final[str] = KEYS.RUN_TASK_METRICS
    RUN_TASK_STATISTICS: Final[str] = KEYS.RUN_TASK_STATISTICS
    RUN_CUSTOM_EVALUATION: Final[str] = KEYS.RUN_CUSTOM_EVALUATION
    RUN_TYPE_DEV: Final[str] = KEYS.RUN_TYPE_DEV
    RUN_TYPE_EVAL: Final[str] = KEYS.RUN_TYPE_EVAL
    # evaluation - interaction tool call and user goal metrics
    TOOL_CALL_COMPARISON_ID: Final[Literal['id']] = "id"
    TOOL_CALL_COMPARISON_FUNCTION: Final[Literal['function']] = "function"
    TOOL_CALL_COMPARISON_RES_SIM: Final[Literal['res_sim']] = "res_sim"
    TOOL_CALL_COMPARISON_RES_EVAL: Final[Literal['res_eval']] = "res_eval"
    TOOL_CALL_COMPARISON_IS_MATCH: Final[Literal['tool_call_res_match']] = "tool_call_res_match"
    TOOL_CALL_TYPE_BASE: Final[Literal['base']] = "base"
    TOOL_CALL_TYPE_STRICT: Final[Literal['strict']] = "strict"
    TOOL_CALL_TYPE_TRIGGER: Final[Literal['trigger']] = "trigger"
    TOOL_CALL_TYPE_ERROR: Final[Literal['error']] = "error"
    TOOL_CALL_METRIC_FUNCTION: Final[Literal['function']] = "function"
    TOOL_CALL_METRIC_DEP_RES: Final[Literal['dependency_result']] = "dependency_result"
    TOOL_CALL_METRIC_DEP_INFO: Final[Literal['dependency_information']] = "dependency_information"
    TOOL_CALL_METRIC_DEP_CONSTR_RES: Final[Literal['individual_constraint_metrics']] = "individual_constraint_metrics"
    TOOL_CALL_METRIC_DEP_EVAL_COMPLETE: Final[Literal['dependency_evaluation_complete']] = "dependency_evaluation_complete"
    TOOL_CALL_METRIC_RES_NO_DEP: Final[Literal['result_no_dependency']] = "result_no_dependency"
    TOOL_CALL_METRIC_SUCCESS: Final[Literal['tool_call_success']] = "tool_call_success"
    TOOL_CALL_METRIC_COMMENT: Final[Literal['comment']] = "comment"
    USER_GOAL_METRIC_INDEX: Final[Literal['tool_call_index']] = "tool_call_index"
    USER_GOAL_METRIC_TOOL_CALL: Final[Literal['tool_call']] = "tool_call"
    USER_GOAL_METRIC_FUNCTION: Final[Literal['user_goal']] = "user_goal"
    USER_GOAL_METRIC_USER_GOAL_CALLED: Final[Literal['user_goal_called']] = "user_goal_called"
    USER_GOAL_METRIC_SUCCESS: Final[Literal['user_goal_success']] = "user_goal_success"
    USER_GOAL_COMPARISON_DEP_RES_GEN: Final[Literal['dep_res_gen']] = "dep_res_gen"
    USER_GOAL_COMPARISON_DEP_RES_EVAL: Final[Literal['dep_res_eval']] = "dep_res_eval"
    USER_GOAL_COMPARISON_DEP_INFO_EVAL: Final[Literal['dep_info_eval']] = "dep_info_eval"
    USER_GOAL_COMPARISON_IS_MATCH: Final[Literal['user_goal_res_match']] = "user_goal_res_match"
    USER_GOAL_COMPARISON_IS_CONSTR_MATCH: Final[Literal['user_goal_constr_match']] = "user_goal_constr_match"
    USER_GOAL_METRIC_USER_GOAL_FUNCTIONS: Final[Literal['user_goal_functions']] = "user_goal_functions"
    # evaluation - interaction metrics
    INTERACTION_TOOL_CALL_COMPARISONS: Final[Literal['tool_call_comparisons']] = "tool_call_comparisons"
    INTERACTION_TOOL_CALL_FINAL_DATABASE_MATCH: Final[Literal['final_database_matches']] = "final_database_matches"
    INTERACTION_TOOL_CALL_METRICS: Final[Literal['tool_call_metrics']] = "tool_call_metrics"
    INTERACTION_USER_GOAL_METRICS: Final[Literal['user_goal_metrics']] = "user_goal_metrics"
    INTERACTION_USER_GOAL_METRICS_ORDER_KEPT: Final[Literal['user_goal_metrics_order_kept']] = "user_goal_metrics_order_kept"
    INTERACTION_USER_GOAL_METRICS_NO_ORDER: Final[Literal['user_goal_metrics_no_order']] = "user_goal_metrics_no_order"
    INTERACTION_USER_GOAL_COMPARISONS: Final[Literal['user_goal_comparisons']] = "user_goal_comparisons"
    INTERACTION_USER_GOAL_COMPARISONS_ORDER_KEPT: Final[Literal['user_goal_comparisons_order_kept']] = "user_goal_comparisons_order_kept"
    INTERACTION_PROP_TOOL_CALL_COMPARISONS: Final[Literal['prop_tool_call_comparisons']] = "prop_tool_call_comparisons"
    INTERACTION_AGGR_TOOL_CALL_COMPARISONS: Final[Literal['aggr_tool_call_comparisons']] = "aggr_tool_call_comparisons"
    INTERACTION_PROP_TOOL_CALL_METRICS: Final[Literal['prop_tool_call_metrics']] = "prop_tool_call_metrics"
    INTERACTION_AGGR_TOOL_CALL_METRICS: Final[Literal['aggr_tool_call_metrics']] = "aggr_tool_call_metrics"
    INTERACTION_PROP_USER_GOAL_METRICS: Final[Literal['prop_user_goal_metrics']] = "prop_user_goal_metrics"
    INTERACTION_AGGR_USER_GOAL_METRICS: Final[Literal['aggr_user_goal_metrics']] = "aggr_user_goal_metrics"
    INTERACTION_PROP_USER_GOAL_METRICS_NO_ORDER: Final[Literal['prop_user_goal_metrics_no_order']] = "prop_user_goal_metrics_no_order"
    INTERACTION_AGGR_USER_GOAL_METRICS_NO_ORDER: Final[Literal['aggr_user_goal_metrics_no_order']] = "aggr_user_goal_metrics_no_order"
    INTERACTION_PROP_USER_GOAL_COMPARISONS: Final[Literal['prop_user_goal_comparisons']] = "prop_user_goal_comparisons"
    INTERACTION_AGGR_USER_GOAL_COMPARISONS: Final[Literal['aggr_user_goal_comparisons']] = "aggr_user_goal_comparisons"
    INTERACTION_USER_GOAL_METRICS_RUNTIME_DATA: Final[Literal['user_goal_metrics_runtime_data']] = "user_goal_metrics_runtime_data"
    INTERACTION_USER_GOAL_METRICS_NO_ORDER_RUNTIME_DATA: Final[Literal['user_goal_metrics_no_order_runtime_data']] = "user_goal_metrics_no_order_runtime_data"
    INTERACTION_USER_GOAL_COMPARISONS_RUNTIME_DATA: Final[Literal['user_goal_comparisons_runtime_data']] = "user_goal_comparisons_runtime_data"
    INTERACTION_SUCCESS: Final[Literal['interaction_success']] = "interaction_success"
    # evaluation - interaction statistics
    INTERACTION_STATISTICS_NUM_MESSAGES: Final[Literal['num_messages']] = "num_messages"
    INTERACTION_STATISTICS_NUM_USER_MESSAGES: Final[Literal['num_user_messages']] = "num_user_messages"
    INTERACTION_STATISTICS_NUM_ASSISTANT_MESSAGES: Final[Literal['num_assistant_messages']] = "num_assistant_messages"
    INTERACTION_STATISTICS_NUM_TOOL_CALLS: Final[Literal['num_tool_calls']] = "num_tool_calls"
    INTERACTION_STATISTICS_NUM_TRIGGERS_CALLED: Final[Literal['num_triggers_called']] = "num_triggers_called"
    INTERACTION_STATISTICS_AVG_CONSTR_UNITS: Final[Literal['avg_constr_units']] = "avg_constr_units"
    INTERACTION_STATISTICS_AVG_ACTION_UNITS: Final[Literal['avg_action_units']] = "avg_action_units"
    # evaluation - task metrics
    TASK_PASS_AT_K: Final[Literal['pass_at_k']] = "pass_at_k"
    # evaluation - task statistics
    TASK_STATISTICS_USER_GOAL_COUNTS: Final[Literal['user_goal_counts']] = "user_goal_counts"
    # evaluation - run aggregate
    INTERACTION_COUNT: Final[Literal['interaction_count']] = "interaction_count"
    TASK_COUNT: Final[Literal['task_count']] = "task_count"
    CONSTRAINT_RESULTS: Final[Literal['constraint_results']] = "constraint_results"
    CONSTRAINT_DIFF_PARAM_RESULTS: Final[Literal['constraint_diff_param_results']] = "constraint_diff_param_results"
    # overarching evaluation
    OVERARCHING_EVALUATION: Final[str] = KEYS.OVERARCHING_EVALUATION
    OVERALL_EVALUATION: Final[Literal['overall_evaluation']] = "overall_evaluation"
    OVERALL_INTERACTION_EVALUATION: Final[Literal['interaction_evaluation']] = "interaction_evaluation"
    OVERALL_INTERACTION_METRICS: Final[Literal['interaction_metrics']] = "interaction_metrics"
    OVERALL_INTERACTION_STATISTICS: Final[Literal['interaction_statistics']] = "interaction_statistics"
    OVERALL_TASK_EVALUATION: Final[Literal['task_evaluation']] = "task_evaluation"
    OVERALL_TASK_METRICS: Final[Literal['task_metrics']] = "task_metrics"
    OVERALL_TASK_STATISTICS: Final[Literal['task_statistics']] = "task_statistics"
    OVERALL_CUSTOM_EVALUATION: Final[Literal['custom_evaluation']] = "custom_evaluation"
    OVERALL_CONSTRAINT_RESULTS: Final[Literal['constraint_results']] = "constraint_results"
    OVERALL_CONSTRAINT_DIFF_PARAM_RESULTS: Final[Literal['constraint_diff_param_results']] = "constraint_diff_param_results"
    DIMENSION_ALL: Final[Literal['all']] = "all"
    # overarching custom evaluation
    OVERARCHING_CUSTOM_EVALUATION: Final[str] = KEYS.OVERARCHING_CUSTOM_EVALUATION
    # overarching domain evaluation
    OVERARCHING_DOMAIN_EVALUATION: Final[str] = KEYS.OVERARCHING_DOMAIN_EVALUATION

EVAL_KEYS = EvalKeys()


"""Domain class name to alias"""

domain_name_to_alias = {
    "Bank": "bank",
    "DMV": "dmv",
    "Healthcare": "healthcare",
    "Library": "library",
    "OnlineMarket": "onlinemarket",
    "Hotel": "hotel",
    "University": "university",
    "ABCD": "abcd"
}


"""redirecting variables"""

# string domain into domain assistant file
from env.domains.bank import bank_assistant
from env.domains.onlinemarket import onlinemarket_assistant
from env.domains.healthcare import healthcare_assistant
from env.domains.dmv import dmv_assistant
from env.domains.library import library_assistant
from env.domains.hotel import hotel_assistant
from env.domains.university import university_assistant
from env.domains.abcd import abcd_assistant

domain_assistant_keys = {
    "bank": bank_assistant,
    "onlinemarket": onlinemarket_assistant,
    "dmv": dmv_assistant,
    "healthcare": healthcare_assistant,
    "library": library_assistant,
    "hotel": hotel_assistant,
    "university": university_assistant,
    "abcd": abcd_assistant,
}

def gather_domain_assistant_info(domain_str:str) -> tuple:
    """
    Returns:
        tuple: 
    * action_innate_dependencies
    * action_required_dependencies
    * action_customizable_dependencies
    * constraint_links
    * constraint_dependencies
    * constraint_processes
    """
    return (
        domain_assistant_keys[domain_str].action_innate_dependencies,
        domain_assistant_keys[domain_str].action_required_dependencies,
        domain_assistant_keys[domain_str].action_customizable_dependencies,
        domain_assistant_keys[domain_str].constraint_links,
        domain_assistant_keys[domain_str].constraint_dependencies,
        domain_assistant_keys[domain_str].constraint_processes,
    )

def gather_assistant_description_info(domain_str:str) -> tuple:
    """
    Returns:
        tuple:
    * name
    * instructions
    * actions
    """
    return (
        domain_assistant_keys[domain_str].name,
        domain_assistant_keys[domain_str].instructions,
        domain_assistant_keys[domain_str].actions
    )

def gather_generation_description_info(domain_str:str) -> tuple:
    """
    Returns:
        tuple:
    * action_descriptions
    * action_returns
    * positive_constraint_descriptions
    * negative_constraint_descriptions
    * action_params_user_not_needed (None if there is none)
    * generation_excluded_actions (None if there is none)
    * action_param_descriptions
    """
    return (
        domain_assistant_keys[domain_str].action_descriptions,
        domain_assistant_keys[domain_str].action_returns,
        domain_assistant_keys[domain_str].positive_constraint_descriptions,
        domain_assistant_keys[domain_str].negative_constraint_descriptions,
        domain_assistant_keys[domain_str].action_params_user_not_needed\
            if hasattr(domain_assistant_keys[domain_str], "action_params_user_not_needed") else None,
        domain_assistant_keys[domain_str].generation_excluded_actions\
            if hasattr(domain_assistant_keys[domain_str], "generation_excluded_actions") else None,
        domain_assistant_keys[domain_str].action_param_descriptions,
    )

def gather_sensitive_randomization_mapping(domain_str:str) -> list[dict] | None:
    """Returns the optional sensitive randomization mapping for a domain."""
    assistant_module = domain_assistant_keys.get(domain_str)
    if assistant_module is None: return None
    return assistant_module.sensitive_randomization_mapping\
        if hasattr(assistant_module, "sensitive_randomization_mapping") else None

def gather_database_consistency_exception_rules(domain_str:str) -> list[dict] | None:
    """Returns optional domain-scoped database consistency exception rules."""
    assistant_module = domain_assistant_keys.get(domain_str)
    if assistant_module is None: return None
    return assistant_module.database_consistency_exception_rules\
        if hasattr(assistant_module, "database_consistency_exception_rules") else None

def gather_semantic_constraint_groups(domain_str:str) -> dict | None:
    """Returns the optional semantic constraint groups for a domain."""
    assistant_module = domain_assistant_keys.get(domain_str)
    if assistant_module is None: return None
    return assistant_module.semantic_constraint_groups\
        if hasattr(assistant_module, "semantic_constraint_groups") else None
  
def gather_simulation_assistant_info(domain_str:str) -> set | None:
    """
    Returns:
        tuple:
    * simulation_excluded_actions (None if there is none)
    """
    return domain_assistant_keys[domain_str].simulation_excluded_actions\
        if hasattr(domain_assistant_keys[domain_str], "simulation_excluded_actions") else None

from env.domains.bank.bank import Bank, BankStrict
from env.domains.dmv.dmv import DMV, DMVStrict
from env.domains.healthcare.healthcare import Healthcare, HealthcareStrict
from env.domains.library.library import Library, LibraryStrict
from env.domains.onlinemarket.onlinemarket import OnlineMarket, OnlineMarketStrict
from env.domains.hotel.hotel import Hotel, HotelStrict
from env.domains.university.university import University, UniversityStrict
from env.domains.abcd.abcd import ABCD, ABCDStrict

DomainFactory = Callable[..., Any]
domain_keys: dict[str, DomainFactory] = {
    "bank": Bank,
    "bank_strict": BankStrict,
    "dmv": DMV,
    "dmv_strict": DMVStrict,
    "healthcare": Healthcare,
    "healthcare_strict": HealthcareStrict,
    "library": Library,
    "library_strict": LibraryStrict,
    "onlinemarket": OnlineMarket,
    "onlinemarket_strict": OnlineMarketStrict,
    "hotel": Hotel,
    "hotel_strict": HotelStrict,
    "university": University,
    "university_strict": UniversityStrict,
    "abcd": ABCD,
    "abcd_strict": ABCDStrict,
}

from env.domains.bank import bank
from env.domains.dmv import dmv
from env.domains.healthcare import healthcare
from env.domains.library import library
from env.domains.onlinemarket import onlinemarket
from env.domains.hotel import hotel
from env.domains.university import university
from env.domains.abcd import abcd

domain_info_keys = {
    "bank": bank,
    "dmv": dmv,
    "healthcare": healthcare,
    "library": library,
    "onlinemarket": onlinemarket,
    "hotel": hotel,
    "university": university,
    "abcd": abcd,
}

def gather_domain_default_info(domain_str: str) -> tuple:
    """
    Returns the domain default data.
    
    Returns:
        tuple:
    * default database state
    * default dependency parameters
    """
    return (
        domain_info_keys[domain_str].default_data,
        domain_info_keys[domain_str].default_dependency_parameters
    )
