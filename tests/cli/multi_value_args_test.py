from argparse import Namespace
from functools import partial

import pytest

import env.evaluation as evaluation_module
import env.simulation as simulation_module
from env.misc_helpers.basic_read_and_write import write_data_file
from env.misc_helpers.data_read_and_write import select_evaldata_file, select_simdata_file
from env.variables import EVAL_KEYS, KEYS, SIM_KEYS
from run_evaluation import evaluation_parse_args
from run_simulation import simulation_parse_args


def test_simulation_parse_args_accepts_comma_domain_and_strategy():
    args, *_ = simulation_parse_args(["--dry_run", "--domain", "bank,dmv", "--multi_value_strategy", "last"])

    assert args.domain == "bank,dmv"
    assert args.multi_value_strategy == "last"


def test_simulation_parse_args_rejects_invalid_comma_domain_choice():
    with pytest.raises(SystemExit):
        simulation_parse_args(["--dry_run", "--domain", "bank,notadomain"])


def test_evaluation_parse_args_accepts_comma_domain_and_strategy():
    args, *_ = evaluation_parse_args(["--dry_run", "--domain", "bank,dmv", "--multi_value_strategy", "last"])

    assert args.domain == "bank,dmv"
    assert args.multi_value_strategy == "last"


def test_read_simulation_run_returns_single_matching_run_for_comma_filter(tmp_path):
    output_args = {"domain": "dmv", "assistant_model": "qwen3.7-plus"}
    write_data_file(
        {SIM_KEYS.ARGS: output_args, SIM_KEYS.CONVERSATIONS: {"0": {SIM_KEYS.INTERACTIONS: [{"done": True}]}}},
        tmp_path,
        "only_output.json",
    )
    args = Namespace(domain="bank,dmv", assistant_model="qwen3.6-plus,qwen3.7-plus", multi_value_strategy="last")
    criteria = partial(select_simdata_file, domain=args.domain, assistant_model=args.assistant_model)

    sim_data, sim_data_path = simulation_module.read_simulation_run(
        tmp_path,
        "",
        criteria,
    )

    assert sim_data == {SIM_KEYS.ARGS: output_args, SIM_KEYS.CONVERSATIONS: {"0": {SIM_KEYS.INTERACTIONS: [{"done": True}]}}}
    assert sim_data_path is not None
    assert sim_data_path.endswith("only_output.json")


def test_read_simulation_run_errors_when_comma_filter_matches_multiple_runs(tmp_path):
    write_data_file(
        {SIM_KEYS.ARGS: {"domain": "bank", "assistant_model": "qwen3.6-plus"}},
        tmp_path,
        "0_args_only.json",
    )
    write_data_file(
        {SIM_KEYS.ARGS: {"domain": "dmv", "assistant_model": "qwen3.7-plus"}, SIM_KEYS.CONVERSATIONS: {"0": {}}},
        tmp_path,
        "1_output.json",
    )
    args = Namespace(domain="bank,dmv", assistant_model="qwen3.6-plus,qwen3.7-plus", multi_value_strategy="last")
    criteria = partial(select_simdata_file, domain=args.domain, assistant_model=args.assistant_model)

    with pytest.raises(Exception, match="more than one matches"):
        simulation_module.read_simulation_run(
            tmp_path,
            "",
            criteria,
        )


def test_read_evaluation_run_errors_when_comma_filter_matches_multiple_runs(tmp_path):
    stored_args = {"domain": "dmv", "assistant_model": "qwen3.7-plus"}
    write_data_file(
        {
            EVAL_KEYS.ARGS: {"domain": "bank", "assistant_model": "qwen3.6-plus"},
            EVAL_KEYS.INFO: {KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_DEV},
        },
        tmp_path,
        "0_args_only_dev.json",
    )
    write_data_file(
        {
            EVAL_KEYS.ARGS: stored_args,
            EVAL_KEYS.INFO: {KEYS.RUN_TYPE: EVAL_KEYS.RUN_TYPE_DEV},
            EVAL_KEYS.RUN_EVALUATION: {"score": 1},
        },
        tmp_path,
        "1_existing_dev.json",
    )
    args = Namespace(domain="bank,dmv", assistant_model="qwen3.6-plus,qwen3.7-plus", multi_value_strategy="last")
    criteria = partial(select_evaldata_file, run_type=EVAL_KEYS.RUN_TYPE_DEV, domain=args.domain, assistant_model=args.assistant_model)

    with pytest.raises(Exception, match="more than one matches"):
        evaluation_module.read_evaluation_run(
            tmp_path,
            "",
            criteria,
            run_type=EVAL_KEYS.RUN_TYPE_DEV,
        )
