import logging
import os

from pathlib import Path
from env.misc_helpers.logs_and_metrics import setup_logger

def _touch_log_files(logs_dir: Path, names: list[str]) -> None:
    for index, name in enumerate(names):
        path = logs_dir / name
        path.write_text("old log\n", encoding="utf-8")
        os.utime(path, (index, index))

def _close_logger(logger: logging.Logger) -> None:
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

def test_setup_logger_can_cleanup_generation_logs_by_domain_prefix(tmp_path):
    old_log_names = [
        "generation_bank_1_2_aaa.log",
        "generation_bank_3_2_20260507_010101_bbb.log",
        "geneartaion_bank_5_2_ccc.log",
        "geneartaion_bank_7_2_20260507_030303_ddd.log",
        "generation_bank_9_2_eee.log",
        "geneartaion_bank_11_2_20260507_050505_fff.log",
    ]
    _touch_log_files(tmp_path, old_log_names)
    logger, log_path = setup_logger(
        str(tmp_path),
        prefix="geneartaion_bank_13_2_20260507_060606_new",
        include_timestamp=False,
        cleanup_prefix=("geneartaion_bank_", "generation_bank_"),
        num_max_files=5,
    )
    _close_logger(logger)
    assert log_path is not None
    assert log_path == str(tmp_path / "geneartaion_bank_13_2_20260507_060606_new.log")
    assert Path(log_path).exists()
    assert len(list(tmp_path.glob("geneartaion_bank_*.log"))) + len(list(tmp_path.glob("generation_bank_*.log"))) == 5
    assert not (tmp_path / "generation_bank_1_2_aaa.log").exists()
    assert not (tmp_path / "generation_bank_3_2_20260507_010101_bbb.log").exists()

def test_setup_logger_can_cleanup_generation_transform_logs_by_domain_prefix(tmp_path):
    old_log_names = [
        "generation_transforms_bank_1_2_aaa.log",
        "generation_transforms_bank_3_2_bbb.log",
        "generation_transforms_bank_5_2_ccc.log",
        "generation_transforms_bank_7_2_ddd.log",
        "generation_transforms_bank_9_2_eee.log",
        "generation_transforms_bank_11_2_fff.log",
    ]
    _touch_log_files(tmp_path, old_log_names)
    logger, log_path = setup_logger(
        str(tmp_path),
        prefix="generation_transforms_bank_13_2_new",
        include_timestamp=False,
        cleanup_prefix="generation_transforms_bank_",
        num_max_files=5,
    )
    _close_logger(logger)
    assert log_path is not None
    assert log_path == str(tmp_path / "generation_transforms_bank_13_2_new.log")
    assert Path(log_path).exists()
    assert len(list(tmp_path.glob("generation_transforms_bank_*.log"))) == 5
    assert not (tmp_path / "generation_transforms_bank_1_2_aaa.log").exists()
    assert not (tmp_path / "generation_transforms_bank_3_2_bbb.log").exists()
