import ast
from pathlib import Path
import subprocess
import sys

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LLM_ROOT = REPOSITORY_ROOT / "llm"


def _run_fresh_import(statement: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", statement],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _is_env_import(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(
            alias.name == "env" or alias.name.startswith("env.")
            for alias in node.names
        )
    return (
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module is not None
        and (node.module == "env" or node.module.startswith("env."))
    )


def test_environment_imports_are_confined_to_external_references() -> None:
    boundary_path = LLM_ROOT / "external_references.py"
    violations = []
    for source_path in sorted(LLM_ROOT.rglob("*.py")):
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(source_path))
        if source_path == boundary_path:
            continue
        for node in ast.walk(tree):
            if _is_env_import(node):
                violations.append(
                    f"{source_path.relative_to(REPOSITORY_ROOT)}:{node.lineno}: "
                    f"{ast.get_source_segment(source, node)}"
                )
    assert not violations, (
        "Only llm/external_references.py may import env modules:\n"
        + "\n".join(violations)
    )


@pytest.mark.parametrize("statement", [
    "from llm.generation import LLMHandler",
    "from llm.generation.handler import LLMHandler",
    "from llm.agent import Agent",
    "from llm.core import Swarm",
])
def test_llm_import_does_not_depend_on_environment_import_order(statement):
    result = _run_fresh_import(statement)
    assert result.returncode == 0, result.stderr or result.stdout


def test_external_logger_reference_lazily_resolves_repository_context_logger():
    result = _run_fresh_import(
        "\n".join([
            "import logging",
            "import sys",
            "from llm.external_references import NULL_LOGGER, get_logger",
            'module_name = "env.misc_helpers.logs_and_metrics"',
            "assert module_name not in sys.modules",
            "assert get_logger() is NULL_LOGGER",
            "assert module_name in sys.modules",
            "repository_logging = sys.modules[module_name]",
            'custom_logger = logging.getLogger("llm-import-boundary-custom")',
            "token = repository_logging.set_logger(custom_logger)",
            "try:",
            "    assert get_logger() is custom_logger",
            "finally:",
            "    repository_logging.reset_logger(token)",
        ])
    )
    assert result.returncode == 0, result.stderr or result.stdout
