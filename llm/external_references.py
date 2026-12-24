"""Repository-owned integrations consumed by the portable LLM package.

Adapt the imports in this module when moving ``llm`` to another repository.
Modules inside ``llm`` should access host-repository code only through this
boundary.
"""

from env.helpers.basic_operation import check_options, copy_doc_from, store_options
from env.helpers.display_info import get_json_str

import logging


NULL_LOGGER = logging.getLogger("null")
if not NULL_LOGGER.handlers: NULL_LOGGER.addHandler(logging.NullHandler())
NULL_LOGGER.propagate = False

def get_logger() -> logging.Logger:
    """Resolve the repository logger without importing the environment during LLM initialization."""
    from env.misc_helpers.logs_and_metrics import get_logger as get_repository_logger
    return get_repository_logger()

__all__ = (
    "NULL_LOGGER",
    "check_options",
    "copy_doc_from",
    "get_json_str",
    "get_logger",
    "store_options",
)
