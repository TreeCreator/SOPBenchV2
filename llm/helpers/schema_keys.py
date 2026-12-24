"""Data keys to use across the stages"""

from dataclasses import dataclass
from typing import Final

@dataclass(frozen=True)
class SwarmKeys:
    ROLE: Final = "role"
    CONTENT: Final = "content"
    TOOL_CALLS: Final = "tool_calls"

SWARM_KEYS = SwarmKeys()