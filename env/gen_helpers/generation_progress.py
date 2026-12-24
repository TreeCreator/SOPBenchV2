from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class GenerationProgressUpdate:
    job_id: str
    phase: str
    completed: int
    total: int


class GenerationProgressSink(Protocol):
    async def emit(self, event: GenerationProgressUpdate) -> None: ...


class NullGenerationProgressSink:
    async def emit(self, event: GenerationProgressUpdate) -> None:
        del event


class AsyncQueueGenerationProgressSink:
    def __init__(
        self, queue: asyncio.Queue[GenerationProgressUpdate | tuple[str, str] | None]
    ) -> None:
        self.queue = queue

    async def emit(self, event: GenerationProgressUpdate) -> None:
        await self.queue.put(event)
