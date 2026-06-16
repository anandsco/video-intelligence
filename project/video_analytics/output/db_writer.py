"""Async MongoDB event writer."""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient

from video_analytics.models.event import AnalyticsEvent


class DBWriter:
    """Batch analytics events into MongoDB."""

    def __init__(self, mongo_url: str, database_name: str) -> None:
        self._client = AsyncIOMotorClient(mongo_url)
        self._collection = self._client[database_name]["events"]
        self._buffer: deque[dict[str, Any]] = deque()
        self._flush_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._flush_task: asyncio.Task[None] | None = None

    async def startup(self) -> None:
        """Ensure indexes exist."""

        await self._collection.create_index([("event_id", 1)], unique=True)

    async def enqueue(self, event: AnalyticsEvent) -> None:
        """Queue an event for batch insertion."""

        self._buffer.append(event.  model_dump(mode="json"))
        if len(self._buffer) >= 50:
            await self.flush()

    async def start(self) -> None:
        """Start the periodic flush task."""

        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._periodic_flush())

    async def _periodic_flush(self) -> None:
        """Flush buffered events every two seconds."""

        while not self._stop_event.is_set():
            await asyncio.sleep(2)
            await self.flush()

    async def flush(self) -> None:
        """Persist buffered events."""

        async with self._flush_lock:
            if not self._buffer:
                return
            batch = list(self._buffer)
            self._buffer.clear()
            await self._collection.insert_many(batch, ordered=False)

    async def drain(self) -> None:
        """Flush and close the client."""

        self._stop_event.set()
        if self._flush_task is not None:
            await asyncio.gather(self._flush_task, return_exceptions=True)
        await self.flush()
        self._client.close()

