"""Flask-compatible JSON event publisher."""

from __future__ import annotations

import asyncio
from collections import deque

from video_analytics.models.event import AnalyticsEvent


class EventPublisher:
    """Background publisher for UI/API access without Redis."""

    def __init__(self) -> None:
        self._queue: deque[AnalyticsEvent] = deque(maxlen=100)
        self._lock = asyncio.Lock()

    async def publish(self, event: AnalyticsEvent) -> None:
        """Store an event in the in-memory queue."""

        async with self._lock:
            self._queue.append(event)

    def recent(self) -> list[AnalyticsEvent]:
        """Return recent events for UI consumption."""

        return list(self._queue)

    async def clear(self) -> None:
        """Remove recent events from the in-memory queue."""

        async with self._lock:
            self._queue.clear()

