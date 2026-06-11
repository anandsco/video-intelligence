"""Async frame capture."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import cv2
import numpy as np


class FrameCapture:
    """Read frames from a video source without blocking the event loop."""

    def __init__(self, video_source: str, frame_skip: int = 2) -> None:
        self._video_source = video_source
        self._frame_skip = max(1, frame_skip)

    async def frames(self) -> AsyncIterator[tuple[int, np.ndarray]]:
        """Yield frame index and image arrays."""

        retry_delay = 1.0
        retries = 0
        is_stream = self._video_source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        while retries <= 5:
            capture = cv2.VideoCapture(self._video_source)
            if not capture.isOpened():
                retries += 1
                await asyncio.sleep(retry_delay)
                retry_delay = min(30.0, retry_delay * 2)
                continue
            frame_index = 0
            try:
                while True:
                    ok, frame = await asyncio.get_running_loop().run_in_executor(None, capture.read)
                    if not ok:
                        break
                    if frame_index % self._frame_skip == 0:
                        yield frame_index, frame
                    frame_index += 1
            finally:
                capture.release()
            if not is_stream:
                break
            retries += 1
            await asyncio.sleep(retry_delay)
            retry_delay = min(30.0, retry_delay * 2)

