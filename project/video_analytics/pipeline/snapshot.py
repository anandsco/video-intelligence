"""Snapshot saving."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from video_analytics.models.event import AnalyticsEvent


class SnapshotSaver:
    """Save cropped JPEG snapshots."""

    def __init__(self, snapshot_dir: str) -> None:
        self._snapshot_dir = Path(snapshot_dir)
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)

    async def save(self, frame: np.ndarray, event: AnalyticsEvent) -> str | None:
        """Crop and write a snapshot for an event."""

        if not event.track_ids:
            return None
        path = self._build_path(event)
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.get_running_loop().run_in_executor(None, self._save_image, frame, path)
        return str(path)

    def _build_path(self, event: AnalyticsEvent) -> Path:
        date_part = datetime.utcnow().strftime("%Y-%m-%d")
        return self._snapshot_dir / event.camera_id / date_part / f"{event.event_type.value}_{event.track_ids[0]}_{event.frame_index}.jpg"

    def _save_image(self, frame: np.ndarray, path: Path) -> None:
        """Write the image crop to disk."""

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = 0, 0, width, height
        padded = frame[y1:y2, x1:x2]
        cv2.imwrite(str(path), padded, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


