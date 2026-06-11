"""StrongSORT tracker wrapper."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np

from video_analytics.models.detection import Detection
from video_analytics.models.track import Track, TrackState
from video_analytics.utils.geometry import bbox_center

try:
    from boxmot import StrongSORT
except Exception:  # pragma: no cover
    StrongSORT = None


class Tracker:
    """Track detected people and maintain short histories."""

    def __init__(self, reid_every_n_frames: int = 5) -> None:
        self._reid_every_n_frames = max(1, reid_every_n_frames)
        self._tracker = self._create_tracker()
        self.track_history: dict[int, deque[TrackState]] = {}
        self._last_boxes: dict[int, list[float]] = {}

    def _create_tracker(self) -> Any | None:
        """Create the StrongSORT instance when available."""

        if StrongSORT is None:
            return None
        try:
            return StrongSORT(model_weights="osnet_x0_25_msmt17.pt", device="cpu", fp16=False)
        except TypeError:
            try:
                return StrongSORT("osnet_x0_25_msmt17.pt", device="cpu", fp16=False)
            except Exception:
                return None
        except Exception:
            return None

    def update(self, detections: list[Detection], frame: np.ndarray, frame_idx: int) -> list[Track]:
        """Update tracks for a frame."""

        track_objects: list[Track] = []
        now = datetime.now(timezone.utc)
        if self._tracker is None:
            for track_id, detection in enumerate(detections, start=1):
                center = bbox_center(detection.bbox)
                prev = self._last_boxes.get(track_id, detection.bbox)
                velocity = float(np.linalg.norm(np.subtract(center, bbox_center(prev))))
                state = TrackState(frame_idx=frame_idx, bbox=detection.bbox, center=center, velocity=velocity, timestamp=now)
                self.track_history.setdefault(track_id, deque(maxlen=60)).append(state)
                self._last_boxes[track_id] = detection.bbox
                track_objects.append(Track(track_id=track_id, bbox=detection.bbox, velocity=velocity, history=list(self.track_history[track_id])))
            return track_objects
        try:
            tracks = self._tracker.update(np.asarray([d.bbox for d in detections], dtype=float), frame)
        except Exception:
            self._tracker = None
            return self.update(detections, frame, frame_idx)
        for row in tracks:
            track_id = int(row[4])
            bbox = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
            center = bbox_center(bbox)
            prev_bbox = self._last_boxes.get(track_id, bbox)
            velocity = float(np.linalg.norm(np.subtract(center, bbox_center(prev_bbox))))
            state = TrackState(frame_idx=frame_idx, bbox=bbox, center=center, velocity=velocity, timestamp=now)
            self.track_history.setdefault(track_id, deque(maxlen=60)).append(state)
            self._last_boxes[track_id] = bbox
            track_objects.append(Track(track_id=track_id, bbox=bbox, velocity=velocity, history=list(self.track_history[track_id])))
        return track_objects
