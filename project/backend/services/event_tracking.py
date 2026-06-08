"""Track helpers for surveillance events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class TrackedDetection:
    """A tracked person with centroid history for event logic."""

    track_id: int
    box: Tuple[float, float, float, float]
    centroid: Tuple[float, float]
    confidence: float


def make_tracked_detection(track_id: int, box: Tuple[float, float, float, float], confidence: float) -> TrackedDetection:
    centroid = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    return TrackedDetection(track_id=track_id, box=box, centroid=centroid, confidence=confidence)
