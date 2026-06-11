"""Track schema."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TrackState(BaseModel):
    """Track state snapshot."""

    frame_idx: int
    bbox: list[float]
    center: tuple[float, float]
    velocity: float
    timestamp: datetime


class Track(BaseModel):
    """Tracked person with history."""

    track_id: int
    bbox: list[float]
    velocity: float
    history: list[TrackState] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


