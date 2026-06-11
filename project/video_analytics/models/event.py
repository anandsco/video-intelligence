"""Event schema."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class EventType(str, Enum):
    PERSON_DETECTED = "person_detected"
    CROWD_COUNT = "crowd_count"
    FALL = "fall"
    FIGHT = "fight"
    CROWD_SURGE = "crowd_surge"
    LOITERING = "loitering"


class AnalyticsEvent(BaseModel):
    """Structured analytics event."""

    event_id: UUID = Field(default_factory=uuid4)
    timestamp: datetime
    frame_index: int
    camera_id: str
    event_type: EventType
    track_ids: list[int]
    person_count: int
    confidence: float
    snapshot_path: Optional[str] = None
    roi_zone: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


