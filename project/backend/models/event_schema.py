"""Schemas for event analysis results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SurveillanceEvent:
    event_id: int
    event: str
    start_time: str
    end_time: str
    description: str = ""
    clip_path: str = ""
    confidence: float | None = None
    person_id: int | str | None = None
    duration: int | None = None
    people_count: int | None = None
    roi_name: str | None = None
    progress: str = "detected"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EventAnalysisResult:
    video_id: str
    filename: str
    status: str
    progress: List[str] = field(default_factory=list)
    events: List[SurveillanceEvent] = field(default_factory=list)
    summary: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["events"] = [event.to_dict() for event in self.events]
        return payload
