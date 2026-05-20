"""Shared response schemas used by routes and services."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class FrameInsight:
    """Single frame level intelligence entry."""

    frame: int
    timestamp_sec: float
    objects: List[str] = field(default_factory=list)
    faces_detected: int = 0
    license_plate: str | None = None
    tampering_flag: bool = False
    tampering_reasons: List[str] = field(default_factory=list)
    vlm_description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineResult:
    """Final result for an uploaded video."""

    run_id: str
    filename: str
    frame_count: int
    objects_summary: List[str]
    faces_total: int
    license_plates: List[str]
    tampering_detected: bool
    summary: str
    frame_insights: List[FrameInsight] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["frame_insights"] = [x.to_dict() for x in self.frame_insights]
        return payload
