"""Detection schema."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Detection(BaseModel):
    """Single-person detection in pixel coordinates."""

    bbox: list[float] = Field(min_length=4, max_length=4)
    confidence: float
    class_id: int


