"""Application settings loaded from environment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


class ROIZone(BaseModel):
    """Configured polygonal region of interest."""

    name: str
    polygon: list[tuple[int, int]]
    surge_threshold: int = 10
    loiter_seconds: int = 30


class Settings(BaseSettings):
    """Typed runtime configuration."""

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    YOLO_MODEL_PATH: str
    VIDEO_SOURCE: str = ""
    CAMERA_ID: str
    FRAME_SKIP: int = 2
    DETECTION_CONFIDENCE: float = 0.4
    REID_EVERY_N_FRAMES: int = 5
    SNAPSHOT_DIR: str = "./snapshots"
    ROI_ZONES: str = "[]"
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "video_analytics"
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_VLM_MODEL: str = "blaifa/InternVL3_5:8b"
    LOITER_SECONDS: int = 30
    SURGE_VELOCITY_THRESHOLD: float = 8.0
    CROWD_COUNT_THRESHOLD: int = 10
    FALL_COOLDOWN_SECONDS: int = 5
    FIGHT_COOLDOWN_SECONDS: int = 10

    @field_validator("ROI_ZONES")
    @classmethod
    def _validate_roi_json(cls, value: str) -> str:
        json.loads(value or "[]")
        return value

    def parsed_roi_zones(self) -> list[dict[str, Any]]:
        """Return ROI zones parsed from JSON."""

        return json.loads(self.ROI_ZONES or "[]")
