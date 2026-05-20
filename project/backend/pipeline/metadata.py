"""Metadata extraction from video container and frames."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2


def extract_metadata(video_path: Path) -> Dict:
    """Return video-level metadata for downstream analytics."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"width": 0, "height": 0, "fps": 0.0, "duration_sec": 0.0, "size_bytes": video_path.stat().st_size}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) 
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    duration = float(frame_count / fps) if fps > 0 else 0.0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_sec": round(duration, 3),
        "frame_count": frame_count,
        "size_bytes": video_path.stat().st_size,
    }
