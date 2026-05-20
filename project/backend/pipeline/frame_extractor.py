"""Video frame extraction and lightweight sampling."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import cv2

from utils.config import FRAME_DIR, FRAME_SAMPLING_STEP, MAX_SAMPLE_FRAMES

logger = logging.getLogger(__name__)


def extract_frames(video_path: Path, run_id: str) -> List[Dict]:
    """Extract sample frames from the source video and save them as JPEG files."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    saved_count = 0
    frame_records: List[Dict] = []
    run_frame_dir = FRAME_DIR / run_id
    run_frame_dir.mkdir(parents=True, exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % FRAME_SAMPLING_STEP == 0:
            frame_file = run_frame_dir / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(frame_file), frame)
            record = {
                "frame_no": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 3),
                "frame_path": str(frame_file),
            }
            frame_records.append(record)
            saved_count += 1
            if saved_count >= MAX_SAMPLE_FRAMES:
                break

        frame_idx += 1

    cap.release()
    logger.info("frame_extractor completed", extra={"saved_frames": len(frame_records)})
    return frame_records
