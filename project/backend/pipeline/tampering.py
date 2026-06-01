"""Tampering detection using brightness, blur, and OCR clock jump heuristics."""

from __future__ import annotations

import logging
import re
from typing import Dict

import cv2
import numpy as np

from utils.config import CLOCK_CROP_Y

logger = logging.getLogger(__name__)

# Heuristic thresholds
DARK_THRESHOLD = 30.0
BLUR_THRESHOLD = 60.0

CLOCK_RE = re.compile(r"\b(\d{2})[.:-](\d{2})[.:-](\d{2})\b")

try:
    import easyocr
except Exception as e:
    logger.error("EasyOCR import failed. Ensure requirements are installed.")
    easyocr = None

_READER = None

def _get_reader():
    global _READER
    if _READER is None:
        if easyocr is None:
            raise RuntimeError("EasyOCR is not installed or failed to import.")
        _READER = easyocr.Reader(["en"], gpu=False)
    return _READER


def _time_str_to_seconds(time_str: str) -> int:
    h, m, s = map(int, time_str.split(":"))
    return h * 3600 + m * 60 + s


def analyze_tampering(
    frame_path: str,
    prev_clock_str: str | None = None,
    expected_elapsed_sec: float = 0.0
) -> Dict:
    """Flag probable tampering, signal blackout, or timestamp discontinuity for one frame."""
    image = cv2.imread(frame_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image at path: {frame_path}")

    # Heuristics checks (blackout / camera obstruction blur)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons = []
    if brightness < DARK_THRESHOLD:
        reasons.append("possible_blackout")
    if blur_var < BLUR_THRESHOLD:
        reasons.append("possible_blur_or_obstruction")

    # Localized OCR clock extraction
    h, w = image.shape[:2]
    crop_h = int(h * CLOCK_CROP_Y)
    cropped = image[0:crop_h, 0:w]

    reader = _get_reader()
    results = reader.readtext(cropped)

    clock_str = None
    for _, text, conf in results:
        # Search for pattern HH:MM:SS
        cleaned = text.strip()
        match = CLOCK_RE.search(cleaned)
        if match:
            h_val, m_val, s_val = int(match.group(1)), int(match.group(2)), int(match.group(3))
            if 0 <= h_val < 24 and 0 <= m_val < 60 and 0 <= s_val < 60:
                clock_str = f"{h_val:02d}:{m_val:02d}:{s_val:02d}"
                break

    # Check for clock jumps / timestamp discontinuity
    if clock_str and prev_clock_str:
        try:
            curr_sec = _time_str_to_seconds(clock_str)
            prev_sec = _time_str_to_seconds(prev_clock_str)

            # Handle wrap-around at midnight
            diff = (curr_sec - prev_sec) % 86400
            if diff > 43200:
                diff -= 86400

            # If absolute time jump deviates from container time by > 1.5s, flag anomaly
            if abs(diff - expected_elapsed_sec) > 1.5:
                reasons.append("timestamp_discontinuity")
                logger.warning(
                    f"Timestamp discontinuity detected! Prev: {prev_clock_str}, "
                    f"Curr: {clock_str}, Expected elapsed: {expected_elapsed_sec}s, "
                    f"Actual elapsed: {diff}s"
                )
        except Exception as exc:
            logger.error(f"Error checking timestamp discontinuity: {exc}")

    return {
        "tampering_flag": len(reasons) > 0,
        "tampering_reasons": reasons,
        "brightness": round(brightness, 2),
        "blur_variance": round(blur_var, 2),
        "detected_clock": clock_str,
    }
