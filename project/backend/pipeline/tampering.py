"""Tampering detection using brightness and blur heuristics."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


DARK_THRESHOLD = 30.0
BLUR_THRESHOLD = 60.0


def analyze_tampering(frame_path: str) -> Dict:
    """Flag probable tampering or camera degradation for one frame."""
    image = cv2.imread(frame_path)
    if image is None:
        return {"tampering_flag": False, "tampering_reasons": ["image_read_error"]}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    reasons = []
    if brightness < DARK_THRESHOLD:
        reasons.append("possible_blackout")
    if blur_var < BLUR_THRESHOLD:
        reasons.append("possible_blur_or_obstruction")

    return {
        "tampering_flag": len(reasons) > 0,
        "tampering_reasons": reasons,
        "brightness": round(brightness, 2),
        "blur_variance": round(blur_var, 2),
    }
