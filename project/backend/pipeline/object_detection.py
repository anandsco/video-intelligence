"""Object detection module backed by YOLOv8 with graceful fallback."""

from __future__ import annotations

import logging
from typing import Dict, List

from utils.config import YOLO_MODEL

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover
    YOLO = None


_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None and YOLO is not None:
        _MODEL = YOLO(YOLO_MODEL)
    return _MODEL


def detect_objects(frame_path: str) -> Dict:
    """Return object labels and detection count for a frame."""
    model = _get_model()
    if model is None:
        return {"objects": [], "object_count": 0, "detector": "mock"}

    try:
        results = model(frame_path, verbose=False)
        labels: List[str] = []
        for box in results[0].boxes:
            cls_id = int(box.cls.item())
            labels.append(results[0].names.get(cls_id, "unknown"))
        unique = sorted(set(labels))
        return {"objects": unique, "object_count": len(labels), "detector": "yolo"}
    except Exception as exc:
        logger.exception("YOLO failure", exc_info=exc)
        return {"objects": [], "object_count": 0, "detector": "error"}
