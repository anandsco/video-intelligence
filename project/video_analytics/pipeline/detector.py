"""YOLOv8 detector wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np
from ultralytics import YOLO

from video_analytics.models.detection import Detection


class Detector:
    """Run YOLOv8 person detection."""

    def __init__(self, model_path: str, confidence: float) -> None:
        self._model = YOLO(model_path)
        self._confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect people in a frame."""

        results = self._model.predict(frame, conf=self._confidence, verbose=False, device="cpu")
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls.item())
                if class_id != 0:
                    continue
                xyxy = box.xyxy[0].tolist()
                confidence = float(box.conf.item())
                detections.append(Detection(bbox=xyxy, confidence=confidence, class_id=class_id))
        return detections

