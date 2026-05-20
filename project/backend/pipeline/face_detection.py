"""Face detection module with optional face_recognition backend."""

from __future__ import annotations

import logging
from typing import Dict

import cv2

logger = logging.getLogger(__name__)

try:
    import face_recognition
except Exception:  # pragma: no cover
    face_recognition = None


HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(frame_path: str) -> Dict:
    """Return face count detected in the frame."""
    image = cv2.imread(frame_path)
    if image is None:
        return {"faces_detected": 0, "backend": "error"}

    if face_recognition is not None:
        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            locations = face_recognition.face_locations(rgb)
            return {"faces_detected": len(locations), "backend": "face_recognition"}
        except Exception as exc:
            logger.exception("face_recognition failure", exc_info=exc)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = HAAR.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(24, 24))
    return {"faces_detected": int(len(faces)), "backend": "haar"}
