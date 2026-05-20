"""License plate recognition module using EasyOCR with regex cleanup."""

from __future__ import annotations

import logging
import re
from typing import Dict

logger = logging.getLogger(__name__)
PLATE_RE = re.compile(r"[A-Z0-9]{6,12}")

try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None


_READER = None


def _get_reader():
    global _READER
    if _READER is None and easyocr is not None:
        _READER = easyocr.Reader(["en"], gpu=False)
    return _READER


def recognize_plate(frame_path: str) -> Dict:
    """Extract the most probable plate-like text from a frame."""
    reader = _get_reader()
    if reader is None:
        return {"license_plate": None, "ocr_backend": "mock"}

    try:
        results = reader.readtext(frame_path)
        candidates = []
        for _, text, conf in results:
            cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
            if PLATE_RE.fullmatch(cleaned):
                candidates.append((cleaned, conf))

        if not candidates:
            return {"license_plate": None, "ocr_backend": "easyocr"}

        plate = sorted(candidates, key=lambda x: x[1], reverse=True)[0][0]
        return {"license_plate": plate, "ocr_backend": "easyocr"}
    except Exception as exc:
        logger.exception("easyocr failure", exc_info=exc)
        return {"license_plate": None, "ocr_backend": "error"}
