"""Scene reasoning via Ollama LLaMA3.2 Vision with mock fallback."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Dict, List

import requests

from utils.config import OLLAMA_MODEL, OLLAMA_URL

logger = logging.getLogger(__name__)

PROMPT = (
    "Analyze this CCTV frame and provide concise scene understanding. "
    "Mention suspicious behavior if present. Respond with one short sentence."
)


def _encode_image(frame_path: str) -> str:
    data = Path(frame_path).read_bytes()
    return base64.b64encode(data).decode("utf-8")


def describe_scene(frame_path: str, yolo_objects: List[str]) -> Dict:
    """Use local Ollama VLM when available, otherwise return deterministic mock text."""
    fallback = {
        "vlm_description": (
            f"Detected objects: {', '.join(yolo_objects) if yolo_objects else 'none visible'}. "
            "VLM mock response because Ollama is unavailable."
        ),
        "vlm_source": "mock",
    }

    try:
        encoded = _encode_image(frame_path)
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [encoded],
                }
            ],
            "stream": False,
        }
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=25)
        resp.raise_for_status()
        message = resp.json().get("message", {}).get("content", "")
        if not message:
            return fallback
        return {"vlm_description": message.strip(), "vlm_source": "ollama"}
    except Exception as exc:
        logger.warning("Ollama unavailable, using mock response", extra={"error": str(exc)})
        return fallback
