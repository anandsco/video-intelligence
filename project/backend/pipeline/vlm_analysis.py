"""Scene reasoning via Ollama LLaMA3.2 Vision for anomaly verification."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Dict, List

import requests

from utils.config import OLLAMA_MODEL, OLLAMA_URL

logger = logging.getLogger(__name__)

PROMPT = (
    "You are a forensic security analyst. Analyze this CCTV frame that was flagged "
    "for an integrity anomaly (such as signal blackout, blur, or time jump). "
    "Verify the presence of this anomaly, detail the scene characteristics, "
    "and provide a concise description of your findings in one short sentence."
)


def _encode_image(frame_path: str) -> str:
    data = Path(frame_path).read_bytes()
    return base64.b64encode(data).decode("utf-8")


def describe_scene(frame_path: str, reasons: List[str]) -> Dict:
    """Use local Ollama LLaMA 3.2 Vision VLM to perform anomaly threat/tamper verification."""
    try:
        encoded = _encode_image(frame_path)
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": f"{PROMPT} Detected anomaly tags: {', '.join(reasons)}",
                    "images": [encoded],
                }
            ],
            "stream": False,
        }
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=240)
        resp.raise_for_status()
        message = resp.json().get("message", {}).get("content", "")
        if not message:
            raise RuntimeError("Ollama VLM returned an empty response")
        return {"vlm_description": message.strip(), "vlm_source": "ollama"}
    except Exception as exc:
        logger.error("Ollama VLM failed under strict forensic constraints", extra={"error": str(exc)})
        raise RuntimeError(f"Ollama vision service offline or failed: {exc}")
