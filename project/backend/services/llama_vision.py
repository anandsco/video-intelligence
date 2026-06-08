"""Llama 3.2 Vision integration helpers."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Iterable, List

import requests

from utils.config import OLLAMA_MODEL, OLLAMA_URL


PROMPT = (
    "You are a CCTV surveillance analyst.\n\n"
    "Describe what is happening in this sequence.\n\n"
    "Focus on:\n"
    "- Suspicious behavior\n"
    "- Intrusions\n"
    "- Loitering\n"
    "- Running\n"
    "- Crowd gathering\n\n"
    "Return a concise incident report in one sentence."
)

logger = logging.getLogger(__name__)


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _call_ollama(frame_paths: list[Path]) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [_encode_image(path) for path in frame_paths],
            },
        ],
        "stream": False,
    }
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", "").strip()


def describe_event_frames(frame_paths: Iterable[Path]) -> str:
    frame_paths = list(frame_paths)
    if not frame_paths:
        return "A surveillance event was detected."

    try:
        description = _call_ollama(frame_paths[:8])
        if description:
            return description
        raise RuntimeError("Empty Ollama response")
    except Exception as first_error:
        logger.exception("Llama vision description failed on multi-frame request")
        try:
            description = _call_ollama(frame_paths[:1])
            return description or "A surveillance event was detected."
        except Exception:
            logger.exception("Llama vision fallback request also failed")
            logger.error("Llama vision description failed", exc_info=first_error)
            return "A surveillance event was detected, but automated vision description was unavailable."
