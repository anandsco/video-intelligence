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
    "- Suspicious behavior & Intrusions\n"
    "- Gunshots, weapon brandishing, or shooters\n"
    "- Brawls, fights, physical struggles, or physical overlap between individuals\n"
    "- Abandoned bags, packages, or items left unattended\n"
    "- Running, loitering, or sudden crowd gathering\n"
    "- Individuals ducking, seeking cover, or chaotic group dispersal\n\n"
    "Do not invent personal names or identities.\n"
    "Describe only what is directly visible.\n"
    "Return a concise, detailed incident report in one sentence."
)

ALTERCATION_PROMPT = (
    "You are a CCTV surveillance analyst.\n\n"
    "Analyze the sequence of frames from a security camera. Labeled bounding boxes (e.g. 'Person 1', 'Person 2', etc.) are superimposed on the people in the images.\n\n"
    "Describe the physical altercation in detail. Specifically, determine and include in your description:\n"
    "1. If they were using a knife or weapon (and identify which Person IDs if visible).\n"
    "2. Who actually was fighting (which Person IDs are actively exchanging blows, wrestling, or attacking).\n"
    "3. Who was trying to intervene or stop the fight (which Person IDs are separating the fighters, holding someone back, or attempting to de-escalate).\n\n"
    "Be direct and concise. Use the Person IDs labeled in the boxes to refer to individuals."
)

logger = logging.getLogger(__name__)


DETECTION_PROMPT = (
    "You are a CCTV surveillance analyst.\n\n"
    "Analyze this sequence of frames from a security camera. Each frame has its timestamp burned in the image.\n\n"
    "Detect any major security events or notable activities (such as physical altercations, running, crowd gatherings, weapon brandishing, loitering, or suspicious items).\n\n"
    "Return a JSON object with a single key 'events' containing a list of events. Each event must have keys:\n"
    "- 'event': the event type (must be one of: 'Physical Altercation', 'Running Activity', 'Crowd Formation', 'Suspicious Object')\n"
    "- 'start_time': the timestamp of when it started (in format HH:MM:SS)\n"
    "- 'end_time': the timestamp of when it ended (in format HH:MM:SS)\n"
    "- 'description': a concise detailed description of the incident\n\n"
    "Only report actual notable security incidents. If nothing suspicious is happening, return an empty list of events."
)


def _encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _call_ollama(frame_paths: list[Path], prompt: str = PROMPT) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [_encode_image(path) for path in frame_paths],
            },
        ],
        "stream": False,
    }
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", "").strip()


def describe_event_frames(frame_paths: Iterable[Path], prompt: str = PROMPT) -> str:
    frame_paths = list(frame_paths)
    if not frame_paths:
        return "A surveillance event was detected."

    try:
        import numpy as np
        # Sample at most 3 frames to keep the Ollama processing very fast
        if len(frame_paths) > 3:
            indices = np.linspace(0, len(frame_paths) - 1, num=3, dtype=int)
            sampled_subset = [frame_paths[idx] for idx in indices]
        else:
            sampled_subset = frame_paths
        description = _call_ollama(sampled_subset, prompt)
        return description or "A surveillance event was detected."
    except Exception:
        logger.warning("Llama vision request failed; returning fallback description")
        return "A surveillance event was detected, but automated vision description was unavailable."


def detect_events_from_video(frame_paths: Iterable[Path]) -> list[dict]:
    frame_paths = list(frame_paths)
    if not frame_paths:
        return []

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": DETECTION_PROMPT,
                "images": [_encode_image(path) for path in frame_paths],
            },
        ],
        "format": "json",
        "stream": False,
    }
    try:
        response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        content = data.get("message", {}).get("content", "").strip()
        
        import json
        parsed = json.loads(content)
        return parsed.get("events", [])
    except Exception as exc:
        logger.exception("Failed to call Llama vision for event detection: %s", exc)
        return []

