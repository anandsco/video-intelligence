"""Ollama-backed video summary generation."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


logger = logging.getLogger(__name__)


class VLMVideoSummarizer:
    """Generate a plain-English summary of what is happening in a video."""

    def __init__(self, ollama_url: str, model: str, timeout: int = 45) -> None:
        self._ollama_url = ollama_url.rstrip("/")
        self._model = model
        self._timeout = timeout

    def summarize_video(self, video_path: str, max_frames: int = 8) -> str:
        """Sample frames and ask Ollama to describe the video in text."""

        logger.info("vlm_summary_start video_path=%s model=%s", video_path, self._model)
        frames = self._sample_frames(Path(video_path), max_frames=max_frames)
        if not frames:
            logger.warning("vlm_summary_no_frames video_path=%s", video_path)
            return "The uploaded video could not be summarized visually."

        prompt = (
            "You are a CCTV analyst. Describe what is happening in this video in plain English. "
            "Focus on people, movement, incidents, interactions, crowd behavior, and notable actions. "
            "Mention if there appears to be a fight, crowd surge, fall, loitering, or other suspicious activity. "
            "Keep it concise but informative. Do not mention that this is a frame sequence."
        )
        try:
            response = requests.post(
                f"{self._ollama_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [self._encode_image(frame_path) for frame_path in frames],
                        }
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 256,
                    },
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
            text = data.get("message", {}).get("content", "").strip()
            logger.info("vlm_summary_complete video_path=%s chars=%s", video_path, len(text))
            return text or "The video contains notable activity, but a detailed VLM summary was unavailable."
        except Exception as exc:
            logger.warning("VLM video summary failed: %s", exc)
            return "The uploaded video contains notable activity, but the visual summary could not be generated."
        finally:
            for frame_path in frames:
                try:
                    frame_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self._cleanup_temp_dir(Path(video_path).parent / "vlm_frames")

    def _sample_frames(self, video_path: Path, max_frames: int) -> list[Path]:
        """Sample a handful of evenly spaced frames from the video."""

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return []
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            capture.release()
            return []
        indices = np.linspace(0, total_frames - 1, num=min(max_frames, total_frames), dtype=int)
        temp_dir = video_path.parent / "vlm_frames"
        temp_dir.mkdir(parents=True, exist_ok=True)
        sampled: list[Path] = []
        for index, frame_no in enumerate(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            if width > 768:
                new_width = 768
                new_height = int(height * (768 / width))
                frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
            frame_path = temp_dir / f"sample_{index:02d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            sampled.append(frame_path)
        capture.release()
        return sampled

    def _encode_image(self, frame_path: Path) -> str:
        """Encode an image file as base64 for Ollama."""

        return base64.b64encode(frame_path.read_bytes()).decode("utf-8")

    def _cleanup_temp_dir(self, temp_dir: Path) -> None:
        """Remove the temporary frame directory when empty."""

        try:
            if temp_dir.exists() and not list(temp_dir.iterdir()):
                temp_dir.rmdir()
        except Exception:
            pass
