"""VLM-based dense captioning using sampled frames from event clips."""

import base64
import json
import logging
from pathlib import Path
from typing import List
import cv2
import numpy as np
import requests

from configs import config

logger = logging.getLogger(__name__)

def encode_image(image_path: Path) -> str:
    """Encode image to base64 string."""
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")

class VLMCaptioner:
    def __init__(self) -> None:
        self.ollama_url = config.OLLAMA_URL
        self.model = config.OLLAMA_MODEL
        self.timeout = config.VLM_TIMEOUT_SEC

    def _sample_frames_from_clip(self, clip_path: Path, num_samples: int = 8) -> List[Path]:
        """Sample num_samples frames uniformly from the video clip, resize them, and save to disk."""
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            logger.error("Failed to open clip for frame sampling: %s", clip_path)
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            cap.release()
            return []

        # Generate indices uniformly
        num_samples = min(num_samples, total_frames)
        indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
        
        sampled_paths = []
        # Create temp folder for frames if it doesn't exist
        temp_dir = clip_path.parent / "temp_frames"
        temp_dir.mkdir(parents=True, exist_ok=True)

        for i, idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Downsample frame size to speed up VLM processing and decrease memory usage
            h, w = frame.shape[:2]
            if w > 640:
                new_w = 640
                new_h = int(h * (640 / w))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            frame_path = temp_dir / f"{clip_path.stem}_frame_{i:02d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            sampled_paths.append(frame_path)

        cap.release()
        return sampled_paths

    def generate_caption(self, clip_path: Path) -> str:
        """Sample frames from clip and generate a dense description using Llama 3.2 Vision."""
        # 1. Sample frames
        frame_paths = self._sample_frames_from_clip(clip_path, num_samples=8)
        if not frame_paths:
            logger.warning("No frames could be sampled from clip: %s. Using default description.", clip_path)
            return "Surveillance event detected."

        prompt = (
            "You are a professional CCTV security analyst. "
            "Analyze this chronological sequence of frames from a recorded event. "
            "Describe the key activity, suspicious behavior, or event happening in the video clip in one detailed, concise sentence. "
            "Focus on actions, objects, or interactions without speculating about motives."
        )

        try:
            # First try calling with all sampled frames
            logger.info("Calling Ollama Vision VLM with %d frames...", len(frame_paths))
            caption = self._call_ollama_api(frame_paths, prompt)
            if caption:
                return caption
        except Exception as exc:
            logger.warning("VLM call with multiple frames failed: %s. Attempting fallback...", exc)
            
            # Fallback to a single middle frame if multi-image context limit was hit or failed
            if len(frame_paths) >= 2:
                mid_frame = frame_paths[len(frame_paths) // 2]
                try:
                    logger.info("Fallback: Calling Ollama Vision VLM with a single middle frame...")
                    caption = self._call_ollama_api([mid_frame], prompt)
                    if caption:
                        return caption
                except Exception as fallback_exc:
                    logger.error("VLM single frame fallback also failed: %s", fallback_exc)

        finally:
            # Always clean up temporary frames
            for p in frame_paths:
                try:
                    p.unlink(missing_ok=True)
                except Exception as cleanup_exc:
                    logger.debug("Failed to delete temp frame %s: %s", p, cleanup_exc)
            try:
                # Remove temp directory if empty
                temp_dir = clip_path.parent / "temp_frames"
                if temp_dir.exists() and not list(temp_dir.iterdir()):
                    temp_dir.rmdir()
            except Exception:
                pass

        return "Notable security activity detected."

    def _call_ollama_api(self, frame_paths: List[Path], prompt: str) -> str:
        """Helper to invoke Ollama's chat API."""
        images_base64 = [encode_image(p) for p in frame_paths]
        
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": images_base64
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        }

        try:
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", "").strip()
        except requests.exceptions.RequestException as exc:
            logger.error("Ollama API request failed: %s", exc)
            raise
