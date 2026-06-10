"""Centralized configuration settings for the video analysis pipeline."""

import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Directories
UPLOAD_DIR = BASE_DIR / "project" / "uploads"
CLIPS_DIR = BASE_DIR / "project" / "clips"
OUTPUTS_DIR = BASE_DIR / "project" / "outputs"
MODELS_DIR = BASE_DIR / "project" / "models"

for directory in [UPLOAD_DIR, CLIPS_DIR, OUTPUTS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Processing Config
FPS = int(os.getenv("PIPELINE_FPS", "2"))
WINDOW_SIZE_FRAMES = int(os.getenv("WINDOW_SIZE_FRAMES", "16"))
STRIDE_FRAMES = int(os.getenv("STRIDE_FRAMES", "8"))

# Thresholds for Event Detection
MOTION_SPIKE_THRESHOLD = float(os.getenv("MOTION_SPIKE_THRESHOLD", "15.0"))
SEMANTIC_SHIFT_THRESHOLD = float(os.getenv("SEMANTIC_SHIFT_THRESHOLD", "0.45"))
SHOT_BOUNDARY_THRESHOLD = float(os.getenv("SHOT_BOUNDARY_THRESHOLD", "0.6"))
MIN_EVENT_DURATION_SEC = float(os.getenv("MIN_EVENT_DURATION_SEC", "3.0"))
EVENT_PADDING_SECONDS = float(os.getenv("EVENT_PADDING_SECONDS", "1.5"))

# NMS Suppression Threshold
NMS_IOU_THRESHOLD = float(os.getenv("NMS_IOU_THRESHOLD", "0.4"))

# VLM Details
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2-vision")
VLM_TIMEOUT_SEC = int(os.getenv("VLM_TIMEOUT_SEC", "30"))

# YOLO Configuration
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "")
TRACK_CONFIDENCE_THRESHOLD = 0.25
