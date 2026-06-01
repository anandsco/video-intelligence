"""Central application configuration for local development."""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = BASE_DIR / "backend"
DATA_DIR = BACKEND_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
FRAME_DIR = DATA_DIR / "frames"

# API config
HOST = os.getenv("PI_SENSE_HOST", "127.0.0.1")
PORT = int(os.getenv("PI_SENSE_PORT", "5001"))
DEBUG = os.getenv("PI_SENSE_DEBUG", "true").lower() == "true"

# MongoDB config
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")

# Pipeline config
MAX_SAMPLE_FRAMES = int(os.getenv("MAX_SAMPLE_FRAMES", "30"))
FRAME_SAMPLING_STEP = int(os.getenv("FRAME_SAMPLING_STEP", "15"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2-vision")

# Clock OCR config
CLOCK_CROP_Y = float(os.getenv("CLOCK_CROP_Y", "0.10"))

# Ensure runtime paths exist before requests are processed.
for path in [DATA_DIR, UPLOAD_DIR, FRAME_DIR]:
    path.mkdir(parents=True, exist_ok=True)
