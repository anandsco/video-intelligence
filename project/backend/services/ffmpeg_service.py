"""FFmpeg clip extraction for detected analysis events."""

from __future__ import annotations

import subprocess
from pathlib import Path


def create_event_clip(source_path: Path, output_path: Path, start_seconds: float, end_seconds: float, reencode: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.5, end_seconds - start_seconds)
    
    if reencode:
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            str(output_path),
        ]
    else:
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-c",
            "copy",
            str(output_path),
        ]
        
    try:
        subprocess.run(command, check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        fallback = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, start_seconds):.3f}",
            "-i",
            str(source_path),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            str(output_path),
        ]
        try:
            subprocess.run(fallback, check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        except Exception:
            pass

