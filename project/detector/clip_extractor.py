"""FFmpeg-based video clip extraction with configurable temporal padding."""

import logging
import subprocess
from pathlib import Path
from configs import config

logger = logging.getLogger(__name__)

def extract_clip(
    video_path: Path,
    output_path: Path,
    start_seconds: float,
    end_seconds: float,
    video_duration: float
) -> Path:
    """Extract a video clip between start_seconds and end_seconds with context padding using FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Apply padding
    pad = config.EVENT_PADDING_SECONDS
    padded_start = max(0.0, start_seconds - pad)
    padded_end = min(video_duration, end_seconds + pad)
    
    duration = max(0.5, padded_end - padded_start)
    
    logger.info(
        "Extracting clip: %.3fs to %.3fs (padded: %.3fs to %.3fs, duration: %.3fs) from %s",
        start_seconds, end_seconds, padded_start, padded_end, duration, video_path.name
    )

    # We use libx264 and aac re-encoding to ensure accurate start frames and web compatibility
    command = [
        "ffmpeg",
        "-y",
        "-ss", f"{padded_start:.3f}",
        "-i", str(video_path),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-c:a", "aac",
        "-pix_fmt", "yuv420p",  # Web compatibility
        str(output_path)
    ]

    try:
        # Run ffmpeg with timeout and stdin=DEVNULL to prevent freezing
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=60
        )
        logger.info("Successfully extracted clip to: %s", output_path)
    except subprocess.TimeoutExpired as exc:
        logger.error("FFmpeg clip extraction timed out: %s", exc)
        raise RuntimeError(f"FFmpeg timed out extracting clip for segment {start_seconds}-{end_seconds}") from exc
    except subprocess.CalledProcessError as exc:
        stderr_msg = exc.stderr.decode("utf-8", errors="replace")
        logger.error("FFmpeg clip extraction failed with error: %s", stderr_msg)
        
        # Attempt copy-based cut fallback if re-encoding failed
        logger.warning("Attempting copy-based fast cut fallback...")
        fallback_command = [
            "ffmpeg",
            "-y",
            "-ss", f"{padded_start:.3f}",
            "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-c", "copy",
            str(output_path)
        ]
        try:
            subprocess.run(
                fallback_command,
                check=True,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=30
            )
            logger.info("Successfully extracted clip using copy fallback to: %s", output_path)
        except Exception as fallback_exc:
            logger.critical("FFmpeg copy fallback also failed: %s", fallback_exc)
            raise RuntimeError(f"FFmpeg failed to extract clip: {stderr_msg}") from fallback_exc

    return output_path
