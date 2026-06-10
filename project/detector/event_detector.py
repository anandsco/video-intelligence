"""Frame extraction and event candidate proposal detection based on motion, semantic, and shot boundary triggers."""

import logging
import math
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from configs import config
from detector.feature_extractor import VideoFeatureExtractor

logger = logging.getLogger(__name__)


def extract_frames(video_path: Path, output_dir: Path, target_fps: int = config.FPS) -> List[Dict]:
    """Extract frames from video at a target FPS and save them to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        logger.error("Failed to open video path: %s", video_path)
        return []

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_interval = max(1, round(fps / target_fps))

    frame_info_list = []
    frame_idx = 0
    saved_count = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / fps
            frame_path = output_dir / f"frame_{saved_count:05d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_info_list.append({
                "frame_id": saved_count,
                "timestamp": timestamp,
                "frame_path": frame_path
            })
            saved_count += 1

        frame_idx += 1

    capture.release()
    logger.info("Extracted %d frames from %s at %d FPS.", saved_count, video_path.name, target_fps)
    return frame_info_list


def compute_cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine distance (1 - cosine_similarity) between two vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    similarity = np.dot(v1, v2) / (norm1 * norm2)
    return float(1.0 - similarity)


def detect_candidate_events(
    frame_info: List[Dict],
    embeddings: np.ndarray,
    window_size: int = config.WINDOW_SIZE_FRAMES,
    stride: int = config.STRIDE_FRAMES
) -> List[Tuple[float, float]]:
    """Detect raw candidate event segments using motion, shot boundaries, and semantic shifts."""
    num_frames = len(frame_info)
    if num_frames < 2:
        return []

    # 1. Compute frame difference motion & color change
    motion_scores = [0.0] * num_frames
    shot_scores = [0.0] * num_frames
    
    prev_gray = None
    prev_hist = None

    for idx, info in enumerate(frame_info):
        frame = cv2.imread(str(info["frame_path"]))
        if frame is None:
            continue
        
        # Resize for speed
        resized = cv2.resize(frame, (256, 256))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # Histogram for shot boundary detection
        hist = cv2.calcHist([resized], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        hist = hist.flatten()

        if prev_gray is not None:
            # Motion score: Mean Squared Difference of pixel intensities
            diff = cv2.absdiff(gray, prev_gray)
            motion_scores[idx] = float(np.mean(diff ** 2))
            
            # Shot boundary score: Histogram correlation change
            corr = cv2.compareHist(hist, prev_hist, cv2.HISTCMP_CORREL)
            shot_scores[idx] = float(1.0 - corr)

        prev_gray = gray
        prev_hist = hist

    # 2. Compute semantic shift from window embeddings
    num_embeddings = len(embeddings)
    semantic_shifts = [0.0] * num_frames
    
    if num_embeddings > 1:
        for i in range(num_embeddings - 1):
            dist = compute_cosine_distance(embeddings[i], embeddings[i+1])
            # Map embedding index back to approximate frame/timestamp
            approx_frame_idx = i * stride + (window_size // 2)
            if approx_frame_idx < num_frames:
                semantic_shifts[approx_frame_idx] = dist

    # Normalize scores for thresholding
    max_motion = max(motion_scores) + 1e-6
    max_shot = max(shot_scores) + 1e-6
    
    normalized_motion = [m / max_motion for m in motion_scores]

    # 3. Detect candidate trigger frames
    candidate_indices = []
    for idx in range(num_frames):
        is_motion = normalized_motion[idx] > (config.MOTION_SPIKE_THRESHOLD / 100.0)
        is_shot = shot_scores[idx] > config.SHOT_BOUNDARY_THRESHOLD
        is_semantic = semantic_shifts[idx] > config.SEMANTIC_SHIFT_THRESHOLD
        
        if is_motion or is_shot or is_semantic:
            candidate_indices.append(idx)

    # 4. Group candidate frames into contiguous temporal segments
    if not candidate_indices:
        return []

    segments: List[Tuple[float, float]] = []
    start_idx = candidate_indices[0]
    prev_idx = candidate_indices[0]
    
    # Max gap allowed between frames to merge into the same segment (e.g. 5 seconds)
    max_gap_frames = int(5 * config.FPS)

    for idx in candidate_indices[1:]:
        if idx - prev_idx <= max_gap_frames:
            prev_idx = idx
        else:
            start_time = frame_info[start_idx]["timestamp"]
            end_time = frame_info[prev_idx]["timestamp"]
            segments.append((start_time, end_time))
            start_idx = idx
            prev_idx = idx
            
    # Add final segment
    start_time = frame_info[start_idx]["timestamp"]
    end_time = frame_info[prev_idx]["timestamp"]
    segments.append((start_time, end_time))

    # 5. Merge overlapping segments and filter duration
    merged_segments = []
    if segments:
        segments.sort(key=lambda x: x[0])
        curr_start, curr_end = segments[0]
        
        for nxt_start, nxt_end in segments[1:]:
            if nxt_start <= curr_end + 1.0: # 1 second overlap margin
                curr_end = max(curr_end, nxt_end)
            else:
                if (curr_end - curr_start) >= config.MIN_EVENT_DURATION_SEC:
                    merged_segments.append((curr_start, curr_end))
                curr_start, curr_end = nxt_start, nxt_end
        
        if (curr_end - curr_start) >= config.MIN_EVENT_DURATION_SEC:
            merged_segments.append((curr_start, curr_end))

    logger.info("Detected %d candidate event segments.", len(merged_segments))
    return merged_segments
