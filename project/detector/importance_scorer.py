"""Event importance scoring and Non-Maximum Suppression (NMS) for event pruning."""

import logging
import math
from pathlib import Path
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np

from configs import config

logger = logging.getLogger(__name__)

# Global YOLO cache to avoid reloading weights repeatedly
_YOLO_MODEL = None

def get_yolo_model():
    """Lazily load the YOLO model and cache it."""
    global _YOLO_MODEL
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL

    model_path = config.YOLO_MODEL_PATH
    if not model_path:
        model_path = "yolov8n.pt"  # Fallback to default yolov8n

    try:
        from ultralytics import YOLO
        logger.info("Loading YOLO model from: %s", model_path)
        _YOLO_MODEL = YOLO(model_path)
        return _YOLO_MODEL
    except Exception as exc:
        logger.error("Failed to load YOLO model: %s. Object scoring will use mock values.", exc)
        return None

def compute_temporal_iou(seg1: Tuple[float, float], seg2: Tuple[float, float]) -> float:
    """Compute 1D Temporal Intersection over Union (IoU) between two segments."""
    start1, end1 = seg1
    start2, end2 = seg2
    
    intersection_start = max(start1, start2)
    intersection_end = min(end1, end2)
    
    if intersection_end <= intersection_start:
        return 0.0
        
    intersection = intersection_end - intersection_start
    union = (end1 - start1) + (end2 - start2) - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)

def run_temporal_nms(scored_segments: List[Tuple[float, float, float]], iou_threshold: float = config.NMS_IOU_THRESHOLD) -> List[Tuple[float, float, float]]:
    """Apply Non-Maximum Suppression (NMS) to filter out highly overlapping event candidates."""
    # Sort segments by score in descending order
    sorted_segs = sorted(scored_segments, key=lambda x: x[2], reverse=True)
    kept_segs: List[Tuple[float, float, float]] = []

    while sorted_segs:
        current = sorted_segs.pop(0)
        kept_segs.append(current)
        
        # Filter remaining segments
        remaining = []
        for seg in sorted_segs:
            iou = compute_temporal_iou((current[0], current[1]), (seg[0], seg[1]))
            if iou < iou_threshold:
                remaining.append(seg)
        sorted_segs = remaining

    # Return kept segments sorted chronologically by start time
    return sorted(kept_segs, key=lambda x: x[0])

class ImportanceScorer:
    def __init__(self) -> None:
        self.yolo_model = get_yolo_model()

    def score_event(
        self,
        start_time: float,
        end_time: float,
        frame_info: List[Dict[str, Any]],
        embeddings: np.ndarray
    ) -> float:
        """Compute an importance score for an event window: motion_score + object_change_score + semantic_change_score."""
        duration = end_time - start_time
        if duration <= 0:
            return 0.0

        # Filter frames within the segment
        segment_frames = [f for f in frame_info if start_time <= f["timestamp"] <= end_time]
        if not segment_frames:
            return 0.0

        # Sample up to 8 frames uniformly for motion and object detection
        num_samples = min(8, len(segment_frames))
        sample_indices = np.linspace(0, len(segment_frames) - 1, num=num_samples, dtype=int)
        sampled_frames = [segment_frames[i] for i in sample_indices]

        # 1. Motion Score: Average pixel intensity difference between successive sampled frames
        motion_score = 0.0
        if len(sampled_frames) > 1:
            diffs = []
            prev_gray = None
            for f_info in sampled_frames:
                frame = cv2.imread(str(f_info["frame_path"]))
                if frame is None:
                    continue
                gray = cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    diffs.append(float(np.mean(diff)))
                prev_gray = gray
            if diffs:
                # Normalize mean difference (usually max is ~50-80, cap at 50 for normalization)
                motion_score = min(1.0, float(np.mean(diffs)) / 50.0)

        # 2. Object Change Score: Detect objects (specifically persons/objects) across sampled frames
        object_change_score = 0.0
        if self.yolo_model is not None:
            try:
                counts = []
                for f_info in sampled_frames:
                    frame = cv2.imread(str(f_info["frame_path"]))
                    if frame is None:
                        continue
                    # Run predictions
                    results = self.yolo_model.predict(frame, verbose=False, conf=config.TRACK_CONFIDENCE_THRESHOLD)
                    # Count instances (class 0 is person in COCO, but let's count all detections for general activity change)
                    counts.append(len(results[0].boxes))
                
                if counts:
                    mean_count = float(np.mean(counts))
                    max_count = float(np.max(counts))
                    min_count = float(np.min(counts))
                    delta = max_count - min_count
                    
                    # Score combines average presence + change activity
                    # Normalize: max score components capped
                    presence_score = min(0.5, mean_count * 0.1)
                    dynamics_score = min(0.5, delta * 0.15)
                    object_change_score = presence_score + dynamics_score
            except Exception as exc:
                logger.warning("Error running YOLO scoring: %s. Using default object score.", exc)
                object_change_score = 0.2

        # 3. Semantic Change Score: Cosine distance from embeddings corresponding to segment
        semantic_change_score = 0.0
        num_embeddings = len(embeddings)
        if num_embeddings > 0:
            # Map start_time and end_time to embedding indices
            # Since embeddings are extracted with stride over window, let's estimate indices
            fps = config.FPS
            stride = config.STRIDE_FRAMES
            window = config.WINDOW_SIZE_FRAMES
            
            # Start embedding index maps to start_time
            # Frame index = time * fps
            start_frame = start_time * fps
            end_frame = end_time * fps
            
            start_emb_idx = max(0, min(num_embeddings - 1, int((start_frame - window/2) / stride)))
            end_emb_idx = max(0, min(num_embeddings - 1, int((end_frame - window/2) / stride)))
            
            if start_emb_idx != end_emb_idx:
                emb_start = embeddings[start_emb_idx]
                emb_end = embeddings[end_emb_idx]
                
                norm1 = np.linalg.norm(emb_start)
                norm2 = np.linalg.norm(emb_end)
                if norm1 > 0 and norm2 > 0:
                    similarity = np.dot(emb_start, emb_end) / (norm1 * norm2)
                    semantic_change_score = float(1.0 - similarity)
                    # Normalize cosine distance (which is already 0 to 2) to 0 to 1
                    semantic_change_score = min(1.0, semantic_change_score / 2.0)

        total_score = motion_score + object_change_score + semantic_change_score
        logger.debug(
            "Segment %.1fs-%.1fs scored: motion=%.3f, object=%.3f, semantic=%.3f, total=%.3f",
            start_time, end_time, motion_score, object_change_score, semantic_change_score, total_score
        )
        return total_score

    def score_and_prune(
        self,
        candidate_segments: List[Tuple[float, float]],
        frame_info: List[Dict[str, Any]],
        embeddings: np.ndarray
    ) -> List[Tuple[float, float, float]]:
        """Scores all candidate segments and runs temporal NMS to yield the final event proposal list."""
        if not candidate_segments:
            return []

        scored = []
        for start_time, end_time in candidate_segments:
            score = self.score_event(start_time, end_time, frame_info, embeddings)
            scored.append((start_time, end_time, score))

        logger.info("Scored %d candidate segments. Running NMS...", len(scored))
        final_segments = run_temporal_nms(scored)
        logger.info("NMS complete. Kept %d segments.", len(final_segments))
        return final_segments
