"""Video event analysis pipeline for surveillance incidents."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import torch
except Exception:  # pragma: no cover - torch is expected on the GPU server
    torch = None

from models.event_schema import EventAnalysisResult, SurveillanceEvent
from services.event_tracking import make_tracked_detection
from services.ffmpeg_service import create_event_clip
from services.llama_vision import describe_event_frames
from storage.db import store_analysis_event, update_analysis_job
from utils.config import (
    ANALYSIS_BATCH_SIZE,
    ANALYSIS_CLIP_DIR,
    ANALYSIS_FRAME_STEP,
    EVENT_PADDING_SECONDS,
    CROWD_THRESHOLD,
    LOITERING_THRESHOLD,
    RUNNING_SPEED_THRESHOLD,
    YOLO_MODEL_PATH,
)

logger = logging.getLogger(__name__)

DEFAULT_ROI = [(0.15, 0.2), (0.85, 0.2), (0.85, 0.85), (0.15, 0.85)]


def _timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    whole_seconds = int(seconds)
    milliseconds = int(round((seconds - whole_seconds) * 1000))
    if milliseconds >= 1000:
        whole_seconds += 1
        milliseconds = 0
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    remaining_seconds = whole_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}.{milliseconds:03d}"


def _parse_timestamp(value: str) -> float:
    parts = value.split(":")
    if len(parts) != 3:
        return 0.0
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return float(hours * 3600 + minutes * 60 + seconds)


def _load_model() -> YOLO:
    model_path = YOLO_MODEL_PATH or "yolov8n.pt"
    try:
        return YOLO(model_path)
    except AttributeError as exc:
        if "C3k2" in str(exc):
            raise RuntimeError(
                "Your YOLO weights were saved with a newer Ultralytics architecture than the one installed here. "
                "Install the same Ultralytics version that was used to train/export the model, or re-export the model "
                "to ONNX/TensorRT/torchscript."
            ) from exc
        raise


def _runtime_device() -> tuple[str, bool]:
    if torch is not None and torch.cuda.is_available():
        return "cuda:0", True
    return "cpu", False


def _point_in_polygon(point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
    pts = np.array(polygon, dtype=np.float32)
    return cv2.pointPolygonTest(pts, point, False) >= 0


def _sample_frames(video_path: Path, start: float, end: float, sample_count: int = 12) -> List[Path]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_frame = max(0, int(start * fps))
    end_frame = min(total_frames - 1, int(end * fps))
    if end_frame <= start_frame:
        end_frame = min(total_frames - 1, start_frame + int(fps * 2))
    sample_indices = np.linspace(start_frame, end_frame, num=min(sample_count, max(1, end_frame - start_frame + 1)), dtype=int)
    frame_paths: List[Path] = []
    for index, frame_no in enumerate(sample_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
        ok, frame = capture.read()
        if not ok:
            continue
        out_path = ANALYSIS_CLIP_DIR / f"sample_{start_frame}_{index}.jpg"
        cv2.imwrite(str(out_path), frame)
        frame_paths.append(out_path)
    capture.release()
    return frame_paths


def _clip_event(video_path: Path, event_id: int, start: float, end: float) -> Path:
    clip_path = ANALYSIS_CLIP_DIR / f"event_{event_id:03d}.mp4"
    create_event_clip(video_path, clip_path, max(0.0, start - EVENT_PADDING_SECONDS), end + EVENT_PADDING_SECONDS)
    return clip_path


def analyze_video_events(
    video_id: str,
    filename: str,
    video_path: Path,
    on_progress: Callable[[str], None] | None = None,
) -> Dict:
    def progress(message: str) -> None:
        if on_progress:
            on_progress(message)
        logger.info(message)

    progress("Loading event analysis model")
    model = _load_model()
    tracker_cfg = "bytetrack.yaml"
    device, use_half = _runtime_device()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Unable to open video for analysis")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if total_frames else 0.0

    track_state: Dict[int, Dict] = {}
    event_records: List[SurveillanceEvent] = []
    event_id = 1
    frame_index = 0
    tracker_created = False

    progress("Beginning frame processing")
    progress("Stage: detecting people")
    while True:
        batch_frames: List[np.ndarray] = []
        batch_indices: List[int] = []
        for _ in range(ANALYSIS_BATCH_SIZE):
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % ANALYSIS_FRAME_STEP != 0:
                frame_index += 1
                continue
            batch_frames.append(frame)
            batch_indices.append(frame_index)
            frame_index += 1
        if not batch_frames:
            if capture.get(cv2.CAP_PROP_POS_FRAMES) >= total_frames:
                break
            continue

        for frame, frame_no in zip(batch_frames, batch_indices):
            try:
                results = model.track(
                    frame,
                    verbose=False,
                    persist=True,
                    tracker=tracker_cfg,
                    device=device,
                    half=use_half,
                    conf=0.25,
                    imgsz=640,
                )
            except Exception:
                results = model.track(
                    frame,
                    verbose=False,
                    persist=True,
                    tracker=tracker_cfg,
                    device=device,
                    half=use_half,
                    conf=0.25,
                    imgsz=640,
                )
            result = results[0]
            timestamp = frame_no / fps
            tracked_people = []
            for box in result.boxes:
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                if cls_id != 0:
                    continue
                xyxy = box.xyxy[0].tolist()
                box_tuple = tuple(map(float, xyxy))
                track_id = int(box.id[0]) if getattr(box, "id", None) is not None else -1
                confidence = float(box.conf[0]) if box.conf is not None else 0.0
                if track_id < 0:
                    track_id = len(track_state) + 1
                tracked_people.append(make_tracked_detection(track_id, box_tuple, confidence))

            person_count = len(tracked_people)
            if person_count > CROWD_THRESHOLD:
                if not event_records or event_records[-1].event != "Crowd Formation":
                    event_records.append(SurveillanceEvent(
                        event_id=event_id,
                        event="Crowd Formation",
                        start_time=_timestamp(timestamp),
                        end_time=_timestamp(timestamp + 1),
                        people_count=person_count,
                    ))
                    event_id += 1
                else:
                    event_records[-1].end_time = _timestamp(timestamp)
                    event_records[-1].people_count = max(event_records[-1].people_count or 0, person_count)

            for track in tracked_people:
                center_x = track.centroid[0] / frame.shape[1]
                center_y = track.centroid[1] / frame.shape[0]
                in_roi = _point_in_polygon((center_x, center_y), DEFAULT_ROI)
                state = track_state.setdefault(track.track_id, {
                    "roi_enter": None,
                    "loiter_start": None,
                    "running_start": None,
                    "previous_center": None,
                    "previous_timestamp": None,
                })
                if in_roi and state["roi_enter"] is None:
                    state["roi_enter"] = timestamp
                    state["loiter_start"] = timestamp
                    event_records.append(SurveillanceEvent(
                        event_id=event_id,
                        event="Restricted Area Intrusion",
                        start_time=_timestamp(timestamp),
                        end_time=_timestamp(timestamp + 1),
                        person_id=track.track_id,
                        confidence=max(0.85, min(0.99, track.confidence)),
                    ))
                    event_id += 1
                if in_roi and state["loiter_start"] is not None and timestamp - state["loiter_start"] >= LOITERING_THRESHOLD:
                    event_records.append(SurveillanceEvent(
                        event_id=event_id,
                        event="Loitering",
                        start_time=_timestamp(state["loiter_start"]),
                        end_time=_timestamp(timestamp),
                        person_id=track.track_id,
                        duration=int(timestamp - state["loiter_start"]),
                    ))
                    event_id += 1
                    state["loiter_start"] = None
                if state["previous_center"] is not None and state["previous_timestamp"] is not None:
                    elapsed = max(1e-6, timestamp - state["previous_timestamp"])
                    pixel_distance = math.dist(state["previous_center"], (center_x, center_y)) * max(frame.shape[0], frame.shape[1])
                    speed = pixel_distance / elapsed
                    if speed > RUNNING_SPEED_THRESHOLD:
                        if state["running_start"] is None:
                            state["running_start"] = timestamp
                    elif state["running_start"] is not None:
                        event_records.append(SurveillanceEvent(
                            event_id=event_id,
                            event="Running Activity",
                            start_time=_timestamp(state["running_start"]),
                            end_time=_timestamp(timestamp),
                            person_id=track.track_id,
                        ))
                        event_id += 1
                        state["running_start"] = None
                state["previous_center"] = (center_x, center_y)
                state["previous_timestamp"] = timestamp

            if frame_no % max(1, int(fps * 5)) == 0:
                progress(f"Processed frame {frame_no + 1}/{total_frames or '?'}")
                progress(f"Stage: detecting people ({frame_no + 1}/{total_frames or '?'})")

    capture.release()

    # Consolidate and enrich events with clips and descriptions.
    progress("Stage: building event clips")
    final_events: List[SurveillanceEvent] = []
    for event in event_records:
        start_seconds = 0.0
        end_seconds = 0.0
        try:
            start_seconds = _parse_timestamp(event.start_time)
            end_seconds = _parse_timestamp(event.end_time)
        except Exception:
            start_seconds = 0.0
            end_seconds = 0.0
        clip_path = _clip_event(video_path, event.event_id, start_seconds, end_seconds)
        progress(f"Stage: sampling frames for {event.event}")
        frame_paths = _sample_frames(video_path, start_seconds, end_seconds)
        progress(f"Stage: generating description for {event.event}")
        description = describe_event_frames(frame_paths[:16]) if frame_paths else "A surveillance event was detected."
        event.clip_path = f"/analysis-clips/{clip_path.name}"
        event.description = description
        final_events.append(event)
        store_analysis_event(video_id, event.to_dict())

    summary = f"Detected {len(final_events)} surveillance events across the video."
    result = EventAnalysisResult(
        video_id=video_id,
        filename=filename,
        status="completed",
        progress=["Analysis complete"],
        events=final_events,
        summary=summary,
    )
    update_analysis_job(video_id, "completed", summary=summary, result=result.to_dict())
    progress("Analysis complete")
    return result.to_dict()
