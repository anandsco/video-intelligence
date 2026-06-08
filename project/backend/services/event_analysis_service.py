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
    MIN_TRACK_FRAMES,
    RUNNING_SPEED_THRESHOLD,
    TRACK_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_PATH,
)

logger = logging.getLogger(__name__)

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


def _build_summary(events: List[SurveillanceEvent], persons: List[Dict[str, str | float]]) -> str:
    if not events:
        return "No major incident was detected in the video."

    event_types = [event.event for event in events]
    crowd_count = max((event.people_count or 0) for event in events if event.event == "Crowd Formation") if any(event.event == "Crowd Formation" for event in events) else 0
    running_count = sum(1 for event in events if event.event == "Running Activity")
    unique_people = len(persons)

    if crowd_count and running_count:
        return f"A crowd formed in the scene, and running activity was detected during the same clip."
    if crowd_count:
        return f"A crowd formed in the scene, peaking at about {crowd_count} people."
    if running_count:
        return f"Running activity was detected in the clip."
    if unique_people:
        return f"{unique_people} person{'s' if unique_people != 1 else ''} were tracked in the clip."

    return f"Events detected: {', '.join(sorted(set(event_types)))}."


def _merge_event(event_records: List[SurveillanceEvent], event_name: str, timestamp: float, event_id: int, *, duration: float = 1.0, person_id: int | None = None, people_count: int | None = None, merge_gap: float = 1.5) -> int:
    last_event = next((event for event in reversed(event_records) if event.event == event_name and event.person_id == person_id), None)
    if last_event and _parse_timestamp(last_event.end_time) >= timestamp - merge_gap:
        last_event.end_time = _timestamp(max(timestamp, _parse_timestamp(last_event.end_time)))
        if people_count is not None:
            last_event.people_count = max(last_event.people_count or 0, people_count)
        return event_id

    event_records.append(SurveillanceEvent(
        event_id=event_id,
        event=event_name,
        start_time=_timestamp(timestamp),
        end_time=_timestamp(timestamp + duration),
        person_id=person_id,
        people_count=people_count,
    ))
    return event_id + 1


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
    crowd_state = {"start": None, "last_seen": None, "peak": 0}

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
                if confidence < TRACK_CONFIDENCE_THRESHOLD:
                    continue
                if track_id < 0:
                    track_id = len(track_state) + 1
                tracked_people.append(make_tracked_detection(track_id, box_tuple, confidence))

            person_count = len(tracked_people)
            if person_count > CROWD_THRESHOLD:
                if crowd_state["start"] is None:
                    crowd_state["start"] = timestamp
                    crowd_state["peak"] = person_count
                crowd_state["last_seen"] = timestamp
                crowd_state["peak"] = max(crowd_state["peak"], person_count)
            elif crowd_state["start"] is not None:
                if crowd_state["last_seen"] is not None and timestamp - crowd_state["last_seen"] <= 2.0:
                    crowd_state["last_seen"] = timestamp
                else:
                    if crowd_state["last_seen"] is not None and crowd_state["peak"] >= CROWD_THRESHOLD + 1:
                        event_id = _merge_event(
                            event_records,
                            "Crowd Formation",
                            crowd_state["start"],
                            event_id,
                            duration=max(1.0, crowd_state["last_seen"] - crowd_state["start"]),
                            people_count=crowd_state["peak"],
                        )
                    crowd_state = {"start": None, "last_seen": None, "peak": 0}

            for track in tracked_people:
                state = track_state.setdefault(track.track_id, {
                    "running_start": None,
                    "previous_center": None,
                    "previous_timestamp": None,
                    "seen_frames": 0,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "running_emitted": None,
                })
                state["seen_frames"] += 1
                state["last_seen"] = timestamp
                if state["previous_center"] is not None and state["previous_timestamp"] is not None:
                    elapsed = max(1e-6, timestamp - state["previous_timestamp"])
                    current_center = track.centroid
                    pixel_distance = math.dist(state["previous_center"], current_center)
                    speed = pixel_distance / elapsed
                    if speed > RUNNING_SPEED_THRESHOLD and state.get("running_emitted") is None and state["seen_frames"] >= MIN_TRACK_FRAMES:
                        if state["running_start"] is None:
                            state["running_start"] = timestamp
                    elif state["running_start"] is not None and speed <= RUNNING_SPEED_THRESHOLD:
                        if timestamp - state["running_start"] >= 0.5:
                            event_id = _merge_event(
                                event_records,
                                "Running Activity",
                                state["running_start"],
                                event_id,
                                duration=max(0.5, timestamp - state["running_start"]),
                                person_id=track.track_id,
                            )
                            state["running_emitted"] = True
                        state["running_start"] = None
                state["previous_center"] = track.centroid
                state["previous_timestamp"] = timestamp

            if frame_no % max(1, int(fps)) == 0:
                progress(f"Processed frame {frame_no + 1}/{total_frames or '?'}")
                progress(f"Stage: detecting people ({frame_no + 1}/{total_frames or '?'})")

    capture.release()

    if crowd_state["start"] is not None and crowd_state["last_seen"] is not None and crowd_state["peak"] >= CROWD_THRESHOLD + 1:
        event_id = _merge_event(
            event_records,
            "Crowd Formation",
            crowd_state["start"],
            event_id,
            duration=max(1.0, crowd_state["last_seen"] - crowd_state["start"]),
            people_count=crowd_state["peak"],
        )

    for track_id, state in track_state.items():
        if state.get("running_start") is not None and state.get("running_emitted") is None:
            event_id = _merge_event(
                event_records,
                "Running Activity",
                state["running_start"],
                event_id,
                duration=max(0.5, (state.get("last_seen") or state["running_start"]) - state["running_start"]),
                person_id=track_id,
            )

    # Consolidate and enrich events with clips and descriptions.
    progress("Stage: building event clips")
    final_events: List[SurveillanceEvent] = []
    seen_people: Dict[int, Dict[str, str | float]] = {}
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
        vlm_desc = describe_event_frames(frame_paths[:12]) if frame_paths else ""
        duration = max(0.5, end_seconds - start_seconds)
        event.duration = int(round(duration))
        
        if event.event == "Running Activity":
            detailed_desc = (
                f"Subject Person {event.person_id} was observed running. "
                f"The subject initiated rapid movement at {event.start_time}, sustaining the activity for {duration:.2f} seconds "
                f"until {event.end_time}. "
            )
            if vlm_desc and "unavailable" not in vlm_desc.lower() and "detected" not in vlm_desc.lower():
                detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()}"
            else:
                detailed_desc += (
                    "Velocity calculations indicate that the tracking speed exceeded the normal walking baseline, "
                    "suggesting urgent movement, panic, or evasive behavior."
                )
        elif event.event == "Crowd Formation":
            detailed_desc = (
                f"A significant group assembly of approximately {event.people_count} individuals was detected gathering. "
                f"The crowd began forming at {event.start_time} and persisted until {event.end_time} "
                f"(total duration: {duration:.2f} seconds). "
            )
            if vlm_desc and "unavailable" not in vlm_desc.lower() and "detected" not in vlm_desc.lower():
                detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()}"
            else:
                detailed_desc += (
                    "The localized density of pedestrians exceeded the safety baseline crowd threshold, "
                    "warranting security verification to ensure pathway access and monitor behavior."
                )
        else:
            if vlm_desc:
                detailed_desc = vlm_desc
            else:
                detailed_desc = f"A notable surveillance event ({event.event}) was detected in the video stream."

        event.clip_path = f"/analysis-clips/{clip_path.name}"
        event.description = detailed_desc
        final_events.append(event)
        store_analysis_event(video_id, event.to_dict())
        if event.person_id is not None:
            seen_people.setdefault(event.person_id, {
                "person_id": event.person_id,
                "label": f"Person {event.person_id}",
                "start_time": event.start_time,
                "end_time": event.end_time,
            })
            seen_people[event.person_id]["end_time"] = event.end_time

    persons = list(seen_people.values())
    summary = _build_summary(final_events, persons)
    result = EventAnalysisResult(
        video_id=video_id,
        filename=filename,
        status="completed",
        progress=["Analysis complete"],
        events=final_events,
        summary=summary,
    )
    result_dict = result.to_dict()
    result_dict["persons"] = persons
    result_dict["summary"] = summary
    update_analysis_job(video_id, "completed", summary=summary, result=result_dict)
    progress("Analysis complete")
    return result_dict
