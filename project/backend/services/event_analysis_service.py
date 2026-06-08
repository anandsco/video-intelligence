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


class CustomTracker:
    """A custom bounding box tracker using IoU and centroid distance fallback."""

    def __init__(self, iou_threshold: float = 0.15, max_lost_frames: int = 15, max_distance: float = 120.0):
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.max_distance = max_distance
        self.next_id = 1
        self.tracks: List[Dict] = []

    def _calculate_iou(self, box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
        x_min = max(box1[0], box2[0])
        y_min = max(box1[1], box2[1])
        x_max = min(box1[2], box2[2])
        y_max = min(box1[3], box2[3])

        if x_max <= x_min or y_max <= y_min:
            return 0.0

        intersection_area = (x_max - x_min) * (y_max - y_min)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union_area = area1 + area2 - intersection_area
        if union_area <= 0.0:
            return 0.0

        return float(intersection_area / union_area)

    def update(self, detections: List[Tuple[Tuple[float, float, float, float], float]]) -> List[Dict]:
        """Update tracks with new detections and return active tracks."""
        det_list = []
        for box, conf in detections:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            det_list.append({
                "box": box,
                "centroid": (cx, cy),
                "confidence": conf,
                "matched": False
            })

        # Step 1: Match by IoU
        iou_matches = []
        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(det_list):
                iou = self._calculate_iou(track["box"], det["box"])
                if iou >= self.iou_threshold:
                    iou_matches.append((iou, t_idx, d_idx))

        iou_matches.sort(key=lambda x: x[0], reverse=True)

        matched_tracks = set()
        matched_dets = set()

        for iou, t_idx, d_idx in iou_matches:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            track = self.tracks[t_idx]
            det = det_list[d_idx]
            track["box"] = det["box"]
            track["centroid"] = det["centroid"]
            track["confidence"] = det["confidence"]
            track["lost_count"] = 0
            det["matched"] = True
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

        # Step 2: Match by centroid distance fallback
        dist_matches = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in matched_tracks:
                continue
            for d_idx, det in enumerate(det_list):
                if det["matched"]:
                    continue
                dist = math.dist(track["centroid"], det["centroid"])
                if dist <= self.max_distance:
                    dist_matches.append((dist, t_idx, d_idx))

        dist_matches.sort(key=lambda x: x[0])

        for dist, t_idx, d_idx in dist_matches:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            track = self.tracks[t_idx]
            det = det_list[d_idx]
            track["box"] = det["box"]
            track["centroid"] = det["centroid"]
            track["confidence"] = det["confidence"]
            track["lost_count"] = 0
            det["matched"] = True
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

        # Step 3: Handle active and lost tracks
        active_this_frame = []
        keep_tracks = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in matched_tracks:
                keep_tracks.append(track)
                active_this_frame.append(track)
            else:
                track["lost_count"] += 1
                if track["lost_count"] <= self.max_lost_frames:
                    keep_tracks.append(track)

        # Step 4: Handle new detections
        for det in det_list:
            if not det["matched"]:
                new_track = {
                    "id": self.next_id,
                    "box": det["box"],
                    "centroid": det["centroid"],
                    "confidence": det["confidence"],
                    "lost_count": 0
                }
                self.next_id += 1
                keep_tracks.append(new_track)
                active_this_frame.append(new_track)

        self.tracks = keep_tracks
        return active_this_frame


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


def _get_color(track_id: int) -> Tuple[int, int, int]:
    palette = [
        (56, 56, 255),    # Coral Red
        (64, 159, 255),   # Orange
        (86, 205, 255),   # Yellow
        (192, 192, 75),   # Teal
        (235, 162, 54),   # Blue
        (255, 102, 153),  # Purple
        (132, 99, 255),   # Pink
        (60, 76, 231),    # Soft Red
        (113, 204, 46),   # Green
        (219, 152, 52),   # Sky Blue
        (182, 89, 155),   # Amethyst
        (15, 196, 241),   # Sun Yellow
        (34, 126, 230),   # Carrot
        (156, 188, 26),   # Turquoise
    ]
    return palette[(track_id - 1) % len(palette)]


def _clip_event(video_path: Path, event_id: int, start: float, end: float, video_id: str) -> Path:
    clip_path = ANALYSIS_CLIP_DIR / f"event_{event_id:03d}.mp4"
    annotated_video_path = ANALYSIS_CLIP_DIR / f"annotated_{video_id}.mp4"
    src_path = annotated_video_path if annotated_video_path.exists() else video_path
    reencode = (src_path == annotated_video_path)
    create_event_clip(src_path, clip_path, max(0.0, start - EVENT_PADDING_SECONDS), end + EVENT_PADDING_SECONDS, reencode=reencode)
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


def _calculate_overlap_pct(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    x_min = max(box1[0], box2[0])
    y_min = max(box1[1], box2[1])
    x_max = min(box1[2], box2[2])
    y_max = min(box1[3], box2[3])

    if x_max <= x_min or y_max <= y_min:
        return 0.0

    intersection_area = (x_max - x_min) * (y_max - y_min)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    if area1 <= 0.0 or area2 <= 0.0:
        return 0.0

    return float(max(intersection_area / area1, intersection_area / area2))


def _is_negated(text: str, keyword: str) -> bool:
    idx = text.lower().find(keyword.lower())
    if idx == -1:
        return False
    context = text[max(0, idx - 40):idx].lower()
    negations = ["no ", "not ", "none ", "never ", "without ", "neither ", "clear of ", "absence of "]
    return any(neg in context for neg in negations)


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
    device, use_half = _runtime_device()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Unable to open video for analysis")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if total_frames else 0.0

    track_state: Dict[int, Dict] = {}
    track_id_map: Dict[int, int] = {}
    overlap_state: Dict[Tuple[int, int], Dict] = {}
    overlap_records: List[Dict] = []
    event_records: List[SurveillanceEvent] = []
    event_id = 1
    frame_index = 0
    crowd_state = {"start": None, "last_seen": None, "peak": 0}
    tracker = CustomTracker(iou_threshold=0.15, max_lost_frames=15, max_distance=120.0)

    progress("Beginning frame processing")
    progress("Stage: detecting people")

    # Get width, height and initialize VideoWriter
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    annotated_video_path = ANALYSIS_CLIP_DIR / f"annotated_{video_id}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps, (width, height))

    active_tracks = []

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        timestamp = frame_index / fps
        is_step = (frame_index % ANALYSIS_FRAME_STEP == 0)

        if is_step:
            try:
                results = model.predict(
                    frame,
                    verbose=False,
                    device=device,
                    half=use_half,
                    conf=0.25,
                    imgsz=640,
                )
            except Exception:
                results = model.predict(
                    frame,
                    verbose=False,
                    device=device,
                    half=use_half,
                    conf=0.25,
                    imgsz=640,
                )
            result = results[0]
            
            # Extract detections for person class (0)
            detections = []
            for box in result.boxes:
                cls_id = int(box.cls[0]) if box.cls is not None else -1
                if cls_id != 0:
                    continue
                xyxy = box.xyxy[0].tolist()
                box_tuple = tuple(map(float, xyxy))
                confidence = float(box.conf[0]) if box.conf is not None else 0.0
                if confidence < TRACK_CONFIDENCE_THRESHOLD:
                    continue
                detections.append((box_tuple, confidence))
            
            # Update custom tracker
            active_tracks = tracker.update(detections)
            
            tracked_people = []
            for track in active_tracks:
                track_id = track["id"]
                if track_id not in track_id_map:
                    track_id_map[track_id] = len(track_id_map) + 1
                seq_id = track_id_map[track_id]
                
                tracked_people.append(make_tracked_detection(seq_id, track["box"], track["confidence"]))

            # Calculate bounding box overlaps in this frame to detect brawls or physical altercation
            active_overlaps = set()
            for i in range(len(tracked_people)):
                for j in range(i + 1, len(tracked_people)):
                    p1 = tracked_people[i]
                    p2 = tracked_people[j]
                    overlap = _calculate_overlap_pct(p1.box, p2.box)
                    if overlap > 0.30:
                        pair = (min(p1.track_id, p2.track_id), max(p1.track_id, p2.track_id))
                        active_overlaps.add(pair)
                        
                        overlap_records.append({
                            "timestamp": timestamp,
                            "person_1": p1.track_id,
                            "person_2": p2.track_id,
                            "overlap_pct": overlap
                        })
                        
                        state = overlap_state.setdefault(pair, {
                            "start_time": timestamp,
                            "last_seen": timestamp,
                            "peak_overlap": overlap,
                            "emitted": False
                        })
                        state["last_seen"] = timestamp
                        state["peak_overlap"] = max(state["peak_overlap"], overlap)

            # Check for ended overlaps and emit Physical Altercation events
            for pair, state in list(overlap_state.items()):
                if pair not in active_overlaps:
                    duration = state["last_seen"] - state["start_time"]
                    if duration >= 0.5 and not state["emitted"]:
                        event_id = _merge_event(
                            event_records,
                            "Physical Altercation",
                            state["start_time"],
                            event_id,
                            duration=max(0.5, duration),
                            person_id=f"{pair[0]} & Person {pair[1]}",
                            people_count=2
                        )
                        state["emitted"] = True
                    if timestamp - state["last_seen"] > 2.0:
                        overlap_state.pop(pair, None)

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
                    "running_start_center": None,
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
                    
                    # Start tracking immediately on high speed
                    if speed > RUNNING_SPEED_THRESHOLD and state.get("running_emitted") is None and state["seen_frames"] >= MIN_TRACK_FRAMES:
                        if state["running_start"] is None:
                            state["running_start"] = timestamp
                            state["running_start_center"] = state["previous_center"]
                    elif state["running_start"] is not None and speed <= RUNNING_SPEED_THRESHOLD:
                        duration = timestamp - state["running_start"]
                        displacement = 0.0
                        if state["running_start_center"] is not None:
                            displacement = math.dist(state["running_start_center"], current_center)
                        
                        # Only emit if speed was sustained and displacement exceeds 15px
                        if duration >= 0.5 and displacement >= 15.0:
                            event_id = _merge_event(
                                event_records,
                                "Running Activity",
                                state["running_start"],
                                event_id,
                                duration=max(0.5, duration),
                                person_id=track.track_id,
                            )
                            state["running_emitted"] = True
                        state["running_start"] = None
                        state["running_start_center"] = None
                state["previous_center"] = track.centroid
                state["previous_timestamp"] = timestamp

        # Annotate frame with bounding boxes and text labels
        for track in active_tracks:
            track_id = track["id"]
            seq_id = track_id_map.get(track_id, track_id)
            box = track["box"]
            color = _get_color(seq_id)
            
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            label = f"Person {seq_id}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            text_y = max(y1, 20)
            cv2.rectangle(frame, (x1, text_y - 20), (x1 + w, text_y), color, -1)
            cv2.putText(frame, label, (x1, text_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Write the annotated frame
        if video_writer is not None:
            video_writer.write(frame)

        if (frame_index + 1) % max(1, int(fps)) == 0:
            progress(f"Processed frame {frame_index + 1}/{total_frames or '?'}")
            progress(f"Stage: detecting people ({frame_index + 1}/{total_frames or '?'})")
            
        frame_index += 1

    capture.release()
    if video_writer is not None:
        video_writer.release()

    # Emit active overlaps at video end
    for pair, state in overlap_state.items():
        if not state["emitted"]:
            duration = state["last_seen"] - state["start_time"]
            if duration >= 0.5:
                event_id = _merge_event(
                    event_records,
                    "Physical Altercation",
                    state["start_time"],
                    event_id,
                    duration=max(0.5, duration),
                    person_id=f"{pair[0]} & Person {pair[1]}",
                    people_count=2
                )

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
            displacement = 0.0
            if state.get("running_start_center") is not None and state.get("previous_center") is not None:
                displacement = math.dist(state["running_start_center"], state["previous_center"])
            duration = (state.get("last_seen") or state["running_start"]) - state["running_start"]
            
            if duration >= 0.5 and displacement >= 15.0:
                event_id = _merge_event(
                    event_records,
                    "Running Activity",
                    state["running_start"],
                    event_id,
                    duration=max(0.5, duration),
                    person_id=track_id,
                )


    # Consolidate and enrich events with clips and descriptions.
    progress("Stage: building event clips")
    final_events: List[SurveillanceEvent] = []
    seen_people: Dict[int, Dict[str, str | float]] = {}
    
    gun_keywords = ["gun", "shoot", "firearm", "weapon", "pistol", "bullet", "rifle", "revolver", "muzzle", "recoil", "shot"]
    fight_keywords = ["brawl", "fight", "struggle", "assault", "physical fight", "punch", "attack", "altercation", "shove", "hitting"]
    bag_keywords = ["abandoned", "unattended", "left behind", "suspicious bag", "package"]

    for event in event_records:
        start_seconds = 0.0
        end_seconds = 0.0
        try:
            start_seconds = _parse_timestamp(event.start_time)
            end_seconds = _parse_timestamp(event.end_time)
        except Exception:
            start_seconds = 0.0
            end_seconds = 0.0
        clip_path = _clip_event(video_path, event.event_id, start_seconds, end_seconds, video_id)
        progress(f"Stage: sampling frames for {event.event}")
        frame_paths = _sample_frames(video_path, start_seconds, end_seconds)
        progress(f"Stage: generating description for {event.event}")
        vlm_desc = describe_event_frames(frame_paths[:12]) if frame_paths else ""
        duration = max(0.5, end_seconds - start_seconds)
        event.duration = int(round(duration))
        
        # Check overlap records during this event
        has_overlap = any(
            start_seconds <= r["timestamp"] <= end_seconds
            for r in overlap_records
        )
        
        # Scan VLM visual descriptions for threat and gun/brawl/bag keywords
        threat_detected = False
        threat_reason = ""
        vlm_lower = vlm_desc.lower()
        
        # Check gunshots (making sure they are not negated!)
        for kw in gun_keywords:
            if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                threat_detected = True
                threat_reason = f"Visual evidence of a firearm or shooting ({kw}) was reported."
                break
        
        # Check fights if not already triggered
        if not threat_detected:
            for kw in fight_keywords:
                if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                    threat_detected = True
                    threat_reason = f"Visual evidence of a physical struggle ({kw}) was reported."
                    break
                    
        # Check abandoned bags if not already triggered
        if not threat_detected:
            for kw in bag_keywords:
                if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                    threat_detected = True
                    threat_reason = f"Visual evidence of an unattended package or bag ({kw}) was reported."
                    break

        # Validate Physical Altercation events against VLM description
        if event.event == "Physical Altercation":
            has_fight_keywords = False
            if vlm_desc and "unavailable" not in vlm_desc.lower():
                for kw in fight_keywords:
                    if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                        has_fight_keywords = True
                        break
            
            # Discard false brawl alarms for sitting/talking/laughing people if VLM is online
            if vlm_desc and "unavailable" not in vlm_desc.lower() and not has_fight_keywords:
                progress(f"Discarding false Physical Altercation event {event.event_id} (confirmed talking/laughing by VLM)")
                continue

        if event.event == "Running Activity":
            detailed_desc = (
                f"Subject Person {event.person_id} was observed running. "
                f"The subject initiated rapid movement at {event.start_time}, sustaining the activity for {duration:.2f} seconds "
                f"until {event.end_time}. "
            )
            if vlm_desc and "unavailable" not in vlm_desc.lower() and "detected" not in vlm_desc.lower():
                detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
            else:
                detailed_desc += (
                    "Velocity calculations indicate that the tracking speed exceeded the normal walking baseline, "
                    "suggesting urgent movement, panic, or evasive behavior. "
                )
            if has_overlap:
                detailed_desc += "Multiple individuals were observed overlapping in close physical proximity, indicating potential crowding, contact, or a struggle. "
            if threat_detected:
                detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
        elif event.event == "Crowd Formation":
            detailed_desc = (
                f"A significant group assembly of approximately {event.people_count} individuals was detected gathering. "
                f"The crowd began forming at {event.start_time} and persisted until {event.end_time} "
                f"(total duration: {duration:.2f} seconds). "
            )
            if vlm_desc and "unavailable" not in vlm_desc.lower() and "detected" not in vlm_desc.lower():
                detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
            else:
                detailed_desc += (
                    "The localized density of pedestrians exceeded the safety baseline crowd threshold, "
                    "warranting security verification to ensure pathway access and monitor behavior. "
                )
            if has_overlap:
                detailed_desc += "High physical overlap indicates crowded congestion, collisions, or group altercation. "
            if threat_detected:
                detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
        elif event.event == "Physical Altercation":
            involved_str = f"Person {event.person_id}"
            if isinstance(event.person_id, str) and " & " in event.person_id:
                involved_str = f"Person {event.person_id}"
            else:
                involved_str = f"Person {event.person_id} and another subject"
                
            detailed_desc = (
                f"A physical altercation was detected involving {involved_str}. "
                f"Close contact and bounding box overlap began at {event.start_time} and lasted for {duration:.2f} seconds "
                f"until {event.end_time}. "
            )
            if vlm_desc and "unavailable" not in vlm_desc.lower() and "detected" not in vlm_desc.lower():
                detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
            else:
                detailed_desc += (
                    "The high spatial overlap between individual tracking bounding boxes suggests close physical contact, "
                    "crowding, or potential struggle/altercation in the scene. "
                )
            if threat_detected:
                detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
        else:
            if vlm_desc:
                detailed_desc = vlm_desc
            else:
                detailed_desc = f"A notable surveillance event ({event.event}) was detected in the video stream. "
            if has_overlap:
                detailed_desc += "Physical overlaps between individuals were noted during the event. "
            if threat_detected:
                detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "

        event.clip_path = f"/analysis-clips/{clip_path.name}"
        event.description = detailed_desc.strip()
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
