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
from services.llama_vision import describe_event_frames, detect_events_from_video, ALTERCATION_PROMPT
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
        # Resize to max width 768 to optimize network payload and speed up Ollama VLM processing
        h, w = frame.shape[:2]
        if w > 768:
            new_w = 768
            new_h = int(h * (768 / w))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        out_path = ANALYSIS_CLIP_DIR / f"sample_{start_frame}_{index}.jpg"
        cv2.imwrite(str(out_path), frame)
        frame_paths.append(out_path)
    capture.release()
    return frame_paths


def _sample_full_video_frames(video_path: Path, max_samples: int = 20) -> List[Path]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        capture.release()
        return []
    num_samples = min(max_samples, total_frames)
    frame_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
    frame_paths: List[Path] = []
    for i, frame_no in enumerate(frame_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
        ok, frame = capture.read()
        if not ok:
            continue
        timestamp_sec = frame_no / fps
        time_text = _timestamp(timestamp_sec).split(".")[0]
        (w, h) = cv2.getTextSize(time_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(frame, (10, 10), (15 + w, 25 + h), (0, 0, 0), -1)
        cv2.putText(frame, time_text, (12, 18 + h), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        # Resize to max width 768 to optimize network payload and speed up Ollama VLM processing
        h_f, w_f = frame.shape[:2]
        if w_f > 768:
            new_w = 768
            new_h = int(h_f * (768 / w_f))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        out_path = ANALYSIS_CLIP_DIR / f"full_sample_{frame_no}_{i}.jpg"
        cv2.imwrite(str(out_path), frame)
        frame_paths.append(out_path)
    capture.release()
    return frame_paths


def _track_and_clip_segment(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    event_id: int,
    video_id: str,
    model,
    device,
    use_half
) -> Tuple[Path, List[int]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None, []
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    start_sec = max(0.0, start_sec - EVENT_PADDING_SECONDS)
    end_sec = min(total_frames / fps, end_sec + EVENT_PADDING_SECONDS)
    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    temp_segment_path = ANALYSIS_CLIP_DIR / f"temp_segment_{video_id}_{event_id}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(str(temp_segment_path), fourcc, fps, (width, height))
    segment_tracker = CustomTracker(iou_threshold=0.15, max_lost_frames=15, max_distance=350.0)
    track_id_map: Dict[int, int] = {}
    involved_person_ids = set()
    frame_index = start_frame
    active_tracks = []
    while frame_index <= end_frame:
        ok, frame = capture.read()
        if not ok:
            break
        # Speed optimization: Run YOLO object detection on every 3rd frame, persist tracks on intermediate frames
        if (frame_index - start_frame) % 3 == 0 or not active_tracks:
            try:
                results = model.predict(frame, verbose=False, device=device, half=use_half, conf=0.25, imgsz=640)
            except Exception:
                results = model.predict(frame, verbose=False, device=device, half=use_half, conf=0.25, imgsz=640)
            result = results[0]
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
            active_tracks = segment_tracker.update(detections)
        for track in active_tracks:
            track_id = track["id"]
            if track_id not in track_id_map:
                track_id_map[track_id] = len(track_id_map) + 1
            seq_id = track_id_map[track_id]
            involved_person_ids.add(seq_id)
            box = track["box"]
            color = _get_color(seq_id)
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"Person {seq_id}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            text_y = max(y1, 20)
            cv2.rectangle(frame, (x1, text_y - 20), (x1 + w, text_y), color, -1)
            cv2.putText(frame, label, (x1, text_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        video_writer.write(frame)
        frame_index += 1
    capture.release()
    if video_writer is not None:
        video_writer.release()
    clip_path = ANALYSIS_CLIP_DIR / f"event_{event_id:03d}.mp4"
    duration = max(0.5, (end_frame - start_frame) / fps)
    create_event_clip(temp_segment_path, clip_path, 0.0, duration, reencode=True)
    try:
        temp_segment_path.unlink(missing_ok=True)
    except Exception:
        pass
    return clip_path, sorted(list(involved_person_ids))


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


def _merge_duplicate_events(events: List[SurveillanceEvent], max_gap_sec: float = 8.0) -> List[SurveillanceEvent]:
    if not events:
        return []
        
    sorted_events = sorted(events, key=lambda e: _parse_timestamp(e.start_time))
    merged: List[SurveillanceEvent] = []
    
    for evt in sorted_events:
        if not merged:
            merged.append(evt)
            continue
            
        parent = None
        for prev in reversed(merged):
            # Check if event types are similar or identical
            same_type = (prev.event == evt.event)
            # Check if both are fight/altercation related
            fight_kws = ["fight", "altercation", "struggle", "brawl", "assault", "clash", "shoving", "hitting"]
            is_prev_fight = any(kw in (prev.event or "").lower() or kw in (prev.description or "").lower() for kw in fight_kws)
            is_evt_fight = any(kw in (evt.event or "").lower() or kw in (evt.description or "").lower() for kw in fight_kws)
            both_fight = is_prev_fight and is_evt_fight
            
            # Check if descriptions are highly similar
            desc_similar = False
            if prev.description and evt.description:
                d1 = prev.description.strip().lower()
                d2 = evt.description.strip().lower()
                desc_similar = (d1 == d2 or d1 in d2 or d2 in d1 or d1[:25] == d2[:25])
            
            if same_type or both_fight or desc_similar:
                prev_end = _parse_timestamp(prev.end_time)
                evt_start = _parse_timestamp(evt.start_time)
                # Use a larger gap limit (12s) if both are fight events to stitch them together
                gap_limit = 12.0 if both_fight else max_gap_sec
                if evt_start <= prev_end + gap_limit or desc_similar:
                    parent = prev
                    break
                    
        if parent:
            p_start = _parse_timestamp(parent.start_time)
            p_end = _parse_timestamp(parent.end_time)
            e_start = _parse_timestamp(evt.start_time)
            e_end = _parse_timestamp(evt.end_time)
            
            parent.start_time = _timestamp(min(p_start, e_start))
            parent.end_time = _timestamp(max(p_end, e_end))
            parent.duration = int(round(max(0.5, max(p_end, e_end) - min(p_start, e_start))))
            
            if not parent.description or "unavailable" in parent.description.lower():
                parent.description = evt.description
            elif evt.description and "unavailable" not in evt.description.lower() and evt.description not in parent.description:
                # Deduplicate substrings during merge
                if evt.description[:20] not in parent.description:
                    parent.description = f"{parent.description} {evt.description}"
                
            if parent.person_id and evt.person_id:
                p_ids = set(str(parent.person_id).replace(" & Person ", " & ").split(" & "))
                e_ids = set(str(evt.person_id).replace(" & Person ", " & ").split(" & "))
                all_ids = sorted([x.strip() for x in p_ids.union(e_ids) if x.strip()])
                if all_ids:
                    if len(all_ids) > 1:
                        parent.person_id = f"{all_ids[0]} & Person " + " & Person ".join(str(x) for x in all_ids[1:])
                    else:
                        parent.person_id = all_ids[0]
            elif evt.person_id:
                parent.person_id = evt.person_id
                
            parent.people_count = max(parent.people_count or 0, evt.people_count or 0)
        else:
            merged.append(evt)
            
    for idx, evt in enumerate(merged):
        evt.event_id = idx + 1
        
    return merged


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
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    capture.release()

    temp_events: List[SurveillanceEvent] = []
    event_id = 1

    # 1. VLM-First Event Detection
    progress("Stage: sampling full video frames for VLM analysis")
    sampled_frames = _sample_full_video_frames(video_path, max_samples=20)
    
    vlm_events = []
    if sampled_frames:
        progress("Stage: sending frames to Llama Vision for event detection")
        vlm_events = detect_events_from_video(sampled_frames)
        # Clean up sampled frames
        for f in sampled_frames:
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
                
    # If VLM successfully detected events, process them in an Event-First manner
    if vlm_events:
        progress(f"Llama Vision detected {len(vlm_events)} events. Starting targeted tracking...")
        for raw_evt in vlm_events:
            evt_name = raw_evt.get("event") or "Notable Event"
            start_str = raw_evt.get("start_time") or "00:00:00"
            end_str = raw_evt.get("end_time") or "00:00:00"
            evt_desc = raw_evt.get("description") or "A security event was detected."
            
            try:
                start_sec = _parse_timestamp(start_str)
                end_sec = _parse_timestamp(end_str)
            except Exception:
                start_sec = 0.0
                end_sec = duration_sec
                
            if start_sec >= end_sec:
                end_sec = min(duration_sec, start_sec + 2.0)
                
            progress(f"Stage: tracking people for event {event_id} ({evt_name} at {start_str} - {end_str})")
            
            # Run YOLO/tracking during the event time window
            clip_path, involved_ids = _track_and_clip_segment(
                video_path, start_sec, end_sec, event_id, video_id, model, device, use_half
            )
            
            if not clip_path:
                continue
                
            # Format combined person_id string
            person_id_str = None
            if involved_ids:
                if len(involved_ids) > 1:
                    person_id_str = f"{involved_ids[0]} & Person " + " & Person ".join(str(x) for x in involved_ids[1:])
                else:
                    person_id_str = involved_ids[0]

            if evt_name == "Physical Altercation":
                duration = max(0.5, end_sec - start_sec)
                frame_paths = _sample_frames(clip_path, 0.0, duration)
                vlm_desc = describe_event_frames(frame_paths, prompt=ALTERCATION_PROMPT) if frame_paths else ""
                
                # Clean up sampled frames
                for f in frame_paths:
                    try:
                        f.unlink(missing_ok=True)
                    except Exception:
                        pass
                
                if vlm_desc and "unavailable" not in vlm_desc.lower():
                    evt_desc = f"A physical altercation was detected involving Person {person_id_str or 'unknown'}. Visual analysis confirms: {vlm_desc.strip()}"
                    
            evt_obj = SurveillanceEvent(
                event_id=event_id,
                event=evt_name,
                start_time=_timestamp(start_sec).split(".")[0],
                end_time=_timestamp(end_sec).split(".")[0],
                description=evt_desc,
                clip_path=f"/analysis-clips/{clip_path.name}",
                person_id=person_id_str,
                duration=int(round(max(0.5, end_sec - start_sec))),
                people_count=len(involved_ids) if involved_ids else 0
            )
            
            temp_events.append(evt_obj)
            event_id += 1
            
    # 2. Fallback to Full YOLO Tracking if VLM failed or returned no events
    else:
        progress("No events detected by Llama Vision (or model is offline). Falling back to YOLO tracking loop...")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError("Unable to open video for analysis")
            
        track_state: Dict[int, Dict] = {}
        track_id_map: Dict[int, int] = {}
        overlap_state: Dict[Tuple[int, int], Dict] = {}
        overlap_records: List[Dict] = []
        raw_event_records: List[SurveillanceEvent] = []
        frame_index = 0
        crowd_state = {"start": None, "last_seen": None, "peak": 0}
        tracker = CustomTracker(iou_threshold=0.15, max_lost_frames=15, max_distance=350.0)
        
        active_tracks = []
        
        progress("Beginning full YOLO tracking loop...")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
                
            timestamp = frame_index / fps
            is_step = (frame_index % ANALYSIS_FRAME_STEP == 0)
            
            if is_step:
                try:
                    results = model.predict(frame, verbose=False, device=device, half=use_half, conf=0.25, imgsz=640)
                except Exception:
                    results = model.predict(frame, verbose=False, device=device, half=use_half, conf=0.25, imgsz=640)
                result = results[0]
                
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
                    
                active_tracks = tracker.update(detections)
                
                tracked_people = []
                for track in active_tracks:
                    track_id = track["id"]
                    if track_id not in track_id_map:
                        track_id_map[track_id] = len(track_id_map) + 1
                    seq_id = track_id_map[track_id]
                    tracked_people.append(make_tracked_detection(seq_id, track["box"], track["confidence"]))
                    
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
                            
                for pair, state in list(overlap_state.items()):
                    if pair not in active_overlaps:
                        duration = state["last_seen"] - state["start_time"]
                        if duration >= 0.5 and not state["emitted"]:
                            event_id = _merge_event(
                                raw_event_records,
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
                                raw_event_records,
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
                        if speed > RUNNING_SPEED_THRESHOLD and state.get("running_emitted") is None and state["seen_frames"] >= MIN_TRACK_FRAMES:
                            if state["running_start"] is None:
                                state["running_start"] = timestamp
                                state["running_start_center"] = state["previous_center"]
                        elif state["running_start"] is not None and speed <= RUNNING_SPEED_THRESHOLD:
                            duration = timestamp - state["running_start"]
                            displacement = 0.0
                            if state["running_start_center"] is not None:
                                displacement = math.dist(state["running_start_center"], current_center)
                            if duration >= 0.5 and displacement >= 15.0:
                                event_id = _merge_event(
                                    raw_event_records,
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
                    
            if (frame_index + 1) % max(1, int(fps)) == 0:
                progress(f"Processed frame {frame_index + 1}/{total_frames or '?'}")
            frame_index += 1
            
        capture.release()
        
        for pair, state in overlap_state.items():
            if not state["emitted"]:
                duration = state["last_seen"] - state["start_time"]
                if duration >= 0.5:
                    event_id = _merge_event(
                        raw_event_records,
                        "Physical Altercation",
                        state["start_time"],
                        event_id,
                        duration=max(0.5, duration),
                        person_id=f"{pair[0]} & Person {pair[1]}",
                        people_count=2
                    )
        if crowd_state["start"] is not None and crowd_state["last_seen"] is not None and crowd_state["peak"] >= CROWD_THRESHOLD + 1:
            event_id = _merge_event(
                raw_event_records,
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
                        raw_event_records,
                        "Running Activity",
                        state["running_start"],
                        event_id,
                        duration=max(0.5, duration),
                        person_id=track_id,
                    )
                    
        gun_keywords = ["gun", "shoot", "firearm", "weapon", "pistol", "bullet", "rifle", "revolver", "muzzle", "recoil", "shot"]
        fight_keywords = ["brawl", "fight", "struggle", "assault", "physical fight", "punch", "attack", "altercation", "shove", "hitting"]
        bag_keywords = ["abandoned", "unattended", "left behind", "suspicious bag", "package"]
        
        for event in raw_event_records:
            start_seconds = _parse_timestamp(event.start_time)
            end_seconds = _parse_timestamp(event.end_time)
            
            # Targeted frame-by-frame tracking loop over the event window
            clip_path, involved_ids = _track_and_clip_segment(
                video_path, start_seconds, end_seconds, event.event_id, video_id, model, device, use_half
            )
            
            if not clip_path:
                continue
                
            # Format combined person_id string
            person_id_str = None
            if involved_ids:
                if len(involved_ids) > 1:
                    person_id_str = f"{involved_ids[0]} & Person " + " & Person ".join(str(x) for x in involved_ids[1:])
                else:
                    person_id_str = involved_ids[0]
            
            event.person_id = person_id_str
            event.people_count = len(involved_ids) if involved_ids else 0
            
            if event.event == "Physical Altercation":
                duration = max(0.5, end_seconds - start_seconds)
                frame_paths = _sample_frames(clip_path, 0.0, duration)
                vlm_desc = describe_event_frames(frame_paths, prompt=ALTERCATION_PROMPT) if frame_paths else ""
            else:
                frame_paths = _sample_frames(video_path, start_seconds, end_seconds)
                vlm_desc = describe_event_frames(frame_paths[:12]) if frame_paths else ""
                
            # Clean up sampled frames
            for f in frame_paths:
                try:
                    f.unlink(missing_ok=True)
                except Exception:
                    pass
            duration = max(0.5, end_seconds - start_seconds)
            event.duration = int(round(duration))
            has_overlap = any(start_seconds <= r["timestamp"] <= end_seconds for r in overlap_records)
            threat_detected = False
            threat_reason = ""
            vlm_lower = vlm_desc.lower()
            for kw in gun_keywords:
                if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                    threat_detected = True
                    threat_reason = f"Visual evidence of a firearm or shooting ({kw}) was reported."
                    break
            if not threat_detected:
                for kw in fight_keywords:
                    if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                        threat_detected = True
                        threat_reason = f"Visual evidence of a physical struggle ({kw}) was reported."
                        break
            if not threat_detected:
                for kw in bag_keywords:
                    if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                        threat_detected = True
                        threat_reason = f"Visual evidence of an unattended package or bag ({kw}) was reported."
                        break
            if event.event == "Physical Altercation":
                has_fight_keywords = False
                if vlm_desc and "unavailable" not in vlm_desc.lower():
                    for kw in fight_keywords:
                        if kw in vlm_lower and not _is_negated(vlm_lower, kw):
                            has_fight_keywords = True
                            break
                if vlm_desc and "unavailable" not in vlm_desc.lower() and not has_fight_keywords:
                    continue
                    
            if event.event == "Running Activity":
                detailed_desc = f"Subject Person {event.person_id} was observed running. "
                if vlm_desc and "unavailable" not in vlm_desc.lower():
                    detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
                if threat_detected:
                    detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
            elif event.event == "Crowd Formation":
                detailed_desc = f"A significant group assembly of approximately {event.people_count} individuals was detected gathering. "
                if vlm_desc and "unavailable" not in vlm_desc.lower():
                    detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
                if threat_detected:
                    detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
            elif event.event == "Physical Altercation":
                involved_str = f"Person {event.person_id}" if " & " in str(event.person_id) else f"Person {event.person_id} and another subject"
                detailed_desc = f"A physical altercation was detected involving {involved_str}. "
                if vlm_desc and "unavailable" not in vlm_desc.lower():
                    detailed_desc += f"Visual analysis confirms: {vlm_desc.strip()} "
                if threat_detected:
                    detailed_desc += f"CRITICAL INCIDENT ALERT: {threat_reason} "
            else:
                detailed_desc = vlm_desc or f"A notable event ({event.event}) was detected."
                
            event.clip_path = f"/analysis-clips/{clip_path.name}"
            event.description = detailed_desc.strip()
            temp_events.append(event)
            event_id += 1

    event_records = _merge_duplicate_events(temp_events)
    
    seen_people = {}
    for event in event_records:
        store_analysis_event(video_id, event.to_dict())
        if event.person_id is not None:
            import re
            matches = re.findall(r"\d+", str(event.person_id))
            for num_str in matches:
                pid = int(num_str)
                seen_people.setdefault(pid, {
                    "person_id": pid,
                    "label": f"Person {pid}",
                    "start_time": event.start_time,
                    "end_time": event.end_time,
                })

    persons = list(seen_people.values())
    summary = _build_summary(event_records, persons)
    result = EventAnalysisResult(
        video_id=video_id,
        filename=filename,
        status="completed",
        progress=["Analysis complete"],
        events=event_records,
        summary=summary,
    )
    result_dict = result.to_dict()
    result_dict["persons"] = persons
    result_dict["summary"] = summary
    update_analysis_job(video_id, "completed", summary=summary, result=result_dict)
    progress("Analysis complete")
    return result_dict
