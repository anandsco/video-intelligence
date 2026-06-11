"""Flask UI for uploading videos and inspecting analytics summaries."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename
import aiofiles

from video_analytics.config import Settings
from video_analytics.main import build_count_event
from video_analytics.models.event import AnalyticsEvent, EventType
from video_analytics.output.db_writer import DBWriter
from video_analytics.output.redis_publisher import EventPublisher
from video_analytics.pipeline.capture import FrameCapture
from video_analytics.pipeline.detector import Detector
from video_analytics.pipeline.incident import IncidentDetector
from video_analytics.pipeline.snapshot import SnapshotSaver
from video_analytics.pipeline.tracker import Tracker


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"


def create_app() -> Flask:
    """Create the Flask application."""

    app = Flask(__name__, template_folder="templates", static_folder="static")
    settings = Settings()
    uploads = UPLOADS_DIR
    outputs = OUTPUTS_DIR
    uploads.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    publisher = EventPublisher()
    app.config["LATEST_SUMMARY_PATH"] = None
    app.config["LATEST_VIDEO_PATH"] = None
    app.config["LATEST_CLIP_PATH"] = None
    app.config["LATEST_RESULT"] = None

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.post("/api/upload")
    def upload_video():
        file = request.files.get("video")
        if not file:
            return jsonify({"error": "video file required"}), 400
        filename = secure_filename(file.filename or f"{uuid4()}.mp4")
        video_path = uploads / filename
        file.save(video_path)
        summary_path = outputs / f"{video_path.stem}_summary.json"
        annotated_video_path = outputs / f"{video_path.stem}_annotated.mp4"
        highlight_clip_path = outputs / f"{video_path.stem}_highlight.mp4"
        app.config["LATEST_SUMMARY_PATH"] = str(summary_path)
        app.config["LATEST_VIDEO_PATH"] = str(annotated_video_path)
        app.config["LATEST_CLIP_PATH"] = str(highlight_clip_path)
        app.config["LATEST_RESULT"] = {"status": "processing", "video": str(video_path), "summary": str(summary_path), "output_video": str(annotated_video_path), "highlight_clip": str(highlight_clip_path)}
        threading.Thread(
            target=_process_video,
            args=(app, str(video_path), str(summary_path), str(annotated_video_path), str(highlight_clip_path), settings, publisher),
            daemon=True,
        ).start()
        return jsonify({"status": "processing", "video": str(video_path), "summary": str(summary_path), "output_video": str(annotated_video_path), "highlight_clip": str(highlight_clip_path)})

    @app.get("/api/events")
    def events():
        return jsonify([event.model_dump(mode="json") for event in publisher.recent()])

    @app.get("/api/summary/<path:filename>")
    def summary(filename: str):
        path = outputs / filename
        if not path.exists():
            return jsonify({"error": "not found"}), 404
        return send_file(path)

    @app.get("/api/summary/latest")
    def latest_summary():
        latest_result = app.config.get("LATEST_RESULT")
        summary_path = app.config.get("LATEST_SUMMARY_PATH")
        if latest_result and latest_result.get("status") in {"completed", "failed"}:
            return jsonify(latest_result)
        if not summary_path:
            return jsonify({"error": "no summary requested yet"}), 404
        path = Path(summary_path)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                if "narrative" not in payload:
                    payload["narrative"] = _build_narrative_summary(payload)
                app.config["LATEST_RESULT"] = payload
                return jsonify(payload)
            except Exception:
                return jsonify({"status": "processing", "summary": summary_path}), 202
        return jsonify({"status": "processing", "summary": summary_path}), 202

    @app.get("/api/video/latest")
    def latest_video():
        video_path = app.config.get("LATEST_VIDEO_PATH")
        if not video_path:
            return jsonify({"error": "no video requested yet"}), 404
        path = Path(video_path)
        if not path.exists() or path.stat().st_size < 1024:
            return jsonify({"status": "processing", "video": video_path}), 202
        try:
            return send_file(path.resolve(), mimetype="video/mp4", as_attachment=False, conditional=False)
        except FileNotFoundError:
            return jsonify({"status": "processing", "video": video_path}), 202

    @app.get("/api/clip/latest")
    def latest_clip():
        clip_path = app.config.get("LATEST_CLIP_PATH")
        if not clip_path:
            return jsonify({"error": "no clip requested yet"}), 404
        path = Path(clip_path)
        if not path.exists() or path.stat().st_size < 1024:
            return jsonify({"status": "processing", "clip": clip_path}), 202
        try:
            return send_file(path.resolve(), mimetype="video/mp4", as_attachment=False, conditional=False)
        except FileNotFoundError:
            return jsonify({"status": "processing", "clip": clip_path}), 202

    @app.post("/api/reset")
    def reset_results():
        app.config["LATEST_SUMMARY_PATH"] = None
        app.config["LATEST_VIDEO_PATH"] = None
        app.config["LATEST_CLIP_PATH"] = None
        app.config["LATEST_RESULT"] = None
        asyncio.run(publisher.clear())
        return jsonify({"status": "cleared"})

    return app


def _process_video(app: Flask, video_path: str, summary_path: str, annotated_video_path: str, highlight_clip_path: str, settings: Settings, publisher: EventPublisher) -> None:
    """Run the analytics pipeline against an uploaded video."""

    async def _runner() -> dict[str, Any]:
        logger.info("job_started video_path=%s summary_path=%s", video_path, summary_path)
        db_writer = DBWriter(settings.MONGODB_URL, settings.MONGODB_DB)
        await db_writer.startup()
        await db_writer.start()
        try:
            capture = FrameCapture(video_path, settings.FRAME_SKIP)
            logger.info("capture_ready video_path=%s frame_skip=%s", video_path, settings.FRAME_SKIP)
            detector = Detector(settings.YOLO_MODEL_PATH, settings.DETECTION_CONFIDENCE)
            logger.info("detector_ready model_path=%s confidence=%s", settings.YOLO_MODEL_PATH, settings.DETECTION_CONFIDENCE)
            tracker = Tracker(settings.REID_EVERY_N_FRAMES)
            incident_detector = IncidentDetector(
                settings.CAMERA_ID,
                settings.parsed_roi_zones(),
                settings.LOITER_SECONDS,
                settings.SURGE_VELOCITY_THRESHOLD,
                settings.FALL_COOLDOWN_SECONDS,
                settings.FIGHT_COOLDOWN_SECONDS,
            )
            snapshot = SnapshotSaver(settings.SNAPSHOT_DIR)
            collected: list[dict[str, Any]] = []
            incident_rankings: list[dict[str, Any]] = []
            frame_counter = 0
            video_capture = cv2.VideoCapture(video_path)
            fps = video_capture.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            video_writer = None
            final_annotated_video_path = annotated_video_path
            final_highlight_clip_path = highlight_clip_path
            if width <= 0 or height <= 0:
                sample_ok, sample_frame = video_capture.read()
                if not sample_ok:
                    raise RuntimeError("Unable to read input video dimensions")
                height, width = sample_frame.shape[:2]
                video_capture.release()
                video_capture = cv2.VideoCapture(video_path)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(final_annotated_video_path), fourcc, fps, (width, height))
            if not video_writer.isOpened():
                fallback_video_path = str(Path(final_annotated_video_path).with_suffix(".avi"))
                logger.info("video_writer_mp4_failed fallback=%s", fallback_video_path)
                final_annotated_video_path = fallback_video_path
                video_writer = cv2.VideoWriter(fallback_video_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
            if not video_writer.isOpened():
                raise RuntimeError("Unable to open annotated video writer")
            async for frame_idx, frame in capture.frames():
                frame_counter += 1
                if frame_counter == 1:
                    logger.info("first_frame_received frame_idx=%s", frame_idx)
                detections = detector.detect(frame)
                logger.info("frame_processed frame_idx=%s detections=%s", frame_idx, len(detections))
                tracks = tracker.update(detections, frame, frame_idx)
                logger.info("tracks_updated frame_idx=%s tracks=%s", frame_idx, len(tracks))
                incidents = incident_detector.analyze(tracks, frame_idx)
                count_event = build_count_event(settings.CAMERA_ID, tracks, frame_idx, settings.CROWD_COUNT_THRESHOLD)
                events = ([count_event] if count_event else []) + incidents
                logger.info("events_built frame_idx=%s events=%s", frame_idx, len(events))
                annotated_frame = _annotate_frame(frame, detections, tracks, events)
                video_writer.write(annotated_frame)
                for event in events:
                    event.snapshot_path = await snapshot.save(frame, event)
                    await publisher.publish(event)
                    await db_writer.enqueue(event)
                    event_payload = event.model_dump(mode="json")
                    collected.append(event_payload)
                    incident_rankings.append(event_payload)
            logger.info("job_completed frames=%s events=%s", frame_counter, len(collected))
            result = {
                "events": collected,
                "status": "completed",
                "frames_processed": frame_counter,
                "output_video": final_annotated_video_path,
                "highlight_clip": final_highlight_clip_path,
                "event_counts": _build_event_counts(collected),
            }
            result["key_incidents"] = _select_key_incidents(incident_rankings)
            _write_highlight_clip(video_path, final_highlight_clip_path, result["key_incidents"])
            if not Path(final_highlight_clip_path).exists() or Path(final_highlight_clip_path).stat().st_size < 1024:
                highlight_fallback = str(Path(final_highlight_clip_path).with_suffix(".avi"))
                logger.info("highlight_writer_fallback=%s", highlight_fallback)
                _write_highlight_clip(video_path, highlight_fallback, result["key_incidents"])
                final_highlight_clip_path = highlight_fallback
                result["highlight_clip"] = final_highlight_clip_path
            result["output_video_ready"] = Path(final_annotated_video_path).exists() and Path(final_annotated_video_path).stat().st_size >= 1024
            result["highlight_clip_ready"] = Path(final_highlight_clip_path).exists() and Path(final_highlight_clip_path).stat().st_size >= 1024
            result["narrative"] = _build_narrative_summary(result)
            return result
        except Exception as exc:
            logger.exception("job_failed video_path=%s", video_path)
            error_payload = {"status": "failed", "error": str(exc), "video": video_path}
            return error_payload
        finally:
            if "video_writer" in locals() and video_writer is not None:
                video_writer.release()
            if "video_capture" in locals():
                video_capture.release()
            await db_writer.drain()
            logger.info("db_drain_complete video_path=%s", video_path)

    result = asyncio.run(_runner())
    logger.info("summary_write_start path=%s status=%s", summary_path, result.get("status"))
    asyncio.run(_write_summary(summary_path, result))
    with app.app_context():
        app.config["LATEST_RESULT"] = result
    logger.info("summary_write_complete path=%s", summary_path)


def _build_event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate event counts by type."""

    counts: dict[str, int] = {}
    for event in events:
        event_type = str(event.get("event_type", "unknown"))
        counts[event_type] = counts.get(event_type, 0) + 1
    return counts


def _select_key_incidents(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick the most important incidents for clip generation."""

    if not events:
        return []
    priority = {"fight": 4.0, "fall": 3.0, "crowd_surge": 2.5, "loitering": 1.5, "crowd_count": 1.0}
    scored = []
    for event in events:
        event_type = str(event.get("event_type", "unknown"))
        score = priority.get(event_type, 0.0)
        score += float(event.get("confidence", 0.0))
        score += float(event.get("metadata", {}).get("importance", 0.0))
        score += float(event.get("metadata", {}).get("mean_velocity", event.get("metadata", {}).get("velocity", 0.0))) / 10.0
        scored.append((score, event))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [event for _, event in scored[:3]]


def _write_highlight_clip(video_path: str, output_path: str, events: list[dict[str, Any]], seconds_before: float = 2.0, seconds_after: float = 4.0) -> None:
    """Write a short highlight clip around the strongest incident."""

    if not events:
        return
    best_event = events[0]
    frame_index = int(best_event.get("frame_index", 0))
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        return
    start_frame = max(0, int(frame_index - seconds_before * fps))
    end_frame = int(frame_index + seconds_after * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        return
    current_frame = start_frame
    while current_frame <= end_frame:
        ok, frame = capture.read()
        if not ok:
            break
        label = f"Highlight: {best_event.get('event_type', 'event')} | frame {frame_index}"
        cv2.rectangle(frame, (8, 8), (min(width - 8, 520), 60), (0, 0, 0), -1)
        cv2.putText(frame, label, (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        current_frame += 1
    writer.release()
    capture.release()


def _build_narrative_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Create a readable summary from structured events."""

    events = result.get("events", [])
    counts = _build_event_counts(events)
    scored_events: dict[str, float] = {}
    for event in events:
        event_type = str(event.get("event_type", "unknown"))
        importance = float(event.get("metadata", {}).get("importance", 1.0))
        velocity = float(event.get("metadata", {}).get("mean_velocity", event.get("metadata", {}).get("velocity", 0.0)))
        score = importance
        if event_type == "crowd_count":
            score *= max(0.0, (float(event.get("person_count", 0)) - 1) / 5.0)
        elif event_type == "crowd_surge":
            score += velocity / 10.0 + float(event.get("person_count", 0)) / 10.0
        elif event_type == "fight":
            score += 2.0 + velocity / 8.0
        elif event_type == "fall":
            score += 2.5
        elif event_type == "loitering":
            score += float(event.get("metadata", {}).get("elapsed_seconds", 0.0)) / 30.0
        scored_events[event_type] = max(scored_events.get(event_type, 0.0), score)
    dominant_event = max(scored_events.items(), key=lambda item: item[1])[0] if scored_events else None
    readable_map = {
        "crowd_count": "Crowd monitoring",
        "crowd_surge": "Crowd surge",
        "fight": "Possible fight / aggression",
        "fall": "Possible fall",
        "loitering": "Loitering",
    }
    top_types = [name for name, _ in sorted(scored_events.items(), key=lambda item: item[1], reverse=True)[:3]]
    if any(event in {"fight", "fall", "crowd_surge"} for event in top_types):
        narrative = " / ".join(readable_map.get(event, event) for event in top_types if event != "crowd_count") or "General activity"
    else:
        narrative = readable_map.get(dominant_event, "General activity") if dominant_event else "No notable incident"
    return {
        "title": narrative,
        "dominant_event": dominant_event,
        "importance": scored_events.get(dominant_event, 0.0) if dominant_event else 0.0,
        "counts": counts,
        "top_events": top_types,
    }


def _annotate_frame(frame: np.ndarray, detections: list[Any], tracks: list[Any], events: list[AnalyticsEvent]) -> np.ndarray:
    """Draw detections, tracks, and event labels on a frame."""

    annotated = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection.bbox)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"person {detection.confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    overlay_lines = [
        f"events: {', '.join(event.event_type.value for event in events)}" if events else "events: none",
        f"tracks: {len(tracks)} detections: {len(detections)}",
    ]
    y = 28
    for line in overlay_lines:
        cv2.putText(annotated, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        y += 26
    return annotated


async def _write_summary(summary_path: str, result: dict[str, Any]) -> None:
    """Write a summary JSON file asynchronously."""

    async with aiofiles.open(summary_path, "w", encoding="utf-8") as handle:
        await handle.write(json.dumps(result, indent=2))


if __name__ == "__main__":
    create_app().run(debug=True, host="127.0.0.1", port=5000)
