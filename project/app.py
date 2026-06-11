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


def create_app() -> Flask:
    """Create the Flask application."""

    app = Flask(__name__, template_folder="templates", static_folder="static")
    settings = Settings()
    uploads = Path("uploads")
    outputs = Path("outputs")
    uploads.mkdir(exist_ok=True)
    outputs.mkdir(exist_ok=True)
    publisher = EventPublisher()
    app.config["LATEST_SUMMARY_PATH"] = None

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
        app.config["LATEST_SUMMARY_PATH"] = str(summary_path)
        threading.Thread(target=_process_video, args=(str(video_path), str(summary_path), settings, publisher), daemon=True).start()
        return jsonify({"status": "processing", "video": str(video_path), "summary": str(summary_path)})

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
        summary_path = app.config.get("LATEST_SUMMARY_PATH")
        if not summary_path:
            return jsonify({"error": "no summary requested yet"}), 404
        path = Path(summary_path)
        if not path.exists():
            return jsonify({"status": "processing", "summary": summary_path}), 202
        try:
            return send_file(path)
        except FileNotFoundError:
            return jsonify({"status": "processing", "summary": summary_path}), 202

    return app


def _process_video(video_path: str, summary_path: str, settings: Settings, publisher: EventPublisher) -> None:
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
            frame_counter = 0
            async for frame_idx, frame in capture.frames():
                frame_counter += 1
                if frame_counter == 1:
                    logger.info("first_frame_received frame_idx=%s", frame_idx)
                detections = detector.detect(frame)
                logger.info("frame_processed frame_idx=%s detections=%s", frame_idx, len(detections))
                tracks = tracker.update(detections, frame, frame_idx)
                logger.info("tracks_updated frame_idx=%s tracks=%s", frame_idx, len(tracks))
                events = [build_count_event(settings.CAMERA_ID, tracks, frame_idx), *incident_detector.analyze(tracks, frame_idx)]
                logger.info("events_built frame_idx=%s events=%s", frame_idx, len(events))
                for event in events:
                    event.snapshot_path = await snapshot.save(frame, event)
                    await publisher.publish(event)
                    await db_writer.enqueue(event)
                    collected.append(event.model_dump(mode="json"))
            logger.info("job_completed frames=%s events=%s", frame_counter, len(collected))
            return {"events": collected, "status": "completed", "frames_processed": frame_counter}
        except Exception as exc:
            logger.exception("job_failed video_path=%s", video_path)
            error_payload = {"status": "failed", "error": str(exc), "video": video_path}
            return error_payload
        finally:
            await db_writer.drain()
            logger.info("db_drain_complete video_path=%s", video_path)

    result = asyncio.run(_runner())
    logger.info("summary_write_start path=%s status=%s", summary_path, result.get("status"))
    asyncio.run(_write_summary(summary_path, result))
    logger.info("summary_write_complete path=%s", summary_path)


async def _write_summary(summary_path: str, result: dict[str, Any]) -> None:
    """Write a summary JSON file asynchronously."""

    async with aiofiles.open(summary_path, "w", encoding="utf-8") as handle:
        await handle.write(json.dumps(result, indent=2))


if __name__ == "__main__":
    create_app().run(debug=True, host="127.0.0.1", port=5000)
