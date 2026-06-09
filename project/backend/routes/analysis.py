"""Event analysis API routes."""

from __future__ import annotations

import uuid
import logging
from pathlib import Path
from threading import Thread

from flask import Blueprint, current_app, jsonify, request

from services.event_analysis_service import analyze_video_events
from storage.db import create_analysis_job, get_analysis_events, get_analysis_job, update_analysis_job
from utils.config import UPLOAD_DIR

analysis_bp = Blueprint("analysis", __name__)
logger = logging.getLogger(__name__)


def _analysis_worker(video_id: str, filename: str, video_path: Path, jobs: dict) -> None:
    def on_progress(message: str) -> None:
        jobs[video_id]["progress"].append(message)
        jobs[video_id]["last_message"] = message

    try:
        result = analyze_video_events(video_id, filename, video_path, on_progress=on_progress)
        jobs[video_id]["status"] = "completed"
        jobs[video_id]["result"] = result
    except Exception as exc:
        logger.exception("Event analysis failed for %s", video_id)
        jobs[video_id]["status"] = "error"
        jobs[video_id]["error"] = str(exc)
        update_analysis_job(video_id, "error", summary=str(exc), result={"error": str(exc)})


@analysis_bp.post("/analyze-events")
def analyze_events():
    logger.info("analyze_events request received. Files: %s, Form: %s, Headers: %s", list(request.files.keys()), list(request.form.keys()), dict(request.headers))
    if "video" not in request.files:
        logger.warning("No 'video' key in request.files")
        return jsonify({"error": "No video file found in form field 'video'"}), 400

    video = request.files["video"]
    if not video.filename:
        logger.warning("Empty filename for video")
        return jsonify({"error": "Empty filename"}), 400

    video_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{video_id}_{video.filename}"
    video.save(str(save_path))

    create_analysis_job(video_id, video.filename)

    jobs = current_app.config["EVENT_JOBS"]
    jobs[video_id] = {
        "status": "processing",
        "progress": ["Upload received", "Starting event analysis"],
        "last_message": "Starting event analysis",
        "result": None,
    }

    Thread(target=_analysis_worker, args=(video_id, video.filename, save_path, jobs), daemon=True).start()
    return jsonify({"video_id": video_id, "status": "processing"})


@analysis_bp.get("/analysis/<video_id>")
def get_analysis(video_id: str):
    jobs = current_app.config["EVENT_JOBS"]
    job = jobs.get(video_id)
    if not job:
        stored = get_analysis_job(video_id)
        if not stored:
            return jsonify({"error": "analysis not found"}), 404
        events = get_analysis_events(video_id)
        return jsonify({
            "video_id": video_id,
            "status": stored.get("status", "unknown"),
            "summary": stored.get("summary"),
            "events": [event.get("event_json") for event in events],
            "progress": ["Loaded from database"],
        })
    return jsonify({
        "video_id": video_id,
        "status": job.get("status"),
        "progress": job.get("progress", []),
        "last_message": job.get("last_message"),
        "result": job.get("result"),
        "error": job.get("error"),
    })
