"""Upload and run-status routes."""

from __future__ import annotations

import uuid
from pathlib import Path
from threading import Thread
from typing import Dict

from flask import Blueprint, current_app, jsonify, request

from services.pipeline_runner import run_pipeline
from storage.db import create_run, get_run, get_run_frames, update_run_status
from utils.config import UPLOAD_DIR

upload_bp = Blueprint("upload", __name__)


def _worker(run_id: str, video_path: Path, jobs: Dict) -> None:
    """Background worker to keep Flask request thread responsive."""

    def on_progress(message: str) -> None:
        jobs[run_id]["progress"].append(message)
        jobs[run_id]["last_message"] = message

    try:
        result = run_pipeline(run_id, video_path, on_progress=on_progress)
        jobs[run_id]["status"] = "completed"
        jobs[run_id]["result"] = result
    except Exception as exc:
        jobs[run_id]["status"] = "error"
        jobs[run_id]["error"] = str(exc)
        update_run_status(run_id, "error", summary=str(exc), result={"error": str(exc)})


@upload_bp.post("/upload")
def upload_video():
    """Accept video upload and trigger async pipeline processing."""
    if "video" not in request.files:
        return jsonify({"error": "No video file found in form field 'video'"}), 400

    video = request.files["video"]
    if not video.filename:
        return jsonify({"error": "Empty filename"}), 400

    run_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{run_id}_{video.filename}"
    video.save(str(save_path))

    create_run(run_id, video.filename)

    jobs = current_app.config["JOBS"]
    jobs[run_id] = {
        "status": "processing",
        "progress": ["Upload received", "Starting pipeline"],
        "last_message": "Starting pipeline",
        "result": None,
    }

    Thread(target=_worker, args=(run_id, save_path, jobs), daemon=True).start()

    return jsonify({"run_id": run_id, "status": "processing"})


@upload_bp.get("/run/<run_id>")
def get_run_status(run_id: str):
    """Return run state, progress messages, and final result when completed."""
    jobs = current_app.config["JOBS"]
    job = jobs.get(run_id)
    if not job:
        run = get_run(run_id)
        if not run:
            return jsonify({"error": "run not found"}), 404
        return jsonify({
            "run_id": run_id,
            "status": run.get("status", "unknown"),
            "result": run.get("result_json"),
            "progress": ["Loaded from database"],
        })

    return jsonify(
        {
            "run_id": run_id,
            "status": job.get("status"),
            "progress": job.get("progress", []),
            "last_message": job.get("last_message"),
            "result": job.get("result"),
            "error": job.get("error"),
        }
    )


@upload_bp.get("/run/<run_id>/frames")
def get_run_frame_records(run_id: str):
    """Return frame-level stored JSON for debug and UI rendering."""
    frames = get_run_frames(run_id)
    return jsonify({"run_id": run_id, "frames": frames})
