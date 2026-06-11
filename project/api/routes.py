"""FastAPI routes for video event analysis pipeline."""

import logging
import uuid
from pathlib import Path
from typing import Dict, Any
import cv2
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse

from configs import config
from detector.event_detector import extract_frames, detect_candidate_events
from detector.feature_extractor import VideoFeatureExtractor
from detector.importance_scorer import ImportanceScorer
from detector.clip_extractor import extract_clip
from captioner.vlm_captioner import VLMCaptioner
from timeline.generator import TimelineGenerator

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory database registries
JOBS: Dict[str, Dict[str, Any]] = {}
EVENT_CLIPS: Dict[str, Path] = {}

def run_pipeline_task(job_id: str, video_path: Path, filename: str) -> None:
    """Asynchronous background worker execution pipeline."""
    JOBS[job_id]["status"] = "processing"
    JOBS[job_id]["progress"].append("Starting video frame extraction...")
    
    try:
        # 1. Frame extraction
        frames_dir = config.OUTPUTS_DIR / f"{job_id}_frames"
        JOBS[job_id]["progress"].append(f"Extracting frames at {config.FPS} FPS...")
        frame_info = extract_frames(video_path, frames_dir, target_fps=config.FPS)
        
        if not frame_info:
            raise RuntimeError("Frame extraction failed: no frames were extracted from the video.")
        
        JOBS[job_id]["progress"].append(f"Extracted {len(frame_info)} frames successfully.")

        # 2. Feature extraction
        JOBS[job_id]["progress"].append("Computing visual features / embeddings (using fallback chain)...")
        extractor = VideoFeatureExtractor()
        frame_paths = [f["frame_path"] for f in frame_info]
        embeddings = extractor.extract_video_features(
            frame_paths,
            window_size=config.WINDOW_SIZE_FRAMES,
            stride=config.STRIDE_FRAMES
        )
        JOBS[job_id]["progress"].append(f"Visual embeddings computed. Feature matrix shape: {embeddings.shape}")

        # 3. Detect candidate events
        JOBS[job_id]["progress"].append("Analyzing motion, shot boundaries, and semantic shifts...")
        candidates = detect_candidate_events(
            frame_info,
            embeddings,
            window_size=config.WINDOW_SIZE_FRAMES,
            stride=config.STRIDE_FRAMES
        )
        JOBS[job_id]["progress"].append(f"Detected {len(candidates)} raw candidate event segments.")

        # 4. Score and Prune
        JOBS[job_id]["progress"].append("Scoring event importance and applying Non-Maximum Suppression (NMS)...")
        scorer = ImportanceScorer()
        final_segments = scorer.score_and_prune(candidates, frame_info, embeddings)
        JOBS[job_id]["progress"].append(f"NMS completed. Retained {len(final_segments)} key events.")

        # Get video duration
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_duration = float(total_frames / fps) if total_frames > 0 else 3600.0
        cap.release()

        # 5. Extract clips and generate descriptions
        events_data = []
        captioner = VLMCaptioner()

        for idx, (start, end, score) in enumerate(final_segments):
            evt_id = f"evt_{uuid.uuid4().hex[:8]}"
            JOBS[job_id]["progress"].append(f"[{idx+1}/{len(final_segments)}] Clipping event (id: {evt_id}) from {start:.1f}s to {end:.1f}s...")
            
            # Clip path
            clip_path = config.CLIPS_DIR / f"{evt_id}.mp4"
            extract_clip(video_path, clip_path, start, end, video_duration)
            
            # Register clip path for streaming
            EVENT_CLIPS[evt_id] = clip_path
            
            # Captioning
            JOBS[job_id]["progress"].append(f"[{idx+1}/{len(final_segments)}] Submitting clip to VLM (Llama 3.2 Vision) for captioning...")
            caption = captioner.generate_caption(clip_path)
            
            events_data.append({
                "event_id": evt_id,
                "start_time": start,
                "end_time": end,
                "importance_score": score,
                "clip_path": clip_path,
                "caption": caption
            })

        # 6. Timeline Generation
        JOBS[job_id]["progress"].append("Compiling event metadata into timeline JSON...")
        timeline_file = config.OUTPUTS_DIR / f"{job_id}_timeline.json"
        timeline = TimelineGenerator.compile_timeline(job_id, filename, events_data, timeline_file)

        # Clean up temporary frames folder
        import shutil
        if frames_dir.exists():
            try:
                shutil.rmtree(frames_dir)
            except Exception as cleanup_exc:
                logger.warning("Failed to clean up temp frames folder: %s", cleanup_exc)

        # Update final job state
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["timeline"] = timeline
        JOBS[job_id]["progress"].append("Event detection, clipping, and captioning completed successfully.")
        
    except Exception as exc:
        logger.exception("Pipeline execution failed for job %s", job_id)
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)
        JOBS[job_id]["progress"].append(f"Pipeline crashed: {exc}")


@router.post("/analyze", status_code=202)
async def analyze_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...)
):
    """Upload a video and start the background event detection and captioning pipeline."""
    if not video.filename:
        raise HTTPException(status_code=400, detail="Uploaded file has an empty filename.")

    job_id = str(uuid.uuid4())
    
    # Save the uploaded file
    save_path = config.UPLOAD_DIR / f"{job_id}_{video.filename}"
    try:
        with open(save_path, "wb") as buffer:
            while chunk := await video.read(1024 * 1024):  # 1MB chunks
                buffer.write(chunk)
    except Exception as exc:
        logger.error("Failed to save uploaded file: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")

    # Initialize job tracking
    JOBS[job_id] = {
        "status": "queued",
        "progress": ["Video successfully uploaded.", "Job placed in the execution queue."],
        "timeline": None,
        "error": None
    }

    # Queue background task
    background_tasks.add_task(run_pipeline_task, job_id, save_path, video.filename)

    return {
        "job_id": job_id,
        "status": "queued"
    }


@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    """Retrieve the progress logs and execution status of an active analysis job."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    
    job = JOBS[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "error": job["error"]
    }


@router.get("/events/{job_id}")
async def get_job_events(job_id: str):
    """Retrieve the completed timeline JSON for a successful analysis job."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found.")
    
    job = JOBS[job_id]
    if job["status"] == "processing" or job["status"] == "queued":
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": "Analysis is currently processing. Check /status endpoint."
        }
    elif job["status"] == "failed":
        raise HTTPException(status_code=500, detail=f"Job failed: {job['error']}")
    
    return job["timeline"]


@router.get("/clip/{event_id}")
async def get_event_clip(event_id: str):
    """Retrieve and stream the MP4 video clip corresponding to a specific event ID."""
    if event_id not in EVENT_CLIPS:
        raise HTTPException(status_code=404, detail="Event clip not found.")
    
    clip_path = EVENT_CLIPS[event_id]
    if not clip_path.exists():
        raise HTTPException(status_code=404, detail="Clip file not found on disk.")
    
    return FileResponse(clip_path, media_type="video/mp4", filename=clip_path.name)
