"""Coordinates all pipeline stages for one uploaded video."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List

from models.schema import FrameInsight, PipelineResult
from pipeline.face_detection import detect_faces
from pipeline.frame_extractor import extract_frames
from pipeline.lpr import recognize_plate
from pipeline.metadata import extract_metadata
from pipeline.object_detection import detect_objects
from pipeline.summarization import summarize_results
from pipeline.tampering import analyze_tampering
from pipeline.vlm_analysis import describe_scene
from storage.db import store_frame_insight, update_run_status
from storage.vector_store import STORE

logger = logging.getLogger(__name__)


def run_pipeline(run_id: str, video_path: Path, on_progress: Callable[[str], None] | None = None) -> Dict:
    """Execute the end-to-end intelligence flow and return final payload."""

    def progress(message: str) -> None:
        if on_progress:
            on_progress(message)
        logger.info(message)

    progress("Extracting metadata")
    meta = extract_metadata(video_path)

    progress("Extracting sampled frames")
    frames = extract_frames(video_path, run_id)

    frame_results: List[Dict] = []

    for idx, frame in enumerate(frames, start=1):
        progress(f"Processing frame {idx}/{len(frames)}")

        obj = detect_objects(frame["frame_path"])
        face = detect_faces(frame["frame_path"])
        plate = recognize_plate(frame["frame_path"])
        tamp = analyze_tampering(frame["frame_path"])
        vlm = describe_scene(frame["frame_path"], obj.get("objects", []))

        insight = FrameInsight(
            frame=frame["frame_no"],
            timestamp_sec=frame["timestamp_sec"],
            objects=obj.get("objects", []),
            faces_detected=face.get("faces_detected", 0),
            license_plate=plate.get("license_plate"),
            tampering_flag=tamp.get("tampering_flag", False),
            tampering_reasons=tamp.get("tampering_reasons", []),
            vlm_description=vlm.get("vlm_description", ""),
        )

        insight_dict = insight.to_dict()
        frame_results.append(insight_dict)
        store_frame_insight(run_id, insight_dict)

        # Index text for natural language query.
        searchable_text = (
            f"objects={', '.join(insight.objects)}; "
            f"faces={insight.faces_detected}; "
            f"plate={insight.license_plate}; "
            f"tampering={insight.tampering_flag}; "
            f"scene={insight.vlm_description}"
        )
        STORE.add(
            doc_id=f"{run_id}:{insight.frame}",
            text=searchable_text,
            metadata={"run_id": run_id, "frame": insight.frame, "timestamp_sec": insight.timestamp_sec},
        )

    progress("Generating summary")
    summary = summarize_results(frame_results)

    all_objects = sorted({obj for row in frame_results for obj in row.get("objects", [])})
    all_plates = sorted({row["license_plate"] for row in frame_results if row.get("license_plate")})

    result = PipelineResult(
        run_id=run_id,
        filename=video_path.name,
        frame_count=len(frame_results),
        objects_summary=all_objects,
        faces_total=sum(int(row.get("faces_detected", 0)) for row in frame_results),
        license_plates=all_plates,
        tampering_detected=any(bool(row.get("tampering_flag")) for row in frame_results),
        summary=summary,
        frame_insights=[FrameInsight(**row) for row in frame_results],
    ).to_dict()

    result["metadata"] = meta
    update_run_status(run_id, "completed", summary=summary, result=result)
    progress("Pipeline completed")
    return result
