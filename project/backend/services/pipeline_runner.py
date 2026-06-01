"""Coordinates CCTV Integrity Check pipeline for uploaded videos."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List

from models.schema import FrameInsight, PipelineResult
from pipeline.frame_extractor import extract_frames
from pipeline.metadata import extract_metadata
from pipeline.tampering import analyze_tampering
from pipeline.vlm_analysis import describe_scene
from storage.db import store_frame_insight, update_run_status
from storage.vector_store import STORE

logger = logging.getLogger(__name__)


def run_pipeline(run_id: str, video_path: Path, on_progress: Callable[[str], None] | None = None) -> Dict:
    """Execute the CCTV integrity check flow and save forensic results to MongoDB."""

    def progress(message: str) -> None:
        if on_progress:
            on_progress(message)
        logger.info(message)

    progress("Extracting metadata")
    meta = extract_metadata(video_path)

    progress("Extracting sampled frames")
    frames = extract_frames(video_path, run_id)

    frame_results: List[Dict] = []
    
    # State variables for absolute OCR CCTV clock tracking
    prev_clock_str: str | None = None
    prev_timestamp_sec: float = 0.0

    for idx, frame in enumerate(frames, start=1):
        progress(f"Integrity Check: frame {idx}/{len(frames)}")

        # Calculate container time step
        expected_elapsed_sec = frame["timestamp_sec"] - prev_timestamp_sec

        tamp = analyze_tampering(
            frame_path=frame["frame_path"],
            prev_clock_str=prev_clock_str,
            expected_elapsed_sec=expected_elapsed_sec
        )

        # Update absolute clock tracker state if a clock was successfully read
        if tamp.get("detected_clock"):
            prev_clock_str = tamp["detected_clock"]
        prev_timestamp_sec = frame["timestamp_sec"]

        # Run VLM reasoning strictly for secondary verification of flagged frame anomalies
        vlm_description = ""
        if tamp.get("tampering_flag", False):
            progress(f"Flagged anomaly on frame {frame['frame_no']}. Triggering LLaMA Vision verification.")
            vlm_res = describe_scene(frame["frame_path"], tamp.get("tampering_reasons", []))
            vlm_description = vlm_res.get("vlm_description", "")

        insight = FrameInsight(
            frame=frame["frame_no"],
            timestamp_sec=frame["timestamp_sec"],
            objects=[],
            faces_detected=0,
            license_plate=None,
            tampering_flag=tamp.get("tampering_flag", False),
            tampering_reasons=tamp.get("tampering_reasons", []),
            vlm_description=vlm_description,
        )

        insight_dict = insight.to_dict()
        # Append detected absolute clock to insight dictionary for frontend tracking
        insight_dict["detected_clock"] = tamp.get("detected_clock")
        frame_results.append(insight_dict)
        
        # Save each integrity alert document individually to MongoDB
        store_frame_insight(run_id, insight_dict)

        # Index the forensic verification in the local vector store for natural language queries
        if insight.tampering_flag:
            searchable_text = (
                f"tampering={insight.tampering_flag}; "
                f"reasons={', '.join(insight.tampering_reasons)}; "
                f"scene={insight.vlm_description}; "
                f"clock={tamp.get('detected_clock')}"
            )
            STORE.add(
                doc_id=f"{run_id}:{insight.frame}",
                text=searchable_text,
                metadata={
                    "run_id": run_id,
                    "frame": insight.frame,
                    "timestamp_sec": insight.timestamp_sec,
                    "clock": tamp.get("detected_clock"),
                },
            )

    progress("Summarizing integrity report")
    
    # Generate concise summary text based on detected anomalies
    anomalous_frames = [f for f in frame_results if f.get("tampering_flag")]
    if anomalous_frames:
        summary_text = (
            f"Integrity check complete. Detected {len(anomalous_frames)} anomalous frames "
            f"exhibiting: {', '.join(sorted({r for f in anomalous_frames for r in f.get('tampering_reasons', [])}))}."
        )
    else:
        summary_text = "Integrity check complete. No tampering, signal blackouts, or clock discontinuities detected."

    result = PipelineResult(
        run_id=run_id,
        filename=video_path.name,
        frame_count=len(frame_results),
        objects_summary=[],
        faces_total=0,
        license_plates=[],
        tampering_detected=len(anomalous_frames) > 0,
        summary=summary_text,
        frame_insights=[FrameInsight(**{k: v for k, v in row.items() if k != "detected_clock"}) for row in frame_results],
    ).to_dict()

    # Re-inject the raw keys including detected_clock into the result dictionary
    for i, row in enumerate(frame_results):
        result["frame_insights"][i]["detected_clock"] = row.get("detected_clock")

    result["metadata"] = meta
    update_run_status(run_id, "completed", summary=summary_text, result=result)
    progress("CCTV Integrity pipeline completed successfully")
    return result
