"""Timeline compiler that structures and serializes the detected video event timeline."""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from configs import config

logger = logging.getLogger(__name__)

def seconds_to_hms(seconds: float) -> str:
    """Helper to convert float seconds to HH:MM:SS format."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

class TimelineGenerator:
    @staticmethod
    def compile_timeline(
        job_id: str,
        filename: str,
        events: List[Dict[str, Any]],
        output_file: Path
    ) -> Dict[str, Any]:
        """Compile final event metadata list into a structured JSON timeline and save it to output_file."""
        formatted_events = []
        for idx, event in enumerate(events):
            start = event["start_time"]
            end = event["end_time"]
            duration = end - start
            
            formatted_event = {
                "event_id": event.get("event_id", f"evt_{idx + 1:03d}"),
                "start_time_sec": round(start, 2),
                "end_time_sec": round(end, 2),
                "start_time_hms": seconds_to_hms(start),
                "end_time_hms": seconds_to_hms(end),
                "duration_sec": round(duration, 2),
                "importance_score": round(event.get("importance_score", 0.0), 3),
                "clip_url": f"/clip/{event.get('event_id', f'evt_{idx + 1:03d}')}",
                "clip_path": str(event.get("clip_path", "")),
                "caption": event.get("caption", "No description available.")
            }
            formatted_events.append(formatted_event)

        timeline = {
            "job_id": job_id,
            "filename": filename,
            "total_events": len(formatted_events),
            "events": formatted_events
        }

        # Write to JSON file
        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(timeline, f, indent=2)
            logger.info("Timeline successfully compiled and saved to: %s", output_file)
        except Exception as exc:
            logger.error("Failed to write timeline JSON file: %s", exc)

        return timeline
