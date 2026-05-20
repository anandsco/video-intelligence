"""Natural-language summary synthesis from frame intelligence."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List


def summarize_results(frame_results: List[Dict]) -> str:
    """Generate a short narrative summary for the full processed video."""
    if not frame_results:
        return "No analyzable frames were found in the video."

    object_counter = Counter()
    faces_total = 0
    tampering_hits = 0
    plates = set()

    for item in frame_results:
        object_counter.update(item.get("objects", []))
        faces_total += int(item.get("faces_detected", 0))
        if item.get("tampering_flag"):
            tampering_hits += 1
        plate = item.get("license_plate")
        if plate:
            plates.add(plate)

    top_objects = [name for name, _ in object_counter.most_common(3)]
    objects_text = ", ".join(top_objects) if top_objects else "no major objects"
    plate_text = ", ".join(sorted(plates)) if plates else "no readable license plates"

    return (
        f"Video analysis found {objects_text}. "
        f"Total detected faces across sampled frames: {faces_total}. "
        f"License plate findings: {plate_text}. "
        f"Tampering indicators appeared in {tampering_hits} sampled frames."
    )
