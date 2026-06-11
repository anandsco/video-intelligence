"""Pipeline entry point."""

from __future__ import annotations

import asyncio
import logging
import signal
from datetime import datetime, timezone
from typing import Optional

from video_analytics.config import Settings
from video_analytics.models.event import AnalyticsEvent, EventType
from video_analytics.output.db_writer import DBWriter
from video_analytics.output.redis_publisher import EventPublisher
from video_analytics.pipeline.capture import FrameCapture
from video_analytics.pipeline.detector import Detector
from video_analytics.pipeline.incident import IncidentDetector
from video_analytics.pipeline.snapshot import SnapshotSaver
from video_analytics.pipeline.tracker import Tracker


def configure_logging() -> None:
    """Configure structured JSON logging."""

    from pythonjsonlogger.jsonlogger import JsonFormatter
    import sys

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def build_count_event(camera_id: str, tracks: list, frame_idx: int, crowd_threshold: int) -> Optional[AnalyticsEvent]:
    """Create a crowd/person count event."""

    person_count = len(tracks)
    if person_count < crowd_threshold:
        return None
    return AnalyticsEvent(
        timestamp=datetime.now(timezone.utc),
        frame_index=frame_idx,
        camera_id=camera_id,
        event_type=EventType.CROWD_COUNT,
        track_ids=[track.track_id for track in tracks],
        person_count=person_count,
        confidence=1.0,
        metadata={"track_count": person_count, "importance": min(1.0, person_count / max(1, crowd_threshold))},
    )


async def run_pipeline() -> None:
    """Run the analytics pipeline."""

    settings = Settings()
    capture = FrameCapture(settings.VIDEO_SOURCE, settings.FRAME_SKIP)
    detector = Detector(settings.YOLO_MODEL_PATH, settings.DETECTION_CONFIDENCE)
    tracker = Tracker(settings.REID_EVERY_N_FRAMES)
    incident_detector = IncidentDetector(settings.CAMERA_ID, settings.parsed_roi_zones(), settings.LOITER_SECONDS, settings.SURGE_VELOCITY_THRESHOLD, settings.FALL_COOLDOWN_SECONDS, settings.FIGHT_COOLDOWN_SECONDS)
    snapshot = SnapshotSaver(settings.SNAPSHOT_DIR)
    publisher = EventPublisher()
    db_writer = DBWriter(settings.MONGODB_URL, settings.MONGODB_DB)
    await db_writer.startup()
    await db_writer.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    async for frame_idx, frame in capture.frames():
        if stop_event.is_set():
            break
        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame, frame_idx)
        incidents = incident_detector.analyze(tracks, frame_idx)
        count_event = build_count_event(settings.CAMERA_ID, tracks, frame_idx, settings.CROWD_COUNT_THRESHOLD)
        events = ([count_event] if count_event else []) + incidents
        for event in events:
            event.snapshot_path = await snapshot.save(frame, event)
            await publisher.publish(event)
            await db_writer.enqueue(event)
    await db_writer.drain()


if __name__ == "__main__":
    configure_logging()
    asyncio.run(run_pipeline())
