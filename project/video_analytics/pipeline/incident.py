"""Incident detection logic."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations

from video_analytics.config import ROIZone
from video_analytics.models.event import AnalyticsEvent, EventType
from video_analytics.models.track import Track
from video_analytics.utils.geometry import bbox_aspect_ratio, bbox_center, iou, point_in_polygon


class IncidentDetector:
    """Rule-based incident detectors."""

    def __init__(self, camera_id: str, roi_zones: list[dict], loiter_seconds: int, surge_velocity_threshold: float, fall_cooldown_seconds: int = 5, fight_cooldown_seconds: int = 10) -> None:
        self._camera_id = camera_id
        self._roi_zones = roi_zones
        self._loiter_seconds = loiter_seconds
        self._surge_velocity_threshold = surge_velocity_threshold
        self._fall_cooldown = timedelta(seconds=fall_cooldown_seconds)
        self._fight_cooldown = timedelta(seconds=fight_cooldown_seconds)
        self._fall_last: dict[int, datetime] = {}
        self._fight_last: dict[tuple[int, int], datetime] = {}
        self._loiter_last: dict[int, datetime] = {}
        self._fight_streak: dict[tuple[int, int], int] = defaultdict(int)

    def analyze(self, tracks: list[Track], frame_idx: int) -> list[AnalyticsEvent]:
        """Run all incident detectors."""

        events = []
        events.extend(self.detect_falls(tracks, frame_idx))
        events.extend(self.detect_fights(tracks, frame_idx))
        events.extend(self.detect_crowd_surge(tracks, frame_idx))
        events.extend(self.detect_loitering(tracks, frame_idx))
        return events

    def detect_falls(self, tracks: list[Track], frame_idx: int) -> list[AnalyticsEvent]:
        """Detect potential falls."""

        now = datetime.now(timezone.utc)
        events: list[AnalyticsEvent] = []
        for track in tracks:
            if len(track.history) < 10:
                continue
            if track.track_id in self._fall_last and now - self._fall_last[track.track_id] < self._fall_cooldown:
                continue
            current = track.history[-1]
            previous = track.history[-10]
            if bbox_aspect_ratio(previous.bbox) < 0.8 and bbox_aspect_ratio(current.bbox) > 1.2 and (current.center[1] - previous.center[1]) > 30:
                self._fall_last[track.track_id] = now
                events.append(self._build_event(EventType.FALL, frame_idx, [track.track_id], 1, 0.92, metadata={"velocity": current.velocity}))
        return events

    def detect_fights(self, tracks: list[Track], frame_idx: int) -> list[AnalyticsEvent]:
        """Detect close-proximity aggressive motion."""

        now = datetime.now(timezone.utc)
        events: list[AnalyticsEvent] = []
        for left, right in combinations(tracks, 2):
            pair = tuple(sorted((left.track_id, right.track_id)))
            if pair in self._fight_last and now - self._fight_last[pair] < self._fight_cooldown:
                continue
            current_iou = iou(left.bbox, right.bbox)
            if current_iou > 0.15 and len(left.history) >= 8 and len(right.history) >= 8:
                self._fight_streak[pair] += 1
            else:
                self._fight_streak[pair] = 0
            avg_velocity = (left.velocity + right.velocity) / 2.0
            if self._fight_streak[pair] >= 8 and avg_velocity > 5.0:
                self._fight_last[pair] = now
                events.append(self._build_event(EventType.FIGHT, frame_idx, [left.track_id, right.track_id], 2, 0.9, metadata={"iou": current_iou, "avg_velocity": avg_velocity}))
        return events

    def detect_crowd_surge(self, tracks: list[Track], frame_idx: int) -> list[AnalyticsEvent]:
        """Detect crowd surge inside configured ROIs."""

        events: list[AnalyticsEvent] = []
        zones = self._roi_zones or [{"name": "full_frame", "polygon": None, "surge_threshold": 10}]
        for zone in zones:
            polygon = zone.get("polygon")
            if polygon:
                inside_tracks = [track for track in tracks if point_in_polygon(bbox_center(track.bbox), polygon)]
            else:
                inside_tracks = list(tracks)
            if len(inside_tracks) <= int(zone.get("surge_threshold", 10)):
                continue
            mean_velocity = sum(track.velocity for track in inside_tracks) / max(1, len(inside_tracks))
            if mean_velocity > self._surge_velocity_threshold:
                events.append(self._build_event(EventType.CROWD_SURGE, frame_idx, [track.track_id for track in inside_tracks], len(inside_tracks), 0.85, roi_zone=zone.get("name"), metadata={"mean_velocity": mean_velocity}))
        return events

    def detect_loitering(self, tracks: list[Track], frame_idx: int) -> list[AnalyticsEvent]:
        """Detect loitering in configured ROIs."""

        now = datetime.now(timezone.utc)
        events: list[AnalyticsEvent] = []
        for zone in self._roi_zones:
            polygon = zone.get("polygon", [])
            required_seconds = int(zone.get("loiter_seconds", self._loiter_seconds))
            for track in tracks:
                if not track.history:
                    continue
                if not all(point_in_polygon(state.center, polygon) for state in track.history):
                    continue
                start_time = track.history[0].timestamp
                elapsed = (now - start_time).total_seconds()
                if elapsed < required_seconds:
                    continue
                last = self._loiter_last.get(track.track_id)
                if last and (now - last).total_seconds() < 30:
                    continue
                self._loiter_last[track.track_id] = now
                events.append(self._build_event(EventType.LOITERING, frame_idx, [track.track_id], 1, 0.88, roi_zone=zone.get("name"), metadata={"elapsed_seconds": elapsed}))
        return events

    def _build_event(self, event_type: EventType, frame_idx: int, track_ids: list[int], person_count: int, confidence: float, roi_zone: str | None = None, metadata: dict | None = None) -> AnalyticsEvent:
        """Create an analytics event."""

        return AnalyticsEvent(timestamp=datetime.now(timezone.utc), frame_index=frame_idx, camera_id=self._camera_id, event_type=event_type, track_ids=track_ids, person_count=person_count, confidence=confidence, roi_zone=roi_zone, metadata=metadata or {})

