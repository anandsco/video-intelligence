"""Unit tests for the Video Event Detection, Clipping, and Captioning System."""

import json
from pathlib import Path
import pytest
import numpy as np
import cv2
from fastapi.testclient import TestClient

from configs import config
from main import app
from detector.feature_extractor import VideoFeatureExtractor
from detector.event_detector import compute_cosine_distance, detect_candidate_events
from detector.importance_scorer import compute_temporal_iou, run_temporal_nms, ImportanceScorer

client = TestClient(app)

@pytest.fixture
def dummy_video(tmp_path) -> Path:
    """Fixture to generate a short mock video for testing."""
    video_file = tmp_path / "test_video.mp4"
    # Create a simple video with 30 frames, white squares moving across black background
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(video_file), fourcc, 10.0, (width, height))
    
    for i in range(30):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Add a moving white rectangle to simulate motion
        cv2.rectangle(frame, (i * 5, 50), (i * 5 + 40, 90), (255, 255, 255), -1)
        out.write(frame)
    out.release()
    return video_file

def test_health_endpoint():
    """Verify that the FastAPI health check route works."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "video-event-pipeline"}

def test_temporal_iou():
    """Verify 1D Temporal IoU calculation."""
    # Perfect overlap
    assert compute_temporal_iou((0, 10), (0, 10)) == 1.0
    # No overlap
    assert compute_temporal_iou((0, 5), (6, 10)) == 0.0
    # Partial overlap
    assert compute_temporal_iou((0, 10), (5, 15)) == 5.0 / 15.0  # intersection=5, union=15
    # Contained overlap
    assert compute_temporal_iou((2, 8), (0, 10)) == 6.0 / 10.0  # intersection=6, union=10

def test_temporal_nms():
    """Verify Non-Maximum Suppression (NMS) for overlapping event proposals."""
    # Setup candidate segments: (start, end, score)
    candidates = [
        (0.0, 10.0, 0.9),  # Highest score
        (1.0, 9.0, 0.8),   # Overlaps significantly with first -> should be suppressed
        (12.0, 15.0, 0.7), # No overlap with first -> should be kept
        (13.0, 14.5, 0.4), # Overlaps with third -> should be suppressed
    ]
    
    results = run_temporal_nms(candidates, iou_threshold=0.4)
    # Check that only two events are kept
    assert len(results) == 2
    # Ensure they are the high-scoring ones
    assert results[0][0] == 0.0  # 0.0 - 10.0 (score 0.9)
    assert results[1][0] == 12.0 # 12.0 - 15.0 (score 0.7)

def test_feature_extractor_fallback():
    """Verify feature extractor fallback defaults and method outputs."""
    extractor = VideoFeatureExtractor()
    assert extractor.mode in ["videomae", "resnet50", "histogram"]
    
    # Create test frames
    frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(5)]
    emb = extractor.extract_window_features(frames)
    assert isinstance(emb, np.ndarray)
    assert len(emb) > 0

def test_cosine_distance():
    """Verify computation of cosine distance."""
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([1.0, 0.0, 0.0])
    # Orthogonal vectors should have cosine distance of 1.0
    assert pytest.approx(compute_cosine_distance(v1, v2)) == 1.0
    # Identical vectors should have cosine distance of 0.0
    assert pytest.approx(compute_cosine_distance(v1, v3)) == 0.0

def test_status_endpoint_invalid_job():
    """Verify endpoint 404 behavior for invalid job IDs."""
    response = client.get("/status/invalid-job-id")
    assert response.status_code == 404
    assert "Job ID not found" in response.json()["detail"]

def test_events_endpoint_invalid_job():
    """Verify endpoint 404 behavior for invalid job IDs on events fetch."""
    response = client.get("/events/invalid-job-id")
    assert response.status_code == 404
    assert "Job ID not found" in response.json()["detail"]

def test_clip_endpoint_invalid_id():
    """Verify endpoint 404 behavior for invalid event IDs."""
    response = client.get("/clip/invalid-evt-id")
    assert response.status_code == 404
    assert "Event clip not found" in response.json()["detail"]
