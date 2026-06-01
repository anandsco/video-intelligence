"""End-to-end automated verification for CCTV Integrity Check pipeline."""

import sys
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import cv2
from pathlib import Path
import shutil

# Add backend directory to system path relatively
backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from utils.config import FRAME_DIR
from pipeline.tampering import analyze_tampering
from services.pipeline_runner import run_pipeline
import storage.db as db


class TestCCTVIntegrityPipeline(unittest.TestCase):
    def setUp(self):
        self.run_id = "test_run_integrity_123"
        self.temp_dir = Path(__file__).resolve().parent / "temp_test_frames"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Define clean test files
        self.frame_normal = self.temp_dir / "normal.jpg"
        self.frame_blackout = self.temp_dir / "blackout.jpg"
        self.frame_blur = self.temp_dir / "blur.jpg"
        
        # 1. Normal Frame (medium brightness, sharp)
        normal_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
        # Add some high-contrast lines to keep Laplacian variance high (no blur)
        for i in range(0, 480, 20):
            cv2.line(normal_img, (0, i), (640, i), (0, 0, 0), 2)
        cv2.imwrite(str(self.frame_normal), normal_img)
        
        # 2. Blackout Frame (average brightness < 30)
        black_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imwrite(str(self.frame_blackout), black_img)
        
        # 3. Blur Frame (extremely smooth, low Laplacian variance < 60)
        blur_img = np.ones((480, 640, 3), dtype=np.uint8) * 128
        cv2.imwrite(str(self.frame_blur), blur_img)

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
        # Clear MongoDB test collections if connected
        try:
            db_instance = db._get_db()
            db_instance["runs"].delete_many({"run_id": self.run_id})
            db_instance["integrity_alerts"].delete_many({"run_id": self.run_id})
        except Exception:
            pass

    @patch("pipeline.tampering._get_reader")
    def test_heuristics_and_blackout(self, mock_get_reader):
        # Set up mock EasyOCR reader to return normal clock time
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [ (None, "15:14:09", 0.99) ]
        mock_get_reader.return_value = mock_reader

        # Test normal frame
        res_normal = analyze_tampering(str(self.frame_normal))
        self.assertFalse(res_normal["tampering_flag"])
        self.assertEqual(res_normal["detected_clock"], "15:14:09")

        # Test blackout frame
        res_blackout = analyze_tampering(str(self.frame_blackout))
        self.assertTrue(res_blackout["tampering_flag"])
        self.assertIn("possible_blackout", res_blackout["tampering_reasons"])

        # Test blur frame
        res_blur = analyze_tampering(str(self.frame_blur))
        self.assertTrue(res_blur["tampering_flag"])
        self.assertIn("possible_blur_or_obstruction", res_blur["tampering_reasons"])

    @patch("pipeline.tampering._get_reader")
    def test_clock_jump_anomaly(self, mock_get_reader):
        mock_reader = MagicMock()
        mock_get_reader.return_value = mock_reader

        # Frame 1: 15:14:09
        mock_reader.readtext.return_value = [ (None, "15:14:09", 0.99) ]
        res_1 = analyze_tampering(str(self.frame_normal))
        self.assertEqual(res_1["detected_clock"], "15:14:09")
        self.assertFalse(res_1["tampering_flag"])

        # Frame 2: clock jumped to 15:14:15 (6 seconds difference)
        # Expected elapsed time is 0.6 seconds (e.g. 15 frames sampling gap at 25 fps)
        mock_reader.readtext.return_value = [ (None, "15:14:15", 0.99) ]
        res_2 = analyze_tampering(
            str(self.frame_normal),
            prev_clock_str="15:14:09",
            expected_elapsed_sec=0.6
        )
        self.assertTrue(res_2["tampering_flag"])
        self.assertIn("timestamp_discontinuity", res_2["tampering_reasons"])


if __name__ == "__main__":
    unittest.main()
