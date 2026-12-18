import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from face_detection_config import FaceDetectionConfig, mask_rtsp_url

SPEC = importlib.util.spec_from_file_location("face_detect_demo", ROOT / "face_detect_demo.py")
face_detect_demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(face_detect_demo)


class TestFaceDetectDemoConfig(unittest.TestCase):
    def test_load_config(self):
        with patch.dict(os.environ, {"RTSP_URL": "rtsp://example.invalid/live"}):
            cfg = face_detect_demo.load_config(ROOT / "face_detect_config.yaml")
        self.assertEqual(cfg["model"], "yolov11n-face.pt")
        self.assertEqual(cfg["source_type"], "rtsp")
        self.assertTrue(str(cfg["source"]).startswith("rtsp://"))
        self.assertNotIn("192.168.", str(cfg["source"]))

    def test_mask_rtsp_url_hides_credentials(self):
        masked = mask_rtsp_url("rtsp://myuser:mysecret@example.invalid:554/stream")
        self.assertEqual(masked, "[private stream]")
        self.assertNotIn("mysecret", masked)

    def test_env_rtsp_url_required_and_resolved(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            dummy_pt = Path(tmp_dir) / "dummy.pt"
            dummy_pt.write_bytes(b"pt")
            cfg_dict = {"model": str(dummy_pt), "source": "${RTSP_URL}", "source_type": "rtsp"}
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    _ = FaceDetectionConfig(cfg_dict).source
            with patch.dict(os.environ, {"RTSP_URL": "rtsp://demo:pass123@example.invalid:554/live"}, clear=False):
                resolved = FaceDetectionConfig(cfg_dict).source
                self.assertEqual(resolved, "rtsp://demo:pass123@example.invalid:554/live")
