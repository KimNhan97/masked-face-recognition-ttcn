from pathlib import Path
import importlib.util
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPEC = importlib.util.spec_from_file_location("face_detect_demo", ROOT / "face_detect_demo.py")
face_detect_demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(face_detect_demo)


class TestFaceDetectDemoConfig(unittest.TestCase):
    def test_load_config(self):
        cfg = face_detect_demo.load_config(ROOT / "face_detect_config.yaml")
        self.assertEqual(cfg["model"], "yolov11n-face.pt")
        self.assertEqual(cfg["source_type"], "rtsp")
        self.assertTrue(str(cfg["source"]).startswith("rtsp://"))
        self.assertNotIn("192.168.", str(cfg["source"]))
