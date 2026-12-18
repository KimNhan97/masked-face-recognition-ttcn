import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import audit_cv as cv
import run_pipeline_demo as demo
from face_detect_demo import load_config
from face_detection_config import FaceDetectionConfig, mask_rtsp_url
from face_detector import FaceDetector


class Configuration(unittest.TestCase):
    def test_invalid_yaml_and_missing_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            with self.assertRaises(FileNotFoundError):
                load_config(path)
            for text in ("[]", "source: [rtsp://example.invalid", ""):
                path.write_text(text, encoding="utf8")
                with self.assertRaises(ValueError) as err:
                    load_config(path)
                self.assertNotIn("example.invalid", str(err.exception))

    def test_local_paths_and_missing_model(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("model: sample.pt\nsource: still.png\n", encoding="utf8")
            with self.assertRaises(FileNotFoundError):
                FaceDetectionConfig(path)
            (path.parent / "sample.pt").touch()
            with self.assertRaises(FileNotFoundError):
                FaceDetectionConfig(path)
            (path.parent / "still.png").touch()
            cfg = FaceDetectionConfig(path)
            self.assertEqual(cfg.source, path.parent / "still.png")
            self.assertEqual(cfg.source_type, "image")

    def test_no_fallback_stream(self):
        with patch.dict(os.environ, {"RTSP_URL": ""}):
            with self.assertRaises(ValueError):
                load_config(cv.HERE / "face_detect_config.yaml")

    def test_json_and_embedded_urls(self):
        url = "rtsp://unit:p%40ss@example.invalid/stream?token=unit"
        self.assertEqual(mask_rtsp_url("x " + url + " " + url),
                         "x [private stream] [private stream]")
        detector = FaceDetector.__new__(FaceDetector)
        detector.source, detector.source_type, detector.results = url, "rtsp", []
        with TemporaryDirectory() as tmp:
            result = detector.save_results_report(Path(tmp) / "report.json")
            self.assertEqual(json.loads(result.read_text())["source"], "[private stream]")


class Evaluation(unittest.TestCase):
    def test_confusion_and_tied_auc(self):
        m = cv.metrics(np.array([1, 1, 0, 0, 0]), np.array([1, 0, 0, 0, 1]),
                       np.array([2, 1, 1, 0, 2]))
        self.assertEqual([m[k] for k in ("TP", "FP", "TN", "FN")], [1, 1, 2, 1])
        self.assertAlmostEqual(m["AUC"], 4 / 6)
        self.assertAlmostEqual(m["BA"], 100 * 7 / 12)
        self.assertEqual((m["Acc"], m["Precision"], m["Recall"], m["F1"]),
                         (60, 50, 50, 50))

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            cv.calibrate(np.array([0.2, 0.5]), np.array([1, 1]))
        with self.assertRaises(ValueError):
            cv.metrics(np.array([0]), np.array([0]), np.array([0.3]))

    def test_fold_both_endpoints(self):
        rows = cv.read_csv(cv.DATA / "predictions_RMFRD_eval_focusface.csv")
        groups = json.loads((cv.DATA / "content_groups.json").read_text())["RMFRD_eval"]
        seen = set()
        for tr, te in cv.split(rows, "Clean5", groups):
            self.assertFalse(seen.intersection(te))
            seen.update(te)
            for key in ("id", "path"):
                def values(indices):
                    return {rows[i][key + s] for i in indices for s in "12"}
                self.assertFalse(values(tr) & values(te))
            self.assertEqual(cv.overlap(rows, tr, te, groups)["Content"], 0)
            self.assertEqual({rows[i]["is_same"] for i in te}, {"0", "1"})
        self.assertEqual(len(seen), 578)

    def test_unordered_and_content_duplicates(self):
        rows = [dict(id1=i, id2=i, path1=i + "/a", path2=i + "/b") for i in "abcdef"]
        rows.append(dict(id1="a", id2="a", path1="a/b", path2="a/a"))
        pairs = cv.split(rows, "Clean5", [["b/b", "c/a"]])
        self.assertEqual(sorted(i for _, te in pairs for i in te), [0, 3, 4, 5])


class Video(unittest.TestCase):
    def test_counts_only_successful_reads(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        cap = MagicMock()
        cap.get.return_value = 3
        cap.read.side_effect = [(True, frame), (False, None), (True, frame)]
        detector = MagicMock()

        def face(label, status):
            return MagicMock(bbox=(0, 0, 1, 1), metadata={"matched_identity": label},
                             blacklist_status=status)

        detector._detect_frame.side_effect = [
            [face("nhan_test", "blacklist"), face("other", "blacklist")],
            [face("nhan_test", "non_blacklist")]]
        with TemporaryDirectory() as tmp, patch.object(demo.cv2, "VideoCapture", return_value=cap), \
                patch.object(demo, "annotate_frame", return_value=frame):
            r = demo.run_video_eval(Path("test.mp4"), "dlib", .55, Path(tmp), 3, detector=detector)
            self.assertEqual([r[k] for k in ("frames_sampled", "faces_detected",
                                             "blacklist_hits", "nhan_hits")], [2, 3, 2, 1])
            self.assertEqual(json.loads((Path(tmp) / "frames_test_dlib.json").read_text())["read"],
                             [0, 2])
            self.assertEqual([x["frame_index"] for x in r["records"]], [0, 0, 2])
