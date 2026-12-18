from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

from face_detector import FaceDetector
from face_detection_config import FaceDetectionConfig, mask_rtsp_url


def load_config(config_path: str | os.PathLike[str] = "face_detect_config.yaml") -> dict[str, Any]:
    """Load YAML configuration dictionary for face_detect_demo."""
    path = Path(config_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if isinstance(data.get("source"), str) and data["source"].strip() == "${RTSP_URL}":
        data["source"] = os.environ.get("RTSP_URL", "rtsp://username:password@<camera-ip>:554/stream")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run face detection with YAML config")
    parser.add_argument("--config", default="face_detect_config.yaml", help="Path to YAML config file")
    args = parser.parse_args()

    config = FaceDetectionConfig(args.config)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {config.model_path}")
    print(f"Source type: {config.source_type}")
    print(f"Source: {mask_rtsp_url(config.source)}")
    print(f"Output dir: {config.output_dir}")

    face_detector = FaceDetector(config)
    results, saved_paths = face_detector.run(output_dir=config.output_dir)
    first_result = face_detector.get_result(0)

    print(f"Saved {len(saved_paths)} face crops")
    print(f"Total detected results: {len(results)}")

    if results:
        for idx, result in enumerate(results, start=1):
            mask_status = result.mask_status or "unknown"
            blacklist_status = result.blacklist_status or "non_blacklist"
            mask_text = {
                "mask": "Người này đang đeo khẩu trang",
                "no_mask": "Người này không đeo khẩu trang",
                "unknown": "Không xác định khẩu trang",
            }.get(mask_status, "Không xác định khẩu trang")
            blacklist_text = (
                "Người này thuộc danh sách blacklist" if blacklist_status == "blacklist"
                else "Người này không thuộc danh sách blacklist"
            )
            print(
                f"Result {idx}: frame={result.frame_index}, bbox={result.bbox}, {mask_text}, {blacklist_text}"
            )

    if first_result is not None:
        print(f"First result bbox: {first_result.bbox}")
    if face_detector.last_report_path is not None:
        print(f"Report saved to: {face_detector.last_report_path}")


if __name__ == "__main__":
    main()
