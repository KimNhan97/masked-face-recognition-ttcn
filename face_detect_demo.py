from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any


os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

from face_detector import FaceDetector
from face_detection_config import FaceDetectionConfig, mask_rtsp_url, read_yaml, stream_from_env


def load_config(config_path: str | os.PathLike[str] = "face_detect_config.yaml") -> dict[str, Any]:
    """Load YAML configuration dictionary for face_detect_demo."""
    path = Path(config_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    data = read_yaml(path)
    source = data.get("source")
    if isinstance(source, str) and source.strip() == "${RTSP_URL}":
        data["source"] = stream_from_env()
    elif isinstance(source, str) and "://" in source:
        raise ValueError("Use the RTSP_URL environment variable for streams")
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
                "Kích hoạt cảnh báo" if blacklist_status == "blacklist"
                else "Không kích hoạt cảnh báo"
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
