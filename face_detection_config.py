from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml


def mask_rtsp_url(value: Any) -> str:
    """Mask username:password in RTSP/HTTP URLs before logging or saving to JSON."""
    text = str(value)
    return re.sub(r"^([a-zA-Z]+://)([^/@:]+):([^/@]+)@", r"\1***:***@", text)


class FaceDetectionConfig:
    def __init__(self, config_path: str | os.PathLike[str] | dict[str, Any] | None = None) -> None:
        if isinstance(config_path, dict):
            self.config_path = Path.cwd()
            self.data = config_path
        else:
            self.config_path = Path(config_path or "face_detect_config.yaml")
            self.data = self._load_config()
        self._validate()

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.is_absolute():
            self.config_path = (Path.cwd() / self.config_path).resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @property
    def model_path(self) -> Path:
        return self._resolve_path(self.data.get("model")) or Path(self.data.get("model", "yolov11n-face.pt"))

    @property
    def source(self) -> str | Path | None:
        value = self.data.get("source")
        if value in (None, ""):
            return None

        if isinstance(value, str) and value.strip() == "${RTSP_URL}":
            env_url = os.environ.get("RTSP_URL", "").strip()
            if not env_url:
                raise ValueError("Environment variable RTSP_URL is not set while source is '${RTSP_URL}'.")
            return env_url

        if isinstance(value, str) and value.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return value

        if isinstance(value, os.PathLike):
            path = Path(value)
        else:
            path = Path(str(value))

        if path.is_absolute():
            return path
        return (self.config_path.parent / path).resolve()

    @property
    def source_type(self) -> str:
        source_type = str(self.data.get("source_type", "")).strip().lower()
        if source_type:
            return source_type

        source_value = self.source
        if isinstance(source_value, str) and source_value.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return "rtsp"

        suffix = Path(source_value).suffix.lower() if source_value else ""
        return "video" if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm"} else "image"

    @property
    def output_dir(self) -> Path:
        return self._resolve_path(self.data.get("output_dir", "runs/face_demo")) or (self.config_path.parent / "runs" / "face_demo")

    @property
    def conf(self) -> float:
        return float(self.data.get("conf", 0.25))

    @property
    def imgsz(self) -> int:
        return int(self.data.get("imgsz", 640))

    @property
    def min_size(self) -> int:
        return int(self.data.get("min_size", 30))

    @property
    def max_frames(self) -> int:
        return int(self.data.get("max_frames", 10))

    @property
    def capture_interval_sec(self) -> float:
        return float(self.data.get("capture_interval_sec", 1.0))

    @property
    def mask_threshold(self) -> float:
        return float(self.data.get("mask_threshold", 0.15))

    @property
    def recognition_backend(self) -> str:
        return str(self.data.get("recognition_backend", "dlib")).strip().lower()

    @property
    def recognition_threshold(self) -> float | None:
        val = self.data.get("recognition_threshold")
        return None if val is None else float(val)

    @property
    def blacklist_dir(self) -> Path:
        value = self.data.get("blacklist_dir", "blacklist_faces")
        if isinstance(value, str) and value.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return Path(value)
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.config_path.parent / path).resolve()

    def _validate(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        if not self.source:
            raise FileNotFoundError("No source specified")

        source_value = self.source
        if isinstance(source_value, str) and source_value.startswith(("rtsp://", "rtmp://", "http://", "https://")):
            return
        if not Path(source_value).exists():
            raise FileNotFoundError(f"Source file not found: {self.source}")

    def _resolve_path(self, value: str | os.PathLike[str] | None) -> Path | None:
        if value in (None, ""):
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        return (self.config_path.parent / path).resolve()
