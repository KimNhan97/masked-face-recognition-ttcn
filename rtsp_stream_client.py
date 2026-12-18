from __future__ import annotations

import os
import time
import threading
from pathlib import Path
from typing import Optional

from face_detection_config import stream_from_env

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2
import numpy as np


class RTSPStreamClient:
    def __init__(
        self,
        stream_url: str,
        save_dir: str | os.PathLike[str] | None = None,
        max_frames: int = 10,
        capture_interval_sec: float = 0.0,
    ) -> None:
        self.stream_url = stream_url
        self.save_dir = Path(save_dir or "runs/rtsp_frames")
        self.max_frames = max_frames
        self.capture_interval_sec = max(0.0, float(capture_interval_sec))
        self.cap: Optional[cv2.VideoCapture] = None
        
        self._frame_count = 0
        self._last_frame: Optional[np.ndarray] = None
        self._connected = False
        self._next_capture_time: float | None = None
        
        # Các biến phục vụ Đa luồng (Multi-threading)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def connect(self) -> bool:
        try:
            self.cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                self.cap.release()
                return False
        except cv2.error:
            raise RuntimeError("Cannot open private stream") from None

        self._connected = True
        self._running = True
        self._next_capture_time = time.monotonic()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Khởi chạy luồng (thread) ngầm để xả buffer liên tục
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        
        return True

    def _update(self) -> None:
        """Luồng chạy ngầm (Background Thread) liên tục đọc và xả bộ đệm của camera."""
        while self._running and self.cap is not None:
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                self._running = False
                return
            if ok and frame is not None:
                # Dùng Lock để tránh xung đột dữ liệu khi luồng chính lấy ảnh
                with self._lock:
                    self._last_frame = frame
            else:
                # Ngủ một chút nếu rớt frame để tránh ngốn 100% CPU
                time.sleep(0.01)

    def get_img(self) -> Optional[np.ndarray]:
        if not self._connected and not self.connect():
            return None

        now = time.monotonic()
        if self._next_capture_time is None:
            self._next_capture_time = now

        # Nếu chưa đến thời gian chụp (chưa đủ interval), trả về None
        if now < self._next_capture_time:
            return None

        # Lấy bản sao của frame mới nhất một cách an toàn
        with self._lock:
            if self._last_frame is None:
                return None
            frame = self._last_frame.copy()

        self._frame_count += 1

        # Xử lý lưu ảnh theo khung thời gian
        if self._frame_count <= self.max_frames:
            save_path = self.save_dir / f"frame_{self._frame_count:02d}.jpg"
            cv2.imwrite(str(save_path), frame)

        # Cập nhật mốc thời gian cho lần bắt frame tiếp theo
        self._next_capture_time += self.capture_interval_sec
        return frame

    def get_last_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def save_last_frame(self, filename: str | None = None) -> Optional[Path]:
        frame_to_save = self.get_last_frame()
        if frame_to_save is None:
            return None
            
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = filename or f"last_frame_{int(time.time())}.jpg"
        save_path = self.save_dir / name
        cv2.imwrite(str(save_path), frame_to_save)
        return save_path

    def close(self) -> None:
        self._running = False
        self._connected = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


if __name__ == "__main__":
    stream_url = stream_from_env()
    # Test thử lấy 5 frame, mỗi frame cách nhau 2 giây
    client = RTSPStreamClient(stream_url=stream_url, save_dir="runs/rtsp_frames", max_frames=5, capture_interval_sec=2.0)

    print("Connecting to RTSP stream...")
    if client.connect():
        print("Connected successfully. Capturing frames...")
        captured = 0
        while captured < client.max_frames:
            frame = client.get_img()
            if frame is not None:
                captured += 1
                print(f"Captured frame {captured}/{client.max_frames}, shape={frame.shape}")
            time.sleep(0.1) # Chờ 0.1s trước khi hỏi lại (mô phỏng vòng lặp thực tế)
    else:
        print("Failed to connect to RTSP stream")

    client.close()