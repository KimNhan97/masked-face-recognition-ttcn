import os
import subprocess
import cv2
import numpy as np

RTSP_URL = os.environ.get("RTSP_URL", "rtsp://username:password@<camera-ip>:554/live")

WIDTH = 640
HEIGHT = 480


def read_exact_bytes(stream, size: int) -> bytes:
    """Read exactly `size` bytes from a stream, accumulating partial chunks."""
    chunks = []
    remaining = size

    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f"Stream ended before {size} bytes were received")
        chunks.append(chunk)
        remaining -= len(chunk)

    return b"".join(chunks)


def main() -> None:
    cmd = [
        "ffmpeg",
        "-rtsp_transport", "tcp",
        "-nostdin",
        "-loglevel", "error",
        "-i", RTSP_URL,
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-vf", f"scale={WIDTH}:{HEIGHT}",
        "-",
    ]

    print("[INFO] Đang kết nối RTSP...")
    print("[INFO] Command:", " ".join(cmd))

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        bufsize=10**8,
    )

    frame_size = WIDTH * HEIGHT * 3

    try:
        while True:
            try:
                raw_frame = read_exact_bytes(process.stdout, frame_size)
            except EOFError as exc:
                print(f"\n[ERROR] FFmpeg không trả về frame đầy đủ: {exc}")
                error = process.stderr.read().decode("utf-8", errors="ignore")
                if error:
                    print("\n===== FFMPEG ERROR =====")
                    print(error)
                break

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))
            cv2.imshow("RTSP Camera", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if process.poll() is None:
            process.kill()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()