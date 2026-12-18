from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent
# Ensure installed ultralytics package takes priority over legacy local ultralytics/ directory
from face_detection_config import FaceDetectionConfig
from face_detector import FaceDetector


def annotate_frame(frame: np.ndarray, detections: list[Any]) -> np.ndarray:
    canvas = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        is_bl = det.blacklist_status == "blacklist"
        color = (0, 0, 255) if is_bl else (0, 200, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        ident = det.metadata.get("matched_identity") or "unknown"
        score = det.metadata.get("match_score")
        mask_txt = det.mask_status or "unknown"
        score_txt = f"{score:.2f}" if score is not None else "-"
        if is_bl:
            label = f"ALERT: {ident} ({score_txt}) | {mask_txt}"
        else:
            label = f"NON-BL ({ident}:{score_txt}) | {mask_txt}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y1 - th - 10)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, y_top + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_video_eval(
    video_path: Path,
    backend: str,
    threshold: float,
    out_dir: Path,
    sample_count: int = 15,
    save_demo_video: bool = False,
    detector: FaceDetector | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if detector is None:
        cfg = FaceDetectionConfig({
            "model": str(ROOT / "yolov11n-face.pt"),
            "source": str(video_path),
            "source_type": "video",
            "output_dir": str(out_dir),
            "conf": 0.25,
            "imgsz": 640,
            "min_size": 30,
            "blacklist_dir": str(ROOT / "blacklist"),
            "recognition_backend": backend,
            "recognition_threshold": threshold,
        })
        detector = FaceDetector(cfg)
    else:
        detector.source = video_path
        detector.source_type = "video"
        detector.output_dir = out_dir
        detector.results = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0 or sample_count <= 0:
        cap.release()
        raise ValueError("Expected positive frame and sample counts")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    indices = sorted(set(int(i * (total_frames - 1) / max(1, sample_count - 1)) for i in range(sample_count)))
    writer = None
    if save_demo_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_dir / f"demo_{video_path.stem}_{backend}.mp4"), fourcc, 3.0, (w, h))

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    t_start = time.perf_counter()

    records: list[dict[str, Any]] = []
    sampled = []
    saved_snapshots = 0
    for fi in indices:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, fi):
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        sampled.append(fi)
        dets = detector._detect_frame(frame, frame_index=fi, source_type="video")
        detector.results.extend(dets)

        annotated = annotate_frame(frame, dets)
        if writer is not None:
            writer.write(annotated)
        if dets and saved_snapshots < 5:
            cv2.imwrite(str(out_dir / f"snapshot_{video_path.stem}_{backend}_f{fi:04d}.jpg"), annotated)
            saved_snapshots += 1

        for d in dets:
            records.append({
                "video": video_path.name,
                "backend": backend,
                "frame_index": fi,
                "bbox": str(d.bbox),
                "det_conf": d.metadata.get("confidence"),
                "mask_status": d.mask_status,
                "blacklist_status": d.blacklist_status,
                "matched_identity": d.metadata.get("matched_identity"),
                "match_score": d.metadata.get("match_score"),
            })

    elapsed = time.perf_counter() - t_start
    cpu_pct = proc.cpu_percent(interval=None)
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    cap.release()
    if writer is not None:
        writer.release()

    (out_dir / f"frames_{video_path.stem}_{backend}.json").write_text(
        json.dumps({"requested": indices, "read": sampled}), encoding="utf-8"
    )
    detector.save_results_report(out_dir / f"report_{video_path.stem}_{backend}.json")
    return {
        "video": video_path.name,
        "backend": backend,
        "threshold": threshold,
        "frames_sampled": len(sampled),
        "faces_detected": len(records),
        "blacklist_hits": sum(1 for r in records if r["blacklist_status"] == "blacklist"),
        "nhan_hits": sum(
            1 for r in records
            if r["blacklist_status"] == "blacklist" and str(r["matched_identity"]).startswith("nhan")
        ),
        "elapsed_sec": round(elapsed, 2),
        "pipeline_fps": round(len(sampled) / elapsed, 2) if elapsed > 0 else 0.0,
        "rss_mb": round(rss_mb, 1),
        "cpu_pct": round(cpu_pct, 1),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end pipeline verification & demo generation")
    parser.add_argument("--samples", type=int, default=15, help="Sampled frames per video")
    args = parser.parse_args()

    demo_root = ROOT / "ketqua" / "pipeline_demo"
    demo_root.mkdir(parents=True, exist_ok=True)

    # Thresholds calibrated from MFR2 benchmark (with slightly stricter margin for kd_maskinv)
    configs = [
        ("dlib", 0.55),
        ("elasticface", 0.14),
        ("kd_maskinv", 0.20),
        ("focusface", 0.43),
    ]
    videos = [
        ROOT / "HDvideo" / "mask_nhan.mp4",
        ROOT / "HDvideo" / "no_mask_nhan.mp4",
        ROOT / "HDvideo" / "HD1.mp4",
        ROOT / "HDvideo" / "HD2.mp4",
    ]

    summary_rows = []
    all_records = []
    for backend, thr in configs:
        print(f"\n=== Đang khởi tạo pipeline cho backend: {backend} (threshold={thr}) ===")
        shared_cfg = FaceDetectionConfig({
            "model": str(ROOT / "yolov11n-face.pt"),
            "source": str(videos[0]),
            "source_type": "video",
            "output_dir": str(demo_root / backend),
            "conf": 0.25,
            "imgsz": 640,
            "min_size": 30,
            "blacklist_dir": str(ROOT / "blacklist"),
            "recognition_backend": backend,
            "recognition_threshold": thr,
        })
        shared_detector = FaceDetector(shared_cfg)
        if not shared_detector.blacklist_classifier._templates:
            raise ValueError("No usable reference embeddings")
        for vp in videos:
            print(f"--- Đang xử lý video: {vp.name} ({backend}) ---")
            save_vid = (vp.stem in ("mask_nhan", "HD1") and backend in ("elasticface", "kd_maskinv", "focusface"))
            res = run_video_eval(
                vp,
                backend=backend,
                threshold=thr,
                out_dir=demo_root / backend,
                sample_count=args.samples,
                save_demo_video=save_vid,
                detector=shared_detector,
            )
            recs = res.pop("records")
            all_records.extend(recs)
            summary_rows.append(res)
            print("[SUMMARY]", res)

    with (demo_root / "internal_video_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (demo_root / "internal_video_detections.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["video", "backend", "frame_index", "bbox", "det_conf", "mask_status",
                  "blacklist_status", "matched_identity", "match_score"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_records)

    print("[OK] End-to-end pipeline demo outputs saved to:", demo_root)
    print_demo_tables(summary_rows, ROOT / "benchmark_results.csv")


def _print_table(title: str, headers: list[str], rows: list[list[str]], align_right: set[int] | None = None) -> None:
    align_right = align_right or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    def fmt_row(vals: list[str]) -> str:
        parts = []
        for i, val in enumerate(vals):
            parts.append(val.rjust(widths[i]) if i in align_right else val.ljust(widths[i]))
        return "| " + " | ".join(parts) + " |"

    print(f"\n{'=' * len(sep)}")
    print(f"  {title}")
    print(f"{'=' * len(sep)}")
    print(sep)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)


def print_demo_tables(summary_rows: list[dict[str, Any]], benchmark_csv: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if benchmark_csv.exists():
        with benchmark_csv.open("r", encoding="utf-8") as f:
            b_rows = list(csv.DictReader(f))
        if b_rows:
            _print_table(
                "BẢNG 1: KẾT QUẢ ĐÁNH GIÁ CÁC MÔ HÌNH TRÊN DATASET CÔNG KHAI (benchmark_results.csv)",
                ["Tập dữ liệu", "Mô hình", "Độ chính xác (%)", "Precision (%)", "Recall (%)", "F1-score (%)", "Độ trễ (ms)", "FPS"],
                [
                    [
                        r["Dataset"],
                        r["Model"],
                        r["Accuracy (%)"],
                        r["Precision (%)"],
                        r["Recall (%)"],
                        r["F1-score (%)"],
                        r["Latency (ms)"],
                        r["FPS"],
                    ]
                    for r in b_rows
                ],
                align_right={2, 3, 4, 5, 6, 7},
            )
            print("-> Ý nghĩa Bảng 1: So sánh độ chính xác (10-fold CV) và tốc độ suy luận trên ảnh cắt sẵn từ MFR2 & RMFRD_eval.")

    if summary_rows:
        _print_table(
            "BẢNG 2: KẾT QUẢ CHẠY PIPELINE END-TO-END TRÊN 4 VIDEO NỘI BỘ",
            ["Video kiểm thử", "Mô hình", "Ngưỡng", "Số mặt", "Tổng cảnh báo", "Nhãn nhan*", "Nhãn khác", "Không cảnh báo", "FPS", "Thời gian (s)", "RSS (MiB)"],
            [
                [
                    str(r["video"]),
                    str(r["backend"]),
                    str(r["threshold"]),
                    str(r["faces_detected"]),
                    str(r["blacklist_hits"]),
                    str(r["nhan_hits"]),
                    str(int(r["blacklist_hits"]) - int(r["nhan_hits"])),
                    str(int(r["faces_detected"]) - int(r["blacklist_hits"])),
                    str(r["pipeline_fps"]),
                    str(r["elapsed_sec"]),
                    str(r["rss_mb"]),
                ]
                for r in summary_rows
            ],
            align_right={2, 3, 4, 5, 6, 7, 8, 9},
        )
        print("Đếm theo lượt phát hiện. Chưa có nhãn chuẩn để kết luận đúng hoặc sai.")


if __name__ == "__main__":
    main()
