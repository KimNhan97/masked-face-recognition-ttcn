# Giải pháp nhận diện đối tượng đeo khẩu trang trong danh sách tại điểm kiểm soát (Masked Face Recognition)

- **Sinh viên thực hiện:** Bùi Thị Kim Nhàn (MSSV: `65132360`, Lớp: `65.CNTT-2`, Trường Đại học Nha Trang)
- **Giảng viên hướng dẫn:** TS. Phạm Thị Thu Thúy
- **Đơn vị thực tập:** Công ty Cổ phần Công nghệ Long Sơn (Người hướng dẫn: Trần Viết Thi)

---

## 1. Cấu trúc mã nguồn

### Phần tự phát triển / tích hợp hệ thống
- `face_detect_config.yaml`, `face_detection_config.py`: Cấu hình YAML (hỗ trợ biến môi trường `RTSP_URL`) và kiểm tra tham số pipeline.
- `rtsp_stream_client.py`: Thu nhận luồng RTSP đa luồng (`threading.Lock`, `time.monotonic`).
- `face_detector.py`: Phát hiện khuôn mặt (`YOLOv11n-face`), kiểm tra sơ bộ trạng thái khẩu trang heuristic và điều phối nhận diện.
- `blacklist_classifier.py`: Bộ trích xuất đặc trưng và đối sánh danh sách theo dõi đa backend (`dlib` 128-D, `kd_maskinv` 512-D, `focusface` 512-D, `elasticface` 512-D).
- `face_detect_demo.py`: Nạp cấu hình (`load_config`) và chạy pipeline theo cấu hình YAML.
- `benchmark.py`: Đánh giá định lượng 5 cấu hình mô hình trên `MFR2` và `RMFRD_eval` theo cả giao thức `10-fold KFold` theo cặp và kiểm chứng chéo chia tách danh tính (`--identity-disjoint-only`), xuất `benchmark_results.csv` và `ketqua/benchmark/`.
- `run_pipeline_demo.py`: Kiểm thử end-to-end trên video thực tế (lấy mẫu 15 khung hình/video), xuất video minh họa, `ketqua/pipeline_demo/internal_video_summary.csv` và in 2 bảng tổng hợp ra terminal.
- `tests/`: Bộ kiểm thử đơn vị (`test_blacklist_classifier.py`, `test_face_detect_demo.py`, `test_rtsp.py`).

### Phần kế thừa từ các repository mã nguồn mở (Submodules)
- `masked-face-recognition-kd/`: https://github.com/fdbtrs/Masked-Face-Recognition-KD.git
- `FocusFace/`: https://github.com/NetoPedro/FocusFace
- `ElasticFace/`: https://github.com/fdbtrs/ElasticFace
- `Self-restrained-Triplet-Loss/`: https://github.com/fdbtrs/Self-restrained-Triplet-Loss

> **Lưu ý bảo mật & dữ liệu nội bộ:** Repository công khai **không** chứa thông tin đăng nhập RTSP thật, video camera nội bộ (`HDvideo/`), ảnh mẫu nhân sự (`blacklist/`) hay video kết quả có khuôn mặt thật. Các tệp trọng số (`.pt`, `.pth`, `.mdl`) và bộ dữ liệu công khai (`datasets/`) cũng không đưa trực tiếp lên GitHub do giới hạn dung lượng.

---

## 2. Cài đặt môi trường & Chuẩn bị dữ liệu, trọng số

### 2.1. Clone repository và cài thư viện (Python 3.12)
```powershell
git clone --recurse-submodules https://github.com/KimNhan97/masked-face-recognition-ttcn.git
cd masked-face-recognition-ttcn
python -m pip install torch torchvision opencv-python ultralytics face_recognition scikit-learn psutil pyyaml matplotlib
```

### 2.2. Nguồn tải và vị trí đặt các tệp trọng số (Weights)
Tải các tệp pretrained từ repository gốc của từng tác giả và đặt đúng vào các đường dẫn sau:
- `yolov11n-face.pt`: đặt tại thư mục gốc (`masked-face-recognition-ttcn/yolov11n-face.pt`), nguồn: [akanametov/yolo-face](https://github.com/akanametov/yolo-face).
- `masked-face-recognition-kd/weights/MaskInvHG_backbone.pth`: nguồn: [fdbtrs/Masked-Face-Recognition-KD](https://github.com/fdbtrs/Masked-Face-Recognition-KD).
- `FocusFace/weights/focus_face_w_pretrained.mdl`: nguồn: [NetoPedro/FocusFace](https://github.com/NetoPedro/FocusFace).
- `ElasticFace/weights/ElasticFaceArcAug_backbone.pth`: nguồn: [fdbtrs/ElasticFace](https://github.com/fdbtrs/ElasticFace).

### 2.3. Nguồn tải và cấu trúc thư mục dữ liệu (Datasets)
Đặt hai bộ dữ liệu công khai vào thư mục `datasets/` đúng cấu trúc mà `benchmark.py` đọc:
1. **MFR2** (nguồn: [MaskTheFace / Anwar et al.](https://github.com/aqeelanwar/MaskTheFace)):
   ```text
   datasets/mfr2/mfr2/
   ├── mfr2_labels.txt
   ├── pairs.txt
   └── <TenDanhTinh>/<TenDanhTinh>_0001.png ...
   ```
2. **RMFRD_eval** (trích lọc 98 danh tính / 1.000 cặp từ [WHU-RMFRD](https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset)):
   ```text
   datasets/rmfrd_eval/
   ├── manifest.csv
   ├── pairs.csv
   └── images/<TenDanhTinh>/(masked|unmasked)/*.jpg
   ```

---

## 3. Lệnh chạy kiểm thử, thực nghiệm & phạm vi tái lập

> **Phân biệt phạm vi tái lập từ repository công khai:**
> - **Chạy được ngay sau khi clone & cài thư viện:** Bộ kiểm thử đơn vị (`tests/`) và tái tính thống kê chia tách danh tính từ các tệp `ketqua/benchmark/predictions_*.csv` đã lưu sẵn (`--identity-disjoint-only`).
> - **Cần tự chuẩn bị thêm tệp ngoài GitHub:** Chạy lại toàn bộ `python benchmark.py` yêu cầu tải thêm 4 tệp trọng số (Mục 2.2) và bộ dữ liệu `MFR2`, `RMFRD_eval` (Mục 2.3); chạy `run_pipeline_demo.py` yêu cầu có thêm các video trong `HDvideo/` và ảnh mẫu trong `blacklist/` (không công khai trên GitHub).

### 3.1. Chạy bộ kiểm thử đơn vị (không cần trọng số hay dữ liệu nội bộ)
```powershell
python -m unittest discover -s tests -v
```

### 3.2. Chạy benchmark định lượng trên `MFR2` và `RMFRD_eval`
```powershell
# Tái tính ngay bảng Strict 5-Fold Identity-Disjoint (Balanced Accuracy, TPR, TNR) từ predictions_*.csv có sẵn
python benchmark.py --identity-disjoint-only

# Kiểm tra danh sách 5 cấu hình mô hình (yêu cầu đã đặt đủ trọng số tại Mục 2.2)
python -c "import benchmark; print([m['name'] for m in benchmark.build_models()])"

# Chạy toàn bộ benchmark từ ảnh gốc (yêu cầu đủ trọng số Mục 2.2 và dữ liệu Mục 2.3)
python benchmark.py
```

### 3.3. Chạy pipeline theo cấu hình YAML (RTSP qua biến môi trường)
```powershell
$env:RTSP_URL = "rtsp://<username>:<password>@<camera-ip>:554/stream"
python face_detect_demo.py --config face_detect_config.yaml
```

### 3.4. Chạy pipeline end-to-end trên video (khi có thư mục `HDvideo/` và `blacklist/`)
```powershell
python -u run_pipeline_demo.py --samples 15
```

---

## 4. Kết quả thực nghiệm đã lưu sẵn trong repository
- `benchmark_results.csv`: Tổng hợp `Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`, `Latency (ms)`, `FPS`, `RAM`, `CPU` trên `MFR2` (848 cặp) và `RMFRD_eval` (1.000 cặp).
- `ketqua/benchmark/benchmark_detailed.csv` & `benchmark_identity_disjoint.csv`: Dữ liệu chi tiết 10-fold theo cặp và đối chứng chia tách danh tính.
- `ketqua/benchmark/predictions_*.csv`, `environment_info.json`, `charts/*.png`: Dự đoán từng cặp, thông số phần cứng và 4 biểu đồ so sánh.
- `ketqua/pipeline_demo/internal_video_summary.csv` & `internal_video_detections.csv`: Kết quả kiểm thử end-to-end trên 4 video thực tế (15 khung hình mẫu/video).
