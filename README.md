# Hệ thống phát hiện và gợi ý điều trị mụn trên khuôn mặt dựa vào học sâu

Pipeline 4 tầng: YOLO11 phát hiện từng nốt mụn → CNN phân loại 6 loại tổn thương → mô hình học máy đánh giá mức độ (thang Hayashi) → mô hình gợi ý phác đồ T0–T5 theo hướng dẫn AAD 2024 / Bộ Y tế. Có ứng dụng web FastAPI.

## Kết quả trên tập kiểm thử

| Tầng | Mô hình chốt (chọn theo tập val) | Kết quả |
|---|---|---|
| Phát hiện (nhãn ACNE04-v2, 238 ảnh, 6.041 nốt) | YOLO11s, 3 lượt suy luận (1280, 1280+TTA, 1536) gộp WBF | P 58,6% · R 54,9% · F1 56,7% · mAP@50 55,8% · mAP@50-95 21,5% |
| Phân loại 6 lớp (1.470 crop) | Ensemble DINOv2 ViT-B/14 ×2 + ConvNeXt-S IN-22k + ConvNeXt-S | Acc 72,9% · Macro-F1 65,0% · Top-2 90,3% · Top-3 96,7% |
| Phân loại, nốt tin cậy ≥ 0,64 | Ngưỡng chọn trên val | Đúng 85,6% trên 68,2% số nốt (còn lại hiển thị "chưa chắc chắn") |
| Mức độ Hayashi (nhãn bác sĩ ACNE04, 292 ảnh) | ConvNeXt-S toàn ảnh + Logistic Regression trên số đếm (w=0,8) | Acc 82,5% · Macro-F1 79,5% · QWK 0,89 (CNN đơn 83,2%) |
| Gợi ý phác đồ | XGBoost | Acc 64,4% · Macro-F1 61,0% (luật trên số đếm AI: 50,9%) |

Kết quả ban đầu (trước khi làm lại): detector mAP@50 29,8%, F1 37,6%. Khoảng 14,7% nhãn loại tổn thương của bộ Syed có dấu hiệu sai (`models/noisy_labels.json`); 34% crop test lấy từ ảnh 294×222 px (độ chính xác 61,6% so với 78,6% trên ảnh độ phân giải cao).

## Chạy ứng dụng web

```
chay_web.bat
```

hoặc:

```
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Mở http://127.0.0.1:8010. Không có GPU vẫn chạy được trên CPU (chậm hơn; GPU RTX 4060 khoảng 1,5 giây/ảnh).

## Cài đặt môi trường mới

```
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
npm install
npx playwright install chromium
```

## Tái lập toàn bộ huấn luyện (GPU)

| Bước | Lệnh | Kết quả |
|---|---|---|
| 1. Chuẩn bị dữ liệu (tải parquet vào `data/raw/`) | `python src/prepare_data.py` rồi `python src/prepare_v2.py` | ảnh 1728px, nhãn YOLO toàn ảnh + tile |
| 2. Crop phân loại | `python src/prepare_classifier.py` | `data/processed/cls/` |
| 3. Detector | `python src/train_detector.py --exp A2_full640 C2_tile640 B2_full1280 --epochs 60` | `runs/detect/*` |
| 4. Đánh giá detector | `python src/eval_detector.py --runs A2_full640 C2_tile640 B2_full1280` | `models/detector_test_metrics.json` |
| 5. Classifier | `python src/train_classifier.py` và `--arch convnext_small --epochs 40 --batch 32 --lr 2e-4` | `models/classifier_*.pt` |
| 6. Classifier v2 | `python src/prepare_classifier.py --out cls_c3_s320 --context 3.0 --size 320`, `python src/find_noisy_labels.py`, `python src/train_classifier_v2.py --arch ... --tag ...` (xem `logs/run_cls_v2.sh`, `logs/run_queue4.sh`) | `models/classifier_v2_*.pt` |
| 7. Ensemble + gộp detector | `python src/eval_ensemble_v2.py`, `python src/eval_detector_ensemble.py` | `models/*_ensemble*_metrics.json` |
| 8. Mức độ CNN | `python src/train_severity_cnn.py` | `models/severity_cnn.pt` |
| 9. Chốt cấu hình | `python src/finalize_v2.py` | `models/pipeline_config.json` |
| 10. Mức độ + phác đồ | `python src/train_decision.py` | `models/*.joblib` |

Nguồn dữ liệu: ACNE04 (HuggingFace `Layered-Labs/ACNE04`), ACNE04-v2 (github.com/AIpourlapeau/acne04v2), bộ loại tổn thương `SyedAliJafri/acne-detection-dataset`.

## Kiểm thử

```
npx playwright test
```

Ảnh chụp giao diện lưu trong `screenshots/`.

## Báo cáo

`baocao/build.bat` sinh `baocao/output/bao_cao_do_an.docx` và `.pdf` (cần Microsoft Word). Thông tin sinh viên, trường, GVHD sửa trong dict `INFO` ở đầu `baocao/main_report.py`.

Lưu ý: kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.
