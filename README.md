# Building Footprint Segmentation - V10 Ensemble

Mô hình trích xuất ranh giới nhà từ ảnh UAV/GeoTIFF sử dụng Ensemble **Unet (ConvNeXt-Tiny + MiT-B2 + scSE)**, tự căn GSD, hỗ trợ suy luận cuốn chiếu cho ảnh UAV cỡ lớn không tràn RAM và hậu xử lý nắn góc đa giác.

## Cấu trúc mã nguồn
- `code_predict_moi_nhat.py`: Script suy luận chính thức (Ensemble V10, TTA x4, xuất `.shp` và `_mask.tif`).
- `code_train_moi_nhat.py`: Script fine-tune cuốn chiếu V9 -> V10.
- `code_train_noitiep_v10.py`: Script chạy nối tiếp epoch cuối cho `mit_b2` trên GPU VRAM 4GB.
- `train_v10_log.txt`: Log huấn luyện và điểm Val của bản V10.

## 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

## 2. Tải trọng số V10
1. Vào mục **Releases** bên phải repository này để tải 2 file trọng số:
   - `best_convnext_v10.pth`
   - `best_mit_b2_v10.pth`
2. Tạo thư mục `checkpoints_v10/` ngay tại thư mục gốc dự án và đặt 2 file `.pth` vào đó.

## 3. Chạy dự đoán
```bash
python code_predict_moi_nhat.py --tif "duong_dan/anh_uav.tif" --out "thu_muc_ket_qua"
```

Tùy chọn thêm:
- Đánh giá với nhãn chuẩn: `--gt "duong_dan/nhan_chuan.shp"`
- Chạy nhanh x4 cho ảnh cực lớn: `--tta 1` (mặc định `--tta 4`)
- Điều chỉnh ngưỡng lọc: `--thr 0.58 --min-conf 0.68`
- Chỉ định thư mục chứa trọng số riêng: `--ckpt "duong_dan/checkpoints_v10"`