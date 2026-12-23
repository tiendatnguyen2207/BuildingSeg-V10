# -*- coding: utf-8 -*-
"""
predict_v10.py — Suy luận Ensemble V10 (Unet ConvNeXt-Tiny + MiT-B2 + scSE)
- Tương thích tuyệt đối với checkpoints_v10 (tự nhận đường dẫn tương đối khi đẩy lên Git)
- TTA x4 | Tự căn GSD khớp V9/V10 (sai số 20%) | Cắt gối 50% + làm mịn cửa sổ Hann
- Lọc 2 tầng chống nhận nhầm sân gạch: THRESHOLD = 0.58 + MIN_POLY_CONF = 0.68
- Dùng memmap cho ảnh UAV cỡ lớn | Xuất Shapefile (.shp) + GeoTIFF mask (_mask.tif)
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

import gc
import math
import time
import shutil
import tempfile
import argparse
from contextlib import ExitStack

import cv2
import numpy as np
import torch
import rasterio
from rasterio import Affine
from rasterio.enums import ColorInterp, MaskFlags, Resampling
from rasterio.features import shapes, rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import shape
from tqdm.auto import tqdm
import segmentation_models_pytorch as smp

try:
    from shapely import make_valid
except ImportError:
    make_valid = None

# ==================== 1. CẤU HÌNH NHANH (SỬA ĐƯỜNG DẪN TẠI ĐÂY) ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Ảnh test mặc định (ảnh test gần nhất của bạn; muốn test ảnh khác chỉ cần đổi dòng này)
INPUT_TIF = r"D:\DULIEUCANTHIET\vscode2\Mau_BoSung_03\NinhBinh-02112026-07 04-11-2026.tif"
# INPUT_TIF = r"D:\DULIEUCANTHIET\vscode2\Mau_BoSung_04-20261129T095029Z-1-001 (1)\Mau_BoSung_04\NinhBinh-16112026-09 16-11-2026.tif"

# (Tùy chọn) Điền file .shp nhãn chuẩn nếu muốn tự tính IoU/F1, không có thì để None
GT_SHP_PATH = None

# Thư mục lưu kết quả dự đoán (.shp và _mask.tif)
OUT_DIR = os.path.join(SCRIPT_DIR, "predictions_v10")

# Thư mục chứa 2 checkpoint V10 (ưu tiên cùng thư mục script để đẩy Git chạy được ngay)
CKPT_DIR = os.path.join(SCRIPT_DIR, "checkpoints_v10")
if not os.path.isdir(CKPT_DIR):
    CKPT_DIR = r"D:\DULIEUCANTHIET\vscode2\checkpoints_v10"

MODEL_SPECS = [
    ("best_convnext_v10.pth", 0.50),   # (Tên file model, trọng số trong Ensemble)
    ("best_mit_b2_v10.pth",   0.50),
]

# ==================== 2. THAM SỐ SUY LUẬN & LỌC NHIỄU ĐÃ TINH CHỈNH ====================
TILE_SIZE       = 512
STRIDE          = 256        # Gối 50%
TTA_LEVEL       = 4          # 1 (nhanh) hoặc 4 (chuẩn: gốc + lật ngang + lật dọc + xoay 180°)
THRESHOLD       = 0.58       # Tăng từ 0.50 -> 0.58 để cắt phần viền lem ra mặt sân
MIN_POLY_CONF   = 0.68       # Loại các khối sân gạch/bóng cây độ tự tin thấp (< 0.68)

MATCH_TRAIN_GSD = True
GSD_TOLERANCE   = 0.20       # Chỉ resize khi GSD lệch > 20% so với tập train
MAX_UPSCALE     = 2.2
MIN_DOWNSCALE   = 0.25

MIN_AREA_M2     = 12.0       # Loại bỏ đốm nhiễu nhỏ hơn 12 m²
MAX_HOLE_M2     = 20.0       # Lấp lỗ hổng nhỏ bên trong mái nhà (< 20 m²)
RECT_SNAP_RATIO = 0.88       # Tầng 1: đa giác gần chữ nhật >= 88% -> nắn vuông góc 90°
SIMPLIFY_M      = 0.35       # Tầng 2: làm mượt biên nhà phức tạp (mét)
SAVE_MASK_TIF   = True       # Xuất kèm file ảnh nhị phân _mask.tif
MEMMAP_PIXELS   = 4096 * 4096

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (DEVICE.type == "cuda")
BATCH_TILES = 2 if (USE_AMP and torch.cuda.get_device_properties(0).total_memory < 6 * 1024**3) else 4
# =======================================================================================


def torch_load_cpu(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def clean_geom(g):
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g) if make_valid is not None else g.buffer(0)
    return g


def estimate_gsd_cm(src):
    if src.crs is None:
        return None
    t = src.transform
    px_x, px_y = math.hypot(t.a, t.b), math.hypot(t.d, t.e)
    if src.crs.is_geographic:
        lat_mid = 0.5 * (src.bounds.bottom + src.bounds.top)
        m_y = px_y * 111320.0
        m_x = px_x * 111320.0 * max(0.1, math.cos(math.radians(lat_mid)))
        return 0.5 * (m_x + m_y) * 100.0
    try:
        unit_m = float(src.crs.linear_units_factor[1])
    except Exception:
        unit_m = 1.0
    return 0.5 * (px_x + px_y) * unit_m * 100.0


def compute_stretch_if_needed(reader):
    if reader.dtypes[0] == "uint8":
        return None
    scale = min(1.0, 2048.0 / max(reader.height, reader.width))
    oh, ow = max(1, int(round(reader.height * scale))), max(1, int(round(reader.width * scale)))
    arr = reader.read([1, 2, 3], out_shape=(3, oh, ow), resampling=Resampling.nearest).astype(np.float32)
    lo, hi = [], []
    for c in range(3):
        vals = arr[c][arr[c] > 0]
        if len(vals) < 100:
            vals = arr[c].ravel()
        p1, p99 = float(np.percentile(vals, 1.0)), float(np.percentile(vals, 99.5))
        lo.append(p1)
        hi.append(max(p1 + 1.0, p99))
    return np.array(lo, dtype=np.float32).reshape(3, 1, 1), np.array(hi, dtype=np.float32).reshape(3, 1, 1)


def make_blend_window(size):
    """Cửa sổ Hann 2D giúp ghép các tile gối 50% không còn đường vết cắt."""
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    w2d = np.outer(w1d, w1d)
    return np.clip(w2d, 0.05, 1.0)


def make_coords(total_len, tile_size, stride):
    if total_len <= tile_size:
        return [0]
    coords = list(range(0, total_len - tile_size + 1, stride))
    if coords[-1] + tile_size < total_len:
        coords.append(total_len - tile_size)
    return sorted(set(coords))


def load_ensemble(ckpt_dir, specs):
    models, weights = [], []
    stats = None
    for fname, w in specs:
        fpath = os.path.join(ckpt_dir, fname)
        assert os.path.exists(fpath), f"Không tìm thấy checkpoint V10: {fpath}"
        ck = torch_load_cpu(fpath)
        if stats is None:
            stats = ck["stats"]
        enc = ck.get("encoder_name", "tu-convnext_tiny" if "convnext" in fname else "mit_b2")
        att = ck.get("decoder_attention_type", "scse")
        m = smp.Unet(encoder_name=enc, encoder_weights=None, in_channels=3, classes=1, decoder_attention_type=att)
        m.load_state_dict(ck.get("model_state_dict", ck), strict=True)
        m.to(DEVICE).eval()
        models.append(m)
        weights.append(float(w))
        print(f"[MODEL] Đã nạp {fname} ({enc} + {att}) | Ep={ck.get('epoch', '?')} | w={w:.2f}")

    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]
    return models, weights, stats


@torch.inference_mode()
def predict_batch_tta(models, weights, x_tensor, tta_level=4):
    """Dự đoán batch (B, 3, H, W) với Ensemble + TTA x4."""
    B, _, H, W = x_tensor.shape
    ens_prob = torch.zeros((B, 1, H, W), dtype=torch.float32, device=DEVICE)

    for model, w in zip(models, weights):
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            p = torch.sigmoid(model(x_tensor).float())
            if tta_level >= 4:
                p_h  = torch.flip(torch.sigmoid(model(torch.flip(x_tensor, [3])).float()), [3])
                p_v  = torch.flip(torch.sigmoid(model(torch.flip(x_tensor, [2])).float()), [2])
                p_hv = torch.flip(torch.sigmoid(model(torch.flip(x_tensor, [2, 3])).float()), [2, 3])
                p = 0.25 * (p + p_h + p_v + p_hv)
        ens_prob += w * p

    return ens_prob[:, 0].cpu().numpy()


def postprocess_mask(prob_map, valid_mask, eff_gsd_cm, threshold=0.58, min_poly_conf=0.68):
    """Cắt ngưỡng + hình thái học + lấp lỗ mái + lọc bỏ khối có độ tin cậy thấp (< min_poly_conf)."""
    bin_m = ((prob_map >= threshold) & valid_mask).astype(np.uint8)

    # Làm sạch đốm nhỏ 3x3 và khép khe hở siêu nhỏ
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, k3)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3)

    # Lấp lỗ hổng nhỏ bên trong mái nhà (< MAX_HOLE_M2)
    px_area_m2 = ((eff_gsd_cm or 15.0) / 100.0) ** 2
    max_hole_px = max(16, int(round(MAX_HOLE_M2 / max(1e-6, px_area_m2))))
    inv = (1 - bin_m).astype(np.uint8)
    num_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H, W = bin_m.shape
    for lbl in range(1, num_lbl):
        area_px = stats_cc[lbl, cv2.CC_STAT_AREA]
        x0 = stats_cc[lbl, cv2.CC_STAT_LEFT]
        y0 = stats_cc[lbl, cv2.CC_STAT_TOP]
        ww = stats_cc[lbl, cv2.CC_STAT_WIDTH]
        hh = stats_cc[lbl, cv2.CC_STAT_HEIGHT]
        touches_border = (x0 == 0 or y0 == 0 or (x0 + ww) >= W or (y0 + hh) >= H)
        if not touches_border and area_px <= max_hole_px:
            sub_bin = bin_m[y0:y0 + hh, x0:x0 + ww]
            sub_bin[labels[y0:y0 + hh, x0:x0 + ww] == lbl] = 1

    # Lọc đồng bộ trên mask: loại các khối diện tích quá nhỏ hoặc độ tự tin trung bình < min_poly_conf
    min_area_px_rough = max(4, int(round((MIN_AREA_M2 * 0.8) / max(1e-6, px_area_m2))))
    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    dropped_low_conf = 0
    for lbl in range(1, num_fg):
        area_px = fg_stats[lbl, cv2.CC_STAT_AREA]
        x0 = fg_stats[lbl, cv2.CC_STAT_LEFT]
        y0 = fg_stats[lbl, cv2.CC_STAT_TOP]
        ww = fg_stats[lbl, cv2.CC_STAT_WIDTH]
        hh = fg_stats[lbl, cv2.CC_STAT_HEIGHT]
        comp_mask = (fg_labels[y0:y0 + hh, x0:x0 + ww] == lbl)

        if area_px < min_area_px_rough:
            sub_bin = bin_m[y0:y0 + hh, x0:x0 + ww]
            sub_bin[comp_mask] = 0
            continue

        mean_p = float(prob_map[y0:y0 + hh, x0:x0 + ww][comp_mask].mean())
        if mean_p < min_poly_conf:
            sub_bin = bin_m[y0:y0 + hh, x0:x0 + ww]
            sub_bin[comp_mask] = 0
            dropped_low_conf += 1

    bin_m[~valid_mask] = 0
    print(f"[LỌC NHIỄU] Đã loại {dropped_low_conf} khối nghi là sân/nhiễu (conf < {min_poly_conf:.2f})")
    return bin_m


def regularize_polygon(geom, simplify_tol_crs):
    """Nắn góc 2 tầng: Tầng 1 nắn vuông góc cho nhà chữ nhật | Tầng 2 làm mượt biên cho nhà phức tạp."""
    g = clean_geom(geom)
    if g is None or g.is_empty or g.area <= 0:
        return None

    mrr = g.minimum_rotated_rectangle
    if mrr is not None and mrr.area > 0 and (g.area / mrr.area) >= RECT_SNAP_RATIO:
        out = mrr
    else:
        out = g.simplify(simplify_tol_crs, preserve_topology=True)

    return clean_geom(out)


def compute_poly_confidence(geom, prob_map, transform, H, W):
    """Tính điểm tin cậy trung bình (0..1) ngay bên trong phạm vi đa giác nhà."""
    inv_tf = ~transform
    minx, miny, maxx, maxy = geom.bounds
    corners = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]
    cols = [inv_tf[0] * x + inv_tf[1] * y + inv_tf[2] for x, y in corners]
    rows = [inv_tf[3] * x + inv_tf[4] * y + inv_tf[5] for x, y in corners]

    c0 = max(0, int(math.floor(min(cols))))
    c1 = min(W, int(math.ceil(max(cols))) + 1)
    r0 = max(0, int(math.floor(min(rows))))
    r1 = min(H, int(math.ceil(max(rows))) + 1)
    if c1 <= c0 or r1 <= r0:
        return 0.0

    sub_tf = transform * Affine.translation(c0, r0)
    sub_mask = rasterize(
        [(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=sub_tf, fill=0, dtype=np.uint8, all_touched=True
    )
    vals = prob_map[r0:r1, c0:c1][sub_mask > 0]
    return float(vals.mean()) if vals.size > 0 else 0.0


def vectorize_buildings(bin_mask, prob_map, reader, eff_gsd_cm, min_poly_conf=0.68):
    """Chuyển mask nhị phân thành GeoDataFrame đã lọc diện tích, lọc conf, nắn góc & gắn cột area_m2, conf."""
    H, W = bin_mask.shape
    crs = reader.crs

    if crs is not None and crs.is_geographic:
        simplify_tol = SIMPLIFY_M / 111320.0
    else:
        try:
            unit_m = float(crs.linear_units_factor[1]) if crs is not None else 1.0
        except Exception:
            unit_m = 1.0
        simplify_tol = SIMPLIFY_M / max(1e-6, unit_m)

    raw_geoms = []
    for geom_dict, val in shapes(bin_mask, mask=(bin_mask > 0), transform=reader.transform):
        if int(val) == 1:
            g = clean_geom(shape(geom_dict))
            if g is not None and not g.is_empty:
                raw_geoms.append(g)

    if not raw_geoms:
        return gpd.GeoDataFrame({"id": [], "area_m2": [], "conf": []}, geometry=[], crs=crs)

    gdf_raw = gpd.GeoDataFrame(geometry=raw_geoms, crs=crs)
    if crs is not None and crs.is_geographic:
        utm_crs = gdf_raw.estimate_utm_crs()
        areas_m2 = gdf_raw.to_crs(utm_crs).geometry.area.values
    elif crs is not None:
        try:
            unit_m = float(crs.linear_units_factor[1])
        except Exception:
            unit_m = 1.0
        areas_m2 = gdf_raw.geometry.area.values * (unit_m ** 2)
    else:
        px_m = (eff_gsd_cm or 15.0) / 100.0
        areas_m2 = gdf_raw.geometry.area.values * (px_m ** 2)

    records = []
    for g, area_m2 in zip(raw_geoms, areas_m2):
        if float(area_m2) < MIN_AREA_M2:
            continue
        reg_g = regularize_polygon(g, simplify_tol)
        if reg_g is None or reg_g.is_empty:
            continue
        conf = compute_poly_confidence(reg_g, prob_map, reader.transform, H, W)
        if conf < min_poly_conf:
            continue
        records.append({"geometry": reg_g, "conf": round(conf, 4)})

    if not records:
        return gpd.GeoDataFrame({"id": [], "area_m2": [], "conf": []}, geometry=[], crs=crs)

    gdf = gpd.GeoDataFrame(records, crs=crs)
    if crs is not None and crs.is_geographic:
        gdf["area_m2"] = np.round(gdf.to_crs(gdf.estimate_utm_crs()).geometry.area.values, 2)
    elif crs is not None:
        try:
            unit_m = float(crs.linear_units_factor[1])
        except Exception:
            unit_m = 1.0
        gdf["area_m2"] = np.round(gdf.geometry.area.values * (unit_m ** 2), 2)
    else:
        px_m = (eff_gsd_cm or 15.0) / 100.0
        gdf["area_m2"] = np.round(gdf.geometry.area.values * (px_m ** 2), 2)

    gdf = gdf[gdf["area_m2"] >= MIN_AREA_M2].reset_index(drop=True)
    gdf.insert(0, "id", np.arange(1, len(gdf) + 1, dtype=np.int32))
    return gdf[["id", "area_m2", "conf", "geometry"]]


def evaluate_against_gt(bin_mask, valid_mask, reader, gt_shp_path):
    """Chấm điểm IoU / F1 / Precision / Recall so với nhãn chuẩn .shp (nếu có)."""
    gdf_gt = gpd.read_file(gt_shp_path)
    if gdf_gt.crs is not None and reader.crs is not None and gdf_gt.crs != reader.crs:
        gdf_gt = gdf_gt.to_crs(reader.crs)
    geoms = [clean_geom(g) for g in gdf_gt.geometry]
    geoms = [g for g in geoms if g is not None and not g.is_empty]

    gt_mask = rasterize(
        [(g, 1) for g in geoms],
        out_shape=(reader.height, reader.width),
        transform=reader.transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )

    p = (bin_mask > 0) & valid_mask
    g = (gt_mask > 0) & valid_mask
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())

    iou  = tp / max(1e-6, tp + fp + fn)
    f1   = 2.0 * tp / max(1e-6, 2.0 * tp + fp + fn)
    prec = tp / max(1e-6, tp + fp)
    rec  = tp / max(1e-6, tp + fn)
    print("\n" + "=" * 72)
    print(f"[ĐÁNH GIÁ V10 vs NHÃN CHUẨN] {os.path.basename(gt_shp_path)}")
    print(f"  IoU       : {iou * 100:.2f}%")
    print(f"  F1-Score  : {f1  * 100:.2f}%")
    print(f"  Precision : {prec * 100:.2f}% (ít báo nhầm)")
    print(f"  Recall    : {rec  * 100:.2f}% (ít bỏ sót nhà)")
    print("=" * 72)


def run_predict(tif_path, out_dir, ckpt_dir, gt_shp_path=None, threshold=THRESHOLD, min_poly_conf=MIN_POLY_CONF):
    t_start = time.time()
    assert os.path.exists(tif_path), f"Không thấy ảnh test: {tif_path}"
    os.makedirs(out_dir, exist_ok=True)

    dev_name = torch.cuda.get_device_name(0) if USE_AMP else "CPU"
    print(f"[DEVICE] {dev_name} | TTA=x{TTA_LEVEL} | Thr={threshold:.2f} | MinConf={min_poly_conf:.2f} | BatchTiles={BATCH_TILES}")

    models, weights, stats = load_ensemble(ckpt_dir, MODEL_SPECS)
    p98  = np.array(stats["p98"],  dtype=np.float32).reshape(3, 1, 1)
    mean = np.array(stats["mean"], dtype=np.float32).reshape(3, 1, 1)
    std  = np.array(stats["std"],  dtype=np.float32).reshape(3, 1, 1)
    ref_gsd_cm = stats.get("ref_gsd_cm")

    tmp_dir = None
    prob_acc = weight_acc = valid_map = None

    try:
        with ExitStack() as stack:
            src = stack.enter_context(rasterio.open(tif_path))
            native_gsd = estimate_gsd_cm(src)
            scale_factor = 1.0
            if MATCH_TRAIN_GSD and ref_gsd_cm and native_gsd:
                ratio = native_gsd / float(ref_gsd_cm)
                if abs(ratio - 1.0) > GSD_TOLERANCE and MIN_DOWNSCALE <= ratio <= MAX_UPSCALE:
                    scale_factor = ratio

            if scale_factor != 1.0:
                new_w = max(16, int(round(src.width * scale_factor)))
                new_h = max(16, int(round(src.height * scale_factor)))
                new_tf = src.transform * Affine.scale(src.width / new_w, src.height / new_h)
                reader = stack.enter_context(
                    WarpedVRT(src, crs=src.crs, transform=new_tf, width=new_w, height=new_h, resampling=Resampling.bilinear)
                )
                eff_gsd = native_gsd / scale_factor
            else:
                reader = src
                eff_gsd = native_gsd

            H, W = reader.height, reader.width
            gsd_str = f"{native_gsd:.2f}cm -> {eff_gsd:.2f}cm (x{scale_factor:.2f})" if native_gsd else "N/A"
            print(f"[ẢNH TEST] {os.path.basename(tif_path)} | {W}x{H} px | GSD: {gsd_str} | Ref V10={ref_gsd_cm}cm")

            has_alpha = bool(src.count >= 4 and len(src.colorinterp) >= 4 and src.colorinterp[3] == ColorInterp.alpha)
            try:
                mflags = src.mask_flag_enums[0]
                has_gdal_mask = any(f != MaskFlags.all_valid for f in mflags)
            except Exception:
                has_gdal_mask = src.nodata is not None

            stretch_params = compute_stretch_if_needed(reader)

            use_memmap = (H * W) > MEMMAP_PIXELS
            if use_memmap:
                tmp_dir = tempfile.mkdtemp(prefix="v10_pred_")
                prob_acc   = np.memmap(os.path.join(tmp_dir, "prob.dat"), dtype=np.float32, mode="w+", shape=(H, W))
                weight_acc = np.memmap(os.path.join(tmp_dir, "wgt.dat"),  dtype=np.float32, mode="w+", shape=(H, W))
                valid_map  = np.memmap(os.path.join(tmp_dir, "val.dat"),  dtype=np.uint8,   mode="w+", shape=(H, W))
                prob_acc[:] = 0.0
                weight_acc[:] = 0.0
                valid_map[:] = 0
                print("[BỘ NHỚ] Ảnh lớn -> tự bật chế độ Memmap chống tràn RAM.")
            else:
                prob_acc   = np.zeros((H, W), dtype=np.float32)
                weight_acc = np.zeros((H, W), dtype=np.float32)
                valid_map  = np.zeros((H, W), dtype=np.uint8)

            blend_w = make_blend_window(TILE_SIZE)
            xs = make_coords(W, TILE_SIZE, STRIDE)
            ys = make_coords(H, TILE_SIZE, STRIDE)
            coords = [(x, y) for y in ys for x in xs]

            batch_imgs, batch_meta = [], []

            def flush_batch():
                if not batch_imgs:
                    return
                x_t = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(DEVICE, non_blocking=True)
                preds = predict_batch_tta(models, weights, x_t, tta_level=TTA_LEVEL)
                for pred_tile, (x, y, h_t, w_t, v_sub) in zip(preds, batch_meta):
                    bw = blend_w[:h_t, :w_t]
                    prob_acc[y:y + h_t, x:x + w_t]   += pred_tile[:h_t, :w_t] * bw
                    weight_acc[y:y + h_t, x:x + w_t] += bw
                    valid_map[y:y + h_t, x:x + w_t]  |= v_sub.astype(np.uint8)
                batch_imgs.clear()
                batch_meta.clear()

            for x, y in tqdm(coords, desc="Đang dự đoán V10", leave=True):
                w_t = min(TILE_SIZE, W - x)
                h_t = min(TILE_SIZE, H - y)
                win = Window(x, y, w_t, h_t)

                if has_alpha:
                    b4 = reader.read(4, window=win)
                    v_sub = b4 >= (128 if float(b4.max()) > 1.5 else 1)
                elif has_gdal_mask:
                    v_sub = reader.read_masks(1, window=win) > 0
                else:
                    v_sub = np.ones((h_t, w_t), dtype=bool)

                if not np.any(v_sub):
                    continue

                raw = reader.read([1, 2, 3], window=win)
                if stretch_params is None:
                    rgb_sub = raw.astype(np.uint8, copy=False)
                else:
                    lo, hi = stretch_params
                    rgb_sub = np.round(np.clip((raw.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

                v_sub = v_sub & np.any(rgb_sub > 0, axis=0)
                if not np.any(v_sub):
                    continue

                tile_u8 = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.uint8)
                tile_u8[:, :h_t, :w_t] = rgb_sub
                valid_full = np.zeros((TILE_SIZE, TILE_SIZE), dtype=bool)
                valid_full[:h_t, :w_t] = v_sub

                arr = tile_u8.astype(np.float32)
                arr = np.clip(arr / p98, 0.0, 1.0)
                arr = (arr - mean) / std
                arr[:, ~valid_full] = 0.0

                batch_imgs.append(arr)
                batch_meta.append((x, y, h_t, w_t, v_sub))
                if len(batch_imgs) >= BATCH_TILES:
                    flush_batch()

            flush_batch()

            prob_map = np.divide(prob_acc, np.maximum(weight_acc, 1e-6), out=prob_acc)
            valid_bool = valid_map > 0

            print("[HẬU XỬ LÝ] Đang lọc sân/nhiễu, lấp lỗ mái & nắn góc đa giác...")
            bin_mask = postprocess_mask(
                prob_map, valid_bool, eff_gsd, threshold=threshold, min_poly_conf=min_poly_conf
            )
            gdf = vectorize_buildings(bin_mask, prob_map, reader, eff_gsd, min_poly_conf=min_poly_conf)

            stem = os.path.splitext(os.path.basename(tif_path))[0]
            out_shp = os.path.join(out_dir, f"{stem}_v10.shp")
            gdf.to_file(out_shp, encoding="utf-8")
            print(f"[XONG VECTOR] Phát hiện {len(gdf)} khối nhà -> {out_shp}")

            if SAVE_MASK_TIF:
                out_tif = os.path.join(out_dir, f"{stem}_v10_mask.tif")
                prof = {
                    "driver": "GTiff", "height": H, "width": W,
                    "count": 1, "dtype": "uint8", "crs": reader.crs,
                    "transform": reader.transform, "compress": "lzw",
                }
                with rasterio.open(out_tif, "w", **prof) as dst:
                    dst.write((bin_mask * 255).astype(np.uint8), 1)
                print(f"[XONG RASTER] Đã lưu mặt nạ ảnh -> {out_tif}")

            if gt_shp_path and os.path.exists(gt_shp_path):
                evaluate_against_gt(bin_mask, valid_bool, reader, gt_shp_path)

    finally:
        del prob_acc, weight_acc, valid_map
        gc.collect()
        if USE_AMP:
            torch.cuda.empty_cache()
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"[HOÀN TẤT] Tổng thời gian: {time.time() - t_start:.1f}s")


def parse_args():
    ap = argparse.ArgumentParser(description="Predict Building Footprint Ensemble V10")
    ap.add_argument("--tif",      default=INPUT_TIF,     help="Đường dẫn ảnh GeoTIFF cần dự đoán")
    ap.add_argument("--gt",       default=GT_SHP_PATH,   help="(Tùy chọn) File .shp nhãn chuẩn để tính IoU/F1")
    ap.add_argument("--out",      default=OUT_DIR,       help="Thư mục xuất kết quả")
    ap.add_argument("--ckpt",     default=CKPT_DIR,      help="Thư mục chứa 2 file checkpoint V10")
    ap.add_argument("--thr",      type=float, default=THRESHOLD,     help="Ngưỡng cắt pixel (mặc định 0.58)")
    ap.add_argument("--min-conf", type=float, default=MIN_POLY_CONF, help="Ngưỡng conf tối thiểu của khối nhà (mặc định 0.68)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_predict(args.tif, args.out, args.ckpt, args.gt, args.thr, args.min_conf)