# -*- coding: utf-8 -*-
"""
code_train_moi_nhat.py — Bản hoàn thiện Fine-tune cuốn chiếu V9 -> V10 (100% dataset_tiles_v8)
- Học đủ 100% ảnh cũ + 100% ảnh Ninh Bình mới nhồi (có NEW_REPEAT nhẹ để không bị loãng)
- Chống rung lắc & chống overfit: Freeze BatchNorm (Batch<=4), Differential LR nhỏ + Warmup,
  Edge-Weighted BCE + Batch-level Dice, NaN-guard, Early Stopping & khóa chống tụt Val_Cu
- Tự động ghi log ra checkpoints_v10/train_v10_log.txt
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

import gc
import math
import time
import random

import cv2
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm.auto import tqdm

# ==================== 1. ĐƯỜNG DẪN CHUẨN TRÊN MÁY BẠN ====================
DATASET_DIR  = r"D:\DULIEUCANTHIET\vscode2\dataset_tiles_v8"
CKPT_V9_DIR  = r"D:\DULIEUCANTHIET\vscode2\checkpoints_v9"
OUT_CKPT_DIR = r"D:\DULIEUCANTHIET\vscode2\checkpoints_v10"
NEW_PREFIX   = "NinhBinh_"   # Khớp với PREFIX trong cat_nhoi_v8.py

# ==================== 2. SIÊU THAM SỐ FINE-TUNE CHUẨN ====================
IMG_SIZE     = 512
EPOCHS       = 8         # Full ~5000 ảnh -> 8 epoch là vừa đẹp, tránh overfit
PATIENCE     = 3         # Tự dừng sớm nếu 3 epoch liên tiếp không tăng Best
LR_ENCODER   = 1e-5      # Rất nhỏ để giữ vững nền tảng V9
LR_DECODER   = 2.5e-5    # Chỉnh nhẹ phần biên mái nhà
WEIGHT_DECAY = 1e-2

NEW_REPEAT   = 3         # Lặp nhẹ ảnh Ninh Bình x3 để không bị chìm (đổi thành 1 nếu muốn đúng 1x)
MAX_OLD_DROP = 0.02      # Phanh chống quên: không lưu best nếu Val_Cu tụt quá 2% so với mốc V9
EDGE_WEIGHT  = 1.5       # Nhấn nhẹ mép mái nhà giống V9
SEED         = 42

if torch.cuda.is_available():
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if VRAM_GB >= 12:
        BATCH_SIZE, GRAD_ACCUM = 8, 2
    elif VRAM_GB >= 7:
        BATCH_SIZE, GRAD_ACCUM = 4, 4
    else:                # RTX 3050 Laptop 4GB
        BATCH_SIZE, GRAD_ACCUM = 2, 8
else:
    VRAM_GB, BATCH_SIZE, GRAD_ACCUM = 0.0, 2, 4

FREEZE_BN_STATS = (BATCH_SIZE <= 4)
NUM_WORKERS     = 0 if os.name == "nt" else 2
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP         = (DEVICE.type == "cuda")
# =========================================================================

IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
LOG_FILE = os.path.join(OUT_CKPT_DIR, "train_v10_log.txt")


def log_print(msg):
    print(msg, flush=True)
    os.makedirs(OUT_CKPT_DIR, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load_cpu(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def pair_img_mask(root_dir):
    img_dir = os.path.join(root_dir, "images")
    msk_dir = os.path.join(root_dir, "masks")
    assert os.path.isdir(img_dir) and os.path.isdir(msk_dir), f"Thiếu images/ hoặc masks/ trong: {root_dir}"

    imgs = {
        os.path.splitext(fn)[0]: os.path.join(img_dir, fn)
        for fn in os.listdir(img_dir)
        if fn.lower().endswith(IMG_EXTS)
    }

    pairs = []
    for fn in sorted(os.listdir(msk_dir)):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(fn)[0]
        if stem in imgs:
            pairs.append((imgs[stem], os.path.join(msk_dir, fn)))
        elif stem.endswith("_mask") and stem[:-5] in imgs:
            pairs.append((imgs[stem[:-5]], os.path.join(msk_dir, fn)))
    return pairs


def imread_unicode(path, flags):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def read_rgb_u8(path):
    if path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            arr = src.read([1, 2, 3])
            if arr.dtype != np.uint8:
                arr_f = arr.astype(np.float32)
                lo, hi = float(np.percentile(arr_f, 1.0)), float(np.percentile(arr_f, 99.5))
                arr = np.clip((arr_f - lo) / max(1.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
            return np.transpose(arr, (1, 2, 0))
    bgr = imread_unicode(path, cv2.IMREAD_COLOR)
    assert bgr is not None, f"Lỗi đọc ảnh: {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask_bin(path):
    if path.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path) as src:
            m = src.read(1)
    else:
        m = imread_unicode(path, cv2.IMREAD_GRAYSCALE)
    assert m is not None, f"Lỗi đọc mask: {path}"
    return (m > 0).astype(np.float32)


def augment_pair(img, msk):
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1, :])
        msk = np.ascontiguousarray(msk[:, ::-1])
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[::-1, :, :])
        msk = np.ascontiguousarray(msk[::-1, :])
    k = random.randint(0, 3)
    if k > 0:
        img = np.ascontiguousarray(np.rot90(img, k))
        msk = np.ascontiguousarray(np.rot90(msk, k))

    # Biến đổi sáng/màu nhẹ để tăng tổng quát hóa mà không lệch phân phối V9
    if random.random() < 0.5:
        alpha = random.uniform(0.90, 1.10)
        beta  = random.uniform(-10.0, 10.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < 0.25:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.90, 1.10), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return img, msk


class BuildingDataset(Dataset):
    def __init__(self, pairs, stats, is_train=True):
        self.pairs = pairs
        self.is_train = is_train
        self.p98  = np.array(stats["p98"],  dtype=np.float32).reshape(3, 1, 1)
        self.mean = np.array(stats["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std  = np.array(stats["std"],  dtype=np.float32).reshape(3, 1, 1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_p, msk_p = self.pairs[idx]
        img = read_rgb_u8(img_p)
        msk = read_mask_bin(msk_p)

        if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        if self.is_train:
            img, msk = augment_pair(img, msk)

        valid = np.any(img > 0, axis=2)
        arr = np.transpose(img, (2, 0, 1)).astype(np.float32)
        arr = np.clip(arr / self.p98, 0.0, 1.0)
        arr = (arr - self.mean) / self.std
        arr[:, ~valid] = 0.0

        return torch.from_numpy(arr), torch.from_numpy(msk[None, :, :])


class EdgeBCEDiceLoss(nn.Module):
    """Edge-Weighted BCE + Batch-level Dice (an toàn trên ô nền neg)."""
    def __init__(self, bce_w=0.5, dice_w=0.5, edge_weight=1.5):
        super().__init__()
        self.bce_w = bce_w
        self.dice_w = dice_w
        self.edge_weight = edge_weight

    def forward(self, logits, targets):
        if self.edge_weight > 1.0:
            dil = F.max_pool2d(targets, kernel_size=5, stride=1, padding=2)
            ero = -F.max_pool2d(-targets, kernel_size=5, stride=1, padding=2)
            edge = (dil - ero).clamp(0.0, 1.0)
            w = 1.0 + (self.edge_weight - 1.0) * edge
            loss_bce = (F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * w).mean()
        else:
            loss_bce = F.binary_cross_entropy_with_logits(logits, targets)

        probs = torch.sigmoid(logits.float())
        t_f   = targets.float()
        if t_f.sum() > 0:
            inter = (probs * t_f).sum()
            denom = probs.sum() + t_f.sum()
            loss_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        else:
            loss_dice = probs.mean()

        return self.bce_w * loss_bce + self.dice_w * loss_dice


def freeze_bn_stats(model):
    """Khóa running_mean/running_var của BatchNorm2d để tránh lệch thống kê khi Batch<=4."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def make_grad_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=USE_AMP)


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    tp = fp = fn = 0.0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(x)
        preds = (torch.sigmoid(logits.float()) >= 0.5).float()
        tp += (preds * y).sum().item()
        fp += (preds * (1.0 - y)).sum().item()
        fn += ((1.0 - preds) * y).sum().item()

    iou = tp / max(1e-6, tp + fp + fn)
    f1  = 2.0 * tp / max(1e-6, 2.0 * tp + fp + fn)
    return iou, f1


def train_one_model(encoder_name, v9_ckpt_path, out_v10_path, train_pairs, nb_val_pairs, old_val_pairs, stats):
    log_print(f"\n{'=' * 98}")
    log_print(f"FINE-TUNE V10 (FULL 100% DATA): Unet + {encoder_name} + scse")
    log_print(f"  Khởi tạo V9  : {v9_ckpt_path}")
    log_print(f"  Lưu V10 mới  : {out_v10_path}")
    log_print(f"  Tổng Train   : {len(train_pairs)} ảnh/epoch | Batch={BATCH_SIZE} x Accum={GRAD_ACCUM} | FreezeBN={FREEZE_BN_STATS}")
    log_print(f"  LR(Enc={LR_ENCODER:.1e}, Dec={LR_DECODER:.1e}) | Epochs={EPOCHS} | Patience={PATIENCE}")
    log_print(f"{'=' * 98}")

    assert os.path.exists(v9_ckpt_path), f"Không thấy checkpoint V9: {v9_ckpt_path}"
    ck = torch_load_cpu(v9_ckpt_path)

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        decoder_attention_type=ck.get("decoder_attention_type", "scse"),
    )
    model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    model.to(DEVICE)

    train_ds = BuildingDataset(train_pairs, stats, is_train=True)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=USE_AMP, drop_last=(len(train_ds) >= BATCH_SIZE)
    )
    old_val_loader = DataLoader(
        BuildingDataset(old_val_pairs, stats, is_train=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=USE_AMP
    )
    has_nb_val = len(nb_val_pairs) > 0
    nb_val_loader = (
        DataLoader(
            BuildingDataset(nb_val_pairs, stats, is_train=False),
            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=USE_AMP
        )
        if has_nb_val else None
    )

    criterion = EdgeBCEDiceLoss(bce_w=0.5, dice_w=0.5, edge_weight=EDGE_WEIGHT)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    dec_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": LR_ENCODER},
            {"params": dec_params, "lr": LR_DECODER},
        ],
        weight_decay=WEIGHT_DECAY,
    )

    # Warmup nhẹ Epoch 1 (0.5x LR), đạt đỉnh Epoch 2 rồi hạ dần cosine về 0.15x LR
    def lr_lambda(ep_idx):
        if ep_idx == 0:
            return 0.5
        prog = float(ep_idx - 1) / float(max(1, EPOCHS - 1))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = make_grad_scaler()
    os.makedirs(os.path.dirname(os.path.abspath(out_v10_path)), exist_ok=True)

    def save_ckpt(score, nb_iou, old_iou, ep):
        torch.save(
            {
                "encoder_name": encoder_name,
                "decoder_attention_type": ck.get("decoder_attention_type", "scse"),
                "model_state_dict": model.state_dict(),
                "val_iou": float(score),
                "val_iou_nb": float(nb_iou),
                "val_iou_old": float(old_iou),
                "stats": stats,
                "epoch": ep,
                "version": "v10",
            },
            out_v10_path,
        )

    # Mốc Epoch 0 (nguyên bản V9 trước khi fine-tune)
    old_iou0, old_f10 = evaluate(model, old_val_loader)
    nb_iou0, nb_f10   = evaluate(model, nb_val_loader) if has_nb_val else (old_iou0, old_f10)
    score0            = (0.5 * nb_iou0 + 0.5 * old_iou0) if has_nb_val else old_iou0
    min_old_allowed   = old_iou0 - MAX_OLD_DROP

    log_print(
        f"[Ep 00 - Mốc V9] Val_NB: IoU={nb_iou0:.4f} (F1={nb_f10:.4f}) | "
        f"Val_Cu: IoU={old_iou0:.4f} (F1={old_f10:.4f}) | TB={score0:.4f} | Giữ Val_Cu >= {min_old_allowed:.4f}"
    )
    log_print("-" * 98)

    best_score   = score0
    best_nb_iou  = nb_iou0
    best_old_iou = old_iou0
    no_improve   = 0
    save_ckpt(score0, nb_iou0, old_iou0, 0)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        if FREEZE_BN_STATS:
            freeze_bn_stats(model)

        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        valid_samples = 0
        nan_skips = 0

        pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"  Ep {epoch:02d}/{EPOCHS}", leave=False)
        for step, (x, y) in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(x)
                loss = criterion(logits, y) / GRAD_ACCUM

            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            run_loss += (loss.item() * GRAD_ACCUM) * x.size(0)
            valid_samples += x.size(0)

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        cur_lr_dec = optimizer.param_groups[1]["lr"]
        scheduler.step()

        tr_loss = run_loss / max(1, valid_samples)
        old_iou, old_f1 = evaluate(model, old_val_loader)
        nb_iou, nb_f1   = evaluate(model, nb_val_loader) if has_nb_val else (old_iou, old_f1)
        score           = (0.5 * nb_iou + 0.5 * old_iou) if has_nb_val else old_iou

        tag = ""
        if score > best_score and old_iou >= min_old_allowed:
            best_score   = score
            best_nb_iou  = nb_iou
            best_old_iou = old_iou
            no_improve   = 0
            save_ckpt(score, nb_iou, old_iou, epoch)
            tag = " <-- BEST SAVED"
        else:
            no_improve += 1
            if old_iou < min_old_allowed:
                tag = " (! tụt Val_Cu)"
        if nan_skips > 0:
            tag += f" [skip_nan={nan_skips}]"

        log_print(
            f"[Ep {epoch:02d}/{EPOCHS}] {time.time()-t0:5.1f}s | LR_dec={cur_lr_dec:.2e} | TrLoss={tr_loss:.4f} | "
            f"Val_NB: IoU={nb_iou:.4f} F1={nb_f1:.4f} | Val_Cu: IoU={old_iou:.4f} F1={old_f1:.4f} | "
            f"TB={score:.4f}{tag}"
        )

        if no_improve >= PATIENCE:
            log_print(f"  [EARLY STOP] Đã {PATIENCE} epoch không tăng thêm -> Dừng sớm tại Ep {epoch:02d}.")
            break

    log_print(
        f"[XONG {encoder_name}] Val_NB: {nb_iou0:.4f} -> {best_nb_iou:.4f} | "
        f"Val_Cu: {old_iou0:.4f} -> {best_old_iou:.4f} -> {out_v10_path}"
    )

    del model, optimizer, scheduler, scaler, train_loader, old_val_loader, nb_val_loader
    gc.collect()
    if USE_AMP:
        torch.cuda.empty_cache()


def main():
    seed_everything(SEED)
    os.makedirs(OUT_CKPT_DIR, exist_ok=True)
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write(f"=== TRAIN V10 LOG ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")

    dev_name = torch.cuda.get_device_name(0) if USE_AMP else "CPU"
    log_print(f"[DEVICE] {dev_name} ({VRAM_GB:.1f} GB VRAM) | Batch={BATCH_SIZE} x Accum={GRAD_ACCUM}")

    v9_conv = os.path.join(CKPT_V9_DIR, "best_convnext_v9.pth")
    v9_mit  = os.path.join(CKPT_V9_DIR, "best_mit_b2_v9.pth")
    assert os.path.exists(v9_conv), f"Không thấy {v9_conv}"
    assert os.path.exists(v9_mit),  f"Không thấy {v9_mit}"

    stats = torch_load_cpu(v9_conv)["stats"]
    log_print(f"[STATS V9] p98={stats['p98']} | ref_gsd_cm={stats.get('ref_gsd_cm')}")

    all_tr = pair_img_mask(os.path.join(DATASET_DIR, "train"))
    all_va = pair_img_mask(os.path.join(DATASET_DIR, "val"))

    new_tr = [p for p in all_tr if os.path.basename(p[0]).startswith(NEW_PREFIX)]
    old_tr = [p for p in all_tr if not os.path.basename(p[0]).startswith(NEW_PREFIX)]
    new_va = [p for p in all_va if os.path.basename(p[0]).startswith(NEW_PREFIX)]
    old_va = [p for p in all_va if not os.path.basename(p[0]).startswith(NEW_PREFIX)]

    assert len(old_tr) > 0 and len(old_va) > 0, f"Kiểm tra lại tập cũ trong {DATASET_DIR}!"
    assert len(new_tr) > 0, f"Chưa thấy file '{NEW_PREFIX}*' trong {DATASET_DIR}\\train — hãy chạy cat_nhoi_v8.py trước!"

    train_pairs = old_tr + (new_tr * max(1, NEW_REPEAT))
    log_print(
        f"[FULL DATA] Cũ: Train={len(old_tr)}, Val={len(old_va)} | "
        f"Ninh Bình ({NEW_PREFIX}*): Train={len(new_tr)} (x{NEW_REPEAT}), Val={len(new_va)}"
    )
    log_print(f"[TỔNG TRAIN] {len(train_pairs)} ảnh/epoch (dùng 100% dữ liệu)")

    jobs = [
        ("tu-convnext_tiny", v9_conv, os.path.join(OUT_CKPT_DIR, "best_convnext_v10.pth")),
        ("mit_b2",           v9_mit,  os.path.join(OUT_CKPT_DIR, "best_mit_b2_v10.pth")),
    ]
    for enc, src_ck, dst_ck in jobs:
        train_one_model(enc, src_ck, dst_ck, train_pairs, new_va, old_va, stats)

    log_print("\n" + "=" * 98)
    log_print(f"HOÀN TẤT ENSEMBLE V10 -> {OUT_CKPT_DIR}")
    log_print(f"Log đầy đủ đã lưu tại  -> {LOG_FILE}")
    log_print("=" * 98)


if __name__ == "__main__":
    main()