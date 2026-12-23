# -*- coding: utf-8 -*-
"""
resume_mit_b2_v10.py — Chạy tiếp nốt 3 epoch cuối (Ep 6, 7, 8) cho mit_b2 từ bản best Ep 5
- Tự backup best_mit_b2_v10.pth -> best_mit_b2_v10_ep5_backup.pth trước khi train
- Giảm Batch=1 x Accum=16 (Hiệu dụng=16) + dọn VRAM định kỳ để triệt tiêu lỗi CUDA OOM trên RTX 3050 4GB
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:32"

import gc
import math
import time
import shutil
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

# ==================== 1. CẤU HÌNH ĐƯỜNG DẪN ====================
DATASET_DIR   = r"D:\DULIEUCANTHIET\vscode2\dataset_tiles_v8"
OUT_CKPT_DIR  = r"D:\DULIEUCANTHIET\vscode2\checkpoints_v10"
CKPT_V10_PATH = os.path.join(OUT_CKPT_DIR, "best_mit_b2_v10.pth")
BACKUP_PATH   = os.path.join(OUT_CKPT_DIR, "best_mit_b2_v10_ep5_backup.pth")
LOG_FILE      = os.path.join(OUT_CKPT_DIR, "train_v10_log.txt")
NEW_PREFIX    = "NinhBinh_"

# ==================== 2. THAM SỐ NỐI TIẾP EP 6 -> 8 ====================
ENCODER_NAME = "mit_b2"
IMG_SIZE     = 512
START_EPOCH  = 6
TOTAL_EPOCHS = 8
LR_ENCODER   = 1e-5
LR_DECODER   = 2.5e-5
WEIGHT_DECAY = 1e-2
NEW_REPEAT   = 3
EDGE_WEIGHT  = 1.5
MIN_OLD_IOU  = 0.8476   # Giữ đúng ngưỡng khóa chống quên từ mốc V9 (0.8676 - 0.02)
SEED         = 42

if torch.cuda.is_available():
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if VRAM_GB >= 12:
        BATCH_SIZE, GRAD_ACCUM = 8, 2
    elif VRAM_GB >= 7:
        BATCH_SIZE, GRAD_ACCUM = 4, 4
    else:               # RTX 3050 4GB: Batch=1 x Accum=16 -> VRAM nhẹ một nửa, hiệu dụng vẫn = 16
        BATCH_SIZE, GRAD_ACCUM = 1, 16
else:
    VRAM_GB, BATCH_SIZE, GRAD_ACCUM = 0.0, 1, 16

FREEZE_BN_STATS = True
NUM_WORKERS     = 0 if os.name == "nt" else 2
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP         = (DEVICE.type == "cuda")
IMG_EXTS        = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
# =======================================================================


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
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def lr_scale_for_epoch(epoch_1based):
    ep_idx = epoch_1based - 1
    if ep_idx == 0:
        return 0.5
    prog = float(ep_idx - 1) / float(max(1, TOTAL_EPOCHS - 1))
    return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))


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
        del x, y, logits, preds
    iou = tp / max(1e-6, tp + fp + fn)
    f1  = 2.0 * tp / max(1e-6, 2.0 * tp + fp + fn)
    return iou, f1


def main():
    seed_everything(SEED + START_EPOCH)
    assert os.path.exists(CKPT_V10_PATH), f"Không thấy checkpoint Ep 5: {CKPT_V10_PATH}"

    if not os.path.exists(BACKUP_PATH):
        shutil.copy2(CKPT_V10_PATH, BACKUP_PATH)
        log_print(f"\n[BACKUP] Đã lưu dự phòng Ep 5 -> {BACKUP_PATH}")

    ck = torch_load_cpu(CKPT_V10_PATH)
    stats = ck["stats"]
    best_score   = float(ck.get("val_iou", 0.8942))
    best_nb_iou  = float(ck.get("val_iou_nb", 0.8573))
    best_old_iou = float(ck.get("val_iou_old", 0.9311))

    log_print("=" * 98)
    log_print(f"RESUME MIT-B2 V10: Ep {START_EPOCH} -> {TOTAL_EPOCHS} | Batch={BATCH_SIZE} x Accum={GRAD_ACCUM} (Chống OOM)")
    log_print(f"  Nạp từ Ep {ck.get('epoch', 5)} | Best hiện tại: Val_NB={best_nb_iou:.4f} | Val_Cu={best_old_iou:.4f} | TB={best_score:.4f}")
    log_print("=" * 98)

    all_tr = pair_img_mask(os.path.join(DATASET_DIR, "train"))
    all_va = pair_img_mask(os.path.join(DATASET_DIR, "val"))

    new_tr = [p for p in all_tr if os.path.basename(p[0]).startswith(NEW_PREFIX)]
    old_tr = [p for p in all_tr if not os.path.basename(p[0]).startswith(NEW_PREFIX)]
    new_va = [p for p in all_va if os.path.basename(p[0]).startswith(NEW_PREFIX)]
    old_va = [p for p in all_va if not os.path.basename(p[0]).startswith(NEW_PREFIX)]

    train_pairs = old_tr + (new_tr * max(1, NEW_REPEAT))
    train_ds = BuildingDataset(train_pairs, stats, is_train=True)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=False, drop_last=False
    )
    old_val_loader = DataLoader(
        BuildingDataset(old_va, stats, is_train=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False
    )
    nb_val_loader = DataLoader(
        BuildingDataset(new_va, stats, is_train=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False
    )

    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        decoder_attention_type=ck.get("decoder_attention_type", "scse"),
    )
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(DEVICE)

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
    scaler = make_grad_scaler()

    for epoch in range(START_EPOCH, TOTAL_EPOCHS + 1):
        t0 = time.time()
        scale = lr_scale_for_epoch(epoch)
        optimizer.param_groups[0]["lr"] = LR_ENCODER * scale
        optimizer.param_groups[1]["lr"] = LR_DECODER * scale
        cur_lr_dec = optimizer.param_groups[1]["lr"]

        model.train()
        if FREEZE_BN_STATS:
            freeze_bn_stats(model)

        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        valid_samples = 0
        nan_skips = 0

        pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"  Ep {epoch:02d}/{TOTAL_EPOCHS}", leave=False)
        for step, (x, y) in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(x)
                loss = criterion(logits, y) / GRAD_ACCUM

            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                del x, y, logits, loss
                continue

            scaler.scale(loss).backward()
            run_loss += (loss.item() * GRAD_ACCUM) * x.size(0)
            valid_samples += x.size(0)
            del x, y, logits, loss

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if USE_AMP and step % 500 == 0:
                torch.cuda.empty_cache()

        if USE_AMP:
            torch.cuda.empty_cache()

        tr_loss = run_loss / max(1, valid_samples)
        old_iou, old_f1 = evaluate(model, old_val_loader)
        nb_iou, nb_f1   = evaluate(model, nb_val_loader)
        score = 0.5 * nb_iou + 0.5 * old_iou

        tag = ""
        if score > best_score and old_iou >= MIN_OLD_IOU:
            best_score   = score
            best_nb_iou  = nb_iou
            best_old_iou = old_iou
            torch.save(
                {
                    "encoder_name": ENCODER_NAME,
                    "decoder_attention_type": ck.get("decoder_attention_type", "scse"),
                    "model_state_dict": model.state_dict(),
                    "val_iou": float(score),
                    "val_iou_nb": float(nb_iou),
                    "val_iou_old": float(old_iou),
                    "stats": stats,
                    "epoch": epoch,
                    "version": "v10",
                },
                CKPT_V10_PATH,
            )
            tag = " <-- BEST SAVED"
        elif old_iou < MIN_OLD_IOU:
            tag = " (! tụt Val_Cu)"
        if nan_skips > 0:
            tag += f" [skip_nan={nan_skips}]"

        log_print(
            f"[Ep {epoch:02d}/{TOTAL_EPOCHS}] {time.time()-t0:5.1f}s | LR_dec={cur_lr_dec:.2e} | TrLoss={tr_loss:.4f} | "
            f"Val_NB: IoU={nb_iou:.4f} F1={nb_f1:.4f} | Val_Cu: IoU={old_iou:.4f} F1={old_f1:.4f} | "
            f"TB={score:.4f}{tag}"
        )

        gc.collect()
        if USE_AMP:
            torch.cuda.empty_cache()

    log_print("=" * 98)
    log_print(f"[HOÀN TẤT MIT-B2 V10] Best cuối: Val_NB={best_nb_iou:.4f} | Val_Cu={best_old_iou:.4f} | TB={best_score:.4f}")
    log_print(f"File model chốt -> {CKPT_V10_PATH}")
    log_print("=" * 98)


if __name__ == "__main__":
    main()