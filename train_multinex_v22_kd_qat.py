#!/usr/bin/env python3
"""MultinexV2 v2.2: Large-Receptive-Field 4-Level Teacher -> C16 Student KD + INT8 QAT.

3-Stage pipeline on RTX 5090:
  Stage 1 (Teacher): Train 4-level C48 U-Net (4.44M params) at 512x512 crops for global shadow uniformity.
  Stage 2 (KD):      Distill Teacher -> MultinexV2-C16 (initialized from v2.1 best.pth) using:
                       - Paired GT loss + Teacher soft-label loss (Charbonnier + Sobel Edge + Low-freq Luma)
                       - Real-dark AVM Teacher distillation (captured_avm_data_261130) to close Sim-to-Real gap.
  Stage 3 (QAT):     Per-channel W8 + per-tensor A8 STE fake-quantization fine-tuning (8 epochs)
                     so A8W8 (~16.5 ms on SA8255P) approaches A16W8 visual smoothness.
"""
import argparse
import csv
import glob
import importlib.util
import os
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

MNX_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(MNX_ROOT, "../../../data")))

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_v2_arch = _load_mod("MultinexV2_arch", os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py"))
_v2_train = _load_mod("train_multinex_v2", os.path.join(MNX_ROOT, "train_multinex_v2.py"))

MultinexV2 = _v2_arch.MultinexV2
ConvBNReLU = _v2_arch.ConvBNReLU
ResBlock = _v2_arch.ResBlock
LightSE = _v2_arch.LightSE
count_params = _v2_arch.count_params

AVMDegradationDataset = _v2_train.AVMDegradationDataset
MultinexV2Loss = _v2_train.MultinexV2Loss
CharbonnierLoss = _v2_train.CharbonnierLoss
SobelEdgeLoss = _v2_train.SobelEdgeLoss
ChromaLoss = _v2_train.ChromaLoss
FFTBandLoss = _v2_train.FFTBandLoss
FlatChromaHFLoss = _v2_train.FlatChromaHFLoss
save_real_dark_preview = _v2_train.save_real_dark_preview


# ---------------------------------------------------------------------------
# Stage 1: Heavy 4-Level Large-Receptive-Field Teacher (~3.3M params)
# ---------------------------------------------------------------------------
class DilatedContextBlock(nn.Module):
    """Multi-scale dilated context + global SE at the coarsest 1/16 bottleneck."""
    def __init__(self, ch: int):
        super().__init__()
        self.d1 = nn.Conv2d(ch, ch // 2, 3, padding=1, dilation=1, bias=False)
        self.d2 = nn.Conv2d(ch, ch // 2, 3, padding=2, dilation=2, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.se = LightSE(ch, reduction=4)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.d1(x), self.d2(x)], dim=1)
        y = self.se(self.act(self.bn(y)))
        return x + y


class MultinexV2Teacher(nn.Module):
    """4-level heavy teacher (base_ch=48 -> 48/96/144/192), 4,435,404 params, for global illumination & denoising."""
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_ch: int = 48):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)

        self.enc1 = nn.Sequential(ConvBNReLU(in_ch * 4, c1), ResBlock(c1))
        self.down1 = ConvBNReLU(c1, c2, k=3, s=2, p=1)
        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.down2 = ConvBNReLU(c2, c3, k=3, s=2, p=1)
        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3))
        self.down3 = ConvBNReLU(c3, c4, k=3, s=2, p=1)
        self.bot = nn.Sequential(ResBlock(c4), DilatedContextBlock(c4), ResBlock(c4), LightSE(c4, 4))

        self.up3_proj = ConvBNReLU(c4, c3, k=1, s=1, p=0)
        self.dec3 = nn.Sequential(ResBlock(c3), ResBlock(c3))
        self.up2_proj = ConvBNReLU(c3, c2, k=1, s=1, p=0)
        self.dec2 = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.up1_proj = ConvBNReLU(c2, c1, k=1, s=1, p=0)
        self.dec1 = nn.Sequential(ResBlock(c1), ConvBNReLU(c1, c1))
        self.head = nn.Conv2d(c1, out_ch * 4, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.unshuffle(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bot(self.down3(e3))

        d3 = self.dec3(self.up3_proj(F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)) + e3)
        d2 = self.dec2(self.up2_proj(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)) + e2)
        d1 = self.dec1(self.up1_proj(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)) + e1)
        delta = self.shuffle(self.head(d1))
        return torch.clamp(x + delta, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Real Dark AVM Dataset (unlabeled real frames for Teacher -> Student KD)
# ---------------------------------------------------------------------------
class RealDarkAVMDataset(Dataset):
    def __init__(self, crop_size=384, manifests=None, target_w=960, target_h=768):
        self.crop_size = crop_size
        self.target_w = target_w
        self.target_h = target_h
        self.et_frames = {}
        self.files = []
        if manifests:
            for manifest in map(Path, manifests):
                with manifest.open(newline="") as f:
                    for row in csv.DictReader(f):
                        if int(row["keep"]):
                            path = (manifest.parent / row["path"]).resolve()
                            w, h = int(row["width"]), int(row["height"])
                            if min(w, h) < crop_size:
                                raise ValueError(f"{path} is too small for a {crop_size}px crop")
                            self.et_frames[path] = (w, h, bool(int(row["trust_untagged_png"])))
            self.files = list(self.et_frames)
        else:
            for cam in ["front", "back", "left", "right"]:
                d = os.path.join(DATA_ROOT, "captured_avm_data_261130", cam)
                self.files.extend(sorted(glob.glob(os.path.join(d, "*.jpg"))))
        if not self.files:
            raise ValueError("No retained real-dark frames for KD. Check the input directories or selection CSV.")
        print(f"[RealDark] Loaded {len(self.files)} {'ET BT.601 full-range (INTER_AREA->960x768 scale)' if manifests else 'legacy JPG'} frames for KD")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        rng = np.random.default_rng()
        path = self.files[idx % len(self.files)]
        cs = self.crop_size
        if self.et_frames:
            from tools.et_avm_capture.unpack_et_avm_uyvy import read_kd_rgb
            w, h, trust = self.et_frames[path]
            # Match the 960x768 operating scale of Teacher/Student/deployment (e.g. 1920x1536 -> 2x crop + INTER_AREA)
            scale = max(1, int(round(min(w / float(self.target_w), h / float(self.target_h)))))
            src_cs = min(w, h, cs * scale)
            top = int(rng.integers(0, h - src_cs + 1))
            left = int(rng.integers(0, w - src_cs + 1))
            im = read_kd_rgb(path, w, h, (left, top, left + src_cs, top + src_cs), trust)
            if src_cs != cs:
                im = cv2.resize(im, (cs, cs), interpolation=cv2.INTER_AREA)
        else:
            with Image.open(path) as img:
                im = np.asarray(img.convert("RGB"))
            h, w = im.shape[:2]
            if h > cs and w > cs:
                top = int(rng.integers(0, h - cs + 1))
                left = int(rng.integers(0, w - cs + 1))
                im = im[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            im = np.ascontiguousarray(im[:, ::-1, :])
        return torch.from_numpy(im.transpose(2, 0, 1).astype(np.float32) / 255.0)


def real_dark_loader(args):
    if args.w_kd_real <= 0:
        return None
    ds = RealDarkAVMDataset(crop_size=384, manifests=args.real_dark_manifest)
    return DataLoader(ds, batch_size=max(1, args.batch_size // 2), shuffle=True,
                      num_workers=min(2, args.num_workers), pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Stage 3: Clean STE Fake-Quantization (Per-Channel W8 + Per-Tensor A8)
# ---------------------------------------------------------------------------
def fake_quant_weight_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 127
    dims = tuple(range(1, w.ndim))
    scale = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-7) / qmax
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()


class FakeQuantAct(nn.Module):
    """EMA min/max asymmetric per-tensor UINT8 fake quantizer (matches QAIRT A8)."""
    def __init__(self, bits: int = 8, momentum: float = 0.05):
        super().__init__()
        self.qmax = (1 << bits) - 1  # 255
        self.momentum = momentum
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            cur_min = x.detach().amin()
            cur_max = x.detach().amax()
            if self.initialized.item() == 0:
                self.min_val.copy_(cur_min)
                self.max_val.copy_(cur_max)
                self.initialized.fill_(1)
            else:
                self.min_val.mul_(1.0 - self.momentum).add_(cur_min * self.momentum)
                self.max_val.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)
        lo = self.min_val
        hi = torch.maximum(self.max_val, lo + 1e-6)
        scale = (hi - lo) / self.qmax
        x_q = torch.clamp(torch.round((x - lo) / scale), 0, self.qmax) * scale + lo
        return x + (x_q - x).detach()


class QATConvWrapper(nn.Module):
    """Wraps a Conv2d with per-channel W8 + output A8 fake quantization (preserves exact state_dict keys after unwrap)."""
    def __init__(self, conv: nn.Conv2d, quant_out: bool = True):
        super().__init__()
        self.conv = conv
        self.act_q = FakeQuantAct(bits=8) if quant_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = fake_quant_weight_per_channel(self.conv.weight, bits=8)
        y = F.conv2d(x, wq, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        return self.act_q(y)


def apply_qat_wrappers(model: nn.Module, skip_head_se_act: bool = True) -> nn.Module:
    """Fold BN into Conv first, then wrap Conv2d layers with W8A8 fake quantization.

    When skip_head_se_act=True, keep W8 fake-quant on `head` and `LightSE` (`fc1`/`fc2`)
    but skip their A8 output FakeQuantAct clamping so highlight residuals (PixelShuffle
    output head) do not overshoot into magenta checkerboard artifacts after unwrap.
    """
    _v2_arch.fold_bn_into_conv(model)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv2d):
                is_sensitive = (name in ("head", "fc1", "fc2")) or isinstance(parent, LightSE)
                quant_out = not (skip_head_se_act and is_sensitive)
                setattr(parent, name, QATConvWrapper(child, quant_out=quant_out))
    return model


def export_clean_qat_state_dict(model: nn.Module) -> dict:
    """Extract clean folded-BN MultinexV2 state_dict from a QAT-wrapped model without mutating wrappers."""
    clean = {}
    for k, v in model.state_dict().items():
        if ".act_q." in k:
            continue
        k_clean = k.replace(".conv.conv.", ".conv.").replace(".fc1.conv.", ".fc1.").replace(".fc2.conv.", ".fc2.").replace("head.conv.", "head.")
        clean[k_clean] = v.detach().cpu().clone()
    return clean


# ---------------------------------------------------------------------------
# Distillation Loss (Pixel + Edge + Low-Frequency Illumination + Chroma + FFT)
# ---------------------------------------------------------------------------
class KDLoss(nn.Module):
    def __init__(self, w_chroma: float = 0.25, w_fft: float = 0.25, w_flat_chroma: float = 0.05):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.edge = SobelEdgeLoss()
        self.chroma = ChromaLoss() if w_chroma > 0 else None
        self.fft = FFTBandLoss() if w_fft > 0 else None
        self.flat_chroma = FlatChromaHFLoss() if w_flat_chroma > 0 else None
        self.w_chroma = w_chroma
        self.w_fft = w_fft
        self.w_flat_chroma = w_flat_chroma

    def forward(self, student_out: torch.Tensor, teacher_out: torch.Tensor) -> torch.Tensor:
        l_pix = self.charb(student_out, teacher_out)
        l_edge = self.edge(student_out, teacher_out)
        # Low-frequency illumination alignment (8x downsampled) for global shadow uniformity
        s_low = F.avg_pool2d(student_out, kernel_size=8, stride=8)
        t_low = F.avg_pool2d(teacher_out, kernel_size=8, stride=8)
        l_illum = F.l1_loss(s_low, t_low)
        loss = l_pix + 0.35 * l_edge + 0.50 * l_illum
        if self.chroma is not None:
            loss = loss + self.w_chroma * self.chroma(student_out, teacher_out)
        if self.fft is not None:
            loss = loss + self.w_fft * self.fft(student_out, teacher_out)
        if self.flat_chroma is not None:
            loss = loss + self.w_flat_chroma * self.flat_chroma(student_out, teacher_out)
        return loss


# ---------------------------------------------------------------------------
# Fast Online pos05 Dev-Val Evaluator (pure PyTorch/NumPy, zero cv2 dependency)
# ---------------------------------------------------------------------------
_POS05_FLAT_FLOORS = [
    (0, (460, 390, 140, 100)),
    (0, (190, 390, 120, 90)),
    (2, (250, 410, 130, 100)),
    (3, (560, 430, 110, 100)),
]
_POS05_EDGE_ROIS = [
    (0, (110, 260, 130, 120)),
    (0, (740, 290, 130, 120)),
    (2, (400, 465, 110, 80)),
    (3, (400, 165, 130, 110)),
]


def _build_gauss5_kernel():
    ax = torch.arange(-2, 3, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (ax / 1.2) ** 2)
    k1 = k1 / k1.sum()
    return (k1[:, None] * k1[None, :]).view(1, 1, 5, 5)


def _gauss5(arr_2d: np.ndarray, k2: torch.Tensor) -> np.ndarray:
    t = torch.from_numpy(arr_2d.astype(np.float32))[None, None]
    return F.conv2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), k2)[0, 0].numpy()


def _load_pos05_val_cache():
    ds = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203")
    if not os.path.isdir(os.path.join(ds, "paired_png/low")):
        return None
    cache = {}
    k2 = _build_gauss5_kernel()
    for c in range(4):
        low_p = os.path.join(ds, f"paired_png/low/pos05_cam{c}.png")
        gt_p = os.path.join(ds, f"paired_png/gt/pos05_cam{c}.png")
        nv12_p = os.path.join(ds, f"pos05/dark/cam{c}_1920x1536_8f.nv12")
        if not (os.path.isfile(low_p) and os.path.isfile(gt_p) and os.path.isfile(nv12_p)):
            return None
        low = np.asarray(Image.open(low_p).resize((960, 768), Image.Resampling.BILINEAR))
        gt = np.asarray(Image.open(gt_p).resize((960, 768), Image.Resampling.BILINEAR))
        raw = np.fromfile(nv12_p, dtype=np.uint8)
        w, h = 1920, 1536
        fsz = w * h * 3 // 2
        n = len(raw) // fsz
        frs = raw[: n * fsz].reshape(n, h * 3 // 2, w)
        rgbs = []
        for f in frs:
            Y = f[:h, :].astype(np.float32)
            uv = f[h:, :].reshape(h // 2, w // 2, 2).astype(np.float32)
            U = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1) - 128.0
            V = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1) - 128.0
            rgb = np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], axis=-1), 0, 255)
            rgbs.append(rgb)
        d8f = np.mean(rgbs, axis=0).reshape(768, 2, 960, 2, 3).mean(axis=(1, 3)).astype(np.float32)
        low_y = 0.299 * low[..., 0] + 0.587 * low[..., 1] + 0.114 * low[..., 2]
        cache[c] = {"low": low, "gt": gt, "d8f": d8f, "dark30_mask": (low_y < 30.0)}
    cache["_k2"] = k2
    return cache


@torch.no_grad()
def eval_pos05_online(model: nn.Module, cache: dict, device: torch.device, state_dict_folded: dict = None) -> dict:
    """Evaluate student (or unwrapped folded QAT state_dict) on pos05 dev-val."""
    if state_dict_folded is not None:
        eval_m = MultinexV2(base_ch=16).to(device)
        _v2_arch.fold_bn_into_conv(eval_m)
        eval_m.load_state_dict(state_dict_folded)
        eval_m.eval()
    else:
        eval_m = model
        eval_m.eval()

    k2 = cache["_k2"]
    preds = {}
    full_chs, dark30_chs, psnrs = [], [], []
    for c in range(4):
        low = cache[c]["low"]
        t = torch.from_numpy(low.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(device)
        out = eval_m(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        p_u8 = (out * 255.0 + 0.5).astype(np.uint8)
        preds[c] = p_u8
        mse = float(np.mean((p_u8.astype(np.float32) - cache[c]["gt"].astype(np.float32)) ** 2))
        psnrs.append(10.0 * np.log10(255.0 * 255.0 / max(mse, 1e-12)))

        r, g, b = p_u8[..., 0].astype(np.float32), p_u8[..., 1].astype(np.float32), p_u8[..., 2].astype(np.float32)
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        cb_hf = cb - _gauss5(cb, k2)
        cr_hf = cr - _gauss5(cr, k2)
        full_chs.append(float(0.5 * (cb_hf.std() + cr_hf.std())))
        m30 = cache[c]["dark30_mask"]
        if m30.sum() > 1000:
            dark30_chs.append(float(0.5 * (cb_hf[m30].std() + cr_hf[m30].std())))

    gexs = []
    for cid, (x0, y0, w, h) in _POS05_FLAT_FLOORS:
        crop = preds[cid][y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        gexs.append(float(crop[..., 1].mean() - 0.5 * (crop[..., 0].mean() + crop[..., 2].mean())))

    nccs = []
    for cid, (x0, y0, w, h) in _POS05_EDGE_ROIS:
        pm = preds[cid][y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        r8 = cache[cid]["d8f"][y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        yp = 0.299 * pm[..., 0] + 0.587 * pm[..., 1] + 0.114 * pm[..., 2]
        yr = 0.299 * r8[..., 0] + 0.587 * r8[..., 1] + 0.114 * r8[..., 2]
        hp = (yp - _gauss5(yp, k2)).astype(np.float64).ravel()
        hr = (yr - _gauss5(yr, k2)).astype(np.float64).ravel()
        hp -= hp.mean()
        hr -= hr.mean()
        den = np.linalg.norm(hp) * np.linalg.norm(hr)
        nccs.append(float(np.dot(hp, hr) / den) if den > 1e-12 else 0.0)

    full_ch = float(np.mean(full_chs))
    max_cam_ch = float(np.max(full_chs))
    dark30_ch = float(np.mean(dark30_chs)) if dark30_chs else 99.0
    flat_gex = float(np.mean(gexs))
    mean_ncc = float(np.mean(nccs))
    mean_psnr = float(np.mean(psnrs))

    guard_pass = (max_cam_ch <= 0.72) and (full_ch <= 0.56) and (dark30_ch <= 0.795) and (abs(flat_gex) <= 5.5)
    # Higher is better; penalize guard violations strongly when falling back
    pen = (
        max(0.0, max_cam_ch - 0.72) * 4.0
        + max(0.0, full_ch - 0.56) * 6.0
        + max(0.0, dark30_ch - 0.795) * 4.0
        + max(0.0, abs(flat_gex) - 5.5) * 0.15
    )
    score = mean_ncc - 0.15 * full_ch - 0.05 * dark30_ch - 0.005 * abs(flat_gex) - pen
    return {
        "psnr": mean_psnr,
        "full_ch": full_ch,
        "max_cam_ch": max_cam_ch,
        "dark30_ch": dark30_ch,
        "flat_gex": flat_gex,
        "mean_ncc": mean_ncc,
        "guard_pass": guard_pass,
        "score": score,
    }


def get_gt_dirs():
    dirs = [
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/front"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/back"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/left"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/right"),
    ]
    return [d for d in dirs if os.path.isdir(d)]


def get_dark_preview_paths():
    dark_dir = os.path.join(DATA_ROOT, "captured_avm_data_261130/front")
    dark_all = sorted(glob.glob(os.path.join(dark_dir, "*.jpg")))
    return [p for p in dark_all if "38623077" in p] + dark_all[::60]


def train_teacher(args, device):
    os.makedirs(args.teacher_dir, exist_ok=True)
    teacher_ckpt = os.path.join(args.teacher_dir, "best.pth")
    if os.path.isfile(teacher_ckpt) and not args.retrain_teacher:
        print(f"[Stage 1] Found existing teacher checkpoint: {teacher_ckpt}, skipping Stage 1.")
        return teacher_ckpt

    ds = AVMDegradationDataset(get_gt_dirs(), crop_size=512, max_images=args.max_images, noise_mode=args.noise_mode,
                               enable_block_blend=(not args.disable_block_blend),
                               enable_dark_jpeg=(not args.disable_dark_jpeg))
    dl = DataLoader(ds, batch_size=args.teacher_bs, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    teacher = MultinexV2Teacher(base_ch=48).to(device)
    print(f"[Stage 1: Teacher] params={count_params(teacher):,} | epochs={args.teacher_epochs} | crop=512 | bs={args.teacher_bs}")
    crit = MultinexV2Loss(w_charb=1.0, w_edge=0.5, w_chroma=0.3,
                         w_snr_edge=args.w_snr_edge, w_fft=args.w_fft,
                         w_flat_chroma=args.w_flat_chroma).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.teacher_epochs * len(dl), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    dark_preview = get_dark_preview_paths()

    best = 1e9
    for ep in range(1, args.teacher_epochs + 1):
        teacher.train()
        t0 = time.time()
        rl = 0.0
        for step, (lq, gt) in enumerate(dl, 1):
            lq, gt = lq.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                pred = teacher(lq)
                loss, parts = crit(pred, gt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            rl += loss.item()
        avg = rl / len(dl)
        print(f"[Teacher Ep {ep:02d}/{args.teacher_epochs}] avg_loss={avg:.4f} time={time.time()-t0:.1f}s lr={sched.get_last_lr()[0]:.2e}", flush=True)
        if avg < best:
            best = avg
            torch.save({"params": teacher.state_dict(), "epoch": ep, "base_ch": 48}, teacher_ckpt)
        if dark_preview and (ep in (1, 10, args.teacher_epochs)):
            save_real_dark_preview(teacher, device, dark_preview, os.path.join(args.teacher_dir, f"preview_ep{ep:02d}.jpg"))
    return teacher_ckpt


def _is_better_val(cur: dict, best: dict) -> bool:
    if best is None:
        return True
    if cur["guard_pass"] != best["guard_pass"]:
        return cur["guard_pass"]
    return cur["score"] > best["score"]


def train_kd(args, device, teacher_ckpt):
    os.makedirs(args.out_dir, exist_ok=True)
    kd_ckpt = os.path.join(args.out_dir, "best_kd.pth")
    if os.path.isfile(kd_ckpt) and not args.retrain_teacher and not args.retrain_kd:
        print(f"[Stage 2] Found existing KD checkpoint: {kd_ckpt}, skipping Stage 2.")
        return kd_ckpt

    teacher = MultinexV2Teacher(base_ch=48).to(device)
    t_state = torch.load(teacher_ckpt, map_location=device, weights_only=True)
    teacher.load_state_dict(t_state["params"] if "params" in t_state else t_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = MultinexV2(base_ch=16).to(device)
    if args.init_student and os.path.isfile(args.init_student):
        s_state = torch.load(args.init_student, map_location=device, weights_only=True)
        student.load_state_dict(s_state["params"] if "params" in s_state else s_state)
        print(f"[Stage 2: KD] Initialized student from {args.init_student}")

    ds = AVMDegradationDataset(get_gt_dirs(), crop_size=384, max_images=args.max_images, noise_mode=args.noise_mode,
                               enable_block_blend=(not args.disable_block_blend),
                               enable_dark_jpeg=(not args.disable_dark_jpeg))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    real_dl = real_dark_loader(args)
    real_iter = iter(real_dl) if real_dl is not None else None

    gt_crit = MultinexV2Loss(w_charb=1.0, w_edge=0.5, w_chroma=0.25,
                            w_snr_edge=args.w_snr_edge, w_fft=args.w_fft,
                            w_flat_chroma=args.w_flat_chroma).to(device)
    kd_crit = KDLoss(w_chroma=args.w_kd_chroma, w_fft=args.w_kd_fft, w_flat_chroma=args.w_kd_flat_chroma).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=args.kd_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.kd_epochs * len(dl), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    dark_preview = get_dark_preview_paths()
    val_cache = _load_pos05_val_cache() if args.val_select else None

    best_loss = 1e9
    best_val = None
    for ep in range(1, args.kd_epochs + 1):
        student.train()
        t0 = time.time()
        rl = 0.0
        for step, (lq, gt) in enumerate(dl, 1):
            lq, gt = lq.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            real_dark = None
            if real_dl is not None:
                try:
                    real_dark = next(real_iter)
                except StopIteration:
                    real_iter = iter(real_dl)
                    real_dark = next(real_iter)
                real_dark = real_dark.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                t_syn = teacher(lq)
                t_real = teacher(real_dark) if real_dark is not None else None

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                s_syn = student(lq)
                l_gt, _ = gt_crit(s_syn, gt)
                l_kd_syn = kd_crit(s_syn, t_syn)
                loss = args.w_gt * l_gt + args.w_kd_syn * l_kd_syn
                if real_dark is not None:
                    s_real = student(real_dark)
                    l_kd_real = kd_crit(s_real, t_real)
                    loss = loss + args.w_kd_real * l_kd_real

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            rl += loss.item()
        avg = rl / len(dl)
        msg = f"[KD Ep {ep:02d}/{args.kd_epochs}] loss={avg:.4f} time={time.time()-t0:.1f}s lr={sched.get_last_lr()[0]:.2e}"
        is_best = False
        vm = None
        if val_cache is not None:
            vm = eval_pos05_online(student, val_cache, device)
            tag = "PASS" if vm["guard_pass"] else "FAIL"
            msg += (f" | pos05: PSNR={vm['psnr']:.2f} ch={vm['full_ch']:.3f} max_ch={vm['max_cam_ch']:.3f} "
                    f"d30={vm['dark30_ch']:.3f} G={vm['flat_gex']:+.2f} NCC={vm['mean_ncc']:.4f} [{tag}]")
            if _is_better_val(vm, best_val):
                best_val = vm
                is_best = True
        elif avg < best_loss:
            best_loss = avg
            is_best = True

        if is_best:
            msg += " *BEST"
            torch.save({"params": student.state_dict(), "epoch": ep, "base_ch": 16, "val_metrics": vm}, kd_ckpt)
        torch.save({"params": student.state_dict(), "epoch": ep, "base_ch": 16, "val_metrics": vm},
                   os.path.join(args.out_dir, "latest_kd.pth"))
        print(msg, flush=True)
        if dark_preview and (ep in (1, 8, args.kd_epochs)):
            save_real_dark_preview(student, device, dark_preview, os.path.join(args.out_dir, f"preview_kd_ep{ep:02d}.jpg"))
    return kd_ckpt


def train_qat(args, device, teacher_ckpt, kd_ckpt):
    qat_ckpt = os.path.join(args.out_dir, "best_kd_qat_folded.pth")

    teacher = MultinexV2Teacher(base_ch=48).to(device)
    t_state = torch.load(teacher_ckpt, map_location=device, weights_only=True)
    teacher.load_state_dict(t_state["params"] if "params" in t_state else t_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = MultinexV2(base_ch=16).to(device)
    s_state = torch.load(kd_ckpt, map_location=device, weights_only=True)
    student.load_state_dict(s_state["params"] if "params" in s_state else s_state)

    # Fold BN and insert W8A8 STE fake-quantization wrappers (skipping sensitive head/SE output A8 clamp)
    apply_qat_wrappers(student, skip_head_se_act=(not args.qat_quant_head_se))
    student.to(device)
    print(f"[Stage 3: QAT] W8A8 fine-tuning for {args.qat_epochs} epochs | lr={args.qat_lr:.1e} | "
          f"skip_head_se_act={not args.qat_quant_head_se}")

    ds = AVMDegradationDataset(get_gt_dirs(), crop_size=384, max_images=args.max_images, noise_mode=args.noise_mode,
                               enable_block_blend=(not args.disable_block_blend),
                               enable_dark_jpeg=(not args.disable_dark_jpeg))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    real_dl = real_dark_loader(args)
    real_iter = iter(real_dl) if real_dl is not None else None

    gt_crit = MultinexV2Loss(w_charb=1.0, w_edge=0.5, w_chroma=0.25,
                            w_snr_edge=args.w_snr_edge, w_fft=args.w_fft,
                            w_flat_chroma=args.w_flat_chroma).to(device)
    kd_crit = KDLoss(w_chroma=args.w_kd_chroma, w_fft=args.w_kd_fft, w_flat_chroma=args.w_kd_flat_chroma).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=args.qat_lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.qat_epochs * len(dl), eta_min=1e-6)
    dark_preview = get_dark_preview_paths()
    val_cache = _load_pos05_val_cache() if args.val_select else None

    best_loss = 1e9
    best_val = None
    for ep in range(1, args.qat_epochs + 1):
        student.train()
        t0 = time.time()
        rl = 0.0
        for step, (lq, gt) in enumerate(dl, 1):
            lq, gt = lq.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            real_dark = None
            if real_dl is not None:
                try:
                    real_dark = next(real_iter)
                except StopIteration:
                    real_iter = iter(real_dl)
                    real_dark = next(real_iter)
                real_dark = real_dark.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_syn = teacher(lq)
                t_real = teacher(real_dark) if real_dark is not None else None

            # Run QAT in FP32 for exact fake-quantization rounding stability
            s_syn = student(lq)
            l_gt, _ = gt_crit(s_syn, gt)
            l_kd_syn = kd_crit(s_syn, t_syn)
            loss = args.w_gt * l_gt + args.w_kd_syn * l_kd_syn
            if real_dark is not None:
                s_real = student(real_dark)
                l_kd_real = kd_crit(s_real, t_real)
                loss = loss + args.w_kd_real * l_kd_real

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            rl += loss.item()
        avg = rl / len(dl)
        clean_sd = export_clean_qat_state_dict(student)
        msg = f"[QAT Ep {ep:02d}/{args.qat_epochs}] loss={avg:.4f} time={time.time()-t0:.1f}s lr={sched.get_last_lr()[0]:.2e}"
        is_best = False
        vm = None
        if val_cache is not None:
            # Evaluate the exact unwrapped folded-BN weights that will be exported to ONNX/DLC
            vm = eval_pos05_online(student, val_cache, device, state_dict_folded=clean_sd)
            tag = "PASS" if vm["guard_pass"] else "FAIL"
            msg += (f" | pos05(folded): PSNR={vm['psnr']:.2f} ch={vm['full_ch']:.3f} max_ch={vm['max_cam_ch']:.3f} "
                    f"d30={vm['dark30_ch']:.3f} G={vm['flat_gex']:+.2f} NCC={vm['mean_ncc']:.4f} [{tag}]")
            if _is_better_val(vm, best_val):
                best_val = vm
                is_best = True
        elif avg < best_loss:
            best_loss = avg
            is_best = True

        if is_best:
            msg += " *BEST"
            torch.save({"params": clean_sd, "epoch": ep, "base_ch": 16, "bn_folded": True, "val_metrics": vm}, qat_ckpt)
        torch.save({"params": clean_sd, "epoch": ep, "base_ch": 16, "bn_folded": True, "val_metrics": vm},
                   os.path.join(args.out_dir, "latest_kd_qat_folded.pth"))
        print(msg, flush=True)
        if dark_preview and ep == args.qat_epochs:
            save_real_dark_preview(student, device, dark_preview, os.path.join(args.out_dir, "preview_qat_final.jpg"))
    return qat_ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_epochs", type=int, default=18)
    ap.add_argument("--kd_epochs", type=int, default=15)
    ap.add_argument("--qat_epochs", type=int, default=5)
    ap.add_argument("--kd_lr", type=float, default=2e-4)
    ap.add_argument("--qat_lr", type=float, default=2e-5)
    ap.add_argument("--teacher_bs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_images", type=int, default=4000)
    ap.add_argument("--num_workers", type=int, default=8)
    # Degradation switches: the g1_flat calibration assumes block-blend and dark JPEG are OFF,
    # matching every 2A run. Leaving them on re-adds 8x8/16x16 macroblock smear plus Q=48..88
    # JPEG, which both breaks the measured noise distribution and softens fine edges.
    ap.add_argument("--enable_block_blend", dest="disable_block_blend", action="store_false")
    ap.add_argument("--enable_dark_jpeg", dest="disable_dark_jpeg", action="store_false")
    ap.set_defaults(disable_block_blend=True, disable_dark_jpeg=True)
    ap.add_argument("--noise_mode", default="g1_flat",
                    choices=["old", "d1_bayer_uv", "d2_bayer_light", "f1_bayer_uv_ab",
                             "f1_realcurve", "real_bank", "g1_flat", "g1_all", "g2_et_dark"])
    ap.add_argument("--w_snr_edge", type=float, default=0.0)
    ap.add_argument("--w_fft", type=float, default=0.5)
    ap.add_argument("--w_flat_chroma", type=float, default=0.10)
    # KD loss & balance weights (default disables mismatched old-JPG RealDarkAVMDataset)
    ap.add_argument("--w_gt", type=float, default=0.55)
    ap.add_argument("--w_kd_syn", type=float, default=0.45)
    ap.add_argument("--real_dark_manifest", nargs="+", type=Path,
                    help="ET selection CSV(s) from tools/et_avm_capture/select_kd_frames.py")
    ap.add_argument("--w_kd_real", type=float, help="Defaults to 0.10 for ET manifests, 0 otherwise")
    ap.add_argument("--w_kd_chroma", type=float, default=0.25)
    ap.add_argument("--w_kd_fft", type=float, default=0.25)
    ap.add_argument("--w_kd_flat_chroma", type=float, default=0.05)
    ap.add_argument("--qat_quant_head_se", action="store_true", help="Legacy: also clamp head/LightSE outputs with FakeQuantAct")
    ap.add_argument("--no_val_select", dest="val_select", action="store_false", help="Disable online pos05 dev-val checkpoint selection")
    ap.set_defaults(val_select=True)
    ap.add_argument("--retrain_teacher", action="store_true")
    ap.add_argument("--retrain_kd", action="store_true")
    ap.add_argument("--teacher_dir")
    ap.add_argument("--init_student")
    ap.add_argument("--out_dir")
    args = ap.parse_args()
    experiments = Path(MNX_ROOT) / "experiments"
    et = bool(args.real_dark_manifest)
    if args.w_kd_real is None:
        args.w_kd_real = 0.10 if et else 0.0
    if args.teacher_dir is None:
        args.teacher_dir = experiments / ("v22b_teacher_c48_g1flat" if et else "multinex_v22_teacher_c48")
    if args.init_student is None:
        args.init_student = experiments / ("v22b_c16_kd_qat_g1flat_v2/best_kd.pth" if et else "multinex_v21_c16_avm/best.pth")
    if args.out_dir is None:
        if et:
            experiments.mkdir(exist_ok=True)
            args.out_dir = tempfile.mkdtemp(prefix="et_real_kd_", dir=experiments)
        else:
            args.out_dir = experiments / "multinex_v22_c16_kd_qat"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[V2.2 Config] noise_mode={args.noise_mode} | w_fft={args.w_fft} "
          f"w_flat_chroma={args.w_flat_chroma} w_snr_edge={args.w_snr_edge} | "
          f"KD(gt={args.w_gt}, syn={args.w_kd_syn}, real={args.w_kd_real}, ch={args.w_kd_chroma}, fft={args.w_kd_fft}, fc={args.w_kd_flat_chroma}) | "
          f"QAT(ep={args.qat_epochs}, lr={args.qat_lr:.1e}, skip_head_se={not args.qat_quant_head_se}) | "
          f"val_select={args.val_select} | block_blend={not args.disable_block_blend} dark_jpeg={not args.disable_dark_jpeg}")
    teacher_ckpt = train_teacher(args, device)
    kd_ckpt = train_kd(args, device, teacher_ckpt)
    qat_ckpt = train_qat(args, device, teacher_ckpt, kd_ckpt)
    print(f"[ALL DONE] Teacher={teacher_ckpt} | KD={kd_ckpt} | QAT={qat_ckpt}")


if __name__ == "__main__":
    main()
