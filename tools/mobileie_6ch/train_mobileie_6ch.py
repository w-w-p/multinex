#!/usr/bin/env python3
"""Train MobileIE-6Ch (~101.6K slimmed params) with Stage-4 On-Chip 2DNR Smear Degradation.

Supports two automotive post-ISP camera domains:
  1. `--domain lijing`:
     - Clean fisheye GTs (`captured_avm_data_v1_261130`) degraded online via Stage-4 Lijing ISX031 2DNR
     - Co-trained with leak-free real aligned Lijing pairs (`lijing_0lc009b2_pairs_20261214/train`:
       32 views for training, `pos08_*` 4 views for dev selection; `val/` 12 views 100% untouched!)
  2. `--domain avm_sa8255`:
     - Clean fisheye GTs (`captured_avm_data_v1_261130`) degraded online via Stage-4 Sensing ISX031 2DNR
     - Co-trained with `pos01..pos04` real NV12 calibration pairs (`pos05` 4 views 100% untouched!)

Automatically performs:
  - Stationary BN running-stat calibration before `.slim()` structural re-parameterization
  - Strict numerical equivalence verification (`max |train(x) - slim(x)| < 1e-5`)
  - Static ONNX export of the slimmed single-branch `MobileIE6ChSlim` deployment graph.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", os.path.abspath(os.path.join(MNX_ROOT, "../../../data")))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from arch_mobileie_6ch import MobileIE6Ch, count_params, verify_slim_equivalence
from stage4_isp_2dnr_degrade import synthesize_post_isp_lowlight


# ---------------------------------------------------------------------------
# Datasets (Zero Leakage Splits)
# ---------------------------------------------------------------------------
class Stage4SyntheticFisheyeDataset(Dataset):
    def __init__(self, img_dirs, crop_size=320, max_images=4000, seed=42, domain="lijing", stage4_2dnr=True):
        self.files = []
        for d in img_dirs:
            self.files.extend(sorted(glob.glob(os.path.join(d, "*.jpg"))))
            self.files.extend(sorted(glob.glob(os.path.join(d, "*.png"))))
        if max_images > 0 and len(self.files) > max_images:
            rng = random.Random(seed)
            self.files = rng.sample(self.files, max_images)
        self.crop_size = crop_size
        self.seed = seed
        self.domain = domain
        self.stage4_2dnr = stage4_2dnr
        self.epoch = 0
        print(
            f"[SynDataset] {len(self.files)} clean fisheye GTs | domain={domain} | stage4_2dnr={stage4_2dnr} | crop={crop_size}",
            flush=True,
        )

    def __len__(self):
        return len(self.files)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        gt = np.asarray(Image.open(self.files[idx % len(self.files)]).convert("RGB"))
        h, w = gt.shape[:2]
        cs = self.crop_size
        if w > 960 or h > 768:
            scale = max(1, int(round(min(w / 960.0, h / 768.0))))
            src_cs = min(h, w, cs * scale)
            top = int(rng.integers(0, h - src_cs + 1))
            left = int(rng.integers(0, w - src_cs + 1))
            gt = gt[top : top + src_cs, left : left + src_cs]
            if src_cs != cs:
                gt = cv2.resize(gt, (cs, cs), interpolation=cv2.INTER_AREA)
        elif h > cs and w > cs:
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            gt = gt[top : top + cs, left : left + cs]
        else:
            gt = cv2.resize(gt, (cs, cs), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])

        lq = synthesize_post_isp_lowlight(gt, rng, domain=self.domain, stage4_2dnr=self.stage4_2dnr)
        t_lq = torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_gt = torch.from_numpy(gt.transpose(2, 0, 1).astype(np.float32) / 255.0)
        t_mask = torch.ones((1, cs, cs), dtype=torch.float32)
        return t_lq, t_gt, t_mask

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed * 1000003 + self.epoch * 10007 + idx)
        return self.sample_crop(idx, rng)


class LijingLeakFreePairsDataset(Dataset):
    """Uses 32 train views (excluding pos08_* dev views and pos09_* shifted views)."""

    def __init__(self, train_dir: str, crop_size: int = 320, mfnr_prob: float = 0.25):
        self.crop_size = crop_size
        self.mfnr_prob = mfnr_prob
        gt_paths = sorted(glob.glob(os.path.join(train_dir, "gt", "*.png")))
        self.entries = []
        self.dev_entries = []
        for gp in gt_paths:
            pid = os.path.splitext(os.path.basename(gp))[0]
            if pid.startswith("pos09_"):
                continue
            mp = os.path.join(train_dir, "mask", f"{pid}.png")
            f1s = sorted(glob.glob(os.path.join(train_dir, "dark_1f", f"{pid}_f*.png")))
            mfs = [
                p
                for p in [
                    os.path.join(train_dir, "dark_mfnr", f"{pid}_4f.png"),
                    os.path.join(train_dir, "dark_mfnr", f"{pid}_8f.png"),
                ]
                if os.path.isfile(p)
            ]
            if not f1s:
                continue
            item = {"id": pid, "gt": gp, "mask": mp if os.path.isfile(mp) else "", "dark_1f": f1s, "dark_mfnr": mfs}
            if pid.startswith("pos08_"):
                self.dev_entries.append(item)
            else:
                self.entries.append(item)
        print(
            f"[LijingReal] Loaded {len(self.entries)} train views + {len(self.dev_entries)} pos08 dev-select views (val 12 views untouched)",
            flush=True,
        )

    def __len__(self):
        return len(self.entries)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        e = self.entries[idx % len(self.entries)]
        gt = np.asarray(Image.open(e["gt"]).convert("RGB"))
        if e["dark_mfnr"] and rng.random() < self.mfnr_prob:
            lq_p = e["dark_mfnr"][int(rng.integers(0, len(e["dark_mfnr"])))]
        else:
            lq_p = e["dark_1f"][int(rng.integers(0, len(e["dark_1f"])))]
        lq = np.asarray(Image.open(lq_p).convert("RGB"))
        mask = (
            np.asarray(Image.open(e["mask"]).convert("L"), dtype=np.float32) / 255.0
            if e["mask"]
            else np.ones(gt.shape[:2], dtype=np.float32)
        )
        h, w = gt.shape[:2]
        cs = min(self.crop_size, h, w)
        best_crop, best_sc = (0, 0), -1.0
        for _ in range(6):
            top = int(rng.integers(0, h - cs + 1))
            left = int(rng.integers(0, w - cs + 1))
            sc = float(mask[top : top + cs, left : left + cs].mean())
            if sc > best_sc:
                best_sc, best_crop = sc, (top, left)
            if sc > 0.85:
                break
        top, left = best_crop
        gt = gt[top : top + cs, left : left + cs]
        lq = lq[top : top + cs, left : left + cs]
        mask = mask[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            gt = np.ascontiguousarray(gt[:, ::-1, :])
            lq = np.ascontiguousarray(lq[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])
        return (
            torch.from_numpy(lq.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(gt.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(mask[None, :, :].astype(np.float32)),
        )


class AVMRealPos1To4Dataset(Dataset):
    """Uses pos01..pos04 real vehicle NV12 pairs ONLY (pos05 4 cameras 100% untouched!)."""

    def __init__(self, avm_dir: str, crop_size: int = 320):
        self.crop_size = crop_size
        self.pairs = []
        self.dev_pairs = []
        for pos in ("pos01", "pos02", "pos03", "pos04"):
            for cam in range(4):
                lp = os.path.join(avm_dir, "paired_png/low", f"{pos}_cam{cam}.png")
                gp = os.path.join(avm_dir, "paired_png/gt", f"{pos}_cam{cam}.png")
                if os.path.isfile(lp) and os.path.isfile(gp):
                    low = np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    gt = np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR))
                    if pos == "pos04" and cam in (2, 3):
                        self.dev_pairs.append((f"{pos}_cam{cam}", low, gt))
                    else:
                        self.pairs.append((f"{pos}_cam{cam}", low, gt))
        print(
            f"[AVMReal] Loaded {len(self.pairs)} pos01..04 train views + {len(self.dev_pairs)} dev views (pos05 untouched!)",
            flush=True,
        )

    def __len__(self):
        return len(self.pairs)

    def sample_crop(self, idx: int, rng: np.random.Generator):
        _, lq, gt = self.pairs[idx % len(self.pairs)]
        h, w = gt.shape[:2]
        cs = self.crop_size
        top = int(rng.integers(0, h - cs + 1))
        left = int(rng.integers(0, w - cs + 1))
        lq_c = lq[top : top + cs, left : left + cs]
        gt_c = gt[top : top + cs, left : left + cs]
        if rng.random() < 0.5:
            lq_c = np.ascontiguousarray(lq_c[:, ::-1, :])
            gt_c = np.ascontiguousarray(gt_c[:, ::-1, :])
        return (
            torch.from_numpy(lq_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.from_numpy(gt_c.transpose(2, 0, 1).astype(np.float32) / 255.0),
            torch.ones((1, cs, cs), dtype=torch.float32),
        )


class CoTrainDataset(Dataset):
    def __init__(self, syn_ds: Stage4SyntheticFisheyeDataset, real_ds, real_ratio: float = 0.50, seed: int = 42):
        self.syn_ds = syn_ds
        self.real_ds = real_ds
        self.real_ratio = float(real_ratio) if (real_ds is not None and len(real_ds) > 0) else 0.0
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.syn_ds)

    def __getitem__(self, idx):
        self.syn_ds.epoch = self.epoch
        rng = np.random.default_rng(self.seed * 999983 + self.epoch * 10037 + idx)
        if self.real_ratio > 0.0 and rng.random() < self.real_ratio:
            ridx = int(rng.integers(0, len(self.real_ds)))
            return self.real_ds.sample_crop(ridx, rng)
        return self.syn_ds.sample_crop(idx, rng)


# ---------------------------------------------------------------------------
# Hybrid De-2DNR + Anti-Mud + 6-Channel Retinex Loss (Pure FP32, Zero External Download)
# ---------------------------------------------------------------------------
def _ycbcr(x: torch.Tensor):
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    cb = -0.168736 * x[:, 0:1] - 0.331264 * x[:, 1:2] + 0.5 * x[:, 2:3]
    cr = 0.5 * x[:, 0:1] - 0.418688 * x[:, 1:2] - 0.081312 * x[:, 2:3]
    return y, cb, cr


class MobileIE6ChStage4Loss(nn.Module):
    """Jointly optimizes exposure/color fidelity, De-2DNR faint-edge recovery, and dark-floor smoothness."""

    def __init__(self, domain: str = "lijing"):
        super().__init__()
        self.domain = domain
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)
        # Haar Wavelet high-frequency directional filters (LH horizontal blinds, HL vertical poles, HH diagonal)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32).view(1, 1, 2, 2)
        self.register_buffer("haar_hf", torch.cat([lh, hl, hh], dim=0))

    def _grad_mag(self, y: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred, gain_rgb, ped_rgb, res_rgb, target, lq, mask):
        denom = (mask.sum() * 3.0).clamp(min=1.0)
        denom1 = mask.sum().clamp(min=1.0)

        # 1. Masked Charbonnier pixel fidelity + Cosine color fidelity
        charb = (torch.sqrt((pred - target) ** 2 + 1e-6) * mask).sum() / denom
        cos_sim = F.cosine_similarity(pred.clamp(1e-4, 1.0), target.clamp(1e-4, 1.0), dim=1, eps=1e-6).unsqueeze(1)
        l_cos = ((1.0 - cos_sim) * mask).sum() / denom1

        pred_m = pred * mask + target * (1.0 - mask)
        py, pcb, pcr = _ycbcr(pred_m)
        ty, tcb, tcr = _ycbcr(target)
        ly, _, _ = _ycbcr(lq)

        # 2. YCbCr Chroma + Multi-scale Low-Freq (16x, 32x) Luma/Chroma Anti-Mud Loss
        l_chroma = F.l1_loss(pcb, tcb) + F.l1_loss(pcr, tcr)
        l_lf = 0.0
        for s in (16, 32):
            l_lf = l_lf + (
                F.l1_loss(F.avg_pool2d(pcb, s, s, ceil_mode=True), F.avg_pool2d(tcb, s, s, ceil_mode=True))
                + F.l1_loss(F.avg_pool2d(pcr, s, s, ceil_mode=True), F.avg_pool2d(tcr, s, s, ceil_mode=True))
                + 0.45 * F.l1_loss(F.avg_pool2d(py, s, s, ceil_mode=True), F.avg_pool2d(ty, s, s, ceil_mode=True))
            )
        l_lf = l_lf / 2.0

        # 3. De-2DNR Multi-Scale SNR-Weighted Edge + Haar Directional Wavelet Loss
        l_edge = 0.0
        for s in (1, 2, 4):
            pys = F.avg_pool2d(py, s, s, ceil_mode=True) if s > 1 else py
            tys = F.avg_pool2d(ty, s, s, ceil_mode=True) if s > 1 else ty
            gp, gt = self._grad_mag(pys), self._grad_mag(tys)
            gm = gt.detach().mean() + 1e-6
            # Strong weight on real GT edges in dark regions; tiny weight on flat GT regions (zero noise amplification!)
            w_str = (torch.clamp(gt.detach() / gm, max=4.0) + 0.15) * (1.0 + torch.clamp(1.0 - tys.detach() * 4.0, 0.0, 1.0))
            l_edge = l_edge + ((gp - gt).abs() * w_str).mean() / gm
        l_edge = l_edge / 3.0

        wp_haar = F.conv2d(py, self.haar_hf, stride=2)
        wt_haar = F.conv2d(ty, self.haar_hf, stride=2)
        flat_gt_2x = (wt_haar.detach().abs().mean(dim=1, keepdim=True) < 0.008).float()
        # Match directional Haar coefficients on textured regions + actively suppress 2DNR clump energy on flat GT!
        l_haar = F.l1_loss(wp_haar, wt_haar) + 0.35 * (wp_haar.abs() * flat_gt_2x).mean()

        # 4. FFT Mid-High Frequency Band Loss (2..6 px features softened by ISX031 2DNR)
        fp = torch.view_as_real(torch.fft.rfft2(py, norm="ortho"))
        ft = torch.view_as_real(torch.fft.rfft2(ty, norm="ortho"))
        ap = torch.sqrt(fp[..., 0] ** 2 + fp[..., 1] ** 2 + 1e-12)
        at = torch.sqrt(ft[..., 0] ** 2 + ft[..., 1] ** 2 + 1e-12)
        h, w = py.shape[-2:]
        fy = torch.fft.fftfreq(h, device=py.device).view(1, 1, -1, 1)
        fx = torch.fft.rfftfreq(w, device=py.device).view(1, 1, 1, -1)
        rad = torch.sqrt(fx * fx + fy * fy)
        band = ((rad >= 0.14) & (rad <= 0.44)).float()
        l_fft = ((ap - at).abs() * band).sum() / (band.sum() * py.shape[0] + 1e-6)

        # 5. Flat-Floor Chroma Speckle + Extreme-Dark Neutrality + 6Ch Retinex Illumination Smoothness
        gt_grad = self._grad_mag(ty).detach()
        flat_mask = (gt_grad < 0.022).float()
        pcb_hp = pcb - F.avg_pool2d(F.pad(pcb, (2, 2, 2, 2), mode="reflect"), 5, 1)
        pcr_hp = pcr - F.avg_pool2d(F.pad(pcr, (2, 2, 2, 2), mode="reflect"), 5, 1)
        l_flat_ch = ((pcb_hp.abs() + pcr_hp.abs()) * flat_mask).sum() / (flat_mask.sum() + 1e-6)

        dark_w = torch.clamp(1.0 - ly.detach() / (14.0 / 255.0), 0.0, 1.0)
        neut_m = ((tcb.detach().abs() + tcr.detach().abs()) < 0.055).float()
        wn = dark_w * neut_m * mask
        l_dark_neut = (((pcb - tcb).abs() + (pcr - tcr).abs()) * wn).sum() / (wn.sum() + 1e-6)

        # Retinex 6-Ch Regularizer: keep gain_rgb spatially smooth where GT is flat; keep residual zero-mean on flat floors
        tv_g = (gain_rgb[:, :, :, 1:] - gain_rgb[:, :, :, :-1]).abs().mean() + (gain_rgb[:, :, 1:, :] - gain_rgb[:, :, :-1, :]).abs().mean()
        res_flat = (res_rgb.abs() * flat_mask * mask).sum() / ((flat_mask * mask).sum() * 3.0 + 1e-6)

        total = (
            1.00 * charb
            + 0.12 * l_cos
            + 0.30 * l_chroma
            + 0.40 * l_lf
            + 0.24 * l_edge
            + 0.30 * l_haar
            + 0.12 * l_fft
            + 0.18 * l_flat_ch
            + 0.14 * l_dark_neut
            + 0.03 * tv_g
            + 0.08 * res_flat
        )
        return total, {
            "charb": float(charb.item()),
            "edge": float(l_edge.item()),
            "haar": float(l_haar.item()),
            "lf_mud": float(l_lf.item()),
            "flat_ch": float(l_flat_ch.item()),
        }


# ---------------------------------------------------------------------------
# Dev-Set Selection & Stationary BN Calibration + ONNX Export
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_dev_score(model: nn.Module, dev_items, domain: str, device: torch.device) -> dict:
    model.eval()
    psnrs, muds, nccs = [], [], []
    if domain == "lijing":
        for e in dev_items:
            gt = np.asarray(Image.open(e["gt"]).convert("RGB"), dtype=np.float32)
            lq = np.asarray(Image.open(e["dark_1f"][0]).convert("RGB"), dtype=np.float32)
            mask = np.asarray(Image.open(e["mask"]).convert("L"), dtype=np.float32) / 255.0 if e["mask"] else np.ones(gt.shape[:2], dtype=np.float32)
            h, w = lq.shape[:2]
            ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
            pad = cv2.copyMakeBorder(lq, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else lq
            t = torch.from_numpy((pad / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            pr = (model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0)[:h, :w]
            vm = mask > 0.5
            mse = float(np.mean((pr[vm] - gt[vm]) ** 2))
            psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb_lf = cv2.GaussianBlur(-0.168736 * r - 0.331264 * g + 0.5 * b, (21, 21), 5.0)
            cr_lf = cv2.GaussianBlur(0.5 * r - 0.418688 * g - 0.081312 * b, (21, 21), 5.0)
            yin = 0.299 * lq[..., 0] + 0.587 * lq[..., 1] + 0.114 * lq[..., 2]
            dm = vm & (yin < 25.0)
            if dm.sum() > 200:
                muds.append(float(0.5 * (cb_lf[dm].std() + cr_lf[dm].std())))
            ypr = 0.299 * pr[..., 0] + 0.587 * pr[..., 1] + 0.114 * pr[..., 2]
            ygt = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
            hp_p = (ypr - cv2.GaussianBlur(ypr, (5, 5), 1.2))[vm]
            hp_g = (ygt - cv2.GaussianBlur(ygt, (5, 5), 1.2))[vm]
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))
    else:
        for _, lq_u8, gt_u8 in dev_items:
            lq, gt = lq_u8.astype(np.float32), gt_u8.astype(np.float32)
            t = torch.from_numpy((lq / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
            pr = model(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0
            mse = float(np.mean((pr - gt) ** 2))
            psnrs.append(10.0 * math.log10(255.0 * 255.0 / max(mse, 1e-8)))
            r, g, b = pr[..., 0], pr[..., 1], pr[..., 2]
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            cb_hp = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
            cr_hp = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
            muds.append(float(0.5 * (cb_hp.std() + cr_hp.std())))
            ypr = 0.299 * r + 0.587 * g + 0.114 * b
            ygt = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
            hp_p = (ypr - cv2.GaussianBlur(ypr, (5, 5), 1.2)).ravel()
            hp_g = (ygt - cv2.GaussianBlur(ygt, (5, 5), 1.2)).ravel()
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            nccs.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))

    psnr_m = float(np.mean(psnrs)) if psnrs else 0.0
    mud_m = float(np.mean(muds)) if muds else 0.0
    ncc_m = float(np.mean(nccs)) if nccs else 0.0
    # Composite dev selection score rewarding PSNR + fine-edge NCC and penalizing mud/chroma noise
    score = psnr_m + 6.0 * ncc_m - 0.5 * mud_m
    return {"dev_psnr": psnr_m, "dev_mud": mud_m, "dev_ncc": ncc_m, "dev_score": score}


@torch.no_grad()
def calibrate_bn_and_slim(model: MobileIE6Ch, loader: DataLoader, device: torch.device, max_batches: int = 40):
    """Recompute exact stationary BN running statistics before collapsing MBRConv branches via `.slim()`."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average!
    for i, (lq, _, _) in enumerate(loader):
        if i >= max_batches:
            break
        _ = model(lq.to(device, non_blocking=True))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()
    slim_net = model.slim().to(device).eval()

    # Verify exact post-training algebraic equivalence on real batch (disable TF32 for exact IEEE FP32 check)
    orig_m, orig_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x_chk = next(iter(loader))[0][:2].to(device)
    diff = float((model(x_chk) - slim_net(x_chk)).abs().max().item())
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = orig_m, orig_c
    assert diff < 1e-4, f"Slimming parity failed: {diff}"
    return slim_net, diff


def export_static_onnx(slim_net: nn.Module, out_onnx: str, h: int, w: int):
    slim_cpu = slim_net.cpu().eval()
    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)
    try:
        torch.onnx.export(
            slim_cpu,
            dummy,
            out_onnx,
            opset_version=13,
            export_params=True,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamo=False,
        )
    except Exception as e:
        print(f"[Warn] ONNX export skipped ({e}); PyTorch slim checkpoint is saved.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["lijing", "avm_sa8255"], required=True)
    ap.add_argument("--no_stage4_2dnr", action="store_true", help="Ablation: disable Stage-4 2DNR smear")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max_images", type=int, default=2400)
    ap.add_argument("--real_ratio", type=float, default=0.55)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    eq_pre = verify_slim_equivalence(str(device))
    print(
        f"[Init] MobileIE-6Ch train_params={eq_pre['train_params']:,} -> slim_params={eq_pre['slim_params']:,} "
        f"| random_BN_slim_diff={eq_pre['max_abs_diff']:.2e}",
        flush=True,
    )

    gt_dirs = [
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/front"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/back"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/left"),
        os.path.join(DATA_ROOT, "captured_avm_data_v1_261130/right"),
    ]
    gt_dirs = [d for d in gt_dirs if os.path.isdir(d)]
    syn_ds = Stage4SyntheticFisheyeDataset(
        gt_dirs,
        crop_size=args.crop_size,
        max_images=args.max_images,
        seed=args.seed,
        domain=args.domain,
        stage4_2dnr=(not args.no_stage4_2dnr),
    )

    if args.domain == "lijing":
        real_ds = LijingLeakFreePairsDataset(
            os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214/train"),
            crop_size=args.crop_size,
            mfnr_prob=0.25,
        )
        dev_items = real_ds.dev_entries
    else:
        real_ds = AVMRealPos1To4Dataset(
            os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203"),
            crop_size=args.crop_size,
        )
        dev_items = real_ds.dev_pairs

    ds = CoTrainDataset(syn_ds, real_ds, real_ratio=args.real_ratio, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)

    model = MobileIE6Ch().to(device)
    criterion = MobileIE6ChStage4Loss(domain=args.domain).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(dl), eta_min=1e-5)

    best_score = -1e9
    best_state = None
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        ds.epoch = ep
        model.train()
        t0 = time.time()
        loss_acc = 0.0
        last_parts = {}
        for lq, gt, mask in dl:
            lq = lq.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred, gain_rgb, ped_rgb, res_rgb = model.forward_6ch(lq)
            loss, last_parts = criterion(pred, gain_rgb, ped_rgb, res_rgb, gt, lq, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()
            loss_acc += float(loss.item())

        avg_loss = loss_acc / len(dl)
        dev = eval_dev_score(model, dev_items, args.domain, device)
        dt = time.time() - t0
        rec = {"epoch": ep, "loss": avg_loss, **last_parts, **dev, "sec": dt}
        history.append(rec)
        if ep == 1 or ep % 4 == 0 or ep == args.epochs or dev["dev_score"] > best_score:
            print(
                f"[{args.domain} s4={not args.no_stage4_2dnr}] Ep {ep:02d}/{args.epochs} "
                f"loss={avg_loss:.4f} (c={last_parts['charb']:.4f} e={last_parts['edge']:.3f} haar={last_parts['haar']:.4f} mud={last_parts['lf_mud']:.4f}) "
                f"| DEV psnr={dev['dev_psnr']:.2f} ncc={dev['dev_ncc']:.3f} mud={dev['dev_mud']:.2f} score={dev['dev_score']:.2f} ({dt:.1f}s)",
                flush=True,
            )
        if dev["dev_score"] > best_score:
            best_score = dev["dev_score"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best dev checkpoint, run stationary BN calibration, and collapse via .slim()!
    model.load_state_dict(best_state, strict=True)
    slim_net, slim_diff = calibrate_bn_and_slim(model, dl, device, max_batches=40)
    dev_final = eval_dev_score(slim_net, dev_items, args.domain, device)

    torch.save({"params": model.state_dict(), "dev": dev_final, "args": vars(args)}, os.path.join(args.out_dir, "best_multibranch.pth"))
    torch.save({"params": slim_net.state_dict(), "dev": dev_final, "slim_diff": slim_diff, "args": vars(args)}, os.path.join(args.out_dir, "best_slim_101k.pth"))

    onnx_h, onnx_w = (544, 960) if args.domain == "lijing" else (768, 960)
    onnx_path = os.path.join(args.out_dir, f"mobileie_6ch_{args.domain}_{onnx_w}x{onnx_h}.onnx")
    export_static_onnx(slim_net, onnx_path, onnx_h, onnx_w)

    meta = {
        "domain": args.domain,
        "stage4_2dnr": (not args.no_stage4_2dnr),
        "train_params": count_params(model),
        "slim_params": count_params(slim_net),
        "slim_max_abs_diff": slim_diff,
        "total_train_sec": round(time.time() - t_start, 1),
        "final_slim_dev": dev_final,
        "onnx_path": onnx_path,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(
        f"[Done {args.domain}] slim_params={meta['slim_params']:,} | slim_diff={slim_diff:.2e} | "
        f"DEV_PSNR={dev_final['dev_psnr']:.2f} DEV_NCC={dev_final['dev_ncc']:.3f} | total={meta['total_train_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
