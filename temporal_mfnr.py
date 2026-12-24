#!/usr/bin/env python3
"""Multi-Frame Temporal Denoising (MFNR & Causal MC-IIR) for AVM Low-Light Enhancement.

Production-grade computational photography & automotive MCTF design:
1. Noise-clean low-light flow guide: 5x5 Gaussian + fixed gamma=0.42 curve so DIS optical flow
   tracks real macro-structures instead of chasing dark-scene random noise blobs.
2. Zero-Motion Skip vs Motion-Compensated hypothesis selection (HEVC / Qualcomm MCTF principle):
   At every pixel (via 7x7 patch energy), if unwarped (0,0) matches as well as flow-warped,
   keep (0,0) with ZERO interpolation blur and ZERO hallucinated noise flow; otherwise use
   bicubic flow-warped frame + Forward-Backward (FB) occlusion check.
3. Self-calibrating Temporal Noise Estimator: estimates true frame-to-frame noise sigma directly
   from the robust lower-percentile residual of aligned pixels (handles ISP spatially-correlated
   noise and JPEG temporal jitter where spatial Laplacian MAD underestimates by 5-7x).
4. Noise-aware patch-level robust fusion (coherent patch mean shift + excess pixel MSE + FB error):
   - Aligned / static pixels achieve near-full sqrt(N) SNR gain with zero spatial smoothing.
   - Moving / occluded / misaligned pixels smoothly fall back to current frame (zero ghosting).
5. Float32 end-to-end output preserves sub-LSB fractional precision (stochastic dithering bit-depth
   recovery in Y=4..15) when fed directly into Multinex.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


def rgb_to_y(rgb_f32: np.ndarray) -> np.ndarray:
    """BT.601 luma Y from float32 RGB in [0, 255]."""
    return (
        0.299 * rgb_f32[..., 0]
        + 0.587 * rgb_f32[..., 1]
        + 0.114 * rgb_f32[..., 2]
    ).astype(np.float32)


def estimate_temporal_sigma(
    ref_f32: np.ndarray,
    aligned_f32: np.ndarray,
    valid_mask: np.ndarray,
    hist_var_ratio: float = 1.0,
) -> float:
    """Estimate true frame-to-frame noise std from aligned pair (outlier-immune).

    Uses 40th-percentile absolute residual on valid pixels (under N(0, s^2),
    P40(|Z|) = 0.5244 * s, so s = P40 / 0.5244). Robust even if up to 45% of
    the scene contains unaligned moving objects or disocclusions.
    """
    diff_y = np.abs(rgb_to_y(aligned_f32) - rgb_to_y(ref_f32))
    m = valid_mask > 0.5
    vals = diff_y[m] if m.sum() > 1000 else diff_y.ravel()
    # Subsample stride 4 for speed (<0.3ms)
    p40 = float(np.percentile(vals[::4], 40))
    pair_sigma = p40 / 0.5244
    sigma_n = pair_sigma / np.sqrt(1.0 + max(hist_var_ratio, 0.05))
    return float(np.clip(sigma_n, 1.0, 18.0))


def make_flow_guide(rgb_f32: np.ndarray, gamma: float = 0.42) -> np.ndarray:
    """Create a noise-suppressed, brightness-consistent uint8 guide image for optical flow.

    Stronger spatial smoothing (5x5, sigma=1.6) prevents DIS flow from chasing random
    dark-scene noise blobs while preserving real edges, curbs, walls, and vehicles.
    Note: ONLY used to estimate flow; actual pixel fusion uses the untouched sharp frames!
    """
    y = rgb_to_y(rgb_f32)
    y_blur = cv2.GaussianBlur(y, (5, 5), 1.6)
    y_norm = np.clip(y_blur / 255.0, 0.0, 1.0)
    stretched = np.power(y_norm, gamma) * 255.0
    return np.clip(stretched + 0.5, 0.0, 255.0).astype(np.uint8)


def _create_dis(preset: str = "medium"):
    if preset == "ultrafast":
        p = cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST
    elif preset == "fast":
        p = cv2.DISOPTICAL_FLOW_PRESET_FAST
    else:
        p = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    dis = cv2.DISOpticalFlow_create(p)
    dis.setUseMeanNormalization(True)
    dis.setUseSpatialPropagation(True)
    return dis


def compute_flow_dis(
    guide_ref: np.ndarray,
    guide_src: np.ndarray,
    dis=None,
    flow_scale: float = 0.5,
    fb_check: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute dense optical flow mapping reference coords -> source coords."""
    if dis is None:
        dis = _create_dis("medium")

    h, w = guide_ref.shape[:2]
    if flow_scale < 0.999:
        sw = max(32, int(round(w * flow_scale)))
        sh = max(32, int(round(h * flow_scale)))
        g_ref = cv2.resize(guide_ref, (sw, sh), interpolation=cv2.INTER_AREA)
        g_src = cv2.resize(guide_src, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        g_ref, g_src = guide_ref, guide_src
        sh, sw = h, w

    flow_fwd_s = dis.calc(g_ref, g_src, None)

    fb_err = None
    if fb_check:
        flow_bwd_s = dis.calc(g_src, g_ref, None)
        grid_x, grid_y = np.meshgrid(
            np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32)
        )
        map_x = grid_x + flow_fwd_s[..., 0]
        map_y = grid_y + flow_fwd_s[..., 1]
        bwd_warped_x = cv2.remap(
            flow_bwd_s[..., 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4
        )
        bwd_warped_y = cv2.remap(
            flow_bwd_s[..., 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e4
        )
        err_x = flow_fwd_s[..., 0] + bwd_warped_x
        err_y = flow_fwd_s[..., 1] + bwd_warped_y
        fb_err_s = np.hypot(err_x, err_y) * (1.0 / flow_scale if flow_scale < 0.999 else 1.0)
        if flow_scale < 0.999:
            fb_err = cv2.resize(fb_err_s, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            fb_err = fb_err_s

    if flow_scale < 0.999:
        sx = w / float(sw)
        sy = h / float(sh)
        flow_fwd = cv2.resize(flow_fwd_s, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_fwd[..., 0] *= sx
        flow_fwd[..., 1] *= sy
    else:
        flow_fwd = flow_fwd_s

    return flow_fwd, fb_err


def warp_frame_bicubic(
    src_f32: np.ndarray,
    flow_ref_to_src: np.ndarray,
    anti_ringing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp src_f32 onto ref frame coordinates using bicubic interpolation with anti-ringing."""
    h, w = src_f32.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    map_x = grid_x + flow_ref_to_src[..., 0]
    map_y = grid_y + flow_ref_to_src[..., 1]

    warped = cv2.remap(
        src_f32.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if anti_ringing:
        warped_lin = cv2.remap(
            src_f32.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped = np.clip(warped, warped_lin - 10.0, warped_lin + 10.0)

    warped = np.clip(warped, 0.0, 255.0)
    valid = (
        (map_x >= 1.0) & (map_x <= w - 2.0) & (map_y >= 1.0) & (map_y <= h - 2.0)
    ).astype(np.float32)
    return warped, valid


def select_zero_or_warped(
    ref_f32: np.ndarray,
    src_f32: np.ndarray,
    warped_f32: np.ndarray,
    valid_mask: np.ndarray,
    fb_err: Optional[np.ndarray],
    ksize: int = 7,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """HEVC / Qualcomm MCTF Zero-Motion Skip vs Motion-Compensated hypothesis selection.

    Compares 7x7 patch coherent error of unwarped (0,0) vs flow-warped candidate.
    When unwarped (0,0) is at least as accurate (within tiny noise margin), selects (0,0)
    directly — eliminating resampling blur and noise-chasing flow on static regions!
    Returns (best_aligned, best_valid, best_fb_err, use_zero_mask).
    """
    diff_z = cv2.boxFilter(src_f32 - ref_f32, cv2.CV_32F, (ksize, ksize), normalize=True)
    diff_w = cv2.boxFilter(warped_f32 - ref_f32, cv2.CV_32F, (ksize, ksize), normalize=True)
    ez = (diff_z ** 2).mean(axis=2)
    ew = (diff_w ** 2).mean(axis=2) + (1.0 - valid_mask) * 1e6

    # Prefer zero-motion if its coherent patch error is within 1.15x + 0.8 of warped error
    use_zero = ez <= (ew * 1.15 + 0.8)
    # Softly smooth mask boundaries (3x3) only for blending? Better: hard select per-pixel
    # since coherent patch energy is already spatially smooth (7x7)!
    best_aligned = np.where(use_zero[..., None], src_f32, warped_f32)
    best_valid = np.where(use_zero, 1.0, valid_mask).astype(np.float32)
    best_fb = np.where(use_zero, 0.0, fb_err).astype(np.float32) if fb_err is not None else None
    return best_aligned, best_valid, best_fb, use_zero


def compute_robust_weight(
    ref_f32: np.ndarray,
    aligned_f32: np.ndarray,
    valid_mask: np.ndarray,
    sigma_n: float,
    fb_err: Optional[np.ndarray] = None,
    patch_ksize: int = 5,
    hist_var_ratio: float = 1.0,
    tau_mean: float = 2.0,
    scale_mean: float = 4.0,
    tau_var: float = 2.5,
    scale_var: float = 5.0,
    fb_thresh_px: float = 1.5,
    fb_sigma_px: float = 2.0,
) -> np.ndarray:
    """Noise-aware patch-level ghost/occlusion rejection weight in [0, 1]."""
    diff = aligned_f32 - ref_f32
    # 1. Coherent patch mean mismatch (zero-mean sensor noise cancels, real motion spikes!)
    mean_diff = cv2.boxFilter(diff, cv2.CV_32F, (patch_ksize, patch_ksize), normalize=True)
    m_sq = (
        0.30 * mean_diff[..., 0] ** 2
        + 0.45 * mean_diff[..., 1] ** 2
        + 0.25 * mean_diff[..., 2] ** 2
    )

    # 2. Local pixelwise MSE (catches textured misalignment / fine-edge double ghosting)
    pix_sq = (
        0.30 * diff[..., 0] ** 2
        + 0.45 * diff[..., 1] ** 2
        + 0.25 * diff[..., 2] ** 2
    )
    d_sq = cv2.boxFilter(pix_sq, cv2.CV_32F, (patch_ksize, patch_ksize), normalize=True)

    # Local noise floor calibrated to true temporal sigma_n
    y_ref = rgb_to_y(ref_f32)
    sig2 = (sigma_n ** 2) * (1.0 + 0.005 * np.maximum(y_ref - 30.0, 0.0))
    pair_var = (1.0 + hist_var_ratio) * sig2
    # Real ISP/JPEG temporal noise has ~2x2 spatial correlation, so 5x5 patch reduces variance by ~6x
    patch_var = pair_var / 6.0

    excess_m = np.maximum(0.0, m_sq - tau_mean * patch_var)
    w_mean = np.exp(-excess_m / np.maximum(scale_mean * patch_var, 1e-4))

    excess_d = np.maximum(0.0, d_sq - tau_var * pair_var)
    w_var = np.exp(-excess_d / np.maximum(scale_var * pair_var, 1e-4))

    w = valid_mask * w_mean * w_var

    if fb_err is not None:
        excess_fb = np.maximum(0.0, fb_err - fb_thresh_px)
        w_fb = np.exp(-0.5 * (excess_fb / max(fb_sigma_px, 0.2)) ** 2)
        w = w * w_fb

    w = cv2.GaussianBlur(w.astype(np.float32), (3, 3), 0.7)
    return np.clip(w, 0.0, 1.0)


@dataclass
class BurstMFNRResult:
    fused_f32: np.ndarray        # (H, W, 3) float32 in [0, 255]
    n_eff_mean: float            # Mean effective number of frames fused
    n_eff_map: np.ndarray        # (H, W) float32 per-pixel effective count
    sigma_n: float               # Estimated temporal noise std
    elapsed_ms: float            # Total CPU time in ms


def fuse_burst_mfnr(
    frames_f32: List[np.ndarray],
    ref_idx: int = -1,
    align: bool = True,
    flow_scale: float = 0.5,
    flow_preset: str = "medium",
    fb_check: bool = True,
    sigma_override: Optional[float] = None,
    patch_ksize: int = 5,
    tau_mean: float = 2.0,
    scale_mean: float = 4.0,
) -> BurstMFNRResult:
    """Align and robustly fuse a burst of N frames onto frames_f32[ref_idx]."""
    t0 = time.perf_counter()
    n = len(frames_f32)
    if ref_idx < 0:
        ref_idx = n + ref_idx
    ref = frames_f32[ref_idx].astype(np.float32)
    h, w = ref.shape[:2]

    guide_ref = make_flow_guide(ref) if align else None
    dis = _create_dis(flow_preset) if align else None

    acc_img = ref.copy()
    acc_w = np.ones((h, w), dtype=np.float32)
    sigmas = []

    for i, fr in enumerate(frames_f32):
        if i == ref_idx:
            continue
        src = fr.astype(np.float32)
        if align:
            guide_src = make_flow_guide(src)
            flow, fb_err = compute_flow_dis(
                guide_ref, guide_src, dis=dis, flow_scale=flow_scale, fb_check=fb_check
            )
            warped, valid = warp_frame_bicubic(src, flow, anti_ringing=True)
            aligned, best_valid, best_fb, _ = select_zero_or_warped(
                ref, src, warped, valid, fb_err
            )
        else:
            aligned = src
            best_valid = np.ones((h, w), dtype=np.float32)
            best_fb = None

        sigma_n = (
            float(sigma_override)
            if sigma_override is not None
            else estimate_temporal_sigma(ref, aligned, best_valid, hist_var_ratio=1.0)
        )
        sigmas.append(sigma_n)

        w_i = compute_robust_weight(
            ref,
            aligned,
            best_valid,
            sigma_n=sigma_n,
            fb_err=best_fb,
            patch_ksize=patch_ksize,
            hist_var_ratio=1.0,
            tau_mean=tau_mean,
            scale_mean=scale_mean,
        )
        acc_img += aligned * w_i[..., None]
        acc_w += w_i

    fused = acc_img / np.maximum(acc_w[..., None], 1e-6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BurstMFNRResult(
        fused_f32=np.clip(fused, 0.0, 255.0),
        n_eff_mean=float(acc_w.mean()),
        n_eff_map=acc_w,
        sigma_n=float(np.mean(sigmas)) if sigmas else 1.0,
        elapsed_ms=elapsed_ms,
    )


class TemporalMCIIR:
    """Causal 1-buffer Motion-Compensated IIR Temporal Denoiser (SA8255P real-time friendly).

    Memory: O(1) — stores only 1 previous fused float32 frame + 1 previous guide + 1 running count map.
    Compute: O(1) per frame — 1 optical flow + 1 bicubic warp + zero-motion skip + robust blend.
    Zero look-ahead latency.
    """

    def __init__(
        self,
        alpha_min: float = 0.20,
        flow_scale: float = 0.5,
        flow_preset: str = "medium",
        fb_check: bool = True,
        patch_ksize: int = 5,
        tau_mean: float = 2.0,
        scale_mean: float = 4.0,
        sigma_override: Optional[float] = None,
    ):
        self.alpha_min = float(alpha_min)
        self.flow_scale = float(flow_scale)
        self.fb_check = bool(fb_check)
        self.patch_ksize = int(patch_ksize)
        self.tau_mean = float(tau_mean)
        self.scale_mean = float(scale_mean)
        self.sigma_override = sigma_override
        self.dis = _create_dis(flow_preset)
        self.reset()

    def reset(self):
        self.state_f32: Optional[np.ndarray] = None
        self.prev_guide: Optional[np.ndarray] = None
        self.n_acc: Optional[np.ndarray] = None

    def step(self, frame_f32: np.ndarray) -> Tuple[np.ndarray, dict]:
        t0 = time.perf_counter()
        cur = frame_f32.astype(np.float32)
        guide_cur = make_flow_guide(cur)

        if self.state_f32 is None:
            self.state_f32 = cur.copy()
            self.prev_guide = guide_cur
            self.n_acc = np.ones(cur.shape[:2], dtype=np.float32)
            return self.state_f32.copy(), {
                "n_eff_mean": 1.0,
                "alpha_mean": 1.0,
                "sigma_n": 0.0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

        flow, fb_err = compute_flow_dis(
            guide_cur,
            self.prev_guide,
            dis=self.dis,
            flow_scale=self.flow_scale,
            fb_check=self.fb_check,
        )
        warped_state, valid = warp_frame_bicubic(self.state_f32, flow, anti_ringing=True)
        aligned_state, best_valid, best_fb, use_zero = select_zero_or_warped(
            cur, self.state_f32, warped_state, valid, fb_err
        )

        hist_var_ratio = float(1.0 / max(float(self.n_acc.mean()), 1.0))
        sigma_n = (
            float(self.sigma_override)
            if self.sigma_override is not None
            else estimate_temporal_sigma(cur, aligned_state, best_valid, hist_var_ratio=hist_var_ratio)
        )

        w_align = compute_robust_weight(
            cur,
            aligned_state,
            best_valid,
            sigma_n=sigma_n,
            fb_err=best_fb,
            patch_ksize=self.patch_ksize,
            hist_var_ratio=hist_var_ratio,
            tau_mean=self.tau_mean,
            scale_mean=self.scale_mean,
        )

        # Carry previous effective frame count (using zero-motion or warped n_acc matching aligned_state)
        h, w = cur.shape[:2]
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        n_prev_warped = cv2.remap(
            self.n_acc,
            grid_x + flow[..., 0],
            grid_y + flow[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        n_prev_sel = np.where(use_zero, self.n_acc, n_prev_warped)

        max_n = 1.0 / max(self.alpha_min, 1e-3)
        n_carried = np.minimum(n_prev_sel * w_align, max_n - 1.0)
        n_new = 1.0 + n_carried
        alpha = 1.0 / n_new

        fused = (1.0 - alpha[..., None]) * aligned_state + alpha[..., None] * cur
        self.state_f32 = np.clip(fused, 0.0, 255.0)
        self.prev_guide = guide_cur
        self.n_acc = n_new

        return self.state_f32.copy(), {
            "n_eff_mean": float(n_new.mean()),
            "alpha_mean": float(alpha.mean()),
            "w_align_mean": float(w_align.mean()),
            "zero_skip_pct": float(use_zero.mean() * 100.0),
            "sigma_n": sigma_n,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
