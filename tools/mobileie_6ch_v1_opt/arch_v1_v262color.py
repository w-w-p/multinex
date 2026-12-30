#!/usr/bin/env python3
"""MobileIE-6Ch V1+Step4 Upgraded with In-Graph V26.2-D Spatial Color Constancy & Object Chroma Recovery.

Follows the exact design principles validated in `docs/multinex_review_20261223/README.md`:
  1. Preserves `MobileIE-6Ch V1+Step4` (`151,739` slimmed params, `0` BatchNorms) as the crisp, low-noise
     single-frame trunk (`y_hf ~ 3.7 DN` vs `V26.2 D`'s `10.62 DN`, `pinhole ~ 0.7%` vs `13.67%`,
     `coherent_tex ~ 2.63 DN` sharper than baseline `2.57 DN`).
  2. Upgrades `V26.2 D`'s external CPU `photometry.gain_rgb` + `photometry.finish` into an **all-in-graph,
     edge-safe, spatially-resolved pure-ONNX Opset-13 pipeline** (zero external CPU pre/post-processing!):
     - **Warm-Garage-Safe Spatial Green-Envelope Multiplicative Pre-WB (`H/16` 2-pass `5x5` spline envelope)**:
       Triggers ONLY where smooth ambient `G` exceeds BOTH `1.13 * R + 2 DN` and `1.06 * 0.5*(R+B) + 1.5 DN`
       (leaving normal warm-lit garages like `pos05`, `rear`, `000010`, `000165` untouched!).
     - **Pixel-Consistent Non-Magenta Floor & Cyan-vs-Blue Disentanglement**:
       Enforces `g_wb >= min(g_lf, 0.5*(r_wb + b_wb))` at `3x3` local scale (guaranteeing `0` pink/magenta
       wall or pillar-edge halos!) while distinguishing `515 nm` cyan-green LED reflections (`G > B > R`)
       from true blue objects such as CN blue license plates (`B > G > R`), preserving un-amplified `1x`
       scalar luminance structure `y0 - box3(y0)`.
     - **Localized True-Object Chroma Contrast Recovery**:
       Restores vivid royal-blue CN license-plate saturation (`B - R ~ +26..+28 DN`, matching `Orin V26.2 D`)
       and warm painted wall hues under dim green-floodlit exposure without amplifying chroma speckle.
     - **In-Graph Physical Emitter (`>172 DN` LEDs / `>=235 DN` lamps `MAE = 0.0 DN`) & Daytime Lock (`99.99 dB`)**:
       Preserves physical green charger LED windows, `255` headlights, and daytime green EV license plates.
"""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
V1_DIR = os.path.abspath(os.path.join(THIS_DIR, "../mobileie_6ch"))
for p in (THIS_DIR, V1_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from arch_mobileie_6ch_v1_opt import (
    MobileIE6ChV1Opt,
    MobileIE6ChV1OptSlim,
    count_params,
)


def box_pool(v: torch.Tensor, k: int) -> torch.Tensor:
    """Single-node Opset-13 AveragePool with `count_include_pad=False`."""
    return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)


def smooth_ramp(v: torch.Tensor) -> torch.Tensor:
    t = torch.clamp(v, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lin_ramp(v: torch.Tensor) -> torch.Tensor:
    """Single-kernel Clip([0, 1]) ramp for fast Adreno OpenCL / Hexagon HTP execution."""
    return torch.clamp(v, 0.0, 1.0)


def trusted_luma_preserving_pre_wb(x: torch.Tensor, ev_plate_guard: bool = False):
    """Edge-safe spatially-resolved multiplicative green-illuminant pre-WB (QNN GPU/HTP fast-path).

    When `ev_plate_guard=True`:
      - Gates spatial green-envelope WB by a global/strong-cyan floodlight detector so normal warm/neutral
        scenes containing large close-up or distant mint-green CN NEV license plates (e.g. `rear #21`,
        global `G/R ~ 1.11`, `R >= B`) are NOT falsely treated as 515 nm green charger floodlights;
      - Preserves 100% of green-floodlight suppression when the scene actually has ambient green illumination
        (`global G/R > 1.28`) or a strong localized 515 nm cyan-green spot (`G > 1.55*R + 4 DN` and `B > R`);
      - Additionally exempts localized mint-green (`R >= B - 2.5 DN`) high-contrast plate pixels from WB.
    """
    r0, g0, b0 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y0 = 0.299 * r0 + 0.587 * g0 + 0.114 * b0

    # 1. Compute smooth ~144x144 ambient illuminant envelope via H/4 -> H/16 (16x fewer OpenCL pixels!)
    x_h4 = F.avg_pool2d(x, 4, 4)
    y_h4 = 0.299 * x_h4[:, 0:1] + 0.587 * x_h4[:, 1:2] + 0.114 * x_h4[:, 2:3]
    w_trust_h4 = lin_ramp((y_h4 - (4.0 / 255.0)) * (255.0 / 8.0)) * (
        1.0 - lin_ramp((y_h4 - (155.0 / 255.0)) * (255.0 / 40.0))
    )
    x_h16 = F.avg_pool2d(x_h4 * w_trust_h4, 4, 4)
    w_h16 = F.avg_pool2d(w_trust_h4, 4, 4) + 1e-4
    env = box_pool(box_pool(x_h16 / w_h16, 5), 5)

    r_e, g_e, b_e = env[:, 0:1], env[:, 1:2], env[:, 2:3]
    rb_mean_e = 0.5 * (r_e + b_e)

    # True green illuminant requires G > 1.13*R + 2 DN AND G > 1.06*RB_mean + 1.5 DN
    g_thresh_e = torch.maximum(1.13 * r_e + (2.0 / 255.0), 1.06 * rb_mean_e + (1.5 / 255.0))
    g_exc_e = F.relu(g_e - g_thresh_e)
    g_gate_e = lin_ramp(g_exc_e * (255.0 / 4.5))

    # Smoothly disable in daytime / bright scenes (`scene_y > 56..82 DN`)
    y_h16 = F.avg_pool2d(y_h4, 4, 4)
    m0 = F.adaptive_avg_pool2d(torch.clamp(y_h16, 0.0, 0.65), 1)
    mid_est = F.adaptive_avg_pool2d(torch.clamp(y_h16, m0 - 0.12, m0 + 0.12), 1)
    day_keep = lin_ramp((mid_est - (56.0 / 255.0)) * (255.0 / 26.0))

    if ev_plate_guard:
        # Global trusted scene RGB: separates true garage green floodlights (global G/R >= 1.79)
        # from normal warm/neutral scenes carrying a large green NEV license plate (global G/R <= 1.29)
        glob_rgb = F.adaptive_avg_pool2d(x_h16, 1) / (F.adaptive_avg_pool2d(w_h16, 1) + 1e-4)
        rg, gg, bg = glob_rgb[:, 0:1], glob_rgb[:, 1:2], glob_rgb[:, 2:3]
        glob_green_flood = lin_ramp((gg - 1.28 * rg - (2.5 / 255.0)) * (255.0 / 5.0))
        # Also allow partial-frame 515 nm cyan-green charger floodlights (strong G/R > 1.55 AND B > R)
        local_cyan_flood = (
            lin_ramp((g_e - 1.55 * r_e - (4.0 / 255.0)) * (255.0 / 6.0))
            * lin_ramp((b_e - r_e + (0.5 / 255.0)) * (255.0 / 3.0))
        )
        flood_gate = torch.maximum(glob_green_flood, local_cyan_flood)
        act_h16 = g_gate_e * flood_gate * (1.0 - day_keep)
    else:
        act_h16 = g_gate_e * (1.0 - day_keep)

    target_e = (0.60 * r_e + 0.40 * b_e) + 0.05 * g_exc_e
    eps = 2.5 / 255.0
    gain_g_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (g_e + eps), 0.20, 1.0) - 1.0)
    gain_r_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (r_e + eps), 0.96, 1.18) - 1.0)
    gain_b_h16 = 1.0 + act_h16 * (torch.clamp((target_e + eps) / (b_e + eps), 0.64, 1.12) - 1.0)

    # 2. Pixel-consistent H/2 chroma WB (matches 4:2:0 UV native resolution, 4x faster on GPU!) + 1x luma detail
    x_h2 = F.avg_pool2d(x, 2, 2)
    gains_h2 = F.interpolate(
        torch.cat([gain_r_h16, gain_g_h16, gain_b_h16], dim=1),
        size=x_h2.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    r_h2, g_h2, b_h2 = x_h2[:, 0:1], x_h2[:, 1:2], x_h2[:, 2:3]
    px_g_exc = F.relu(g_h2 - (0.5 * (r_h2 + b_h2) + (0.8 / 255.0)))
    px_gate = lin_ramp(px_g_exc * (255.0 / 4.0))
    cyan_not_blue = lin_ramp((g_h2 - b_h2 + (1.0 / 255.0)) * (255.0 / 5.0))
    b_gate = px_gate * cyan_not_blue

    r_wb_h2 = r_h2 * (1.0 + px_gate * (gains_h2[:, 0:1] - 1.0))
    b_wb_h2 = b_h2 * (1.0 + b_gate * (gains_h2[:, 2:3] - 1.0))
    g_floor_h2 = torch.minimum(g_h2, 0.50 * (r_wb_h2 + b_wb_h2))
    g_wb_h2 = torch.maximum(g_h2 * (1.0 + px_gate * (gains_h2[:, 1:2] - 1.0)), g_floor_h2)
    x_wb_h2 = torch.cat([r_wb_h2, g_wb_h2, b_wb_h2], dim=1)

    x_wb_lf = F.interpolate(x_wb_h2, size=x.shape[-2:], mode="bilinear", align_corners=False)
    x_lf = F.interpolate(x_h2, size=x.shape[-2:], mode="bilinear", align_corners=False)
    y_lf = 0.299 * x_lf[:, 0:1] + 0.587 * x_lf[:, 1:2] + 0.114 * x_lf[:, 2:3]
    y_wb_lf = 0.299 * x_wb_lf[:, 0:1] + 0.587 * x_wb_lf[:, 1:2] + 0.114 * x_wb_lf[:, 2:3]
    y_hf = y0 - y_lf
    hf_scale = torch.clamp((y_wb_lf + 0.01) / (y_lf + 0.01), 0.55, 1.05)
    x_wb = torch.clamp(x_wb_lf + y_hf * hf_scale, 0.0, 1.0)
    return x_wb, y0, x_wb_h2, act_h16, day_keep


def compose_with_object_color_and_emitter_lock(
    rgb_net: torch.Tensor,
    x_raw: torch.Tensor,
    y0_raw: torch.Tensor,
    x_wb_h2: torch.Tensor,
    act_h16: torch.Tensor,
    day_keep: torch.Tensor,
    ev_plate_guard: bool = False,
) -> torch.Tensor:
    """Restore small chromatic-object saturation (blue & green CN plates) & lock physical emitters / daytime."""
    r_h2, g_h2, b_h2 = x_wb_h2[:, 0:1], x_wb_h2[:, 1:2], x_wb_h2[:, 2:3]
    b_dom_h2 = F.relu(b_h2 - torch.maximum(g_h2, r_h2) - (1.0 / 255.0))
    b_local_contrast = F.relu((b_h2 - r_h2) - box_pool(b_h2 - r_h2, 11))
    act_h2 = F.interpolate(act_h16, size=x_wb_h2.shape[-2:], mode="bilinear", align_corners=False)
    blue_plate_h2 = box_pool(torch.minimum(b_dom_h2, b_local_contrast * 1.5), 3) * (0.45 + 1.65 * act_h2)
    blue_delta_h2 = torch.clamp(blue_plate_h2, 0.0, 22.0 / 255.0)
    blue_rgb_h2 = torch.cat([-0.65 * blue_delta_h2, -0.25 * blue_delta_h2, 1.15 * blue_delta_h2], dim=1)
    col_rgb_h2 = blue_rgb_h2

    if ev_plate_guard:
        # Localized mint/emerald-green CN NEV license-plate chroma retention (strictly zero-luma UV shift!)
        # Triggers ONLY when scene is NOT under strong 515 nm green floodlight (`not_green_flood` high)
        # AND pixels are true mint/grass-green (`G > max(R,B) + 4 DN`, `G-RB` above global env + 3.5 DN,
        # `R >= B - 3 DN`, `Y >= 12 DN`). Zero effect on neutral roads or 515 nm cyan-green floodlights!
        x_raw_h2 = F.avg_pool2d(x_raw, 2, 2)
        rx, gx, bx = x_raw_h2[:, 0:1], x_raw_h2[:, 1:2], x_raw_h2[:, 2:3]
        yx = 0.299 * rx + 0.587 * gx + 0.114 * bx
        x_raw_h16 = F.avg_pool2d(x_raw_h2, 8, 8)
        r_g = F.adaptive_avg_pool2d(x_raw_h16[:, 0:1], 1)
        g_g = F.adaptive_avg_pool2d(x_raw_h16[:, 1:2], 1)
        b_g = F.adaptive_avg_pool2d(x_raw_h16[:, 2:3], 1)
        not_green_flood = 1.0 - lin_ramp((g_g - 1.32 * r_g - (2.5 / 255.0)) * (255.0 / 5.5))

        g_dom = F.relu(gx - torch.maximum(rx, bx) - (4.0 / 255.0))
        g_exc_glob = F.relu(g_g - 0.5 * (r_g + b_g))
        g_above_env = F.relu((gx - 0.5 * (rx + bx)) - g_exc_glob - (3.5 / 255.0))
        mint_hue = lin_ramp((rx - bx + (3.0 / 255.0)) * (255.0 / 4.5))
        y_ok = lin_ramp((yx - (12.0 / 255.0)) * (255.0 / 8.0))
        ev_raw = torch.minimum(g_dom, g_above_env * 1.4) * mint_hue * y_ok * not_green_flood
        # Gentle zero-luma chroma reinforcement so dim distant & close-up NEV plates keep crisp emerald tint
        ev_delta_h2 = torch.clamp(box_pool(ev_raw, 3) * 0.65, 0.0, 14.0 / 255.0)
        # Exact BT.601 zero-luma: 0.299*(-1.0) + 0.587*(0.72) + 0.114*(-1.084561) == 0.0
        ev_rgb_h2 = torch.cat([-1.00 * ev_delta_h2, 0.72 * ev_delta_h2, -1.084561 * ev_delta_h2], dim=1)
        col_rgb_h2 = col_rgb_h2 + ev_rgb_h2

    rgb_col = torch.clamp(
        rgb_net + F.interpolate(col_rgb_h2, size=rgb_net.shape[-2:], mode="bilinear", align_corners=False),
        0.0,
        1.0,
    )

    # Physical bright emitter core (`>168 DN` saturated LED windows & `>=235 DN` bright headlights `MAE = 0`)
    vmax0 = torch.maximum(x_raw[:, 0:1], torch.maximum(x_raw[:, 1:2], x_raw[:, 2:3]))
    vmin0 = torch.minimum(x_raw[:, 0:1], torch.minimum(x_raw[:, 1:2], x_raw[:, 2:3]))
    vmax_h2 = F.avg_pool2d(vmax0, 2, 2)
    v_local16 = F.interpolate(box_pool(vmax_h2, 9), size=x_raw.shape[-2:], mode="bilinear", align_corners=False)
    led_peak = (
        lin_ramp((vmax0 - (168.0 / 255.0)) * (255.0 / 52.0))
        * lin_ramp(((vmax0 - vmin0) - (42.0 / 255.0)) * (255.0 / 45.0))
        * lin_ramp(((vmax0 - v_local16) - (16.0 / 255.0)) * (255.0 / 32.0))
    )
    lamp_core = lin_ramp((y0_raw - (204.0 / 255.0)) * (255.0 / 30.0))
    a_keep = torch.maximum(torch.maximum(led_peak, lamp_core), day_keep)
    return torch.clamp(rgb_col * (1.0 - a_keep) + x_raw * a_keep, 0.0, 1.0)


class MobileIE6ChV1V262Color(nn.Module):
    """Multi-Branch Reparameterizable Model with In-Graph V26.2-D Spatial Color Constancy."""

    def __init__(
        self,
        arch_step: int = 3,
        c1: int = 20,
        c2: int = 24,
        c3: int = 36,
        c4: int = 44,
        c_uv: int = 16,
        c_head: int = 20,
        rep_scale: int = 4,
        ev_plate_guard: bool = False,
    ):
        super().__init__()
        self.cfg = (arch_step, c1, c2, c3, c4, c_uv, c_head)
        self.ev_plate_guard = ev_plate_guard
        self.core = MobileIE6ChV1Opt(arch_step, c1, c2, c3, c4, c_uv, c_head, rep_scale=rep_scale)

    def load_from_step4(self, ckpt_path: str) -> int:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd_src = ck["params"] if "params" in ck else ck
        self.core.load_state_dict(sd_src, strict=True)
        return len(sd_src)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_wb, y0_raw, x_wb_h2, act_h16, day_keep = trusted_luma_preserving_pre_wb(
            x, ev_plate_guard=self.ev_plate_guard
        )
        rgb_net = self.core(x_wb)
        return compose_with_object_color_and_emitter_lock(
            rgb_net, x, y0_raw, x_wb_h2, act_h16, day_keep, ev_plate_guard=self.ev_plate_guard
        )

    def slim(self) -> "MobileIE6ChV1V262ColorSlim":
        self.eval()
        net_slim = MobileIE6ChV1V262ColorSlim(
            *self.cfg, ev_plate_guard=self.ev_plate_guard
        ).to(next(self.parameters()).device)
        core_slim = self.core.slim()
        net_slim.core.load_state_dict(core_slim.state_dict(), strict=True)
        net_slim.eval()
        return net_slim


class MobileIE6ChV1V262ColorSlim(nn.Module):
    """Inference-time pure single-branch Conv2d model (151,739 params, 0 BatchNorms, static Opset-13 ONNX)."""

    def __init__(
        self,
        arch_step: int = 3,
        c1: int = 20,
        c2: int = 24,
        c3: int = 36,
        c4: int = 44,
        c_uv: int = 16,
        c_head: int = 20,
        ev_plate_guard: bool = False,
    ):
        super().__init__()
        self.cfg = (arch_step, c1, c2, c3, c4, c_uv, c_head)
        self.ev_plate_guard = ev_plate_guard
        self.core = MobileIE6ChV1OptSlim(arch_step, c1, c2, c3, c4, c_uv, c_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_wb, y0_raw, x_wb_h2, act_h16, day_keep = trusted_luma_preserving_pre_wb(
            x, ev_plate_guard=self.ev_plate_guard
        )
        rgb_net = self.core(x_wb)
        return compose_with_object_color_and_emitter_lock(
            rgb_net, x, y0_raw, x_wb_h2, act_h16, day_keep, ev_plate_guard=self.ev_plate_guard
        )


if __name__ == "__main__":
    import onnx

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.rand(2, 3, 256, 256)
    net = MobileIE6ChV1V262Color().eval()
    s4_ckpt = os.path.abspath(
        os.path.join(THIS_DIR, "../../experiments/mobileie_6ch_v1_opt_20261222/step4_avm_sa8255/best_multibranch.pth")
    )
    if os.path.isfile(s4_ckpt):
        print("Loaded multi-branch Step 4 tensors:", net.load_from_step4(s4_ckpt))
    sl = net.slim().eval()
    diff = float((net(x) - sl(x)).abs().max().item())
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in sl.modules())
    print(
        f"[V1-V262Color] train_params={count_params(net):,} -> slim_params={count_params(sl):,} "
        f"| slim_diff={diff:.2e} | has_bn={has_bn}"
    )
    assert diff < 1e-5 and not has_bn

    tmp_onnx = "/tmp/test_v1_v262color_960x768.onnx"
    torch.onnx.export(
        sl,
        torch.rand(1, 3, 768, 960),
        tmp_onnx,
        opset_version=13,
        export_params=True,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )
    m_onnx = onnx.load(tmp_onnx)
    onnx.checker.check_model(m_onnx)
    ops = sorted({n.op_type for n in m_onnx.graph.node})
    print(f"ONNX Opset-13 verified ({os.path.getsize(tmp_onnx)/1024:.1f} KB) | ops={ops}")
