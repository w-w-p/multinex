#!/usr/bin/env python3
"""Run Multinex KD_v2 & F_realbank on session_20261222_174412 Group 000023 to measure exact green & noise suppression."""
import glob
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path("/data/wwp/project/sa8255/multinex")
SESS = Path("/data/wwp/data/et_avm_uyvy_capture/session_20261222_174412_bt601_full_png")
OUT = ROOT / "video_outputs/verify_20261222_174412_step4/multinex_probe"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("MultinexV2_arch", str(ROOT / "basicsr/models/archs/MultinexV2_arch.py"))
mnx_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mnx_mod)

dev = torch.device("cuda:0")
ck = torch.load(ROOT / "pretrained_weights/avm/KD_v2_c16.pth", map_location="cpu", weights_only=False)
state = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
net_kd = mnx_mod.MultinexV2(in_ch=3, out_ch=3, base_ch=16)
if isinstance(ck, dict) and ck.get("bn_folded", False):
    mnx_mod.fold_bn_into_conv(net_kd)
net_kd.load_state_dict(state, strict=True)
net_kd = net_kd.to(dev).eval()

stats = {}
tiles = []
for cam in ("front_video52", "right_video54", "left_video53", "rear_video51"):
    fp = sorted(glob.glob(str(SESS / cam / "000023_*.png")))[0]
    inp = cv2.resize(np.asarray(Image.open(fp).convert("RGB")), (960, 768), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(inp.transpose(2, 0, 1).astype(np.float32) / 255.0).unsqueeze(0).to(dev)
    with torch.no_grad():
        pr = (net_kd(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    s4 = np.asarray(Image.open(ROOT / "video_outputs/verify_20261222_174412_step4/frames_step4" / cam / Path(fp).name))

    def g_exc(a):
        a = a.astype(np.float32)
        return round(float((a[..., 1] - 0.5 * (a[..., 0] + a[..., 2])).mean()), 2)

    stats[cam] = {
        "input_G_exc": g_exc(inp),
        "multinex_kdv2_G_exc": g_exc(pr),
        "step4_G_exc": g_exc(s4),
    }
    tiles.append(cv2.resize(pr, (480, 384), interpolation=cv2.INTER_AREA))

quad_kd = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
Image.fromarray(quad_kd).save(OUT / "multinex_kdv2_group_000023_quad.png")
print(json.dumps(stats, indent=2))
