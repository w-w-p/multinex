#!/usr/bin/env python3
"""Verify dataset paths and zero-leakage clean ET frames inside wp_docker."""
import csv
import glob
import os
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path("/data/wwp/project/sa8255/multinex")
DATA_WWP = Path("/data/wwp/data")
LOL_TRAIN = Path("/data1/ld/data/low_high/LOL-v2/Real_captured/Train")

EXCLUDE_153049 = [10, 144, 162, 165, 181, 224]
EXCLUDE_175808 = [130]

def resolve_et_frame(rel_path: str) -> Path | None:
    tail = rel_path.split("et_avm_uyvy_capture/")[-1]
    png_tail = (tail.replace("session_20261209_153049/", "session_20261209_153049_png/")
                    .replace("session_20261209_175808/", "session_20261209_175808_png/")
                    .replace(".uyvy", ".png"))
    c_png = DATA_WWP / "et_avm_uyvy_capture" / png_tail
    if c_png.is_file():
        return c_png
    return None

def select_et_clean(csv_path: Path, excl_groups, margin=15):
    selected = []
    seen_groups = set()
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("mean_y") or not r.get("group"):
                continue
            g = int(r["group"])
            if any(abs(g - eg) <= margin for eg in excl_groups):
                continue
            key = (g // 2, r["camera"])
            if key in seen_groups:
                continue
            mean_y = float(r["mean_y"])
            ncc = float(r["adj_ncc"] or 0.99)
            bloom = float(r["bloom_pct"] or 0.0)
            focus = float(r["focus"] or 0.0)
            if mean_y >= 68.0 and ncc >= 0.94 and bloom < 1.20 and focus >= 0.46:
                p = resolve_et_frame(r["path"])
                if p is not None:
                    selected.append(str(p))
                    seen_groups.add(key)
    return selected

s1 = select_et_clean(ROOT / "datasets/et_avm_kd_20261209/indoor_153049.csv", EXCLUDE_153049, margin=15)
s2 = select_et_clean(ROOT / "datasets/et_avm_kd_20261209/night_175808.csv", EXCLUDE_175808, margin=15)
print(f"ET clean bright disjoint lossless PNG frames: indoor={len(s1)}, night={len(s2)}, total={len(s1)+len(s2)}")
if s1:
    im = np.asarray(Image.open(s1[0]).convert("RGB"))
    print("Sample ET lossless PNG:", s1[0], im.shape, im.dtype)

day_front = sorted(glob.glob(str(DATA_WWP / "captured_avm_data/front/*.*")))
v1_all = sorted(glob.glob(str(DATA_WWP / "captured_avm_data_v1_261130/*/*.jpg")))
lol_low = sorted(glob.glob(str(LOL_TRAIN / "low/*.png")))
lol_high = sorted(glob.glob(str(LOL_TRAIN / "high/*.png")))
print(f"captured_avm_data_v1_261130={len(v1_all)} | captured_avm_data/front={len(day_front)} | LOLv2_Train={len(lol_low)}/{len(lol_high)}")
