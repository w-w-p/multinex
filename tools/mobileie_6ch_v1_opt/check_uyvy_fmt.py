#!/usr/bin/env python3
"""Verify exact UYVY decoding against session_20261209_153049_png & inspect captured_avm_data_261130."""
import glob
import os
import cv2
import numpy as np
from PIL import Image

p_uyvy = "/data/wwp/data/et_avm_uyvy_capture/session_20261209_153049/left_video53/000000_1796801450993.uyvy"
p_png = "/data/wwp/data/et_avm_uyvy_capture/session_20261209_153049_png/left_video53/000000_1796801450993.png"

raw = np.fromfile(p_uyvy, dtype=np.uint8).reshape(1536, 960, 4)
# Test standard BT.601 full-range UYVY [U0, Y0, V0, Y1] vs OpenCV COLOR_YUV2RGB_UYVY
u = raw[:, :, 0:1].repeat(2, axis=1).reshape(1536, 1920).astype(np.float32) - 128.0
v = raw[:, :, 2:3].repeat(2, axis=1).reshape(1536, 1920).astype(np.float32) - 128.0
y = raw[:, :, 1::2].reshape(1536, 1920).astype(np.float32)
rgb_full = np.clip(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], axis=-1), 0, 255).astype(np.uint8)
rgb_cv = cv2.cvtColor(raw.reshape(1536, 1920, 2), cv2.COLOR_YUV2RGB_UYVY)

ref = np.asarray(Image.open(p_png).convert("RGB"))
print("ref shape:", ref.shape, "mean:", ref.mean())
print("MAE vs BT601 Full-Range:", np.abs(ref.astype(np.float32) - rgb_full.astype(np.float32)).mean())
print("MAE vs OpenCV Limited-Range:", np.abs(ref.astype(np.float32) - rgb_cv.astype(np.float32)).mean())

g_files = sorted(glob.glob("/data/wwp/data/captured_avm_data_261130/front/*.jpg"))
im0 = np.asarray(Image.open(g_files[0]).convert("RGB"))
im80 = np.asarray(Image.open(g_files[len(g_files)//2]).convert("RGB"))
print("captured_avm_data_261130/front count:", len(g_files), "shape:", im0.shape, "mean0:", im0.mean(), "mean_mid:", im80.mean())
