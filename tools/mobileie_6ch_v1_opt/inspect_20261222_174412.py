#!/usr/bin/env python3
"""Inspect /data/wwp/data/et_avm_uyvy_capture/session_20261222_174412_bt601_full_png."""
import glob
import json
import os
from PIL import Image
import numpy as np

D = "/data/wwp/data/et_avm_uyvy_capture/session_20261222_174412_bt601_full_png"
info = {"exists": os.path.isdir(D), "items": {}}
if os.path.isdir(D):
    for name in sorted(os.listdir(D)):
        p = os.path.join(D, name)
        if os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, "*.png"))) + sorted(glob.glob(os.path.join(p, "*.jpg")))
            sample_shape = None
            sample_mean = None
            if files:
                arr = np.asarray(Image.open(files[0]).convert("RGB"))
                sample_shape = list(arr.shape)
                sample_mean = round(float(arr.mean()), 2)
            info["items"][name] = {
                "count": len(files),
                "first": os.path.basename(files[0]) if files else "",
                "last": os.path.basename(files[-1]) if files else "",
                "sample_shape": sample_shape,
                "sample_mean": sample_mean,
            }
        else:
            info["items"][name] = {"file_bytes": os.path.getsize(p)}
print(json.dumps(info, indent=2, ensure_ascii=False))
