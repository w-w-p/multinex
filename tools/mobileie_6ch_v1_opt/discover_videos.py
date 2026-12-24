#!/usr/bin/env python3
"""Check session_20261209_153049_png, session_20261209_175808_png, and Lijing motion/full videos."""
import glob
import json
import os

DATA = "/data/wwp/data"
out = {}
for s in ("session_20261209_153049", "session_20261209_153049_png", "session_20261209_175808", "session_20261209_175808_png"):
    p = os.path.join(DATA, "et_avm_uyvy_capture", s)
    if os.path.isdir(p):
        sub = {}
        for item in sorted(os.listdir(p)):
            ip = os.path.join(p, item)
            if os.path.isdir(ip):
                fs = sorted(os.listdir(ip))
                sub[item] = {"count": len(fs), "first": fs[0] if fs else "", "last": fs[-1] if fs else ""}
            else:
                sub[item] = os.path.getsize(ip)
        out[s] = sub

# Check where video0_lab_test.yuyv or other motion videos live
found = []
for root_d in ("/data/wwp/project/sa8255", "/data/wwp/data", "/tmp"):
    for r, dirs, files in os.walk(root_d):
        if r.count("/") - root_d.count("/") > 3:
            continue
        for f in files:
            if "lab_test" in f or "136.yuyv" in f or f.endswith((".yuyv", ".mp4")) and ("garage" in r.lower() or "orin" in r.lower() or "capture" in r.lower()):
                found.append((os.path.join(r, f), os.path.getsize(os.path.join(r, f))))
out["motion_and_extra"] = found[:40]
print(json.dumps(out, indent=2, ensure_ascii=False))
