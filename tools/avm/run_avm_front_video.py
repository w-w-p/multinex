#!/usr/bin/env python3
"""Generate Original vs SCI vs Multinex(LOLv2-Real) comparison video on captured_avm_data/front."""
import glob
import importlib.util
import os
import subprocess
import sys
import time
import types
import yaml
import cv2
import numpy as np
import torch

FRONT_DIR = "/data/wwp/data/captured_avm_data/front"
OUT_DIR = "/data/wwp/project/sa8255/multinex/video_outputs"
MNX_ROOT = "/data/wwp/project/sa8255/multinex"
TPAMI_ROOT = "/data/wwp/project/sa8255/TPAMI"
FPS = 15
BATCH_SIZE = 8


def load_module_from_file(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_sci(device):
    mod = load_module_from_file(
        "sci_deploy",
        os.path.join(TPAMI_ROOT, "qairt_sci_lowlight_sa8255_rework/deploy_model.py"),
    )
    m = mod.load_deploy_model(os.path.join(TPAMI_ROOT, "weights/weights_1_3500.pt"))
    return m.to(device).eval()


def load_multinex(device):
    if MNX_ROOT not in sys.path:
        sys.path.insert(0, MNX_ROOT)
    archs_dir = os.path.join(MNX_ROOT, "basicsr/models/archs")
    if "mnx_pkg" not in sys.modules:
        pkg = types.ModuleType("mnx_pkg")
        pkg.__path__ = [archs_dir]
        sys.modules["mnx_pkg"] = pkg
    load_module_from_file("mnx_pkg.layers", os.path.join(archs_dir, "layers.py"))
    load_module_from_file("mnx_pkg.arch_util", os.path.join(archs_dir, "arch_util.py"))
    arch_mod = load_module_from_file("mnx_pkg.Multinex", os.path.join(archs_dir, "Multinex_arch.py"))
    with open(os.path.join(MNX_ROOT, "Options/Multinex_LOL-v2-real.yaml")) as f:
        cfg = yaml.safe_load(f)["network_g"]
    cfg.pop("type", None)
    m = arch_mod.Multinex(**cfg)
    ckpt = torch.load(
        os.path.join(MNX_ROOT, "pretrained_weights/Multinex_LOL-v2-real.pth"),
        map_location="cpu",
        weights_only=False,
    )
    m.load_state_dict(ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt, strict=True)
    return m.to(device).eval()


def put_label(img_bgr, text):
    cv2.rectangle(img_bgr, (0, 0), (img_bgr.shape[1], 32), (18, 18, 18), -1)
    cv2.putText(img_bgr, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    return img_bgr


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    files = sorted(glob.glob(os.path.join(FRONT_DIR, "*.jpg")))
    print(f"Found {len(files)} frames in {FRONT_DIR}")
    if not files:
        sys.exit(1)

    sci = load_sci(device)
    mnx = load_multinex(device)

    # Panel size for 3-way side-by-side comparison: 3 x 640 = 1920, height = 512
    pw, ph = 640, 512
    cmp_raw = os.path.join(OUT_DIR, "avm_front_Orig_vs_SCI_vs_Multinex_raw.mp4")
    mnx_raw = os.path.join(OUT_DIR, "avm_front_Multinex_LOLv2Real_960x768_raw.mp4")
    cmp_mp4 = os.path.join(OUT_DIR, "avm_front_Orig_vs_SCI_vs_Multinex.mp4")
    mnx_mp4 = os.path.join(OUT_DIR, "avm_front_Multinex_LOLv2Real_960x768.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w_cmp = cv2.VideoWriter(cmp_raw, fourcc, FPS, (pw * 3, ph))
    w_mnx = cv2.VideoWriter(mnx_raw, fourcc, FPS, (960, 768))

    t0 = time.time()
    processed = 0
    skipped = 0

    with torch.no_grad():
        for i in range(0, len(files), BATCH_SIZE):
            batch_paths = files[i : i + BATCH_SIZE]
            bgrs, fnames = [], []
            for p in batch_paths:
                im = cv2.imread(p)
                if im is None or im.shape[:2] != (768, 960):
                    skipped += 1
                    continue
                bgrs.append(im)
                fnames.append(os.path.splitext(os.path.basename(p))[0])
            if not bgrs:
                continue

            rgbs = [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in bgrs]
            inp = np.stack(rgbs, axis=0).astype(np.float32) / 255.0
            t_in = torch.from_numpy(inp.transpose(0, 3, 1, 2)).to(device, non_blocking=True)

            out_sci = torch.clamp(sci(t_in), 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
            out_mnx = torch.clamp(mnx(t_in), 0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()

            for k, fn in enumerate(fnames):
                orig_bgr = bgrs[k]
                sci_bgr = cv2.cvtColor((out_sci[k] * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
                mnx_bgr = cv2.cvtColor((out_mnx[k] * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)

                w_mnx.write(mnx_bgr)

                p0 = put_label(cv2.resize(orig_bgr, (pw, ph)), f"{fn} | Original (Y={orig_bgr.mean():.0f})")
                p1 = put_label(cv2.resize(sci_bgr, (pw, ph)), f"SCI TPAMI (Y={sci_bgr.mean():.0f})")
                p2 = put_label(cv2.resize(mnx_bgr, (pw, ph)), f"Multinex LOLv2-R 45K (Y={mnx_bgr.mean():.0f})")
                w_cmp.write(np.concatenate([p0, p1, p2], axis=1))
                processed += 1

            if processed % 500 < BATCH_SIZE or (i + BATCH_SIZE) >= len(files):
                dt = time.time() - t0
                print(f"Processed {processed}/{len(files)} frames (skipped={skipped}) in {dt:.1f}s ({processed/max(dt,1e-3):.1f} fps)", flush=True)

    w_cmp.release()
    w_mnx.release()
    print(f"Finished raw MP4s in {time.time() - t0:.1f}s")

    # Transcode to H.264 if ffmpeg is available for universal playback
    if subprocess.call(["which", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        for src, dst in [(cmp_raw, cmp_mp4), (mnx_raw, mnx_mp4)]:
            subprocess.check_call([
                "ffmpeg", "-y", "-i", src,
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", dst
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(src)
            print(f"Encoded H.264: {dst} ({os.path.getsize(dst)/1024/1024:.1f} MB)")
    else:
        os.rename(cmp_raw, cmp_mp4)
        os.rename(mnx_raw, mnx_mp4)
        print(f"Saved MP4V: {cmp_mp4}, {mnx_mp4}")


if __name__ == "__main__":
    main()
