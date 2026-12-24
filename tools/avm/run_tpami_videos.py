#!/usr/bin/env python3
"""Run Original vs SCI vs Multinex(LOLv2-Real) comparison on all videos in TPAMI/video."""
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

VIDEO_DIR = "/data/wwp/project/sa8255/TPAMI/video"
OUT_DIR = "/data/wwp/project/sa8255/multinex/video_outputs/tpami_videos"
MNX_ROOT = "/data/wwp/project/sa8255/multinex"
TPAMI_ROOT = "/data/wwp/project/sa8255/TPAMI"
BATCH_SIZE = 12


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
    return mod.load_deploy_model(os.path.join(TPAMI_ROOT, "weights/weights_1_3500.pt")).to(device).eval()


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
    cv2.rectangle(img_bgr, (0, 0), (img_bgr.shape[1], 30), (18, 18, 18), -1)
    cv2.putText(img_bgr, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    return img_bgr


def process_video(video_path, sci, mnx, device):
    base = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Skip unreadable: {video_path}")
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0 or w <= 0 or h <= 0:
        cap.release()
        return None

    # Panel width 640, keep aspect ratio (even height)
    pw = 640
    ph = int(round(h * (pw / w))) // 2 * 2
    out_w, out_h = pw * 3, ph
    out_mp4 = os.path.join(OUT_DIR, f"{base}_Orig_vs_SCI_vs_Multinex.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    t0 = time.time()
    idx = 0
    keyframe_img = None
    keyframe_idx = total // 2
    y_orig_sum = y_sci_sum = y_mnx_sum = 0.0

    with torch.no_grad():
        while True:
            bgrs = []
            for _ in range(BATCH_SIZE):
                ok, frame = cap.read()
                if not ok:
                    break
                bgrs.append(frame)
            if not bgrs:
                break

            rgbs = [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in bgrs]
            inp = np.stack(rgbs, axis=0).astype(np.float32) / 255.0
            t_in = torch.from_numpy(inp.transpose(0, 3, 1, 2)).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out_sci = torch.clamp(sci(t_in), 0.0, 1.0)
                out_mnx = torch.clamp(mnx(t_in), 0.0, 1.0)

            out_sci_u8 = (out_sci.float().permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            out_mnx_u8 = (out_mnx.float().permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

            for k in range(len(bgrs)):
                orig_bgr = bgrs[k]
                sci_bgr = cv2.cvtColor(out_sci_u8[k], cv2.COLOR_RGB2BGR)
                mnx_bgr = cv2.cvtColor(out_mnx_u8[k], cv2.COLOR_RGB2BGR)

                yo, ys, ym = orig_bgr.mean(), sci_bgr.mean(), mnx_bgr.mean()
                y_orig_sum += yo
                y_sci_sum += ys
                y_mnx_sum += ym

                p0 = put_label(cv2.resize(orig_bgr, (pw, ph)), f"{base[:10]} #{idx} | Orig (Y={yo:.0f})")
                p1 = put_label(cv2.resize(sci_bgr, (pw, ph)), f"SCI TPAMI (Y={ys:.0f})")
                p2 = put_label(cv2.resize(mnx_bgr, (pw, ph)), f"Multinex LOLv2-R (Y={ym:.0f})")
                row = np.concatenate([p0, p1, p2], axis=1)
                proc.stdin.write(row.tobytes())
                if idx == keyframe_idx:
                    keyframe_img = row.copy()
                idx += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    dt = time.time() - t0
    sz_mb = os.path.getsize(out_mp4) / 1024 / 1024
    print(f"[{base}] {idx} frames ({w}x{h}) -> {out_mp4} ({sz_mb:.1f} MB) in {dt:.1f}s ({idx/max(dt,1e-3):.1f} fps) | avgY: Orig={y_orig_sum/idx:.1f}, SCI={y_sci_sum/idx:.1f}, Multinex={y_mnx_sum/idx:.1f}", flush=True)
    return keyframe_img


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    sci = load_sci(device)
    mnx = load_multinex(device)

    # Process shortest first for fast feedback
    videos = [
        os.path.join(VIDEO_DIR, "e97299a8bf844ea62d6358857c11e30f.mp4"),
        os.path.join(VIDEO_DIR, "32524319536fa9e5b7539c52bbbbd525.mp4"),
        os.path.join(VIDEO_DIR, "59b28d7335099e600a63aa8080a2e0b0.mp4"),
        os.path.join(VIDEO_DIR, "27508278255-1-192.mp4"),
    ]
    keyframes = []
    for vp in videos:
        kf = process_video(vp, sci, mnx, device)
        if kf is not None:
            keyframes.append(cv2.resize(kf, (1920, 360)))

    if keyframes:
        grid = np.concatenate(keyframes, axis=0)
        grid_path = os.path.join(OUT_DIR, "tpami_videos_keyframe_summary.jpg")
        cv2.imwrite(grid_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Saved summary grid:", grid_path, flush=True)


if __name__ == "__main__":
    main()

