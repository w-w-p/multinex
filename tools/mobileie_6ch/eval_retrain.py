"""Compare two ordinary MobileIE6ChSlim checkpoints per camera domain, without postprocessing."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/model_shootout_20261221"))
from run_grand_benchmark import (  # noqa: E402
    chroma_hf, chroma_lf_mud, infer_standard, psnr_f32, ssim_gray, to_y,
)
from arch_mobileie_6ch import MobileIE6ChSlim  # noqa: E402


DATA = ROOT / "datasets"
ET = ROOT.parent / "quzao/lpdm_paper_avm/inputs"
AVM = DATA / "avm_real_nv12_paired_20261203"
LAB = DATA / "lijing_0lc009b2_pairs_20261214/val"
OUT = ROOT / "video_outputs/mobileie_6ch_retrain_20261221"
NIGHTS = {"mid": "20261218_001053_15s2", "extreme": "20261219_003307_192f"}
ROIS = {
    "thin_cables": (0, 110, 260, 130, 120),
    "dark_robot": (0, 740, 290, 130, 120),
    "text_zuoshi": (2, 400, 465, 110, 80),
    "shutter_slats": (3, 400, 165, 130, 110),
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pair(domain):
    folders = {
        "stage4": f"mobileie_6ch_20261221/{domain}_stage4",
        "retrained": f"mobileie_6ch_retrain_20261221/{domain}",
    }
    models, identity = {}, {}
    for name, folder in folders.items():
        path = ROOT / "experiments" / folder / "best_slim_101k.pth"
        state = torch.load(path, map_location="cpu", weights_only=True)["params"]
        net = MobileIE6ChSlim()
        net.load_state_dict(state, strict=True)
        models[name] = net.eval().to(DEVICE)
        identity[name] = dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    a, b = models.values()
    changed = sum(int((p != q).sum()) for p, q in zip(a.parameters(), b.parameters()))
    if not changed:
        raise ValueError(f"{domain} model parameters are identical")
    identity.update(changed_params=changed, total_params=sum(p.numel() for p in a.parameters()))
    return models, identity


def read(path, resample=None):
    with Image.open(path) as src:
        im = src.convert("RGB")
        if resample is not None:
            im = im.resize((960, 768), resample)
        return np.asarray(im, np.float32)


def decode(frame):
    """Decode NV12 or YUYV in full range, clip RGB before downsampling."""
    if frame.ndim == 2:
        y = frame[:1536].astype("f")
        uv = frame[1536:].reshape(768, 960, 2).repeat(2, axis=0)
    else:
        y = frame[:, :, ::2].reshape(1080, 1920).astype("f")
        uv = frame[:, :, 1::2]
    u, v = (uv.repeat(2, axis=1).astype("f") - 128).transpose(2, 0, 1)
    rgb = np.stack((y + 1.402*v, y - 0.344136*u - 0.714136*v, y + 1.772*u), axis=-1)
    return cv2.resize(rgb.clip(0, 255), (960, len(y)//2), interpolation=cv2.INTER_AREA)


def examples():
    for path in sorted(ET.glob("000*.png")):
        yield "et", path.stem, read(path, Image.Resampling.BOX), None, None
    day = read(ET / "6415817.jpg", Image.Resampling.BOX)
    yield "day", "day", day, day, None
    lamp = read(ET / "01_garage_261130_front_38623077.png", Image.Resampling.BOX)
    cv2.circle(lamp, (480, 320), 28, (255, 255, 255), -1)
    lamp = cv2.GaussianBlur(lamp, (15, 15), 4)
    cv2.circle(lamp, (480, 320), 14, (255, 255, 255), -1)
    yield "lamp", "lamp", lamp, None, None
    for i in range(4):
        name = f"pos05_cam{i}"
        x, gt = (read(AVM / "paired_png" / d / f"{name}.png", Image.Resampling.BILINEAR)
                 for d in ("low", "gt"))
        yield "pos05", name, x, gt, None
    for path in sorted((LAB / "gt").glob("*.png")):
        x = read(LAB / "dark_1f" / f"{path.stem}_f00.png")
        with Image.open(LAB / "mask" / path.name) as mask:
            valid = np.asarray(mask.convert("L")) > 127
        yield "lijing", path.stem, x, read(path), valid
    for group, take in NIGHTS.items():
        for cam in range(4):
            path = DATA / f"lijing_0lc009b2_validation_{take[:8]}/val_{take}/video{cam}.yuyv"
            raw = np.memmap(path, mode="r", dtype=np.uint8).reshape(-1, 1080, 960, 4)
            # On the second capture cameras 1 and 3 were one frame ahead.
            frame = 4 + (cam % 2 if group == "extreme" else 0)
            ref = raw[64:96, :, :, ::2].mean(axis=0, dtype="f").reshape(1080, 1920)
            ref = cv2.resize(ref, (960, 540), interpolation=cv2.INTER_AREA)
            yield group, group + str(cam), decode(raw[frame]), ref, None


def hp(y):
    return y - cv2.GaussianBlur(y, (5, 5), 1.2)


def detail(signal, ref):
    """High-pass energy projected onto an independent reference, in 8-bit levels."""
    aligned = np.mean((signal - signal.mean()) * (ref - ref.mean())) / max(ref.std(), 1e-8)
    return dict(hp_ncc=float(aligned / max(signal.std(), 1e-8)), aligned_dn=float(aligned))


def score(group, x, out, gt, mask):
    y = to_y(out)
    result = dict(y=float(y.mean()))
    if group in ("pos05", "lijing", "day"):
        result.update(psnr=psnr_f32(out, gt, mask), ssim=ssim_gray(out, gt, mask))
    if group == "et":
        dark = to_y(x) <= 35
        result.update(dark_y=float(y[dark].mean()), dark_chroma_hf=chroma_hf(out, dark),
                      dark_mud_lf=chroma_lf_mud(out, dark))
    elif group == "pos05":
        result.update(full_ch=chroma_hf(out), dark30_ch=chroma_hf(out, to_y(x) < 30))
    elif group == "lijing":
        dark = mask & (to_y(x) < 25)
        ref = to_y(gt)
        mud = abs(cv2.GaussianBlur(y - ref, (25, 25), 6.0))
        result.update(mud_ch=chroma_lf_mud(out, dark), mud_y=float(mud[dark].mean()) if dark.sum() > 500 else 0.,
                      **detail(hp(y)[mask], hp(ref)[mask]))
    elif group == "lamp":
        result.update(core_min=float(out[320, 480].min()), core_min_9x9=float(out[316:325, 476:485].min()))
    elif group in NIGHTS:
        # Follow the independent night protocol. The other frames are for scoring only.
        ref_hp = gt - cv2.blur(gt, (5, 5))
        y_hp = y - cv2.blur(y, (5, 5))
        valid = np.zeros_like(y, dtype=bool)
        valid[16:-16, 16:-16] = True
        power = cv2.blur(ref_hp**2, (11, 11))
        flat = valid & (power <= np.median(power))
        result.update(flat_y_hp=float(y_hp[flat].std()), flat_mud_ch=chroma_lf_mud(out, flat),
                      **detail(y_hp[valid], ref_hp[valid]))
    return result


def average(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def region(rgb, roi):
    _, x, y, w, h = roi
    return hp(to_y(rgb[y:y+h, x:x+w]))


def roi_scores(models, png_hps):
    """Test all eight independent full-frame predictions at each of the four ROIs."""
    scores = {}
    for cam in sorted({roi[0] for roi in ROIS.values()}):
        boxes = {k: v for k, v in ROIS.items() if v[0] == cam}
        path = AVM / f"pos05/dark/cam{cam}_1920x1536_8f.nv12"
        burst = np.fromfile(path, "uint8").reshape(8, 2304, 1920)
        crops = {k: {m: [] for m in ("input", *models)} for k in boxes}
        for frame in burst:
            rgb = decode(frame)
            for name in ("input", *models):
                out = rgb if name == "input" else infer_standard(models[name], rgb, DEVICE)
                for key, rect in boxes.items():
                    crops[key][name].append(region(out, rect))
        for key, by_model in crops.items():
            total = sum(by_model["input"])
            refs = [(total - r) / 7 for r in by_model["input"]]
            scores[key] = {}
            for name, hps in by_model.items():
                loo = [detail(pred, ref) for pred, ref in zip(hps, refs)]
                scores[key][name] = dict(**average(loo), ncc8=detail(png_hps[key][name], total/8)["hp_ncc"])
        print(f"pos05 camera {cam} ROI checks complete", flush=True)
    return scores


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    models, weights = {}, {}
    for domain in ("avm", "lijing"):
        models[domain], weights[domain] = load_pair(domain)
    rows, png_hps = {}, {}
    for group, name, x, gt, mask in examples():
        nets = models["lijing" if group in ("lijing", *NIGHTS) else "avm"]
        folder = OUT / "frames" / name
        folder.mkdir(parents=True, exist_ok=True)
        row = rows.setdefault(group, {})[name] = {}
        for method in ("input", *nets):
            out = x if method == "input" else infer_standard(nets[method], x, DEVICE)
            if not np.isfinite(out).all():
                raise ValueError(f"Non-finite output on {name} for {method}")
            if not cv2.imwrite(str(folder / f"{method}.png"), np.rint(out[:, :, ::-1]).astype("uint8")):
                raise OSError(folder)
            row[method] = score(group, x, out, gt, mask)
            if name == "extreme0":
                y = to_y(out)
                row[method].update(window_y=float(y[191:304, 302:517].mean()), floor_y=float(y[360:461, 369:600].mean()))
            for key, roi in ROIS.items():
                if name == f"pos05_cam{roi[0]}":
                    png_hps.setdefault(key, {})[method] = region(out, roi)
        print(name, flush=True)
    expected = dict(et=7, day=1, lamp=1, pos05=4, lijing=12, mid=4, extreme=4)
    if {k: len(v) for k, v in rows.items()} != expected:
        raise ValueError("Unexpected evaluation set sizes")
    rows["roi"] = roi_scores(models["avm"], png_hps)
    summary = {}
    for group, items in rows.items():
        summary[group] = {}
        for method in ("input", "stage4", "retrained"):
            shared = [{k: v for k, v in r[method].items() if k not in ("window_y", "floor_y")}
                      for r in items.values()]
            summary[group][method] = average(shared)
            if group == "roi":
                summary["pos05"][method].update(summary[group][method])
        print(group, summary[group], flush=True)
    protocol = dict(
        model="MobileIE6ChSlim, unmodified single-frame FP32, reflect101 to multiple of 32, crop to input",
        device=str(DEVICE), counts=expected, scenes=NIGHTS, boxes_cam_xywh=ROIS,
        scales="Full-range RGB float [0,255] before PNG rounding. AVM 960x768, Lijing 960x540.",
        paired="RGB PSNR, luma SSIM. Same masks, preprocessing and chroma metrics as run_grand_benchmark.",
        day="Daytime identity vs 6415817.jpg. Lamp is synthetic, center pixel and minimum in central 9x9.",
        roi="All 8 raw NV12 frames as separate inputs. Gaussian HP 5x5 sigma 1.2 vs mean of other 7. Average over frames then ROIs. ncc8 reproduces benchmark PNG vs all 8 reference.",
        detail="aligned_dn = covariance(output HP Y, reference HP Y) / std(reference HP Y). hp_ncc divides aligned_dn by std(output HP Y).",
        independent_nights="Single YUYV frame 4 (extreme cameras 1,3 use 5). Raw Y frames 64-95 only for scoring, HP subtracts 5x5 box. Flat uses lower half of reference 11x11 HP energy; 16px border ignored. No bright reference.",
    )
    result = dict(weights=weights, protocol=protocol, summary=summary, per_image=rows)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
