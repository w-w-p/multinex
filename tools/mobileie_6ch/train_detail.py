"""Train both single-frame MobileIE-6Ch models with independent burst supervision.

Only the training objective sees the other seven dark frames. The exported model
uses the original MobileIE6ChSlim forward without any extra image processing.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .arch_mobileie_6ch import MobileIE6ChSlim
    from .stage4_isp_2dnr_degrade import synthesize_post_isp_lowlight
else:
    from arch_mobileie_6ch import MobileIE6ChSlim
    from stage4_isp_2dnr_degrade import synthesize_post_isp_lowlight


ROOT = Path(__file__).resolve().parents[2]
AVM = ROOT / "datasets/avm_real_nv12_paired_20261203"
LAB = ROOT / "datasets/lijing_0lc009b2_pairs_20261214/train"
CLEAN = (
    Path(os.environ.get("MULTINEX_DATA_ROOT", ROOT.parents[2] / "data"))
    / "captured_avm_data_v1_261130"
)
OUT = ROOT / "experiments/mobileie_6ch_retrain_20261221"


def rgb(path):
    a = cv2.imread(str(path))
    if a is None:
        raise ValueError(path)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def read_avm(name):
    pos, cam = name.split("_")
    path = AVM / pos / "dark" / f"{cam}_1920x1536_8f.nv12"
    raw = np.memmap(path, mode="r", dtype="uint8", shape=(8, 2304, 1920))
    # Full-range BT.601. Each UV sample belongs to the matching 2x2 luma cell.
    frames = []
    for frame in raw:
        y = cv2.resize(
            frame[:1536].astype("f"), (960, 768), interpolation=cv2.INTER_AREA
        )
        u, v = (frame[1536:].reshape(768, 960, 2).astype("f") - 128).transpose(2, 0, 1)
        f = np.stack(
            [y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1
        )
        frames.append(f.round().clip(0, 255).astype("uint8"))
    gt = cv2.resize(
        rgb(AVM / "paired_png" / "gt" / f"{name}.png"),
        (960, 768),
        interpolation=cv2.INTER_AREA,
    )
    return np.stack(frames), gt, np.full(gt.shape[:2], 255, np.uint8)


def read_lab(name):
    frames = np.stack(
        [rgb(p) for p in sorted((LAB / "dark_1f").glob(f"{name}_f*.png"))]
    )
    gt = rgb(LAB / "gt" / f"{name}.png")
    mask = cv2.imread(str(LAB / "mask" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    return frames, gt, mask


class Burst:
    def __init__(self, name, data):
        self.name = name
        self.frames, self.gt, self.mask = data
        assert (
            self.frames.shape == (8, *self.gt.shape)
            and self.mask.shape == self.gt.shape[:2]
        )
        self.total = sum(
            cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
            for frame in self.frames
        )
        self.mean = self.total.mean() / 8.0

    def crop(self, idx, top, left, size):
        crop = np.s_[top : top + size, left : left + size]
        x = self.frames[idx][crop]
        # No target noise shared with the input frame, including on the dev split.
        other = (self.total[crop] - cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)) / 7
        return x, self.gt[crop], self.mask[crop], other, self.mean, 1.0


def bursts(domain):
    if domain == "avm":
        names = [f"pos{p:02d}_cam{c}" for p in range(1, 5) for c in range(4)]
        dev = {"pos04_cam2", "pos04_cam3"}
        reader = read_avm
    else:
        names = sorted(
            p.stem
            for p in (LAB / "gt").glob("*.png")
            if not p.name.startswith("pos09_")
        )
        dev = {name for name in names if name.startswith("pos08_")}
        reader = read_lab
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda name: Burst(name, reader(name)), names))
    return [b for b in rows if b.name not in dev], [b for b in rows if b.name in dev]


class Patches(Dataset):
    def __init__(self, args, train):
        self.args = args
        self.train = train
        self.clean = sorted(
            p
            for side in ("front", "back", "left", "right")
            for p in (CLEAN / side).glob("*.jpg")
        )
        if not self.clean:
            raise FileNotFoundError(CLEAN)
        self.degrade = "avm_sa8255" if args.domain == "avm" else "lijing"

    def __len__(self):
        return self.args.steps * self.args.batch

    def __getitem__(self, idx):
        args = self.args
        rng = np.random.default_rng(args.seed + idx * 8191)
        size = args.patch
        slot = idx % args.batch
        if slot < args.batch // 2:
            row = self.train[rng.integers(len(self.train))]
            h, w = row.mask.shape
            # Bias half of the real samples toward actual repeatable edges.
            candidates = []
            for _ in range(3 if slot % 2 else 1):
                top = rng.integers(h - size + 1)
                left = rng.integers(w - size + 1)
                sl = np.s_[top : top + size, left : left + size]
                support = row.total[sl] / 8.0
                edges = np.minimum(abs(cv2.Sobel(support, cv2.CV_32F, 1, 0)), 64).mean()
                candidates.append((row.mask[sl].mean() + edges, top, left))
            _, top, left = max(candidates)
            data = row.crop(rng.integers(8), top, left, size)
        else:
            gt = rgb(self.clean[rng.integers(len(self.clean))])
            h, w = gt.shape[:2]
            top, left = rng.integers(h - size + 1), rng.integers(w - size + 1)
            gt = gt[top : top + size, left : left + size].copy()
            if slot == args.batch - 1 and rng.random() < 0.75:
                # Give well-lit crops a true identity target.
                x = (
                    gt.copy()
                    if gt.mean() > 86
                    else synthesize_post_isp_lowlight(gt, rng, self.degrade)
                )
            else:
                x = synthesize_post_isp_lowlight(gt, rng, self.degrade)
            if x.mean() < 35 and rng.random() < 0.38:
                _, encoded = cv2.imencode(
                    ".jpg",
                    x[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(58, 87))],
                )
                x = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1]
            data = (
                x,
                gt,
                np.full((size, size), 255, np.uint8),
                cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY),
                1.0,
                0.0,
            )
        return pack(data, rng.random() < 0.5)


def pack(data, flip=False):
    x, gt, mask, ref, mean, real = data
    # Encode the independent reference in units of 1/7 DN, retaining sub-DN precision.
    frame = np.concatenate([x, gt, mask[..., None]], -1)
    if flip:
        frame, ref = frame[:, ::-1], ref[:, ::-1]
    return (
        torch.from_numpy(frame.copy()),
        torch.from_numpy(np.rint(ref * 7).astype(np.int16)),
        torch.tensor([mean, real], dtype=torch.float32),
    )


def unpack(batch, device):
    packed, ref, info = [x.to(device, non_blocking=True) for x in batch]
    x, gt, mask = (packed.permute(0, 3, 1, 2).float() / 255).split((3, 3, 1), dim=1)
    return (
        x.contiguous(),
        gt,
        mask,
        ref[:, None].float() / (255 * 7),
        info[:, :1, None, None] / 255,
        info[:, 1:, None, None],
    )


def y(rgb):
    return rgb[:, :1] * 0.299 + rgb[:, 1:2] * 0.587 + rgb[:, 2:3] * 0.114


def box(x, k=5):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def pool(x, size):
    return F.avg_pool2d(x, size, size)


def average(x, weight):
    return (x * weight).sum() / weight.expand_as(x).sum().clamp_min(1)


def guide(ref, mean, lab):
    # A monotone reference curve for the independently averaged low-light exposure.
    # Its derivative supplies a bounded local contrast target for thin edges.
    black = (5 if lab else 1.5) / 255.0
    gain = (0.73 * (1 - mean) / (mean - black).clamp_min(0.03)).clamp(1.0, 10.0)
    z = ((ref - black) / (1 - black)).clamp_min(0.0)
    return z * gain / (1 + (gain - 1) * z)


def objective(pred, gt, mask, ref, mean, real, lab):
    py, gy = y(pred), y(gt)
    pc, gc = pred - py, gt - gy
    target = guide(ref, mean, lab)
    # Ground truth is acquired under different lights. Use it for color and
    # coarse luminance, avoiding a false edge when a reflection has moved.
    tone = gy + real * (0.60 if lab else 0.68) * (target - gy)
    lo = pool((py - tone) * mask, 8).abs().sum() / pool(mask, 8).sum().clamp_min(1)
    color = average((pc - gc).abs(), mask)
    pixel = average((py - tone).abs(), mask)
    # On the real pairs, keep the signed detail of the same-light burst.
    # Limit weak residual noise and guard against clipping on high contrast edges.
    boundary = 1 - F.max_pool2d(1 - mask, 5, 1, 2)
    detail = 0.0
    for scale in (1, 2, 4):
        p, g, t, w = (
            pool(v, scale) if scale > 1 else v for v in (py, gy, target, boundary)
        )
        hp, hg, ht = (a - box(a) for a in (p, g, t))
        agree = (hg * ht > 0).float()
        # Reject unsupported lighting changes from the bright target.
        evidence = (box(ht.abs(), 3) / (0.027 if lab else 0.021)).clamp(0, 1)
        aligned = ht * (0.35 + 0.82 * evidence)
        aligned = aligned + 0.22 * agree * (hg - aligned).clamp(-0.06, 0.06)
        desired = hg + real * (aligned - hg)
        confidence = (desired.abs() * 32).clamp(max=1)
        detail = detail + average((hp - desired).abs(), w * (0.25 + 2.5 * confidence))
    # Limit granularity only on flat colors. Do not penalize a colored edge.
    flat = (1 - (gc - box(gc)).abs().mean(1, keepdim=True) * 64).clamp_min(0)
    chroma = average((pc - box(pc)).abs(), flat * boundary)
    # Preserve relative order of well-separated same-light regions.
    luma, anchor = pool(py, 16), pool(target, 16)
    rank = 0.0
    for axis in (-2, -1):
        a, b = luma.diff(dim=axis), anchor.diff(dim=axis)
        valid = pool(mask, 16) > 0.90
        w = valid.narrow(axis, 1, valid.size(axis) - 1) & valid.narrow(
            axis, 0, valid.size(axis) - 1
        )
        rank = rank + average(
            (0.52 * b.abs().clamp(max=0.16) - a * b.sign()).relu(),
            real * w * (b.abs() > 0.035),
        )
    terms = torch.stack([pixel, lo, color, detail / 3, chroma, rank / 2])
    return (
        terms * terms.new_tensor([0.65, 0.60, 0.85, 2.25, 1.65, 0.45])
    ).sum(), terms.detach()


def dev_patches(rows, device):
    batches = []
    for row in rows:
        h, w = row.mask.shape
        size = 256
        pts = [
            (0, 0),
            (0, w - size),
            (h - size, 0),
            (h - size, w - size),
            ((h - size) // 2, (w - size) // 2),
        ]
        crops = [pack(row.crop(0, a, b, size)) for a, b in pts]
        batches.append(unpack(torch.utils.data.default_collate(crops), device))
    return batches


@torch.no_grad()
def measure(net, validation, lab):
    stats = []
    net.eval()
    for x, gt, mask, ref, mean, real in validation:
        pr = net(x)
        py = y(pr)
        hp = py - box(py)
        hr = ref - box(ref)
        a = average(hp * hr, mask)
        amp = a / average(hr.square(), mask).sqrt().clamp_min(1e-6)
        corr = amp / average(hp.square(), mask).sqrt().clamp_min(1e-6)
        loss, parts = objective(pr, gt, mask, ref, mean, real, lab)
        psnr = -10 * average((pr - gt).square(), mask).log10()
        stats.append(
            torch.stack(
                [
                    loss,
                    corr,
                    amp * 255,
                    parts[4] * 255,
                    parts[5] * 255,
                    py.mean() * 255,
                    psnr,
                ]
            )
        )
    result = torch.stack(stats).mean(0).cpu().tolist()
    names = [
        "objective",
        "hp_ncc",
        "aligned_dn",
        "chroma_hp",
        "order_loss",
        "y",
        "psnr",
    ]
    return dict(zip(names, result))


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=["avm", "lijing"], required=True)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--patch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=251221)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.patch % 32 or not 64 <= args.patch <= 512 or args.batch < 2:
        ap.error("Choose a multiple of 32 in [64,512] and batch >=2")
    domain = args.domain
    lab = domain == "lijing"
    path = args.out / domain
    path.mkdir(exist_ok=True, parents=True)
    if (path / "train_summary.json").exists():
        raise FileExistsError(f"Already trained in {path}. Supply a different --out.")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_device(device)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    hardware = torch.cuda.get_device_name(device) if gpu else "cpu"
    print("Initializing", domain, hardware, torch.__version__, flush=True)
    train, dev = bursts(domain)
    assert (len(train), len(dev)) == ((32, 4) if lab else (14, 2))
    dataset = Patches(args, train)
    kwargs = {}
    if args.workers:
        kwargs.update(prefetch_factor=1, multiprocessing_context="fork")
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=gpu,
        **kwargs,
    )
    it = iter(loader)
    validation = dev_patches(dev, device)
    base = (
        ROOT / f"experiments/mobileie_6ch_20261221/{domain}_stage4/best_slim_101k.pth"
    )
    initial = torch.load(base, weights_only=True, map_location="cpu")["params"]
    net = MobileIE6ChSlim()
    net.load_state_dict(initial, strict=True)
    net = net.to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=1e-5, fused=gpu
    )
    baseline = measure(net, validation, lab)
    meta = dict(
        domain=domain,
        torch=str(torch.__version__),
        hardware=hardware,
        config={**vars(args), "out": str(args.out)},
        command=sys.argv,
        training=[b.name for b in train],
        dev=[b.name for b in dev],
        clean_frames=len(dataset.clean),
        initial_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        baseline=baseline,
        history=[],
    )
    print(
        json.dumps({k: v for k, v in meta.items() if k not in ("training", "dev")}),
        flush=True,
    )
    start = time.monotonic()
    best = math.inf
    agg = torch.zeros(6, device=device)
    count = 0
    for step in range(1, args.steps + 1):
        net.train()
        x, gt, mask, ref, mean, real = unpack(next(it), device)
        lr = (
            args.lr
            * min(1.0, step / 100)
            * (0.10 + 0.90 * math.cos(math.pi * 0.5 * step / args.steps) ** 2)
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss, parts = objective(net(x), gt, mask, ref, mean, real, lab)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        agg += parts
        count += 1
        if step in (1, 25) or step % 100 == 0:
            print(
                f"{domain} step={step}/{args.steps} loss={loss.item():.6f} grad={norm.item():.4f} "
                f"elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
        if step % args.every == 0 or step == args.steps:
            dev_result = measure(net, validation, lab)
            relative = dev_result["aligned_dn"] / max(baseline["aligned_dn"], 0.01)
            # Penalize suppressing visible edges even when grain also decreases.
            score = (
                dev_result["objective"]
                - 0.32 * dev_result["hp_ncc"]
                + 0.35 * max(0, 1.02 - relative)
            )
            if not math.isfinite(score + loss.item() + norm.item()):
                raise FloatingPointError(f"Non-finite update at step {step}")
            row = dict(
                step=step,
                lr=lr,
                seconds=round(time.monotonic() - start, 2),
                score=score,
                train=dict(
                    zip(
                        ("luma", "coarse", "color", "detail", "chroma_hp", "order"),
                        (agg / count).cpu().tolist(),
                    )
                ),
                dev=dev_result,
            )
            meta["history"].append(row)
            print(json.dumps(row), flush=True)
            agg.zero_()
            count = 0
            ckpt = {
                "params": net.state_dict(),
                "step": step,
                "dev": dev_result,
                "domain": domain,
            }
            if score < best:
                best = score
                meta["selected"] = row
                save(path / "best_slim_101k.pth", ckpt)
            save(path / "last.pth", {**ckpt, "optimizer": optimizer.state_dict()})
            tmp = path / "progress.tmp"
            tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            tmp.replace(path / "progress.json")
    final = torch.load(
        path / "best_slim_101k.pth", weights_only=True, map_location="cpu"
    )["params"]
    meta["changed"] = sum(int((v != initial[k]).sum()) for k, v in final.items())
    meta["max_abs_delta"] = max(
        float((v - initial[k]).abs().max()) for k, v in final.items()
    )
    assert meta["changed"] > 0
    (path / "train_summary.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(
        "FINISHED",
        domain,
        meta["changed"],
        "changed parameters, best step",
        meta["selected"]["step"],
    )


if __name__ == "__main__":
    main()
