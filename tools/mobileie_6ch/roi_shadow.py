"""Fixed-region checks on the saved single-frame PNGs. No model or training data updates."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "video_outputs"
OLD = OUTPUTS / "mobileie_6ch_retrain_20261221"
NEW = OUTPUTS / "mobileie_6ch_shadow_20261222"
ET = ROOT.parents[2] / "data/et_avm_uyvy_capture/session_20261209_153049_png/front_video52"
LAB = ROOT / "datasets/lijing_0lc009b2_validation_20261219/val_20261219_003307_192f/video3.yuyv"
GARAGE = "000165_1796801790726"
FLOOR = (127, 440, 890, 705)
WALL = (88, 260, 422, 420)
# Each patch is a separate piece of bare floor. No patch straddles the wire or board.
PATCHES = [(x, y) for y, xs in (
    (448, (174, 462, 582, 724)),
    (520, (238, 320, 414, 511, 608, 681)),
    (588, (356, 430, 509)),
) for x in xs]


def crop(im, box):
    x0, y0, x1, y1 = box
    return im[y0:y1, x0:x1]


def channels(path, resize=False):
    with Image.open(path) as f:
        im = f.convert("RGB")
        if resize:
            im = im.resize((960, 768), Image.Resampling.BOX)
        r, g, b = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)
    y = 0.299*r + 0.587*g + 0.114*b
    return y, (b-y)/1.772, (r-y)/1.402


def levels(pixels):
    return dict(mean_y=float(pixels.mean()), dark_pct=float(100*(pixels <= 20).mean()),
                **{f"p{p:02}": float(np.percentile(pixels, p)) for p in (1, 5, 10, 50, 95)})


def bands(y):
    smooth = cv2.GaussianBlur(y, (5, 5), 1.2)
    return {"high": y - smooth, "mid": smooth - cv2.GaussianBlur(y, (31, 31), 5)}


def projection(pred, ref):
    # Contrast in the reference direction, separating uncorrelated response.
    a, b = pred - pred.mean(), ref - ref.mean()
    template = b / max(1e-8, b.std())
    signal = float((a*template).mean())
    return dict(aligned_dn=signal, ncc=float(signal / max(1e-8, a.std())),
                residual_dn=float((a - signal*template).std()))


def neighbor_check(y):
    # The board moves relative to the camera. The wire attached to the rig does not.
    boxes = {"board": (288, 438, 436, 511), "cable": (325, 650, 598, 702),
             "floor": (445, 463, 698, 568)}
    source = bands(y)["mid"]
    result = {}
    for i in (164, 167, 168, 169):
        path = next(ET.glob(f"{i:06d}_*.png"))
        neighbor = bands(channels(path, resize=True)[0])["mid"]
        row = {}
        for key, box in boxes.items():
            x0, y0, x1, y1 = box
            search = neighbor[y0-15:y1+15, x0-15:x1+15]
            ncc = cv2.matchTemplate(search, crop(source, box), cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, t) = cv2.minMaxLoc(ncc)
            row[key] = dict(zero=float(ncc[15, 15]), peak=peak, dx=x-15, dy=t-15)
        result[path.stem] = row
    return dict(boxes=boxes, matches=result)


def edge_strength(y):
    # Fixed cross-sections in the 960x768 input. Each value is a mean strip difference.
    x = np.arange(335, 388)
    board = np.rint(np.interp(x, [335, 345, 355, 365, 375, 387], [492, 488, 483, 476, 470, 461])).astype(int)
    above = y[board + np.arange(-6, -2)[:, None], x]
    below = y[board + np.arange(2, 6)[:, None], x]
    x = np.arange(415, 546)
    wire = np.rint(692.8 - 0.0011*(x-482)**2).astype(int)
    ridge = y[wire + np.arange(-9, -5)[:, None], x]
    center = y[wire + np.arange(-2, 2)[:, None], x]
    return dict(board_dn=float(above.mean() - below.mean()), wire_dn=float(ridge.mean() - center.mean()))


def floor_metrics(y, cb, cr):
    # Filter within each patch, so no cable/board energy bleeds into blotch statistics.
    def patches(ch):
        return np.stack([ch[t:t+64, x:x+64] for x, t in PATCHES])

    def blotch(z):
        # 9 and 45 pixel means remove the large illumination gradient and pixel grain.
        return cv2.blur(z, (9, 9)) - cv2.blur(z, (45, 45))

    luma = patches(y)
    averages = luma.mean((1, 2))
    sy = np.array([blotch(z).std() for z in luma])
    sc = np.mean([[blotch(z).std() for z in patches(ch)] for ch in (cb, cr)], axis=0)
    hf = [bands(z)["high"].std() for z in luma]
    return dict(
        **levels(crop(y, FLOOR)), **edge_strength(y), flat=levels(luma),
        y_blotch=float(sy.mean()), chroma_blotch=float(sc.mean()), y_grain=float(np.mean(hf)),
        y_blotch_pct=float(100*(sy / averages).mean()),
        chroma_blotch_pct=float(100*(sc / averages).mean()),
        patch_y_blotch=sy.tolist(), patch_chroma_blotch=sc.tolist(),
    )


def wall_means():
    # Raw camera Y, separate from evaluation input video3 frame 5. Include 20px halo.
    data = np.memmap(LAB, dtype=np.uint8, mode="r", shape=(192, 1080, 1920, 2))
    x0, y0, x1, y1 = WALL
    h, w = y1 - y0 + 40, x1 - x0 + 40
    chunk = data[64:192, 2*(y0-20):2*(y1+20), 2*(x0-20):2*(x1+20), 0]
    return chunk.reshape(2, 64, h, 2, w, 2).mean((1, 3, 5), dtype=np.float32)


def wall_metrics(images):
    a, b = wall_means()
    ref = (a+b) / 2
    inside = np.s_[20:-20, 20:-20]
    # Suppress the two indicator lights and their immediate surroundings.
    support = (cv2.dilate(ref, np.ones((13, 13), np.uint8)) < 25)[inside]
    x0, y0, x1, y1 = WALL
    block = 16

    def grid(z):
        return z[:, 7:-7].reshape(10, block, 20, block).mean((1, 3)).ravel()

    ok = grid(support) >= 0.8

    def means(z):
        return grid(z[inside]*support)[ok] / grid(support)[ok]

    def pairs(z):
        return z[:, None] - z[None, :]

    da, db = pairs(means(a)), pairs(means(b))
    margin = np.minimum(abs(da), abs(db))
    stable = np.triu((da*db > 0) & (margin >= 1) & (margin > abs(da-db)), 1)
    if not stable.any():
        raise ValueError("No stable pairs for wall order")
    anchors = means(ref)
    lo, hi = np.percentile(anchors, [20, 80])
    first, second, avg = bands(a), bands(b), bands(ref)
    stats = dict(support_pixels=int(support.sum()), blocks=int(ok.sum()), pairs=int(stable.sum()),
                 reference=levels(ref[inside]), repeatability={
                     k: projection(first[k][inside][support], second[k][inside][support]) for k in avg})
    for name, (y, _, _) in images.items():
        patch = y[y0-20:y1+20, x0-20:x1+20]
        block_y = means(patch)
        v = dict(**levels(patch[inside]), **{
            k: projection(z[inside][support], avg[k][inside][support]) for k, z in bands(patch).items()})
        v["order"] = dict(
            inversion_pct=float(100*((pairs(block_y)*da)[stable] <= 0).mean()),
            block_ncc=projection(block_y, anchors)["ncc"],
            dark_y=float(block_y[anchors <= lo].mean()), light_y=float(block_y[anchors >= hi].mean()),
        )
        stats[name] = v
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Print the three prior methods without writing results")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = (OLD if args.baseline else NEW) / "frames"
    methods = ["input", "stage4", "retrained"] + ([] if args.baseline else ["shadow"])
    garage = {m: channels(folder / GARAGE / f"{m}.png") for m in methods}
    wall = {m: channels(folder / "extreme3" / f"{m}.png") for m in methods}
    if not np.array_equal(garage["input"][0], channels(ET / f"{GARAGE}.png", resize=True)[0]):
        raise ValueError("ET source differs from the frame used for evaluation")
    result = dict(
        protocol=dict(
            source="Saved RGB PNGs, 8-bit BT.601 Y, Cb and Cr. Coordinates are half-open xyxy.",
            floor=GARAGE, floor_xyxy=FLOOR, flat_xy=PATCHES, flat_side=64,
            smoothness="On 13 non-overlapping bare-floor patches: average spatial std of 9x9 minus 45x45 box-filtered images, per-patch mean Y normalization for percentages. Includes real surface texture. Grain uses high-pass Y.",
            structure="Board and cable mean strip differences (DN). Neighboring shots 2-8 seconds away have moving content. No temporal ground truth on the garage floor.",
            wall="extreme3, frame 5. Raw video3 Y means 64-127 and 128-191. Both are disjoint from the input. Their mean is the texture reference, not a clean target.",
            wall_xyxy=WALL, levels="Unmasked Y percentiles, dark_pct is Y <= 20.",
            bands="High = Y minus Gaussian sigma 1.2; mid = Gaussian sigma 1.2 minus sigma 5. Wall texture/order exclude pixels within 6px of any mean Y >= 25.",
            projection="Covariance divided by reference std (aligned_dn), then by signal std for NCC. Residual can include unrelated texture as well as noise.",
            order="16x16 blocks with >=80% support. Require same ordering in both references, gap >=1 DN in both and greater than gap variation. Output ties count as inversions. Anchors use the bottom/top fifth by reference brightness.",
        ),
        neighbor=neighbor_check(garage["input"][0]),
        floor={m: floor_metrics(*v) for m, v in garage.items()},
        wall=wall_metrics(wall),
    )
    report = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if not args.baseline:
        (NEW / "roi.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
