"""Compare two inference scales on exactly the same native frames, gain and output grid."""

import cv2
import json
import numpy as np
import torch
import torch.nn.functional as F
from eval_scratch_d import (
    OUT,
    ROOT,
    burst,
    new_models,
    splits,
    tensor,
    data,
    y,
    hp,
    save,
    save_csv,
    measure,
)


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(2)
    net = new_models()["matched"]
    warp = json.loads(
        (ROOT / "video_outputs/isx031_static_check/registration.json").read_text()
    )
    rows = []
    for k in splits()["compare"]:
        f, gt, mask, ref = burst("native1080", k, warp)
        g = data.gain_rgb(f[-1])
        x = tensor(f * g) / 255
        d = OUT / "native1080" / k

        def shrink(img):
            return cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)

        # Fixed 540p comparison domain. Downsample the 1080p output before PNG export.
        ref = shrink(ref)
        gt = shrink(gt)
        m = cv2.erode(shrink(mask), np.ones((9, 9), "uint8")) > 127
        m[:18] = m[-18:] = False
        m[:, :18] = m[:, -18:] = False
        power = cv2.blur(hp(ref) ** 2, (11, 11))
        flat = m & (power <= np.median(power[m]))
        for tag, z in [("full_first", x), ("half_first", F.avg_pool2d(x, 2))]:
            h, w = z.shape[-2:]
            inp = F.pad(
                z.reshape(1, 15, h, w), (0, 0, 0, (-h) % 32), mode="replicate"
            ).contiguous(memory_format=torch.channels_last)
            pred = net(inp)[0][0, :, :h, :w].permute(1, 2, 0).cpu().numpy() * 255
            diff = 0.0
            if h == 1080:
                prev = cv2.imread(str(d / "matched.png"))[:, :, ::-1].astype("f")
                diff = np.abs(prev - np.rint(pred).clip(0, 255)).max()
                assert diff <= 1
                pred = shrink(pred)
            im = save(d / (tag + ".png"), pred)
            rec = measure("same_frames", k, tag, im, gt, m, ref, flat)
            rec["max_delta_replay"] = float(diff)
            rec["floor_ripple"] = (
                float(
                    (cv2.blur(y(im), (5, 5)) - cv2.blur(y(im), (35, 35)))[
                        350:470, 300:660
                    ].std()
                )
                if k.startswith("pos04_")
                else None
            )
            rows.append(rec)
            print(
                k,
                tag,
                round(rec["psnr"], 3),
                round(rec["patch_error"], 3),
                rec["floor_ripple"],
                flush=True,
            )
    save_csv(OUT / "scale.csv", rows)
    for tag in ("full_first", "half_first"):
        print(
            tag,
            {
                f: round(
                    float(
                        np.mean(
                            [
                                r[f]
                                for r in rows
                                if r["method"] == tag and r[f] is not None
                            ]
                        )
                    ),
                    4,
                )
                for f in list(rows[0])[3:]
            },
        )


if __name__ == "__main__":
    main()
