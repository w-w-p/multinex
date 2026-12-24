from pathlib import Path
import subprocess as sp
import json
import numpy as np
import cv2

cv2.setNumThreads(1)
root = Path("video_outputs/lijing_night_20261218")
checks = {}
files = list(sorted(root.rglob("*.mp4")))
print(len(files), flush=True)
assert len(files) == 26
for p in files:
    total = 480 if p.name == "watch.mp4" else 60 if "64" in p.parts else 446
    r = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_frames,codec_name",
                "-of",
                "json",
                str(p),
            ]
        )
    )["streams"][0]
    assert (
        r["r_frame_rate"] == "30/1"
        and r["width"] == 1920
        and r["height"] == 1080
        and int(r["nb_frames"]) == total
        and r["codec_name"] == "h264"
    ), (p, r)
    checks[str(p.relative_to(root))] = r
print("all stream headers OK")
for i in range(4):
    p = root / "450" / f"video{i}"
    cap = cv2.VideoCapture(str(p / "compare.mp4"))
    ok, fr = cap.read()
    assert ok
    v = []
    for j, tag in enumerate(["single", "D", "Sharp", "mean5_lit"]):
        got = fr[j // 2 * 540 : (j // 2 + 1) * 540, j % 2 * 960 : (j % 2 + 1) * 960]
        ref = cv2.resize(
            cv2.imread(str(p / (tag + ".png"))),
            (960, 540),
            interpolation=cv2.INTER_AREA,
        )
        diff = np.abs(
            cv2.cvtColor(got, cv2.COLOR_BGR2GRAY)[90:].astype("f")
            - cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)[90:]
        ).mean()
        v.append(round(float(diff), 2))
    cap.release()
    print("keyframe", i, v, flush=True)
    assert max(v) < 2.8, v
for p in files:
    sp.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(p),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
(root / "verified.json").write_text(json.dumps(checks, indent=2))
print("all decoded", flush=True)
