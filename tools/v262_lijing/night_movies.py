"""Synchronized viewing copies. All metrics come from uncompressed arrays."""

from pathlib import Path
import os
import subprocess
import json
import concurrent.futures

ROOT = Path("video_outputs/lijing_night_20261218")
SRC = Path("datasets/lijing_0lc009b2_validation_20261218")
FONT = os.getenv("LAB_FONT", "/tmp/sid262_font.otf")


def render(paths, labels, dest, gpu=0):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "2"]
    graph = ""
    for n, (p, label) in enumerate(zip(paths, labels)):
        raw = p.suffix == ".yuyv"
        if raw:
            cmd += [
                "-f",
                "rawvideo",
                "-pixel_format",
                "yuyv422",
                "-video_size",
                "1920x1080",
                "-framerate",
                "30",
                "-skip_initial_bytes",
                str(4 * 4147200),
            ]
        cmd += ["-threads", "2", "-i", str(p)]
        filt = "scale=960:540:flags=lanczos"
        if raw:
            # Accurate rounding avoids a dark bias on the packed YUYV input tile.
            filt += "+accurate_rnd+full_chroma_int:in_color_matrix=bt601:in_range=full:out_range=tv:out_color_matrix=bt709"
        graph += f"[{n}:v]{filt},format=yuv420p,setsar=1,drawtext=fontfile={FONT}:text='{label}':x=21:y=18:fontsize=24:fontcolor=white:box=1:boxcolor=0x101C26@0.85:boxborderw=10[p{n}];"
    graph += (
        "[p0][p1][p2][p3]xstack=inputs=4:layout=0_0|960_0|0_540|960_540:shortest=1[o]"
    )
    cmd += [
        "-filter_complex",
        graph,
        "-map",
        "[o]",
        "-an",
        "-c:v",
        "h264_nvenc",
        "-gpu",
        str(gpu),
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "15",
        "-b:v",
        "0",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    subprocess.run(cmd, check=True)
    print(dest, flush=True)


def comparison(i):
    d = ROOT / "450" / f"video{i}"
    meta = json.loads((d / "done.json").read_text())
    paths = [
        SRC / meta["take"] / f"video{i}.yuyv",
        d / "D.mp4",
        d / "Sharp.mp4",
        d / "rolling64.mp4",
    ]
    render(
        paths,
        [
            f"CAM {i}    相机原图",
            "V26.2 D     五帧",
            "V26.2 Sharp     五帧",
            "滚动平均     最多 64 帧  +  提亮去偏色",
        ],
        d / "compare.mp4",
        i % 2,
    )


if __name__ == "__main__":
    assert Path(FONT).is_file()
    with concurrent.futures.ThreadPoolExecutor(2) as executor:
        list(executor.map(comparison, range(4)))
    render(
        [ROOT / "450" / f"video{i}" / "D.mp4" for i in range(4)],
        [f"CAM {i}    V26.2 D" for i in range(4)],
        ROOT / "four_D.mp4",
    )
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "2"]
    for i in [0, 1, 2, 3]:
        args += [
            "-threads",
            "2",
            "-ss",
            "3",
            "-t",
            "4",
            "-i",
            str(ROOT / "450" / f"video{i}" / "compare.mp4"),
        ]
    args += [
        "-filter_complex",
        "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[o]",
        "-map",
        "[o]",
        "-an",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-rc",
        "vbr",
        "-cq",
        "13",
        "-b:v",
        "0",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
        str(ROOT / "watch.mp4"),
    ]
    subprocess.run(args, check=True)
    print("done", flush=True)
