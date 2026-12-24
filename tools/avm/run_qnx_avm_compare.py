#!/usr/bin/env python3
"""
Run all 4 SA8255P QNX models on front (168 frames) and back (2817 frames),
and generate original + 5-way side-by-side comparison videos and keyframe sheets.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import cv2
import numpy as np

ADB_SERIAL = "192.168.2.13:5555"
QNX_HOST = "root@192.168.1.1"
QNX_SCI_DIR = "/data/wp/sci"
QNX_WORK_DIR = "/log/avm_work"
OUT_ROOT = "/wwp/5090_remote/data/wwp/project/sa8255/multinex/video_outputs/avm_261130_qnx_compare"

MODELS = [
    ("sci_a16w16", "SCI A16W16 (Baseline)", "sci_lowlight_960x768_sa8255_ctx.bin"),
    ("mnx240_a8w8", "Multinex-240 A8W8 *", "multinex_quarter240_a8w8_ctx.bin"),
    ("mnx240_a16w8", "Multinex-240 A16W8", "multinex_quarter240_a16w8_ctx.bin"),
    ("mnx320_a8w8", "Multinex-320 A8W8", "multinex_third320_a8w8_ctx.bin"),
]

DATASETS = {
    "front": "/wwp/5090_remote/data/wwp/data/captured_avm_data_261130/front",
    "back": "/wwp/5090_remote/data/wwp/data/captured_avm_data_v1_261130/back",
}

BATCH_SIZE = 400
FPS = 10


def adb_qnx_cmd(qnx_shell_cmd, stdin_data=None, capture=True):
    ssh_opts = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
    cmd = ["adb", "-s", ADB_SERIAL, "shell", f"ssh {ssh_opts} {QNX_HOST} '{qnx_shell_cmd}'"]
    if capture:
        res = subprocess.run(cmd, input=stdin_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(
                f"QNX command failed (rc={res.returncode}): {qnx_shell_cmd}\n"
                f"STDOUT: {res.stdout.decode(errors='ignore')[-500:]}\n"
                f"STDERR: {res.stderr.decode(errors='ignore')[-500:]}"
            )
        return res.stdout
    else:
        subprocess.run(cmd, input=stdin_data, check=True)
        return b""


def deploy_qnx_batch_script():
    script = """#!/bin/sh
set -e
WORK_DIR="$1"
cd /data/wp/sci
r=/emmc/tpa/dms_iflytek/chery/lib
export LD_LIBRARY_PATH="/data/wp/sci:$r:/ifs/lib64:/ifs/usr/lib64:/ifs/lib64/dll:/mnt/lib64:/mnt/usr/lib64:/mnt/lib64/dll"
export CDSP_LIBRARY_PATH="$r;/dsplib/image/dsp/cdsp0"

run_one() {
    KEY="$1"
    CTX="$2"
    mkdir -p "$WORK_DIR/out/$KEY"
    T0=$(date +%s)
    ./sci_image_demo_qnx \\
        --ctx "/data/wp/sci/$CTX" \\
        --backend "$r/libQnnHtp.so" \\
        --system "$r/libQnnSystem.so" \\
        --input_dir "$WORK_DIR/in" \\
        --output_dir "$WORK_DIR/out/$KEY" \\
        --jpeg_quality 92 \\
        --threads 4 \\
        --neon > "$WORK_DIR/out/${KEY}.log" 2>&1
    T1=$(date +%s)
    echo "MODEL_DONE $KEY $((T1 - T0))"
}

run_one sci_a16w16 sci_lowlight_960x768_sa8255_ctx.bin
run_one mnx240_a8w8 multinex_quarter240_a8w8_ctx.bin
run_one mnx240_a16w8 multinex_quarter240_a16w8_ctx.bin
run_one mnx320_a8w8 multinex_third320_a8w8_ctx.bin
"""
    adb_qnx_cmd(
        f"cat > {QNX_SCI_DIR}/run_batch.sh && chmod 755 {QNX_SCI_DIR}/run_batch.sh",
        stdin_data=script.encode("utf-8"),
    )


def parse_avg_cpu_ms(log_text):
    m = re.search(r"avg\s+([0-9.]+)\s+ms/call", log_text)
    return float(m.group(1)) if m else None


def run_dataset_on_qnx(ds_name, src_dir):
    files = sorted(glob.glob(os.path.join(src_dir, "*.jpg")))
    if not files:
        raise RuntimeError(f"No jpg files in {src_dir}")

    frames_root = os.path.join(OUT_ROOT, f"{ds_name}_frames")
    for key, _, _ in MODELS:
        os.makedirs(os.path.join(frames_root, key), exist_ok=True)

    # Filter out frames already completed for all 4 models (resume support)
    pending = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        out_name = f"{stem}_enhanced.jpg"
        if all(os.path.isfile(os.path.join(frames_root, key, out_name)) for key, _, _ in MODELS):
            continue
        pending.append(p)

    print(f"[{ds_name}] Total frames: {len(files)}, pending on QNX: {len(pending)}", flush=True)
    stats = {key: {"wall_sec": 0.0, "frames": 0, "cpu_ms_samples": []} for key, _, _ in MODELS}

    total_batches = (len(pending) + BATCH_SIZE - 1) // BATCH_SIZE
    for bi in range(total_batches):
        batch = pending[bi * BATCH_SIZE : (bi + 1) * BATCH_SIZE]
        t_b0 = time.time()
        print(f"[{ds_name}] Batch {bi + 1}/{total_batches} ({len(batch)} frames): pushing to QNX...", flush=True)

        # Pack batch into tar in memory/temp file and stream to QNX
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
            tar_in_path = tf.name
        try:
            with tarfile.open(tar_in_path, "w") as tar:
                for p in batch:
                    tar.add(p, arcname=os.path.basename(p))
            with open(tar_in_path, "rb") as f:
                tar_bytes = f.read()
        finally:
            if os.path.exists(tar_in_path):
                os.remove(tar_in_path)

        # Push tar to Android /data/local/tmp then stream to QNX /log/avm_work/in
        android_in_tar = f"/data/local/tmp/avm_in_{ds_name}.tar"
        android_out_tar = f"/data/local/tmp/avm_out_{ds_name}.tar"
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
            tf.write(tar_bytes)
            local_in_tar = tf.name
        try:
            subprocess.run(["adb", "-s", ADB_SERIAL, "push", local_in_tar, android_in_tar],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            os.remove(local_in_tar)

        ssh_opts = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
        # Extract on QNX, run all 4 models, tar outputs back to Android /data/local/tmp
        remote_chain = (
            f"cat {android_in_tar} | ssh {ssh_opts} {QNX_HOST} "
            f"'rm -rf {QNX_WORK_DIR} && mkdir -p {QNX_WORK_DIR}/in {QNX_WORK_DIR}/out && tar -xf - -C {QNX_WORK_DIR}/in' && "
            f"ssh {ssh_opts} {QNX_HOST} '{QNX_SCI_DIR}/run_batch.sh {QNX_WORK_DIR}' && "
            f"ssh {ssh_opts} {QNX_HOST} 'tar -cf - -C {QNX_WORK_DIR}/out .' > {android_out_tar} && "
            f"ssh {ssh_opts} {QNX_HOST} 'rm -rf {QNX_WORK_DIR}' && "
            f"rm -f {android_in_tar}"
        )
        res = subprocess.run(["adb", "-s", ADB_SERIAL, "shell", remote_chain],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(
                f"Batch {bi+1} failed:\n{res.stdout.decode(errors='ignore')}\n{res.stderr.decode(errors='ignore')}"
            )

        out_stdout = res.stdout.decode(errors="ignore")
        for line in out_stdout.splitlines():
            if line.startswith("MODEL_DONE "):
                parts = line.split()
                if len(parts) == 3 and parts[1] in stats:
                    stats[parts[1]]["wall_sec"] += float(parts[2])
                    stats[parts[1]]["frames"] += len(batch)

        # Pull output tar from Android and extract locally
        with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
            local_out_tar = tf.name
        try:
            subprocess.run(["adb", "-s", ADB_SERIAL, "pull", android_out_tar, local_out_tar],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["adb", "-s", ADB_SERIAL, "shell", f"rm -f {android_out_tar}"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with tarfile.open(local_out_tar, "r") as tar:
                tar.extractall(frames_root)
        finally:
            if os.path.exists(local_out_tar):
                os.remove(local_out_tar)

        for key, _, _ in MODELS:
            log_path = os.path.join(frames_root, f"{key}.log")
            if os.path.isfile(log_path):
                with open(log_path, "r", errors="ignore") as lf:
                    cpu_ms = parse_avg_cpu_ms(lf.read())
                    if cpu_ms is not None:
                        stats[key]["cpu_ms_samples"].append(cpu_ms)

        elapsed = time.time() - t_b0
        print(f"[{ds_name}] Batch {bi + 1}/{total_batches} done in {elapsed:.1f}s.", flush=True)

    return files, frames_root, stats


def put_header(tile, title, color=(0, 255, 255)):
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (16, 20, 28), -1)
    cv2.putText(tile, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
    return tile


def build_info_panel(pw, ph, ds_name, idx, total, stem, stats, luma_means):
    panel = np.full((ph, pw, 3), (18, 22, 30), dtype=np.uint8)
    put_header(panel, f"SA8255P QNX Compare | {ds_name.upper()}", (120, 220, 255))
    y = 74
    lines = [
        (f"Frame: {idx + 1} / {total}  ({stem})", (230, 235, 245), 0.65),
        ("Resolution: 960x768 @ 10 FPS (QNX HTP)", (180, 195, 210), 0.58),
        ("", (0, 0, 0), 0.5),
        (f"Original Input       Y_mean: {luma_means.get('orig', 0):.1f}", (200, 200, 200), 0.58),
    ]
    for key, label, _ in MODELS:
        st = stats.get(key, {})
        avg_ms = (st["wall_sec"] * 1000.0 / st["frames"]) if st.get("frames", 0) > 0 else 0.0
        ym = luma_means.get(key, 0.0)
        color = (0, 255, 160) if "*" in label else (210, 225, 240)
        lines.append((f"{label[:20]:20s} Y:{ym:5.1f} | {avg_ms:4.1f}ms/f", color, 0.55))

    lines.append(("", (0, 0, 0), 0.5))
    lines.append(("Note: ms/f includes QNX JPEG I/O + HTP.", (140, 155, 170), 0.50))
    for txt, col, sc in lines:
        if txt:
            cv2.putText(panel, txt, (18, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
        y += 38
    return panel


def render_comparison_video(ds_name, files, frames_root, stats):
    pw, ph = 640, 512
    grid_w, grid_h = pw * 3, ph * 2
    out_mp4 = os.path.join(OUT_ROOT, f"{ds_name}_qnx_5way_compare.mp4")

    # Pipe raw BGR frames directly into ffmpeg libx264 for crisp, small, universal H.264 MP4
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{grid_w}x{grid_h}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "fast",
        out_mp4,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    n = len(files)
    key_indices = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    key_rows = []
    luma_acc = {"orig": 0.0, **{k: 0.0 for k, _, _ in MODELS}}
    valid_frames = 0

    for idx, orig_path in enumerate(files):
        stem = os.path.splitext(os.path.basename(orig_path))[0]
        orig = cv2.imread(orig_path)
        if orig is None:
            continue

        cur_luma = {"orig": float(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY).mean())}
        luma_acc["orig"] += cur_luma["orig"]

        tiles = [put_header(cv2.resize(orig, (pw, ph), interpolation=cv2.INTER_AREA),
                            f"Original Input ({stem})", (220, 220, 220))]

        for key, label, _ in MODELS:
            enh_path = os.path.join(frames_root, key, f"{stem}_enhanced.jpg")
            enh = cv2.imread(enh_path)
            if enh is None:
                enh = np.zeros_like(orig)
            cur_luma[key] = float(cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY).mean())
            luma_acc[key] += cur_luma[key]
            col = (0, 255, 160) if "*" in label else (0, 255, 255)
            tiles.append(put_header(cv2.resize(enh, (pw, ph), interpolation=cv2.INTER_AREA), label, col))

        info_tile = build_info_panel(pw, ph, ds_name, idx, n, stem, stats, cur_luma)
        top_row = np.hstack([tiles[0], tiles[1], tiles[2]])
        bot_row = np.hstack([tiles[3], tiles[4], info_tile])
        grid = np.vstack([top_row, bot_row])

        proc.stdin.write(grid.tobytes())
        valid_frames += 1

        if idx in key_indices:
            # 1x5 horizontal strip for keyframe sheet
            strip = np.hstack([
                cv2.resize(orig, (480, 384), interpolation=cv2.INTER_AREA),
                *[cv2.resize(cv2.imread(os.path.join(frames_root, k, f"{stem}_enhanced.jpg")),
                             (480, 384), interpolation=cv2.INTER_AREA) for k, _, _ in MODELS]
            ])
            key_rows.append((stem, strip))

        if (idx + 1) % 200 == 0 or idx + 1 == n:
            print(f"[{ds_name}] Encoded {idx + 1}/{n} comparison frames...", flush=True)

    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {out_mp4}: {err.decode(errors='ignore')[-500:]}")

    # Save keyframe comparison sheet
    if key_rows:
        hdr = np.full((40, 480 * 5, 3), (18, 22, 30), dtype=np.uint8)
        headers = ["Original Input"] + [lbl for _, lbl, _ in MODELS]
        for ci, htxt in enumerate(headers):
            cv2.putText(hdr, htxt, (ci * 480 + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)
        sheet = np.vstack([hdr] + [row for _, row in key_rows])
        sheet_path = os.path.join(OUT_ROOT, f"{ds_name}_keyframes_compare.jpg")
        cv2.imwrite(sheet_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])

    avg_luma = {k: round(v / max(valid_frames, 1), 2) for k, v in luma_acc.items()}
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"[{ds_name}] Comparison video ready: {out_mp4} ({sz_mb:.2f} MB)", flush=True)
    return {"video": out_mp4, "size_mb": round(sz_mb, 2), "frames": valid_frames, "avg_luma": avg_luma}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["front", "back"], choices=["front", "back"])
    args = parser.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    deploy_qnx_batch_script()

    summary_path = os.path.join(OUT_ROOT, "summary.json")
    summary = {}
    if os.path.isfile(summary_path):
        with open(summary_path, "r") as f:
            summary = json.load(f)

    for ds in args.datasets:
        files, frames_root, stats = run_dataset_on_qnx(ds, DATASETS[ds])
        res = render_comparison_video(ds, files, frames_root, stats)
        res["qnx_stats"] = stats
        summary[ds] = res
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print("ALL DONE:", json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
