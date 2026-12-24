#!/usr/bin/env python3
"""Record the existing single-plane YUYV streams on a Linux Jetson (Python 3.6+).

Each take gets a new directory containing a manifest and, per camera, one packed
YUYV file and a CSV with the driver sequence, timestamp and byte offsets.
Four-camera takes also save preview.png, a full-resolution 2x2 contact sheet
of the first saved frames in --devices order (left to right, then top to bottom).
The preview uses FFmpeg and the Lijing BT.601 full-range display conversion.
Set the lighting and let exposure and white balance settle before starting.
"""
import argparse
import csv
import ctypes as ct
import datetime
import errno
import fcntl
import json
import mmap
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager


# Native Linux videodev2.h ABI (single-planar capture, MMAP, ARM64/x86_64).
U32 = ct.c_uint32
CAPTURE = 1
MMAP = 1
BUF_ERROR = 0x40


class PixelFormat(ct.Structure):
    _fields_ = [(k, U32) for k in (
        "width", "height", "pixelformat", "field", "bytesperline", "sizeimage",
        "colorspace", "priv", "flags", "ycbcr_enc", "quantization", "xfer_func")]


class FormatUnion(ct.Union):
    _fields_ = [("pix", PixelFormat), ("raw", ct.c_uint8 * 200), ("alignment", ct.c_void_p)]


class Format(ct.Structure):
    _fields_ = [("type", U32), ("fmt", FormatUnion)]


class StreamParams(ct.Structure):
    _fields_ = [("type", U32), ("capability", U32), ("capturemode", U32),
                ("numerator", U32), ("denominator", U32), ("remaining", ct.c_uint8 * 184)]


class RequestBuffers(ct.Structure):
    _fields_ = [("count", U32), ("type", U32), ("memory", U32), ("reserved", U32 * 2)]


class Timeval(ct.Structure):
    _fields_ = [("sec", ct.c_long), ("usec", ct.c_long)]


class Memory(ct.Union):
    _fields_ = [("offset", U32), ("userptr", ct.c_ulong)]


class Buffer(ct.Structure):
    _fields_ = [("index", U32), ("type", U32), ("bytesused", U32), ("flags", U32),
                ("field", U32), ("timestamp", Timeval), ("timecode", ct.c_uint8 * 16),
                ("sequence", U32), ("memory", U32), ("m", Memory),
                ("length", U32), ("reserved2", U32), ("request_fd", ct.c_int32)]


def ioctl(fd, number, value, direction=3):
    request = (direction << 30) | (ct.sizeof(value) << 16) | (ord("V") << 8) | number
    fcntl.ioctl(fd, request, value, True)


def current_format(fd):
    fmt = Format(type=CAPTURE)
    fmt.fmt.pix.priv = 0xFEEDCAFE  # V4L2_PIX_FMT_PRIV_MAGIC for extended format fields
    ioctl(fd, 4, fmt)  # VIDIOC_G_FMT
    pix = fmt.fmt.pix
    meta = {k: getattr(pix, k) for k, _ in PixelFormat._fields_}
    meta["fourcc"] = pix.pixelformat.to_bytes(4, "little").decode("ascii", "replace")
    meta["timeperframe"] = None
    params = StreamParams(type=CAPTURE)
    try:
        ioctl(fd, 21, params)  # VIDIOC_G_PARM is optional on capture drivers
    except OSError as err:
        if err.errno not in (errno.EINVAL, errno.ENOTTY):
            raise
    else:
        if params.numerator and params.denominator:
            meta["timeperframe"] = [params.numerator, params.denominator]
    return meta


@contextmanager
def stream(device, meta):
    """No S_FMT, S_PARM, S_CTRL or subdevice writes. STREAMON owns this handle only."""
    with ExitStack() as cleanup:
        fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        cleanup.callback(os.close, fd)
        meta.update(current_format(fd))
        w, h, stride = meta["width"], meta["height"], meta["bytesperline"]
        if meta["fourcc"] != "YUYV" or not w or w % 2 or not h or stride < 2 * w:
            raise ValueError("Expected active packed YUYV with a valid stride, got {}".format(meta))
        if meta["sizeimage"] < stride * h:
            raise ValueError("sizeimage is smaller than bytesperline x height")
        req = RequestBuffers(count=6, type=CAPTURE, memory=MMAP)
        ioctl(fd, 8, req)  # VIDIOC_REQBUFS
        if req.count < 2:
            raise ValueError("Driver supplied fewer than two streaming buffers")
        maps = []
        for idx in range(req.count):
            buf = Buffer(index=idx, type=CAPTURE, memory=MMAP)
            ioctl(fd, 9, buf)  # VIDIOC_QUERYBUF
            mem = mmap.mmap(fd, buf.length, flags=mmap.MAP_SHARED,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE, offset=buf.m.offset)
            maps.append(mem)
            cleanup.callback(mem.close)
            ioctl(fd, 15, buf)  # VIDIOC_QBUF
        ioctl(fd, 18, ct.c_int(CAPTURE), 1)  # VIDIOC_STREAMON
        cleanup.callback(ioctl, fd, 19, ct.c_int(CAPTURE), 1)  # VIDIOC_STREAMOFF
        poll = select.poll()
        poll.register(fd, select.POLLIN)

        @contextmanager
        def dequeue(timeout):
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not poll.poll(max(1, int(remaining * 1000))):
                    raise TimeoutError("No V4L2 frame within {:.1f}s".format(timeout))
                buf = Buffer(type=CAPTURE, memory=MMAP)
                try:
                    ioctl(fd, 17, buf)  # VIDIOC_DQBUF
                    break
                except BlockingIOError:
                    continue
            if buf.index >= len(maps):
                raise ValueError("Invalid driver buffer index {}".format(buf.index))
            try:
                with memoryview(maps[buf.index]) as payload:
                    yield buf, payload
            finally:
                ioctl(fd, 15, buf)

        yield dequeue


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    with pending.open("w") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)


def save_preview(take, cameras):
    cell_w = max(cam["format"]["width"] for cam in cameras)
    cell_h = max(cam["format"]["height"] for cam in cameras)
    width, height = 2 * cell_w, 2 * cell_h
    # Full-range YUYV black fills any unused part of a tile.
    mosaic = bytearray(b"\x00\x80\x00\x80") * (width * height // 2)
    for index, cam in enumerate(cameras):
        fmt = cam["format"]
        row_bytes = 2 * fmt["width"]
        x = (index % 2) * cell_w
        y = (index // 2) * cell_h
        raw = take / (Path(cam["device"]).name + ".yuyv")
        with raw.open("rb") as f:
            for row in range(fmt["height"]):
                data = f.read(fmt["bytesperline"])
                if len(data) != fmt["bytesperline"]:
                    raise ValueError("Incomplete first frame in {}".format(raw))
                start = 2 * ((y + row) * width + x)
                mosaic[start:start + row_bytes] = data[:row_bytes]

    output = take / "preview.png"
    pending = take / "preview.tmp.png"
    try:
        command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo",
                   "-pixel_format", "yuyv422", "-video_size", "{}x{}".format(width, height),
                   "-i", "pipe:0", "-frames:v", "1", "-vf",
                   "scale=in_color_matrix=bt601:in_range=full:out_range=full:flags=neighbor+full_chroma_int",
                   "-pix_fmt", "rgb24", "-c:v", "png", "-threads", "1", "-update", "1", str(pending)]
        proc = subprocess.run(command, input=mosaic, stderr=subprocess.PIPE)
        if proc.returncode:
            raise RuntimeError("FFmpeg: " + proc.stderr.decode(errors="replace").strip())
        pending.replace(output)
    finally:
        if pending.exists():
            pending.unlink()
    return output.name


def record_camera(take, device, args, stopped):
    base = Path(device).name
    raw = take / (base + ".yuyv")
    meta = {}
    stats = dict(device=device, format=meta, frames=0, written_bytes=0, dropped_frames=0,
                 invalid_frames=0, valid=False, errors=[], started_utc=utc_now())
    first_ts = last_seq = last_ts = None
    max_gap_us = 0
    try:
        with (take / (base + ".csv")).open("x", newline="", buffering=1) as f:
            log = csv.writer(f)
            log.writerow(["frame", "v4l2_sequence", "v4l2_timestamp_us", "timestamp_type_bits",
                          "timestamp_source_bits", "flags", "offset", "bytesused", "written", "issues"])
            with stream(device, meta) as dequeue, raw.open("xb") as dst:
                for idx in range(-args.warmup_frames, args.frames):
                    if stopped.is_set():
                        raise InterruptedError("Recording interrupted")
                    with dequeue(args.timeout) as (buf, payload):
                        if idx < 0:
                            continue
                        seq = buf.sequence
                        ts = buf.timestamp.sec * 1000000 + buf.timestamp.usec
                        issues = []
                        if last_seq is not None:
                            delta = (seq - last_seq) & 0xFFFFFFFF
                            if delta != 1:
                                issues.append("sequence_discontinuity")
                                if 1 < delta < 0x80000000:
                                    stats["dropped_frames"] += delta - 1
                        if ts <= 0 or (last_ts is not None and ts <= last_ts):
                            issues.append("timestamp_nonmonotonic_or_zero")
                        if first_ts is None:
                            first_ts = ts
                        if last_ts is not None:
                            gap = ts - last_ts
                            max_gap_us = max(gap, max_gap_us)
                            period = meta["timeperframe"]
                            if period and gap > 1.8e6 * period[0] / period[1]:
                                issues.append("timestamp_gap_over_1.8_periods")
                        last_seq, last_ts = seq, ts
                        if buf.flags & BUF_ERROR:
                            issues.append("driver_error")
                        minimum = meta["bytesperline"] * meta["height"]
                        if not minimum <= buf.bytesused <= min(len(payload), meta["sizeimage"]):
                            issues.append("invalid_bytesused")
                        offset = dst.tell()
                        written = dst.write(payload[:buf.bytesused])
                        if written != buf.bytesused:
                            issues.append("short_write")
                        log.writerow([idx, seq, ts, buf.flags & 0xE000, buf.flags & 0x70000,
                                      buf.flags, offset, buf.bytesused, written, "|".join(issues)])
                        stats["frames"] += 1
                        stats["written_bytes"] += written
                        stats["invalid_frames"] += int(bool(issues))
                dst.flush()
                os.fsync(dst.fileno())
    except Exception as err:
        stats["errors"].append("{}: {}".format(type(err).__name__, err))
    if stats["frames"] != args.frames:
        stats["errors"].append("Expected {} frames, received {}".format(args.frames, stats["frames"]))
    size = raw.stat().st_size if raw.exists() else 0
    if size != stats["written_bytes"]:
        stats["errors"].append("File size differs from sum of frame byte counts")
    fps = None
    if stats["frames"] > 1 and last_ts > first_ts:
        fps = (stats["frames"] - 1) * 1000000.0 / (last_ts - first_ts)
    stats.update(file_bytes=size, observed_fps=fps, max_timestamp_gap_us=max_gap_us,
                 valid=not stats["errors"] and stats["invalid_frames"] == 0, finished_utc=utc_now())
    try:
        save_json(take / (base + ".json"), stats)
    except OSError as err:
        stats["valid"] = False
        stats["errors"].append("Cannot save camera metadata: {}".format(err))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="Output parent directory (prefer local fast storage)")
    parser.add_argument("--take", required=True, help="New directory name, e.g. pos01_off")
    parser.add_argument("--condition", required=True, help="lights_on, lights_off, gray, darkcap, or other label")
    parser.add_argument("--devices", nargs="+", default=["0", "1", "2", "3"],
                        help="e.g. 0 1 2 3 or /dev/video0,/dev/video1")
    parser.add_argument("--frames", type=int, required=True, help="Frames saved per camera after warm-up")
    parser.add_argument("--warmup-frames", type=int, default=30, help="Initial frames discarded per camera (default 30)")
    parser.add_argument("--timeout", type=float, default=3.0, help="Maximum wait per frame, seconds (default 3)")
    args = parser.parse_args(argv)
    if args.take in ("", ".", "..") or args.take != Path(args.take).name:
        parser.error("--take must be a single directory name")
    if args.frames < 1 or args.warmup_frames < 0 or not 0 < args.timeout < 86400:
        parser.error("invalid --frames, --warmup-frames or --timeout")
    devices = []
    for token in ",".join(args.devices).split(","):
        match = re.fullmatch(r"(?:/dev/video)?([0-9]+)", token)
        if not match:
            parser.error("expected numeric camera index or /dev/videoN, got " + token)
        device = "/dev/video{}".format(int(match.group(1)))
        if device in devices:
            parser.error("duplicate camera " + device)
        devices.append(device)
    take = args.out / args.take
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        take.mkdir()
    except FileExistsError:
        parser.error("take already exists: " + str(take))
    result = dict(status="recording", valid=False, take=args.take, condition=args.condition,
                  devices=devices, requested_frames=args.frames, warmup_frames=args.warmup_frames,
                  frame_timeout_s=args.timeout, hardware_sync_verified=False,
                  free_bytes_at_start=shutil.disk_usage(str(take)).free, started_utc=utc_now())
    save_json(take / "manifest.json", result)
    print("Capturing {} settled frames per camera after discarding {} warm-up frames. "
          "Independent streams; hardware synchronization is unverified.".format(args.frames, args.warmup_frames),
          flush=True)
    stopped = threading.Event()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [pool.submit(record_camera, take, device, args, stopped) for device in devices]
        try:
            cameras = [job.result() for job in jobs]
        except KeyboardInterrupt:
            stopped.set()
            cameras = [job.result() for job in jobs]
    valid = not stopped.is_set() and all(cam["valid"] for cam in cameras)
    status = "complete" if valid else "invalid"
    if valid and len(cameras) == 4:
        try:
            result["preview"] = save_preview(take, cameras)
            print("Saved {}".format(take / result["preview"]))
        except (OSError, ValueError, RuntimeError) as err:
            status, valid = "preview_failed", False
            result["preview_error"] = str(err)
            print("Cannot save preview.png: {}".format(err), file=sys.stderr)
    result.update(cameras=cameras, valid=valid, status=status, finished_utc=utc_now())
    save_json(take / "manifest.json", result)
    for cam in cameras:
        print("{}: {} frames, {} dropped, {} invalid, {}".format(
            cam["device"], cam["frames"], cam["dropped_frames"], cam["invalid_frames"],
            "OK" if cam["valid"] else "; ".join(cam["errors"]) or "see frame CSV"))
    print("{}: {}".format(result["status"], take))
    return 0 if valid else 1


if __name__ == "__main__":
    sys.exit(main())
