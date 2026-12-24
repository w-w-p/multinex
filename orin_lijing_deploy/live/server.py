"""One Orin, one active source. Browser requests consume only the latest synchronized pair."""

import argparse
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass
import errno
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import os
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time
from urllib.parse import urlsplit, parse_qs

import cv2

from backend import BASE, BYTES, MODELS, Model, NIGHT, MOTION
from capture_lijing_avm import stream, BUF_ERROR

clock = time.monotonic
IDLE_SECONDS = 8
HTML = BASE / "index.html"


@dataclass(frozen=True)
class Choice:
    source: str = "live"
    camera: int = 0
    model: str = "D-640"
    direct: bool = False

    def __post_init__(self):
        if (
            self.source not in ("live", "night", "motion")
            or type(self.camera) is not int
            or self.camera not in range(4)
        ):
            raise ValueError("Invalid source")
        if self.source == "motion" and self.camera != 0:
            raise ValueError("Motion recording is on video0")
        if self.model not in MODELS or type(self.direct) is not bool:
            raise ValueError("Invalid model or rendering policy")

    def file(self):
        if self.source == "motion":
            return MOTION
        return NIGHT / ("video%d.yuyv" % self.camera)


def camera_users():
    """Best effort, only after EBUSY. Open handles are hints, not ownership proof."""
    devices = {"/dev/video%d" % n: n for n in range(4)}
    names = {}
    try:
        pids = subprocess.run(
            ["fuser", *devices],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=1,
            check=False,
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return names
    for pid in set(pids):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        proc = Path("/proc") / str(int(pid))
        try:
            name = (proc / "comm").read_text(errors="replace").strip()
            for fd in (proc / "fd").iterdir():
                try:
                    path = os.readlink(fd)
                except OSError:
                    continue
                if path in devices:
                    names[devices[path]] = name
        except OSError:
            continue
    return names


class Capture:
    """Read at sensor speed. Drop old windows under load, never sample five spaced frames."""

    def __init__(self, choice):
        self.choice = choice
        self.stop = threading.Event()
        self.cv = threading.Condition()
        self.burst = None
        self.error = None
        self.discontinuities = 0
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(3)

    def _run(self):
        try:
            if self.choice.source == "live":
                self._camera()
            else:
                self._file()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def _publish(self, number, stamp, frames, rate):
        with self.cv:
            self.burst = (number, stamp, tuple(frames), rate, self.discontinuities)
            self.cv.notify_all()

    def _camera(self):
        recent = deque(maxlen=5)
        stamps = deque(maxlen=31)
        fmt = {}
        last = None
        with stream("/dev/video%d" % self.choice.camera, fmt) as get:
            if (fmt["width"], fmt["height"], fmt["bytesperline"], fmt["fourcc"]) != (
                1920,
                1080,
                3840,
                "YUYV",
            ):
                raise ValueError("Camera requires 1920x1080 packed YUYV")
            while not self.stop.is_set():
                with get(1.8) as (buf, mem):
                    stamp = buf.timestamp.sec + buf.timestamp.usec * 1e-6
                    bad = bool(buf.flags & BUF_ERROR) or buf.bytesused != BYTES
                    if (
                        bad
                        or (
                            last is not None
                            and ((buf.sequence - last) & 0xFFFFFFFF) != 1
                        )
                        or (stamps and not 0.015 < stamp - stamps[-1] < 0.051)
                    ):
                        recent.clear()
                        stamps.clear()
                        self.discontinuities += 1
                    last = buf.sequence
                    if bad:
                        continue
                    stamps.append(stamp)
                    recent.append(bytes(mem[:BYTES]))
                if len(recent) == 5:
                    # Some drivers supply non-monotonic-clock timestamps. Fall back to arrival.
                    now = clock()
                    self._publish(
                        last,
                        stamp if 0 <= now - stamp < 5 else now,
                        recent,
                        (len(stamps) - 1) / (stamp - stamps[0]),
                    )

    def _file(self):
        path = self.choice.file()
        size = path.stat().st_size
        if size % BYTES or size < 5 * BYTES:
            raise ValueError("Expected at least five complete YUYV frames")
        count = size // BYTES
        with path.open("rb") as f:
            while not self.stop.is_set():
                # Reset history on wrap, never mix the last four frames with frame zero.
                recent = deque(maxlen=5)
                f.seek(0)
                begin = clock()
                for j in range(count):
                    if self.stop.wait(max(0, begin + j / 30 - clock())):
                        return
                    data = f.read(BYTES)
                    if len(data) != BYTES:
                        raise IOError("Short YUYV read")
                    recent.append(data)
                    if len(recent) == 5:
                        self._publish(j, clock(), recent, 30.0)

    def latest(self, previous):
        with self.cv:
            ok = self.cv.wait_for(
                lambda: self.error or (self.burst and self.burst[1] != previous),
                timeout=3,
            )
            if not ok:
                raise TimeoutError("No five consecutive frames")
            if self.error:
                raise self.error
            return self.burst


class Manager:
    def __init__(self):
        self.cv = threading.Condition()
        self.choice = Choice()
        self.epoch = 1
        self.users_until = 0
        self.status = "idle"
        self.detail = ""
        self.holders = {}
        self.packet = None
        self.seq = 0
        self.recent = deque(maxlen=8)
        self.frozen = None
        self.still = None
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def info(self):
        with self.cv:
            return dict(
                choice=asdict(self.choice),
                epoch=self.epoch,
                state=self.status,
                detail=self.detail,
                holders=self.holders,
                models=[
                    key
                    for key in MODELS
                    if (BASE / "models" / (key + ".engine")).is_file()
                ],
                night=[i for i in range(4) if (NIGHT / ("video%d.yuyv" % i)).is_file()],
                motion=MOTION.is_file(),
                sequence=self.seq,
            )

    def select(self, choice):
        if not (BASE / "models" / (choice.model + ".engine")).is_file():
            raise ValueError("Model is not built")
        if choice.source != "live" and not choice.file().is_file():
            raise ValueError("Recording unavailable")
        with self.cv:
            if choice != self.choice or self.status in ("error", "busy"):
                self.choice = choice
                self.epoch += 1
                self.packet = None
                self.status = "loading"
                self.detail = ""
                self.holders = {}
            self.cv.notify_all()
        return self.info()

    def read(self, after, epoch):
        with self.cv:
            self.users_until = clock() + IDLE_SECONDS
            self.cv.notify_all()
            self.cv.wait_for(
                lambda: self.epoch != epoch
                or self.status in ("error", "busy")
                or (self.packet and self.seq > after),
                timeout=2,
            )
            if epoch == self.epoch and self.packet and self.seq > after:
                return self.packet

    def inspect(self, seq, cfg):
        """Pin the requested burst, never silently substitute a later one."""
        with self.cv:
            now = clock()
            item = next((x for x in self.recent if x[0]["seq"] == seq), None)
            if self.frozen and self.frozen[0] > now and self.frozen[1][0]["seq"] == seq:
                item = self.frozen[1]
            if item is None:
                raise LookupError
            origin = item[0]["choice"]
            if (cfg.source, cfg.camera) != (origin["source"], origin["camera"]):
                raise ValueError
            if self.still is not None:
                raise RuntimeError("Busy")
            self.frozen = (now + 180, item)
            future = Future()
            self.still = (cfg, item, future)
            self.cv.notify_all()
        return future.result(timeout=12)

    @staticmethod
    def _render_still(active, job):
        cfg, (metadata, burst), future = job
        model = active
        try:
            if not active or active.key != cfg.model:
                model = Model(cfg.model)
            start = clock()
            pair, median = model.predict(burst, cfg.direct)
            elapsed = 1000 * (clock() - start)
            meta = dict(
                metadata,
                choice=asdict(cfg),
                median=round(median, 1),
                compute_ms=round(elapsed, 1),
                passthrough=median >= 82 and not cfg.direct,
            )
            # The active engine reuses its output buffer on the next frame.
            future.set_result((meta, pair.copy()))
        except Exception as exc:
            logging.exception("Still rendering failed")
            future.set_exception(RuntimeError(str(exc)))
        finally:
            if model is not None and model is not active:
                model.close()

    def _worker(self):
        model = src = None
        previous = None
        times = deque(maxlen=25)
        observed = None
        try:
            while True:
                with self.cv:
                    if not self.running:
                        break
                    if self.frozen and self.frozen[0] <= clock():
                        self.frozen = None
                    job = self.still
                    self.still = None
                    idle = clock() >= self.users_until
                    cfg = self.choice
                    version = self.epoch
                if job:
                    self._render_still(model, job)
                    job = None
                    continue
                if idle:
                    if src:
                        src.close()
                    src = None
                    frames = None
                    previous = None
                    times.clear()
                    with self.cv:
                        self.recent.clear()
                        if self.epoch == version:
                            self.packet = None
                            self.status = "idle"
                            self.detail = ""
                            self.holders = {}
                        self.cv.wait_for(
                            lambda: not self.running
                            or self.still
                            or clock() < self.users_until,
                            timeout=30,
                        )
                    if clock() >= self.users_until and model:
                        model.close()
                        model = None
                    continue
                try:
                    if observed != version:
                        times.clear()
                        observed = version
                    if src and (src.choice.source, src.choice.camera) != (
                        cfg.source,
                        cfg.camera,
                    ):
                        src.close()
                        previous = src = None
                    if not src:
                        src = Capture(cfg)
                    # Don't deserialize a TensorRT engine every time a busy camera is retried.
                    number, previous, frames, rate, gaps = src.latest(previous)
                    if not model or model.key != cfg.model:
                        if model:
                            model.close()
                        model = None
                        model = Model(cfg.model)
                        number, previous, frames, rate, gaps = src.latest(None)
                    start = clock()
                    pair, median = model.predict(frames, cfg.direct)
                    done = clock()
                    ok, jpg = cv2.imencode(".jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise RuntimeError("JPEG encode failed")
                    now = clock()
                    times.append(now)
                    with self.cv:
                        if version != self.epoch:
                            continue
                        self.seq += 1
                        m = dict(
                            choice=asdict(cfg),
                            epoch=version,
                            seq=self.seq,
                            frame=number,
                            fps=round((len(times) - 1) / (times[-1] - times[0]), 2)
                            if len(times) > 1
                            else 0,
                            source_fps=round(rate, 2),
                            latency_ms=round(1000 * (now - previous), 1),
                            compute_ms=round(1000 * (done - start), 1),
                            gaps=gaps,
                            median=round(median, 1),
                            passthrough=median >= 82 and not cfg.direct,
                        )
                        self.packet = (m, jpg.tobytes())
                        self.recent.append((m, frames))
                        self.status = "playing"
                        self.detail = ""
                        self.holders = {}
                        self.cv.notify_all()
                except Exception as exc:
                    busy = (
                        cfg.source == "live"
                        and isinstance(exc, OSError)
                        and exc.errno == errno.EBUSY
                    )
                    if not busy:
                        logging.exception("Frame generation failed")
                    if src:
                        src.close()
                    previous = src = None
                    times.clear()
                    if model:
                        model.close()
                    model = None
                    holders = camera_users() if busy else {}
                    with self.cv:
                        if version == self.epoch:
                            if busy and self.status != "busy":
                                logging.warning(
                                    "video%d busy, open handles: %s",
                                    cfg.camera,
                                    holders,
                                )
                            self.status = "busy" if busy else "error"
                            self.holders = holders
                            self.detail = (
                                f"video{cfg.camera} 正被 {holders.get(cfg.camera, '其他程序')} 使用"
                                if busy
                                else str(exc)[:260]
                            )
                            self.packet = None
                            self.cv.notify_all()
                            self.cv.wait_for(
                                lambda: not self.running or version != self.epoch,
                                timeout=3,
                            )
        finally:
            if src:
                src.close()
            if model:
                model.close()

    def shutdown(self):
        with self.cv:
            self.running = False
            self.cv.notify_all()
        self.thread.join(12)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_request(self, *args):
        pass

    def respond(self, code, data, kind="application/json", meta=None):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if meta:
            self.send_header("X-Frame", json.dumps(meta, separators=(",", ":")))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        token = self.headers.get("Authorization", "")
        if hmac.compare_digest(token.encode(), self.server.bearer):
            return True
        self.close_connection = True
        self.respond(401, dict(error="Access key required"))
        return False

    def do_GET(self):
        parts = urlsplit(self.path)
        if parts.path == "/":
            return self.respond(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if not self.authorized():
            return
        mgr = self.server.mgr
        if parts.path == "/api/info":
            return self.respond(200, mgr.info())
        if parts.path != "/api/frame":
            return self.respond(404, {})
        try:
            p = parse_qs(parts.query, max_num_fields=3)
            after = int(p.get("after", ["0"])[0])
            epoch = int(p.get("epoch", [mgr.info()["epoch"]])[0])
        except ValueError:
            return self.respond(400, {})
        packet = mgr.read(after, epoch)
        if not packet:
            return self.respond(202, mgr.info())
        meta, jpg = packet
        return self.respond(200, jpg, "image/jpeg", meta)

    def do_POST(self):
        self.close_connection = True
        if not self.authorized():
            return
        if self.path not in ("/api/select", "/api/still"):
            return self.respond(404, {})
        try:
            count = int(self.headers.get("Content-Length", 0))
            if (
                not 0 < count <= 1024
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError
            data = json.loads(self.rfile.read(count))
            if self.path == "/api/still" and isinstance(data, dict):
                seq = data.pop("seq", None)
                if type(seq) is not int or seq < 1:
                    raise ValueError
            if not isinstance(data, dict) or set(data) != {
                "camera",
                "model",
                "source",
                "direct",
            }:
                raise ValueError
            cfg = Choice(**data)
            if self.path == "/api/still":
                meta, pair = self.server.mgr.inspect(seq, cfg)
                ok, png = cv2.imencode(".png", pair, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise RuntimeError("PNG failure")
                return self.respond(200, png.tobytes(), "image/png", meta)
            info = self.server.mgr.select(cfg)
        except LookupError:
            return self.respond(409, dict(error="Expired burst"))
        except (RuntimeError, FutureTimeout):
            return self.respond(503, dict(error="Busy"))
        except (ValueError, TypeError, RecursionError):
            return self.respond(400, dict(error="Unavailable source or model"))
        return self.respond(200, info)


class Server(ThreadingHTTPServer):
    def handle_error(self, request, address):
        import sys

        if issubclass(sys.exc_info()[0], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, address)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    key = BASE / ".key"
    if not key.exists():
        with os.fdopen(
            os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as out:
            out.write(secrets.token_urlsafe(20))
    value = key.read_text().strip()
    if len(value) < 20 or key.stat().st_mode & 0o077:
        raise ValueError("Invalid key or unsafe key permissions")
    with Server((args.host, args.port), Handler) as server:
        server.bearer = ("Bearer " + value).encode("ascii")
        server.mgr = Manager()
        signal.signal(
            signal.SIGTERM,
            lambda *_: threading.Thread(target=server.shutdown, daemon=True).start(),
        )
        print("Multinex viewer listening on", server.server_address, flush=True)
        try:
            server.serve_forever()
        finally:
            server.mgr.shutdown()


if __name__ == "__main__":
    main()
