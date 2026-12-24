"""TensorRT with a single CUDA worker. The pair is always built from the same burst."""

import ctypes as ct
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
NIGHT = Path.home() / "lijing_validation_20261218/val_20261218_001053_15s2"
MOTION = Path.home() / "lijing_lowlight_orin_v25/lab_test_live/video0_lab_test.yuyv"
BYTES = 1920 * 1080 * 2
MODELS = {"D-640": 640, "Sharp-640": 640, "D": 1920, "Sharp": 1920}


class Model:
    def __init__(self, key):
        w = MODELS[key]
        self.lib = d = ct.CDLL(str(BASE / "engine.so"))
        d.live_open.argtypes = [ct.c_char_p, ct.c_int]
        d.live_open.restype = ct.c_void_p
        d.live_error.argtypes = []
        d.live_error.restype = ct.c_char_p
        d.live_close.argtypes = [ct.c_void_p]
        d.live_close.restype = None
        d.live_run.argtypes = [
            ct.c_void_p,
            ct.POINTER(ct.c_char_p),
            ct.c_void_p,
            ct.c_int,
        ]
        d.live_run.restype = ct.c_float
        self.image = np.empty((w * 9 // 16, w * 2, 3), np.uint8)
        self.ptr = d.live_open(bytes(BASE / "models" / (key + ".engine")), w)
        if not self.ptr:
            raise RuntimeError(d.live_error().decode())
        self.key = key

    def close(self):
        if self.ptr:
            self.lib.live_close(self.ptr)
            self.ptr = None

    def predict(self, frames, direct=False):
        if not self.ptr or len(frames) != 5 or any(len(f) != BYTES for f in frames):
            raise ValueError("Expected five full YUYV frames")
        ptrs = (ct.c_char_p * 5)(*frames)
        median = self.lib.live_run(self.ptr, ptrs, self.image.ctypes.data, direct)
        if median < 0:
            raise RuntimeError(self.lib.live_error().decode())
        return self.image, median
