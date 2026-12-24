"""Replay pre-encoded SID data only. No camera or live-service changes."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from infer_orin_v25 import TensorRTRunner


def run(tag):
    folder = Path(tag)
    sample = "10082_encoded_A.npy" if tag == "A" else "10082_encoded.npy"
    inp = np.load(sample).astype(np.float32)
    ref = np.load(folder / "reference.npy")[0:3].astype(np.float32)
    runner = TensorRTRunner(str(folder / "burst.engine"))
    assert tuple(inp.shape) == tuple(runner.in_shape)
    img = inp[0].transpose(1, 2, 0) * 255.0
    res, _ = runner._exec_raw(img)
    pred = res["output"][:1080]
    assert np.isfinite(pred).all()
    diff = np.abs(pred - ref.transpose(1, 2, 0)) * 255.0
    cv2.imwrite(
        str(folder / "orin.png"),
        np.rint(np.clip(pred, 0, 1)[:, :, ::-1] * 255.0).astype(np.uint8),
    )
    # Input already on device. Synchronize each request for per-frame latency.
    context = runner.context
    stream = runner.stream
    ptr = [int(runner.d_in.value)] + [int(o[4].value) for o in runner.outputs]
    times = []
    for i in range(40):
        begin = time.perf_counter()
        if runner.use_v3:
            ok = context.execute_async_v3(stream_handle=int(stream.value))
        else:
            ok = context.execute_async_v2(bindings=ptr, stream_handle=int(stream.value))
        if not ok:
            raise RuntimeError("inference failed")
        runner.cudart.sync_stream(stream)
        if i >= 10:
            times.append((time.perf_counter() - begin) * 1000)
    stats = dict(
        name=tag,
        shape=list(inp.shape),
        scene="10082",
        engine_bytes=(folder / "burst.engine").stat().st_size,
        mae_dn=float(diff.mean()),
        p99_dn=float(np.percentile(diff, 99)),
        max_dn=float(diff.max()),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        ms=times,
    )
    (folder / "orin.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
