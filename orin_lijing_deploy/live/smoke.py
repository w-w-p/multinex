import time
import cv2
import sys
from backend import Model, NIGHT, BYTES, BASE, MODELS

cv2.setNumThreads(2)


def check(key):
    with (NIGHT / "video0.yuyv").open("rb") as f:
        data = [f.read(BYTES) for _ in range(5)]
    model = Model(key)
    try:
        t = []
        for i in range(9):
            tic = time.perf_counter()
            pair, median = model.predict(data)
            t.append(round(1000 * (time.perf_counter() - tic), 1))
        w = pair.shape[1] // 2
        print(
            key,
            median,
            t,
            "Y",
            cv2.cvtColor(pair[:, :w], cv2.COLOR_BGR2GRAY).mean(),
            cv2.cvtColor(pair[:, w:], cv2.COLOR_BGR2GRAY).mean(),
            flush=True,
        )
        assert cv2.imwrite(str(BASE / (key + "_smoke.png")), pair)
        model.predict(data, True)
        assert cv2.imwrite(str(BASE / (key + "_direct.png")), pair[:, w:])
    finally:
        model.close()


if __name__ == "__main__":
    for key in sys.argv[1:] or MODELS:
        check(key)
