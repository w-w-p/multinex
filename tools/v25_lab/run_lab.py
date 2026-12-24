"""Run on the Jetson. Operate on short real YUYV captures, or exact validation PNGs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from infer_orin_lijing import TensorRTRunner, pad_to_mult32, yuv422_to_rgb_bt601_full

cv2.setNumThreads(2)
SIZE = 1920*1080*2


def decode(frame):
    rgb = yuv422_to_rgb_bt601_full(frame, 1920, 1080)
    return cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA)


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def strength(rgb):
    # These thresholds are lab-specific, in full-range 8-bit BT.601 units.
    h, w = rgb.shape[:2]
    mid = float(np.median(luma(rgb)[h//10:h-h//10, w//10:w-w//10]))
    t = min(1., max(0., (70-mid)/35))
    return mid, t*t*(3-2*t)


def combine(frames):
    """For near-static scenes. Suppress history where local luma changed."""
    result = frames[-1].copy()
    weight = np.ones(result.shape[:2], 'float32')
    current = cv2.blur(luma(result), (5, 5))
    for prev in frames[:-1]:
        delta = cv2.absdiff(cv2.blur(luma(prev), (5, 5)), current)
        delta = cv2.dilate(delta, np.ones((5, 5), 'uint8'))
        w = np.clip((8-delta)/5, 0, 1)
        result += prev*w[..., None]
        weight += w
    return result/weight[..., None], float(weight.mean())


def save(path, rgb):
    data = np.rint(np.clip(rgb, 0, 255)).astype('uint8')[:, :, ::-1]
    if not cv2.imwrite(str(path), data):
        raise IOError(str(path))


def sources(replay, captures):
    for take in captures:
        manifest = json.loads((take/'manifest.json').read_text())
        if not manifest['valid']:
            raise ValueError('Invalid capture: '+str(take))
        for meta in manifest['cameras']:
            if not meta['valid'] or meta['format']['fourcc'] != 'YUYV':
                raise ValueError(meta)
            path = take/(Path(meta['device']).name+'.yuyv')
            if path.stat().st_size != meta['frames']*SIZE:
                raise ValueError(path)
            yield take.name, path
    if replay:
        for group in ['off', 'on', 'aligned']:
            files = sorted((replay/group).glob('*.png' if group == 'aligned' else '*.yuyv'))
            if len(files) != 12:
                raise ValueError('Expected 12 files in '+group)
            for path in files:
                yield group, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine', default='models/v25_fp16.engine')
    p.add_argument('--replay', type=Path)
    p.add_argument('--captures', type=Path, nargs='*', default=[])
    p.add_argument('--out', default=Path('outputs/test'), type=Path)
    p.add_argument('--preview-only', action='store_true', help='Validate decoding without loading TRT')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner = None
    if not args.preview_only:
        runner = TensorRTRunner(args.engine)
        for i in range(3):
            runner.infer(np.full((544, 960, 3), 18, dtype='float32'))
    rows = []
    for group, path in sources(args.replay, args.captures):
        dest = args.out/group/path.stem
        dest.mkdir(exist_ok=True, parents=True)
        aligned = group == 'aligned'
        if aligned:
            raw = cv2.imread(str(path))[:, :, ::-1].astype('float32')
            history = []
        else:
            if path.stat().st_size % SIZE:
                raise ValueError(path)
            frames = np.memmap(str(path), dtype='uint8', mode='r').reshape(-1, SIZE)
            raw = decode(frames[-1])
            history = frames[-8:-1]
        mid, alpha = strength(raw)
        if alpha > 0 and len(history):
            x, used = combine([decode(a) for a in history]+[raw])
            x = alpha*x+(1-alpha)*raw
        else:
            x, used = raw, 8. if aligned else 1.
        record = dict(group=group, key=path.stem, median_y=mid, weight=alpha,
                      frames_used_mean=used, input_y=float(luma(raw).mean()))
        save(dest/'input.png', raw)
        if args.preview_only:
            if len(history) and alpha > 0:
                save(dest/'fused.png', x)
        else:
            # Measure the unprotected result even when daylight bypass applies.
            pad, h, w = pad_to_mult32(x)
            if pad.shape != (544, 960, 3):
                raise ValueError(pad.shape)
            start = perf_counter()
            bare = runner.infer(pad)[:h, :w]
            ms = 1000*(perf_counter()-start)
            if not np.isfinite(bare).all():
                raise ValueError('Nonfinite result for '+str(path))
            auto = alpha*bare+(1-alpha)*raw
            record.update(runner_ms=ms, bare_y=float(luma(bare).mean()),
                          output_y=float(luma(auto).mean()), bare_mae=float(np.abs(bare-raw).mean()),
                          auto_mae=float(np.abs(auto-raw).mean()))
            save(dest/'output.png', auto)
            if alpha < 1:
                save(dest/'unprotected.png', bare)
            if aligned:
                np.save(str(dest/'fp.npy'), bare)
            if alpha > 0 and len(history):
                save(dest/'fused.png', x)
                save(dest/'single.png', runner.infer(pad_to_mult32(raw)[0])[:h, :w])
        print(group, path.stem, 'median %.1f, weight %.2f, input %.1f, output %.1f' %
              (mid, alpha, record['input_y'], record.get('output_y', -1)), flush=True)
        rows.append(record)
    if not rows:
        p.error('pass --replay or --captures')
    (args.out/'measurements.json').write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
