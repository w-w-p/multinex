"""Check real board outputs against identical ONNX inputs and the lab reference masks."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from validate import DATA, ROOT, OUT, metrics, flat_dark_mask, slat_contrast_dn


def read(path):
    a = cv2.imread(str(path))
    if a is None:
        raise FileNotFoundError(path)
    return a[:, :, ::-1].astype('float32')


def average(items):
    return {k: round(float(np.mean([s[k] for s in items if k in s])), 6)
            for k in set().union(*(s.keys() for s in items))
            if k not in ['group', 'key']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dest', type=Path, default=ROOT/'video_outputs/v25_lijing_lab')
    dest = p.parse_args().dest
    folder = dest/'outputs/trt'
    stats = json.loads((folder/'measurements.json').read_text())
    model = str(OUT/'v25_lab.onnx')
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sess = ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])
    report = {}
    results = []
    val = DATA/'val'
    for tag in ('sceneA', 'on', 'off', 'aligned'):
        cases = [row for row in stats if row['group'] == tag]
        assert len(cases) == (2 if tag == 'sceneA' else 12)
        for row in cases:
            key = row['key']
            case = folder/tag/key
            x, y = read(case/'input.png'), read(case/'output.png')
            if tag in ('sceneA', 'on'):
                assert row['weight'] == 0 and np.array_equal(x, y)
            else:
                assert row['weight'] == 1
            if tag != 'aligned':
                continue
            assert np.array_equal(x, read(val/'dark_mfnr'/(key+'_8f.png')))
            gt = read(val/'gt'/(key+'.png'))
            mask = cv2.imread(str(val/'mask'/(key+'.png')), 0)>127
            flat = flat_dark_mask(read(val/'dark_mfnr'/(key+'_64f.png')), gt, mask)
            img = cv2.copyMakeBorder(x,0,4,0,0,cv2.BORDER_REFLECT_101)
            ref = sess.run(None, {'input':np.ascontiguousarray(img.transpose(2,0,1)[None]/255)})[0]
            ref = ref[0,:,:540].transpose(1,2,0)*255
            raw = np.load(case/'fp.npy')
            assert np.isfinite(raw).all() and np.array_equal(np.rint(raw),y)
            diff = np.abs(ref-raw)
            slats = key.endswith('194653_v0')
            sample = dict(key=key, **metrics(raw, gt, mask, flat, slats),
                          onnx_mae=float(diff.mean()), onnx_p99=float(np.percentile(diff,99)))
            if slats:
                sample['ref_slats'] = float(slat_contrast_dn(gt,gt,(70,267,104,332)))
            results.append(sample)
        report[tag] = average(cases)
    report['trt_quality'] = average(results)
    report['trt_runner_median_ms'] = float(np.median([s['runner_ms'] for s in stats]))
    report['trt_runner_p95_ms'] = float(np.percentile([s['runner_ms'] for s in stats],95))
    report['trt_runner_samples'] = len(stats)
    (dest/'board_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (dest/'board_scores.csv').open('w', newline='') as fd:
        wr = csv.DictWriter(fd, fieldnames=sorted(set().union(*(s.keys() for s in results))))
        wr.writeheader()
        wr.writerows(results)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
