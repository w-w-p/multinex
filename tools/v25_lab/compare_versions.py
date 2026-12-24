"""Compare six archived models on identical, aligned 8-frame Lijing inputs."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from train import DATA, ROOT, SNAP, infer_pad32, load_model
from validate import flat_dark_mask, metrics, slat_contrast_dn, to_y

BASE = ROOT / 'video_outputs/v25_lijing_lab'
DEST = BASE / 'comparison'
DATASET = DATA / 'val'
WEIGHTS = [
    ('v2', 'V2-C16', 'v2_c16', 'v2', 16),
    ('fb', 'FB-Real C16', 'F_realbank_latest', 'v2', 16),
    ('kd', 'KD-v2 C16', 'KD_v2_c16', 'v2', 16),
    ('v23', 'V23-C48', 'v23_c48', 'v23', 48),
    ('v24', 'V24-C24', 'v24_c24', 'v24', 24)
]
LABELS = {'dark':'暗光输入', **{key:label for key,label,*_ in WEIGHTS},
          'v25':'V25 Lab', 'gt':'GT 开灯参考'}
ORDER = [0, 4, 9, 2, 1, 3, 5, 6, 7, 8, 10, 11]


def read(path):
    a = cv2.imread(str(path))
    if a is None:
        raise FileNotFoundError(path)
    assert a.shape == (540, 960, 3)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype('float32')


def write(path, x):
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 255
    if not cv2.imwrite(str(path), np.rint(x[:, :, ::-1]).astype('uint8')):
        raise IOError(path)


@torch.inference_mode()
def main():
    names = sorted(f.stem for f in (DATASET/'gt').glob('*.png'))
    assert len(names) == 12
    assert [names[i] for i in ORDER[:3]] == [
        'office_02__pos01_20261212_194653_v0', 'pos04_20261212_190612_v0', 'pos10_20261212_192724_v1']
    models = {key:load_model(SNAP/(file+'.pth'), arch, ch, 'cpu')
              for key, _, file, arch, ch in WEIGHTS}
    rows, scenes = [], []
    for i, idx in enumerate(ORDER, 1):
        pid = names[idx]
        src = BASE/'outputs/trt/aligned'/pid
        folder = DEST/'images'/f'{i:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        scenes.append({'id':f'{i:02d}', 'pid':pid})
        x = read(DATASET/'dark_mfnr'/(pid+'_8f.png'))
        gt = read(DATASET/'gt'/(pid+'.png'))
        valid = cv2.imread(str(DATASET/'mask'/(pid+'.png')), 0) > 127
        flat = flat_dark_mask(read(DATASET/'dark_mfnr'/(pid+'_64f.png')), gt, valid)
        assert np.array_equal(read(src/'input.png'), x)
        v25 = np.load(src/'fp.npy')
        assert np.array_equal(read(src/'output.png'), np.rint(v25))
        write(folder/'gt.png',gt)
        write(folder/'dark.png',x)
        for key in list(models)+['v25']:
            pred = v25 if key=='v25' else infer_pad32(models[key], x, 'cpu')
            stats = metrics(pred, gt, valid, flat, i==1)
            assert all(np.isfinite(list(stats.values())))
            write(folder/(key+'.png'), pred)
            rows.append(dict(scene=f'{i:02d}', pid=pid, model=LABELS[key], tag=key,
                             device='Orin TRT FP16' if key=='v25' else 'PyTorch CPU FP32',
                             **stats, gt_y=float(to_y(gt)[valid].mean()),
                             gt_slats=float(slat_contrast_dn(gt,gt,(70,267,104,332))) if i==1 else ''))
        print(f'{i:02d}',pid,flush=True)
    with (DEST/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for group, n in [('featured',3),('all',12)]:
        summary[group]={}
        for key in list(models)+['v25']:
            selected=[s for s in rows if s['tag']==key and int(s['scene'])<=n]
            assert len(selected)==n
            summary[group][key]={k:round(float(np.mean([s[k] for s in selected])),6)
                                 for k in ['psnr','ssim','flat_std','flat_band','hp_ncc','avg_y','gt_y']}
    info=dict(scenes=scenes, labels=LABELS, checkpoints={key:file+'.pth' for key,_,file,*_ in WEIGHTS},
              v25_source='outputs/trt/aligned/<pid>/fp.npy', summary=summary)
    (DEST/'index.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(summary['featured']))


if __name__ == '__main__':
    main()
