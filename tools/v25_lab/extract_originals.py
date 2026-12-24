"""Copy single native frames and provide full-range PNG decodes for visual inspection."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
from lijing_0lc009b2.prepare_night_pairs import yuyv_to_rgb_bt601_full

LAB = ROOT/'video_outputs/v25_lijing_lab'
SOURCE = Path(os.environ.get('MULTINEX_DATA_ROOT', ROOT/'../../../data'))/'night_pairs'
W,H = 1920,1080
N = W*H*2


def extract(scene, light, k, src, dest):
    key = scene['id']
    take, cam = scene['pid'].rsplit('_v',1)
    rel = Path(take.replace('__','/')+'_'+light)/('video'+cam+'.yuyv')
    path = src/rel
    cap = json.loads(path.with_suffix('.json').read_text())
    fmt = cap['format']
    assert cap['valid'] and cap['frames'] > k and cap['invalid_frames']==0
    assert (fmt['fourcc'],fmt['width'],fmt['height'],fmt['bytesperline'],fmt['sizeimage']) == ('YUYV',W,H,W*2,N)
    assert path.stat().st_size == cap['frames']*N
    with path.with_suffix('.csv').open() as fd:
        index = next(r for r in csv.DictReader(fd) if int(r['frame'])==k)
    assert not index['issues'] and int(index['offset'])==k*N
    assert int(index['bytesused']) == int(index['written']) == N
    with path.open('rb') as fd:
        fd.seek(k*N)
        buf = fd.read(N)
    assert len(buf)==N
    stem = dest/f'{key}_{light}_f{k:02d}'
    binary, png = stem.with_suffix('.yuyv'),stem.with_suffix('.png')
    binary.write_bytes(buf)
    assert binary.read_bytes()==buf
    rgb = yuyv_to_rgb_bt601_full(np.frombuffer(buf,dtype=np.uint8),W,H)
    bgr = np.ascontiguousarray(np.rint(rgb[:,:,::-1]).astype('uint8'))
    if not cv2.imwrite(str(png), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise IOError(png)
    assert np.array_equal(cv2.imread(str(png)), bgr)
    print(stem.name, path.name, 'OK', flush=True)
    return dict(scene=key,light=light,source=rel.as_posix(),frame_index=k,
                sequence=index['v4l2_sequence'],timestamp_us=index['v4l2_timestamp_us'],
                byte_offset=k*N,size=N,width=W,height=H,format='YUYV',yuyv=binary.name,
                sha256=hashlib.sha256(buf).hexdigest(),png=png.name)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=SOURCE)
    ap.add_argument('--out',type=Path,default=LAB/'original_1080p')
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    scenes=json.loads((LAB/'comparison/index.json').read_text())['scenes']
    assert len(scenes)==len({i['pid'] for i in scenes})==12
    cv2.setNumThreads(2)
    # The Orin replay used frames 0..7. Its unenhanced image was frame 7.
    rows=[extract(item,mode,k,args.source,out) for mode,k in [('off',7),('on',0)]
          for item in scenes]
    with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as fd:
        writer=csv.DictWriter(fd, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'readme.txt').write_text(
        '每个视角取一帧关灯画面和一帧开灯画面，编号与六版模型对比页相同。\n'
        'off_f07 为关灯序列的第 8 帧单帧，on_f00 为同机位开灯序列的第 1 帧。帧号从 0 开始。\n'
        'YUYV 文件是相机输出的原始字节，每帧 1920×1080，YUYV 4:2:2，8 位，4,147,200 字节。'
        '相机内部可能已做 ISP 处理。这里没有 Bayer RAW 数据。\n'
        'PNG 按项目使用的 BT.601 全范围将单帧解码为 RGB 并保存，不缩放、不配准、不叠帧、不降噪、不提亮。\n'
        '建议使用 100% 原始比例查看噪点。frames.csv 含源文件、字节偏移、帧序号和 YUYV 的 SHA-256。\n',
        encoding='utf-8')
    for kind in ['png','yuyv']:
        archive=out/('frames_1080p_'+kind+'.zip')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED if kind=='png' else zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for name in ['frames.csv','readme.txt']+[r[kind] for r in rows]:
                z.write(out/name,arcname=name)
        with zipfile.ZipFile(archive) as z:
            assert len(z.namelist())==26 and z.testzip() is None
        print(archive,archive.stat().st_size,flush=True)


if __name__=='__main__':
    main()
