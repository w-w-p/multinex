"""Bundle all 96 PNGs as pixel-verified, lossless WebP in a self-contained HTML file."""
from pathlib import Path
import base64
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

here=Path(__file__).resolve().parent
folder=here.parents[1]/'video_outputs/v25_lijing_lab/comparison'
info=json.loads((folder/'index.json').read_text())
info['stats']={r['scene']+'-'+r['tag']:[round(float(r[k]),4) for k in ('ssim','hp_ncc','flat_band')]
               for r in csv.DictReader((folder/'metrics.csv').open(encoding='utf-8-sig'))}
cv2.setNumThreads(1)


def encode(path):
    a=cv2.imread(str(path))
    assert a.shape==(540,960,3), path
    ok, content=cv2.imencode('.webp',a,[cv2.IMWRITE_WEBP_QUALITY,101])
    if not ok or not np.array_equal(a,cv2.imdecode(content,cv2.IMREAD_COLOR)):
        raise RuntimeError('Lossless check failed for '+str(path))
    token=path.parent.name+'-'+path.stem
    return '<script type="application/octet-stream" id="asset-'+token+'">'+base64.b64encode(content).decode('ascii')+'</script>\n'


def build():
    template=(here/'compare_viewer.html').read_text()
    prefix,suffix=template.replace('__JSON__',json.dumps(info,ensure_ascii=False)).split('<!--ASSETS-->')
    out=folder/'Multinex_viewer.html'
    with out.open('w',encoding='utf-8') as f:
        f.write(prefix)
        f.write((Path(sys.argv[1])/'assets.txt').read_text())
        f.write(suffix)
    print(out,out.stat().st_size)


if __name__=='__main__':
    bundle=Path(sys.argv[1])/'assets.txt'
    if '--reuse' not in sys.argv:
        paths=[folder/'images'/scene['id']/(key+'.png') for scene in info['scenes'] for key in info['labels']]
        assert len(paths)==96
        with ThreadPoolExecutor(4) as pool,bundle.open('w') as f:
            f.writelines(pool.map(encode,paths))
    if '--encode-only' not in sys.argv:
        build()
