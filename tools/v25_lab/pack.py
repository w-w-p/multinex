"""Prepare unmodified YUYV bursts and the exact 540p benchmark inputs."""
from pathlib import Path
import argparse
import tarfile
import hashlib
import io

root = Path(__file__).resolve().parents[2]
data = root / 'datasets/lijing_0lc009b2_pairs_20261214/val'
p = argparse.ArgumentParser()
p.add_argument('destination', type=Path)
p.add_argument('--recordings', type=Path, default=root / '../../../data/night_pairs')
args = p.parse_args()
keys = sorted(f.stem for f in (data/'gt').glob('*.png'))
assert len(keys) == 12
args.destination.mkdir(exist_ok=True, parents=True)
for tag, n in [('aligned',0), ('on',1), ('off',8)]:
    with tarfile.open(args.destination/(tag+'.tar'), 'w') as bundle:
        checks = []
        for key in keys:
            take, cam = key.rsplit('_v', 1)
            if n:
                src = args.recordings / (take.replace('__','/')+'_'+tag) / ('video'+cam+'.yuyv')
                with src.open('rb') as f:
                    blob = f.read(1920*1080*2*n)
                assert len(blob) == 1920*1080*2*n, src
                ext = '.yuyv'
            else:
                blob = (data/'dark_mfnr'/(key+'_8f.png')).read_bytes()
                ext = '.png'
            name = 'replay/'+tag+'/'+key+ext
            checks.append(hashlib.sha256(blob).hexdigest()+'  '+name)
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            bundle.addfile(info, io.BytesIO(blob))
        txt = ('\n'.join(checks)+'\n').encode()
        info = tarfile.TarInfo('replay/'+tag+'.sha256')
        info.size = len(txt)
        bundle.addfile(info, io.BytesIO(txt))
    print(tag,'ok',flush=True)
