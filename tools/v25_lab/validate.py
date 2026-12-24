"""Same-input 540p evaluation using existing Lijing masks and frozen base predictions."""
from pathlib import Path
import argparse
import csv
import json
import math

import cv2
import numpy as np
import torch

from train import DATA, OUT, ROOT, Fusion
from eval_lijing_stage1_stage2 import hp_ncc, slat_contrast_dn, flat_dark_mask, to_y, hp_y, ssim_gray


def metrics(pred,gt,valid,flat,slats):
    y=to_y(pred)
    mse=np.mean((pred[valid]-gt[valid])**2)
    # Band-pass in flat areas with a margin around edges. At 540p, pixels are the reference unit.
    low=cv2.GaussianBlur(y-to_y(gt),(0,0),4)
    band=low-cv2.GaussianBlur(low,(0,0),13)
    inner=cv2.erode(flat.astype('uint8'),np.ones((9,9),'uint8')).astype(bool)
    d=dict(psnr=10*math.log10(255**2/mse),ssim=ssim_gray(pred,gt,valid),hp_ncc=hp_ncc(pred,gt,valid),
           flat_std=float(hp_y(pred)[flat].std()),flat_band=float(np.sqrt((band[inner]**2).mean())),
           avg_y=float(y[valid].mean()))
    if slats:d['slats']=float(slat_contrast_dn(pred,gt,(70,267,104,332)))
    return d


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--model',type=Path,default=OUT/'head.pth')
    p.add_argument('--dest',default=ROOT/'video_outputs/v25_lijing_lab',type=Path)
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    net=Fusion()
    ck=torch.load(args.model,map_location='cpu',weights_only=True)
    net.load_state_dict(ck['head'])
    net.eval()
    results={}
    rows=[]
    for variant in ['8f','f00','4f']:
        by_frame={}
        for f in sorted(args.cache.glob('val_*_'+variant+'.npz')):
            key=f.name[4:-(5+len(variant))]
            assert key not in ck['ids']
            with np.load(f) as z:
                raw,b,c,gt=[z[k].astype('float32') for k in ('raw','v23','v24','gt')]
                valid=z['mask']>127
            ref=cv2.imread(str(DATA/f'val/dark_mfnr/{key}_64f.png'))[:,:,::-1].astype('float32')
            flat=flat_dark_mask(ref,gt,valid)
            def tensor(img):
                return torch.from_numpy(img).permute(2,0,1)[None]/255
            a=net(tensor(raw),tensor(b),tensor(c))[0].permute(1,2,0).numpy()*255
            for model,pr in [('V23',b),('V24',c),('V25',a)]:
                q=metrics(pr,gt,valid,flat,key.endswith('194653_v0'))
                by_frame.setdefault(model,[]).append(q)
                rows.append(dict(pid=key,frames=variant,model=model,**q))
            if variant=='8f' and (key.endswith('194653_v0') or key.endswith('190612_v0') or key.endswith('194653_v2')):
                np.savez(args.cache/(key+'_preview.npz'),raw=raw,v23=b,v24=c,v25=a,gt=gt)
        results[variant]={}
        for model,items in by_frame.items():
            assert len(items)==12
            vals={k:round(float(np.mean([item[k] for item in items if k in item])),5) for k in items[0]}
            results[variant][model]=vals
            print(variant,model,vals,flush=True)
    (args.dest/'validation.json').write_text(json.dumps(results,indent=2))
    with (args.dest/'validation.csv').open('w',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
