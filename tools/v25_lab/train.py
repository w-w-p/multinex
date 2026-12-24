"""V25 Lab. Train a spatial fusion head on frozen V23/V24 predictions, no validation frames."""
import argparse
import copy
import csv
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_lijing_val import load_model, infer_pad32

DATA = ROOT / 'datasets/lijing_0lc009b2_pairs_20261214'
SNAP = ROOT / 'pretrained_weights/avm'
OUT = ROOT / 'experiments/v25_lab'
cv2.setNumThreads(1)


def bases():
    return [load_model(str(SNAP/(name+'.pth')), arch, ch, 'cpu').eval()
            for name,arch,ch in [('v23_c48','v23',48), ('v24_c24','v24',24)]]


def cache_pairs(dest):
    dest.mkdir(exist_ok=True,parents=True)
    models=bases()
    for split in ['train','val']:
        folder=DATA/split
        for gt in sorted((folder/'gt').glob('*.png')):
            for frame in ['8f','4f','f00']:
                path=dest/f'{split}_{gt.stem}_{frame}.npz'
                if path.exists():
                    continue
                kind='dark_1f' if frame=='f00' else 'dark_mfnr'
                raw=cv2.imread(str(folder/kind/f'{gt.stem}_{frame}.png'))[...,::-1].astype('float32')
                b,c=[infer_pad32(model,raw,'cpu') for model in models]
                with open(str(path)+'.part','wb') as f:
                    np.savez(f,raw=raw.astype('uint8'),gt=cv2.imread(str(gt))[...,::-1],
                             mask=cv2.imread(str(folder/'mask'/gt.name),0),
                             v23=b.astype('float16'),v24=c.astype('float16'))
                os.replace(str(path)+'.part',path)


def avg(x,k=5):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)


def y(x):
    return x[:,:1]*0.299+x[:,1:2]*0.587+x[:,2:3]*0.114


class Fusion(nn.Module):
    """Predict bounded detail weights, smooth color mixing and exposure correction."""
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Conv2d(9,16,3,padding=1),nn.ReLU(),
                                nn.Conv2d(16,12,3,padding=1),nn.ReLU(),
                                nn.Conv2d(12,4,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self,x,b,c):
        y0,yb,yc=y(x),y(b),y(c)
        h0=y0-avg(y0)
        hb=yb-avg(yb)
        hc=yc-avg(yc)
        energy=avg(hb.abs())
        base=avg(b-c,9)
        features=torch.cat((y0*5, yb,yc,avg(h0.abs())*90,energy*24,avg(hc.abs())*24,
                            avg((hb-hc).abs())*20,avg((hb*h0).clamp(-0.001,0.001))*1200,
                            y(base)*6),1)
        logits=self.gate(features)
        # The physical prior gives strong supported lines a direct path to the output.
        p=(energy*255-1.5).clamp(-1.5,4)
        g=torch.sigmoid(logits[:,:1].clamp(-2,2)+p)
        w=avg(torch.sigmoid(logits[:,1:2]),7)
        tone=1+0.085*avg(torch.tanh(logits[:,2:3]),15)
        color=avg(torch.sigmoid(logits[:,3:4]),7)
        # Keep the large-scale lighting close to V24, especially on smooth surfaces.
        local=avg(g,9)
        low=c-hc+w*(0.10+0.32*local)*y(base)+color*(base-y(base))
        # On flat surfaces both high frequency terms are damped.
        detail=(0.67+0.33*g)*hc + g*(1.14*hb-hc)
        return (low*tone+detail).clamp(0,1)


class V25(nn.Module):
    def __init__(self,head):
        super().__init__()
        self.v23,self.v24=bases()
        self.fuse=head

    def forward(self,x):
        return self.fuse(x,self.v23(x),self.v24(x))


def train(cache,out,steps):
    torch.manual_seed(35)
    rng=np.random.default_rng(35)
    # Strict allowlist of real supervised inputs and loss targets.
    ids=sorted(p.stem for p in (DATA/'train/gt').glob('*.png'))
    assert len(ids)==36 and all('pos09_' not in i for i in ids)
    assert not set(ids).intersection(p.stem for p in (DATA/'val/gt').glob('*.png'))
    data=[]
    for tag in ('8f','4f','f00'):
        for pid in ids:
            with np.load(cache/f'train_{pid}_{tag}.npz') as z:
                data.append(np.concatenate([z['raw'],z['v23'],z['v24'],z['gt'],z['mask'][...,None]],2).astype('float16'))
    out.mkdir(exist_ok=True,parents=True)
    head=Fusion().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(head.parameters(),lr=0.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=0.00015)
    ema=copy.deepcopy(head).eval()
    with open(out/'loss.csv','w') as report:
        report.write('step,loss,highpass,flat\n')
        for step in range(steps):
            sample=[]
            while len(sample)<8:
                j=int(rng.choice([0,1,2],p=[0.55,0.25,0.20]))*len(ids)+int(rng.integers(len(ids)))
                top,left=rng.integers(0,477),rng.integers(0,897)
                crop=data[j][top:top+64,left:left+64]
                if (crop[...,12]>127).mean()<0.72:
                    continue
                sample.append(crop[:,::-1] if rng.random()<0.5 else crop)
            a=torch.from_numpy(np.stack(sample)).float().permute(0,3,1,2)/255
            x,b,c,gt,m=a.split([3,3,3,3,1],1)
            m=(m>0.5).float()
            pred=head(x,b,c)
            yp,yt=y(pred),y(gt)
            def mae(v):
                return (v.abs()*m).mean()
            hp=yp-avg(yp)
            ht=yt-avg(yt)
            supported=(avg((y(x)-avg(y(x)))*ht)>0).float()
            flatmask=(avg(ht.abs())<0.009).float()
            highpass=mae((hp-ht)*(0.3+0.7*supported))
            flat=mae(flatmask*hp)
            loss=mae(pred-gt)+0.35*mae(avg(yp-yt,13))+1.5*highpass+1.6*flat
            band=avg(yp,9)-avg(yp,23)
            target_band=avg(yt,9)-avg(yt,23)
            loss=loss+0.30*mae((pred-yp)-(gt-yt))+0.7*mae(flatmask*(band-target_band))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            opt.step()
            sched.step()
            with torch.no_grad():
                for e,p in zip(ema.parameters(),head.parameters()):
                    e.lerp_(p,0.04)
            if step%50==0 or step==steps-1:
                row=f'{step+1},{loss.item():.6f},{highpass.item():.6f},{flat.item():.6f}'
                print(row,flush=True)
                report.write(row+'\n')
                report.flush()
    torch.save(dict(head=ema.state_dict(),ids=ids,steps=steps),out/'head.pth')
    return ema


def export(head,out):
    model=V25(head).eval()
    torch.save(dict(params=model.state_dict(),arch='V25Lab',bn_folded=True),out/'v25_lab.pth')
    dummy=torch.rand(1,3,544,960)*0.18
    with torch.inference_mode():
        torch.onnx.export(model,dummy,str(out/'v25_lab.onnx'),opset_version=17,
                          input_names=['input'],output_names=['output'],dynamo=False)
    print('exported',out/'v25_lab.onnx',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--export-only',action='store_true')
    args=ap.parse_args()
    if args.export_only:
        net=Fusion()
        net.load_state_dict(torch.load(args.out/'head.pth',weights_only=True,map_location='cpu')['head'])
    else:
        cache_pairs(args.cache)
        net=train(args.cache,args.out,args.steps)
    export(net,args.out)
