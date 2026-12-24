"""Lay out diagnostic charts from camera, board inference and reference arrays."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('--font', type=str, required=True)
p.add_argument('--cache', type=Path, required=True)
p.add_argument('--dest', type=Path, default=ROOT/'video_outputs/v25_lijing_lab')
args = p.parse_args()
board = args.dest/'outputs/trt'
keys = sorted(path.name for path in (board/'off').iterdir() if path.is_dir())
assert len(keys) == 12
base = '#10181f'
text = '#edf3f7'
muted = '#b9c9d6'
active = '#65e1c4'


def font(size):
    return ImageFont.truetype(args.font, size)


def grid(file, title, note, headers, rows, size, highlight):
    w,h = size
    canvas = Image.new('RGB', (60+(w+10)*len(headers)-10, 158+len(rows)*(h+10)+18), base)
    pen = ImageDraw.Draw(canvas)
    pen.text((30,15), title, fill=text, font=font(32))
    pen.text((31,65), note, fill=muted, font=font(20))
    for j, head in enumerate(headers):
        pen.text((30+j*(w+10),109), head, fill=active if j == highlight else text, font=font(24))
    for i,row in enumerate(rows):
        for j,source in enumerate(row):
            im = Image.open(source) if isinstance(source, Path) else source
            im = im.resize(size, Image.Resampling.LANCZOS if im.width>w else Image.Resampling.NEAREST)
            canvas.paste(im,(30+j*(w+10),158+i*(h+10)))
    canvas.save(args.dest/file)


def replay(k):
    x = board/'off'/k
    return [x/'input.png', x/'output.png', board/'on'/k/'input.png']


grid('camera.png','Orin .56   /   现场开灯抓拍',
     '上排  video1 工作台     下排  video3 椅子和地面     ·     两路均从 1080p 采集，按模型输入尺寸展示',
     ['相机输入','强制增强，供诊断','自动模式，保留原画'],
     [[board/'sceneA'/key/f for f in ['input.png','unprotected.png','output.png']]
      for key in ('video1','video3')], (544,306), 2)
grid('night.png','Orin .56   /   实验室关灯录像回放',
     '同机位开关灯分次采集。V25 使用连续 8 帧，输入图展示其中最后一帧。右栏为开灯实拍参考。',
     ['关灯原图','V25 Lab  ·  TensorRT FP16','开灯参考'],[replay(keys[i]) for i in (0,4,9)], (576,324),1)
grid('all.png','Orin .56   /   12 个视角逐一对照',
     '历史录像按机位和通道排列，每行同一视角。各场景灯光不同，未测量照度。',
     ['关灯原图','V25 Lab  ·  8 帧','开灯参考'],[replay(k) for k in keys], (480,270),1)
rows = []
for index,x,y in [(0,46,225),(4,232,328),(2,15,152)]:
    key = keys[index]
    with np.load(args.cache/(key+'_preview.npz')) as z:
        def local(tag):
            return Image.fromarray(np.rint(z[tag]).clip(0,255).astype('uint8'))
        images=[local('v23'),local('v24'),Image.open(board/'aligned'/key/'output.png'),local('gt')]
        rows.append([im.crop((x,y,x+200,y+132)) for im in images])
grid('crops.png','相同输入下的细节   /   局部放大 2 倍',
     '左两列为本地模型，V25 在 Orin 上运行。三者均用同一张配准后的 8 帧均值图，开灯参考为 64 帧均值。',
     ['V23-C48','V24-C24','V25 Lab  ·  FP16','开灯参考'],rows,(400,264),2)

