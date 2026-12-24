"""Create a lossless, zoomable PDF with linked comparison pages, plus PNG previews."""
import argparse
import csv
import json
from pathlib import Path

import pymupdf as pdf

root = Path(__file__).resolve().parents[2]
dest = root/'video_outputs/v25_lijing_lab/comparison'
data = json.loads((dest/'index.json').read_text())
labels = data['labels']
rows = list(csv.DictReader((dest/'metrics.csv').open(encoding='utf-8-sig')))
stats = {(row['scene'],row['tag']):row for row in rows}
p = argparse.ArgumentParser()
p.add_argument('--font', required=True)
p.add_argument('--bold', default='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
args = p.parse_args()
fonts = [pdf.Font(fontfile=s) for s in (args.font,args.bold)]
doc = pdf.open()
doc.set_metadata({'title':'Multinex 低光增强对比 | 六版模型与开灯参考','author':'Multinex Lab'})
W,H = 1720,1080
ink,dim,aqua,gold,base,soft = 'F4F7FA','ADBDCA','65E5C5','FFD697','0B131D','142332'
refs, toc, links = {}, [], []
main = ['v23','v24','v25','gt']
descriptions = [
    ('百叶窗与黑椅背','V25 的横纹比 V24 清楚，黑椅背仍看不见参考图里的网孔。'),
    ('地面与椅轮','V25 的大块明暗起伏减轻，细颗粒仍多于 V24。地面细纹与开灯参考仍有差距。'),
    ('工作台与远处柜门','V25 能区分桌脚和柜门轮廓。近处椅背和远处桌上的小物件仍有涂抹感。'),
    ('包装文字与浅色墙面','包装上的大字轮廓可见，小字难以辨认。红色包装与开灯参考的颜色仍有明显差别。')
]


def color(h):
    return tuple(i/255 for i in bytes.fromhex(h))


def fill(x,y,w,h,c):
    page.draw_rect((x,y,x+w,y+h),color=None,fill=color(c))


def text(x,y,s,pt=22,c=ink,bold=False,right=False,width=None):
    f = int(bold)
    size = fonts[f].text_length(s,fontsize=pt)
    if width is not None and size>width:
        pt *= width/size
        size = width
    if right:
        x -= size
    assert x>=0 and x+size<=W+1 and y<H,(x,y,s)
    page.insert_text((x,y),s,fontsize=pt,fontname='Type'+str(f),color=color(c))


def begin(title,sub,section):
    global page
    page=doc.new_page(width=W,height=H)
    for i,f in enumerate(fonts):
        page.insert_font(fontname='Type'+str(i),fontbuffer=f.buffer)
    toc.append([1,title,len(doc)])
    fill(0,0,W,H,base)
    fill(48,37,7,33,aqua)
    text(72,68,title,36,width=1190)
    text(48,112,sub,22,dim,width=1590)
    text(W-48,60,'MULTINEX   /   '+section,20,aqua,True,True)
    fill(48,1008,W-96,1,'314455')
    text(48,1051,'同机位配准  ·  960 × 540  ·  输入为关灯 8 帧均值  ·  GT 为开灯 64 帧均值',19,dim)
    text(W-48,1051,'%02d    /    07'%len(doc),19,dim,True,True)
    for i,lab in enumerate(['总览','局部','场景 1','场景 2','场景 3','场景 4','数据']):
        left=905+i*88
        text(left,1050,lab,18,aqua if len(doc)==i+1 else dim)
        links.append((len(doc)-1,(left-5,1024,left+78,1061),i))


def pic(num,tag,x,y,w=396,h=222.75,box=None):
    key = (num,tag)
    path = dest/'images'/('%02d'%num)/(tag+'.png')
    if box is not None:
        # Clip the original pixels in the PDF without changing them.
        dx,dy,sw,sh=box
        assert abs(w/h-sw/sh)<1e-5
        prior = set(page.get_contents())
        rect = pdf.Rect(x-dx*w/sw,y-dy*h/sh,x+(960-dx)*w/sw,y+(540-dy)*h/sh)
    else:
        rect = pdf.Rect(x,y,x+w,y+h)
    if key in refs:
        page.insert_image(rect,xref=refs[key])
    else:
        refs[key]=page.insert_image(rect,filename=str(path))
    if box is not None:
        obj, = set(page.get_contents())-prior
        cmd = ('q %.5f %.5f %.5f %.5f re W n\n'%(x,H-y-h,w,h)).encode()
        doc.update_stream(obj,cmd+doc.xref_stream(obj)+b'\nQ\n')


def headings(tags,y):
    for j,tag in enumerate(tags):
        x = 48+j*409
        c = {'gt':gold,'v25':aqua}.get(tag,ink)
        text(x,y,labels[tag],24,c,bold=tag not in ('gt','dark'))
        if tag == 'v25':
            text(x+148,y-1,'Orin FP16',18,c,True)


begin('三张实验室暗图，哪版最接近开灯画面？',
      '从上到下看百叶窗、近处地面和工作台。V25 的条纹更清楚，地面和黑椅背还缺少细纹。','OVERVIEW')
headings(main,168)
for i in range(3):
    for j,t in enumerate(main):
        pic(i+1,t,48+409*j,187+i*238)
text(48,951,'V25 在 Orin 上运行，其他模型在本地运行。每行模型共用同一张暗图，最右列为同机位开灯实拍。',21,dim)
begin('局部放大看细节',
      '依次看百叶窗和椅背、地板接缝、柜门和椅子、包装文字。每行截取的位置与大小完全一致。','DETAILS')
headings(main,164)
# Each 198 x 96 source rectangle is displayed at 2x on this page.
crops=[(50,248),(228,352),(617,180),(2,173)]
for i,(x,y) in enumerate(crops):
    for j,t in enumerate(main):
        pic(i+1,t,48+409*j,181+i*205,396,192,(x,y,198,96))
for n,(title,note) in enumerate(descriptions,1):
    begin(f'场景 {n}   /   '+title,note,'SCENE   %02d'%n)
    for start,yy in [(0,191),(4,548)]:
        tags=list(labels)[start:start+4]
        headings(tags,yy)
        for j,t in enumerate(tags):
            x=48+409*j
            pic(n,t,x,yy+18)
            if t in ('dark','gt'):
                caption = '模型共用的输入' if t=='dark' else '供对照的开灯画面'
            else:
                row=stats[(f'{n:02d}',t)]
                caption='SSIM  %.3f     纹理相关性  %.3f'%(float(row['ssim']),float(row['hp_ncc']))
            text(x,yy+279,caption,20,dim)
    fill(48,882,W-96,86,soft)
    observations = [
        '左侧百叶窗条纹对比度从 V24 的 4.2 提高到 V25 的 40.2，V23 为 30.0，开灯参考为 58.0。这里只测了窗帘的一小块区域。',
        '这一张里，V24 的平坦区细噪为 1.22，V25 为 1.59。反过来看大块斑点，V25 的斑块误差从 V24 的 5.49 降到 4.56。',
        '看右边柜门中间的细框和桌脚。V25 的纹理相关性较高，桌下阴影和地板反光仍与开灯参考有差别。',
        '请留意包装下半部的黄色条带。亮度提升后仍难读出小字，实际阅读能力需要用清晰文字单独检验。'
    ]
    text(68,916,observations[n-1],20)
    text(68,949,'SSIM 衡量亮度结构的相似程度。纹理相关性反映细节位置是否与开灯画面对得上。两项越高越接近参考。',19,dim)
begin('三张主图的平均结果',
      'V25 的结构和纹理平均最接近开灯参考，斑块误差也较低。只看第二张地面图，V24 的结构相似度略高。','MEASUREMENTS')
xs = [66,526,757,967,1191,1419,1647]
for j,s in enumerate(['模型','平均亮度','PSNR ↑','SSIM ↑','纹理相关性 ↑','斑块误差 ↓','平坦区细噪 ↓']):
    text(xs[j],191,s,21,dim,right=j>0)
for i,(key,v) in enumerate(data['summary']['featured'].items()):
    y=215+i*62
    fill(48,y,W-96,60,'153733' if key=='v25' else (soft if i%2==0 else '101D2A'))
    vals=[labels[key],f"{v['avg_y']:.1f}",f"{v['psnr']:.2f}",f"{v['ssim']:.4f}",
          f"{v['hp_ncc']:.4f}",f"{v['flat_band']:.2f}",f"{v['flat_std']:.2f}"]
    for j,s in enumerate(vals):
        text(xs[j],y+40,s,23,aqua if key=='v25' else ink,True,right=j>0)
text(66,628,'GT 的平均亮度为 93.8。只看亮度，V24 比 V25 更接近 GT。亮度相似的两张图，纹理和颜色仍可能差很多。',22,gold)
fill(48,663,W-96,1,'314455')
text(48,715,'如何读这组结果',26)
for i,s in enumerate([
    '三张主图分别为办公室、低机位地面和实验室全景。场景 4 是包装文字补充图。逐视角 CSV 另含全部 12 个视角。',
    'PSNR 和 SSIM 越高越好。斑块误差衡量平坦区域的大块明暗偏差，细噪衡量细小波动，后者也可能包含真实纹理。',
    'V25 取自 Orin TensorRT FP16，其他五版用 PyTorch FP32。FB-Real 采用第 16 轮，KD-v2 采用第 11 轮。',
    '暗图先对齐到开灯参考，再以同一张 8 帧均值图评测。灯光变化也会改变反射和阴影，GT 只能作为视觉参考。',
    '这批静态数据参与过版本选择，未验证动态拖影。平均分适用于这些机位，不能推断夜路表现。']):
    text(48,767+i*47,s,20,dim,width=1620)

for num,box,target in links:
    doc[num].insert_link({'kind':pdf.LINK_GOTO,'from':pdf.Rect(box),'page':target,'to':pdf.Point(0,0)})
doc.set_toc(toc)
path = dest/'Multinex_GT.pdf'
doc.save(path,garbage=4,deflate=True)
doc.close()
with pdf.open(path) as d:
    for i,label in enumerate(['overview','details','scene1','scene2','scene3','scene4','scores']):
        pg=d[i]
        assert len(pg.get_links())==7 and pg.get_text().strip()
        pg.get_pixmap().save(dest/(label+'.png'))
print(path)
