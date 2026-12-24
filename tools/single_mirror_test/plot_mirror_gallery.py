#!/usr/bin/env python3
"""Render full-frame and 1:1 ROI comparison sheets for the Single-Image Mirror Test."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("video_outputs/single_mirror_test")
EXP_DIR = Path("experiments/single_mirror_test")


def get_font(size: int):
    candidates = [
        os.environ.get("LAB_FONT", ""),
        "/tmp/sid262_font.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr[:, :, ::-1]


def make_grid(title: str, subtitle: str, col_titles: list, rows: list, out_path: Path, cell_w: int = 360):
    """rows: list of (row_label, [img_rgb_np, ...], [caption_str, ...])"""
    pad = 14
    ncols = len(col_titles)
    sample_h, sample_w = rows[0][1][0].shape[:2]
    cell_h = int(round(cell_w * sample_h / sample_w))

    header_h = 84
    col_head_h = 34
    row_title_h = 28
    cap_h = 26
    block_h = row_title_h + cell_h + cap_h + 12

    W = pad * 2 + ncols * cell_w + (ncols - 1) * 10
    H = header_h + col_head_h + len(rows) * block_h + pad

    canvas = Image.new("RGB", (W, H), (16, 23, 30))
    draw = ImageDraw.Draw(canvas)
    f_title = get_font(22)
    f_sub = get_font(14)
    f_col = get_font(15)
    f_cap = get_font(13)

    draw.text((pad, 14), title, fill=(235, 243, 250), font=f_title)
    draw.text((pad, 46), subtitle, fill=(165, 184, 201), font=f_sub)

    for c, ct in enumerate(col_titles):
        x = pad + c * (cell_w + 10)
        color = (133, 232, 197) if "照妖镜" in ct or "未见帧" in ct else ((255, 198, 109) if "无预训练" in ct else (210, 224, 236))
        draw.text((x, header_h), ct, fill=color, font=f_col)

    y_cur = header_h + col_head_h
    for r_label, imgs, caps in rows:
        draw.text((pad, y_cur), r_label, fill=(224, 234, 244), font=f_sub)
        y_img = y_cur + row_title_h
        for c, (im, cap) in enumerate(zip(imgs, caps)):
            x = pad + c * (cell_w + 10)
            if (im.shape[1], im.shape[0]) != (cell_w, cell_h):
                interp = cv2.INTER_AREA if im.shape[1] > cell_w else cv2.INTER_NEAREST
                im_r = cv2.resize(im, (cell_w, cell_h), interpolation=interp)
            else:
                im_r = im
            canvas.paste(Image.fromarray(im_r), (x, y_img))
            if cap:
                draw.text((x, y_img + cell_h + 4), cap, fill=(172, 194, 212), font=f_cap)
        y_cur += block_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print("Saved", out_path, flush=True)


def crop_box(im: np.ndarray, box_xyxy):
    x0, y0, x1, y1 = box_xyxy
    return im[y0:y1, x0:x1]


def main():
    sid_info = json.loads((EXP_DIR / "sid_10006.json").read_text())["metrics"]
    lj01_info = json.loads((EXP_DIR / "lijing_01_office.json").read_text())["metrics"]
    lj06_info = json.loads((EXP_DIR / "lijing_06_floor.json").read_text())["metrics"]

    # 1. SID 10006 sheet
    d_sid = OUT_DIR / "sid_10006"
    sid_keys = ["pretrained_v262D", "scratch_train_0to4", "scratch_perm_burst", "scratch_shift32px"]
    sid_imgs = [load_rgb(d_sid / f"{k}.png") for k in sid_keys] + [load_rgb(d_sid / "gt.png")]
    sid_cols = [
        "多图微调 V26.2-D",
        "无预训练单图 [原帧0..4]",
        "无预训练 [帧序轮换]",
        "无预训练 [平移32px照妖镜]",
        "GT 长曝光参考",
    ]
    sid_full_caps = [
        f"PSNR {sid_info[k]['psnr']:.2f} | 细纹 {sid_info[k]['hp_corr']:.3f} | 色差 {sid_info[k]['chroma_mae_dn']:.2f}"
        for k in sid_keys
    ] + ["参考真值"]
    roi1 = (656, 345, 976, 585)
    roi2 = (860, 360, 1180, 600)
    sid_roi1_caps = [
        f"铁丝网相关 {sid_info[k]['roi_fence_corr']:.3f} | 强度比 {sid_info[k]['roi_fence_scale']:.2f}"
        for k in sid_keys
    ] + ["1:1 原生网格"]
    make_grid(
        "SID Sony RAW 单图照妖镜测试 (10006 铁丝网与自行车 · 325万参数 V26.2-D 完全无预训练从头训 3000 步)",
        "对比：无预训练单图能否逼近 GT？向右平移 32 像素推理再移回后，铁丝网和红色车架是否依然清晰跟着画面走？",
        sid_cols,
        [
            ("整图缩略 (2128×1424)", [cv2.resize(im, (360, 240), interpolation=cv2.INTER_AREA) for im in sid_imgs], sid_full_caps),
            ("1:1 局部 ① 铁丝网与黄色前叉 (320×240)", [crop_box(im, roi1) for im in sid_imgs], sid_roi1_caps),
            ("1:1 局部 ② 红色后车架与篮球 (320×240，看暗部红/橙色度恢复)", [crop_box(im, roi2) for im in sid_imgs], [""] * 5),
        ],
        OUT_DIR / "mirror_sid_10006.png",
        cell_w=352,
    )

    # 2. Lijing Panorama Overview (01 Office + 06 Floor)
    lj_cols = [
        "多图微调 V26.2-Sharp",
        "无预训练单图 [训练帧0..4]",
        "无预训练 [未见帧30..34]",
        "无预训练 [未见帧+平移32px照妖镜]",
        "开灯参考 GT",
    ]
    lj_keys = ["pretrained_v262Sharp", "scratch_train_0to4", "scratch_unseen_30to34", "scratch_unseen_shift32px"]
    d01 = OUT_DIR / "lijing_01_office"
    d06 = OUT_DIR / "lijing_06_floor"
    imgs01 = [load_rgb(d01 / f"{k}.png") for k in lj_keys] + [load_rgb(d01 / "gt.png")]
    imgs06 = [load_rgb(d06 / f"{k}.png") for k in lj_keys] + [load_rgb(d06 / "gt.png")]

    caps01 = [f"PSNR {lj01_info[k]['psnr']:.2f} | 细纹 {lj01_info[k]['hp_corr']:.3f} | 色差 {lj01_info[k]['chroma_mae_dn']:.2f}" for k in lj_keys] + ["开顶灯参考"]
    caps06 = [f"PSNR {lj06_info[k]['psnr']:.2f} | 细纹 {lj06_info[k]['hp_corr']:.3f} | 色差 {lj06_info[k]['chroma_mae_dn']:.2f}" for k in lj_keys] + ["开顶灯参考"]

    make_grid(
        "丽景鱼眼单图照妖镜全景测试 (完全无预训练 V26.2-D 从头训 3000 步 → 换未见帧 & 平移 32 像素检验)",
        "看点：单图硬训能否消掉灰雾、画出大理石？换第 30~34 帧并向右平移 32px 后，哪些是真信号保留、哪些是死背坐标露馅？",
        lj_cols,
        [
            ("01 办公室 全景 (1920×1080)", [cv2.resize(im, (360, 202), interpolation=cv2.INTER_AREA) for im in imgs01], caps01),
            ("06 大理石地面 全景 (1920×1080)", [cv2.resize(im, (360, 202), interpolation=cv2.INTER_AREA) for im in imgs06], caps06),
        ],
        OUT_DIR / "mirror_lijing_overview.png",
        cell_w=360,
    )

    # 3. Lijing 1:1 Native ROI Detail Sheet
    r_blinds = (110, 514, 350, 694)      # 240x180
    r_mesh = (290, 500, 530, 680)        # 240x180
    r_tape = (720, 820, 960, 1000)       # 240x180
    r_floor = (800, 795, 1120, 1035)     # 320x240 -> resized cleanly or unified aspect 4:3
    r_seam = (1160, 735, 1480, 975)      # 320x240

    def crop_4x3(im, box_c):
        c = crop_box(im, box_c)
        return cv2.resize(c, (320, 240), interpolation=cv2.INTER_NEAREST)

    make_grid(
        "丽景鱼眼 1:1 局部照妖镜细节拆解 (真信号 vs 相机ISP已磨死/开顶灯假反射)",
        "凡在「未见帧+平移32px」列依然清晰=相机流真信号(可靠改Loss/结构救回)；凡一换帧或一平移就消失糊掉=物理无信号(网络硬背坐标)",
        lj_cols,
        [
            (
                "01 局部 ① 百叶窗条纹 (关灯有微光信号)",
                [crop_4x3(im, r_blinds) for im in imgs01],
                [f"相关 {lj01_info[k]['roi_blinds_corr']:.3f}" for k in lj_keys] + ["开灯真值"],
            ),
            (
                "01 局部 ② 黑椅背网孔 (极暗死黑区)",
                [crop_4x3(im, r_mesh) for im in imgs01],
                [f"相关 {lj01_info[k]['roi_chair_mesh_corr']:.3f}" for k in lj_keys] + ["开灯真值"],
            ),
            (
                "01 局部 ③ 地面黄黑警示胶带 (看黄色度还在不在YUYV里)",
                [crop_4x3(im, r_tape) for im in imgs01],
                [f"相关 {lj01_info[k]['roi_yellow_tape_corr']:.3f}" for k in lj_keys] + ["开灯真值"],
            ),
            (
                "06 局部 ④ 大理石地面中央花纹 (开顶灯才有反射区)",
                [crop_4x3(im, r_floor) for im in imgs06],
                [f"中频相关 {lj06_info[k]['roi_marble_floor_corr']:.3f}" for k in lj_keys] + ["开灯真值"],
            ),
            (
                "06 局部 ⑤ 地面金属接缝 (屏幕侧光能照到的真结构)",
                [crop_4x3(im, r_seam) for im in imgs06],
                [f"中频相关 {lj06_info[k]['roi_floor_seam_corr']:.3f}" for k in lj_keys] + ["开灯真值"],
            ),
        ],
        OUT_DIR / "mirror_lijing_rois.png",
        cell_w=340,
    )


if __name__ == "__main__":
    main()
