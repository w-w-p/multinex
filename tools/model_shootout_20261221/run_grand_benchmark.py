#!/usr/bin/env python3
"""Unified Grand Benchmark Across Public Datasets, ET Car / SA8255P Real Captures, and Lijing Lab.

Evaluates 16 Models side-by-side:
  [New Candidates — Identical Leak-Free Stage-4 Training (~102K-112K params)]
    1. MobileIE-6Ch (101.6K slimmed, pure standard Conv2d, zero BN)
    2. FastLLVE     (112.4K, 4D Intensity-Aware Lookup Table IA-LUT)
    3. L3IE-YUV     (106.5K, Native YUV Frequency-Decoupled DSGLA + YLAFA + GIM)
  [Project Previous Champion]
    4. MultinexV2-KD_v2 (168.6K, distilled from 4.44M Teacher_C48)
  [Previously Tested & Excluded Models (Official Pretrained Checkpoints)]
    5. Retinexformer (1.61M, LOLv2-Real)
    6. SNR-Aware     (39.1M, LOLv2-Real)
    7. HVI-CIDNet    (1.88M, LOLv2-Real)
    8. DarkIR        (3.31M, DarkIR-m 384)
    9. SCI           (0.35K, TPAMI 3500)
   10. MobileIE-Orig (4.1K slimmed, LOLv2-Real)
   11. LiteIE        (11.1K, epoth_199)
   12. LYT-Net       (45.1K, LOLv2-Real)
   13. ELD           (7.76M, UNet-ELD physics noise proxy RAW)
   14. CoMoGAN       (15.4M, Continuous MUNIT Night->Day phi=0)
   15. LED           (7.76M, LED-SonyA7S2 proxy RAW)
   16. LPDM          (25.8M, Latent Poisson Diffusion post-denoiser on Multinex-KD_v2)
"""
from __future__ import annotations

import gc
import glob
import importlib.util
import json
import math
import os
import sys
import time
import types

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MNX_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
SA_ROOT = os.path.abspath(os.path.join(MNX_ROOT, ".."))
DATA_ROOT = os.environ.get("MULTINEX_DATA_ROOT", "/data/wwp/data")
LOLV2_TEST_DIR = "/data1/ld/data/low_high/LOL-v2/Real_captured/Test"
OUT_DIR = os.path.join(MNX_ROOT, "video_outputs/grand_model_shootout_20261221")

for p in (
    THIS_DIR,
    os.path.join(MNX_ROOT, "tools/mobileie_6ch"),
    os.path.join(SA_ROOT, "MobileIE"),
    os.path.join(SA_ROOT, "night_oneplus_eval/scripts"),
):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

from arch_mobileie_6ch import MobileIE6ChSlim
from arch_fastllve_l3ie import FastLLVE, L3IEYUV


def load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Metrics Helpers
# ---------------------------------------------------------------------------
def to_y(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def psnr_f32(a: np.ndarray, b: np.ndarray, mask=None) -> float:
    diff2 = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    mse = float(diff2[mask].mean()) if mask is not None else float(diff2.mean())
    return 99.99 if mse < 1e-10 else float(10.0 * math.log10((255.0 ** 2) / mse))


def ssim_gray(a: np.ndarray, b: np.ndarray, mask=None) -> float:
    ay, by = to_y(a).astype(np.float64), to_y(b).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1, mu2 = cv2.GaussianBlur(ay, (11, 11), 1.5), cv2.GaussianBlur(by, (11, 11), 1.5)
    sig1 = cv2.GaussianBlur(ay * ay, (11, 11), 1.5) - mu1 * mu1
    sig2 = cv2.GaussianBlur(by * by, (11, 11), 1.5) - mu2 * mu2
    sig12 = cv2.GaussianBlur(ay * by, (11, 11), 1.5) - mu1 * mu2
    smap = ((2 * mu1 * mu2 + c1) * (2 * sig12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (sig1 + sig2 + c2))
    return float(smap[mask].mean()) if mask is not None else float(smap.mean())


def chroma_hf(rgb: np.ndarray, mask=None) -> float:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * g * 0.0 - 0.081312 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_hp = cb - cv2.GaussianBlur(cb, (5, 5), 1.2)
    cr_hp = cr - cv2.GaussianBlur(cr, (5, 5), 1.2)
    if mask is not None:
        if mask.sum() < 50:
            return 0.0
        return float(0.5 * (cb_hp[mask].std() + cr_hp[mask].std()))
    return float(0.5 * (cb_hp.std() + cr_hp.std()))


def chroma_lf_mud(rgb: np.ndarray, mask=None) -> float:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    cb_lf = cv2.GaussianBlur(-0.168736 * r - 0.331264 * g + 0.5 * b, (21, 21), 5.0)
    cr_lf = cv2.GaussianBlur(0.5 * r - 0.418688 * g - 0.081312 * b, (21, 21), 5.0)
    if mask is not None:
        if mask.sum() < 200:
            return 0.0
        return float(0.5 * (cb_lf[mask].std() + cr_lf[mask].std()))
    return float(0.5 * (cb_lf.std() + cr_lf.std()))


def draw_tag(img_f32: np.ndarray, text: str, color=(255, 255, 0), scale_wh=None) -> Image.Image:
    im = Image.fromarray(np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8))
    if scale_wh is not None and im.size != scale_wh:
        im = im.resize(scale_wh, Image.Resampling.NEAREST if scale_wh[0] > im.width else Image.Resampling.BOX)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, min(im.width, 7 * len(text) + 12), 22], fill=(0, 0, 0))
    d.text((5, 4), text, fill=color)
    return im


# ---------------------------------------------------------------------------
# Unified Model Registry & Inference Wrappers
# ---------------------------------------------------------------------------
@torch.inference_mode()
def infer_standard(net: nn.Module, img_f32: np.ndarray, device: torch.device, pad_mult: int = 32, amp: bool = False) -> np.ndarray:
    h, w = img_f32.shape[:2]
    ph = (pad_mult - h % pad_mult) % pad_mult if pad_mult > 1 else 0
    pw = (pad_mult - w % pad_mult) % pad_mult if pad_mult > 1 else 0
    pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
    t = torch.from_numpy((pad / 255.0).transpose(2, 0, 1).astype(np.float32)).unsqueeze(0).to(device)
    with torch.autocast("cuda", enabled=amp):
        out = net(t)
        if isinstance(out, (list, tuple)):
            out = out[0]
    out_np = out[0, :, :h, :w].float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
    return out_np.astype(np.float32)


def patch_lyt_attention(model: nn.Module):
    def memory_efficient_attention(self, x):
        b, _, h, w = x.shape
        flat = x.reshape(b, h * w, -1)
        q, k, v = [self.split_heads(f(flat), b).contiguous() for f in (self.query_dense, self.key_dense, self.value_dense)]
        kt = k.transpose(-2, -1)
        chunks = []
        for chunk in q.split(192, dim=-2):
            probs = F.softmax(torch.matmul(chunk, kt) / (self.head_dim ** 0.5), dim=-1)
            chunks.append(torch.matmul(probs, v))
        att = torch.cat(chunks, dim=-2)
        return self.combine_heads(att.permute(0, 2, 1, 3).contiguous().reshape(b, -1, self.embed_size)).reshape(b, h, w, self.embed_size).permute(0, 3, 1, 2)

    for block in model.modules():
        if type(block).__name__ == "MultiHeadSelfAttention":
            block.forward = types.MethodType(memory_efficient_attention, block)


def patch_snr_attention(model: nn.Module):
    def forward(self, q, k, v, mask=None):
        keys = k.transpose(2, 3)
        parts = []
        for queries in q.split(256, dim=2):
            scores = torch.matmul(queries / self.temperature, keys)
            if mask is not None:
                scores.masked_fill_(mask == 0, -1e9)
            attention = self.dropout(scores.softmax(dim=-1))
            parts.append(torch.matmul(attention, v))
        return torch.cat(parts, dim=2), None

    for layer in model.modules():
        if type(layer).__name__ == "ScaledDotProductAttention":
            layer.forward = types.MethodType(forward, layer)


def build_all_model_runners(device: torch.device):
    """Returns ordered list of dicts: {id, label, group, build_fn}."""
    v2_mod = load_mod("MultinexV2_arch_shoot", os.path.join(MNX_ROOT, "basicsr/models/archs/MultinexV2_arch.py"))
    sota_root = os.path.join(SA_ROOT, "sota_eval")

    def make_m6ch(domain_tag: str):
        p = os.path.join(MNX_ROOT, f"experiments/mobileie_6ch_20261221/{domain_tag}/best_slim_101k.pth")
        m = MobileIE6ChSlim()
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["params"], strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 32)

    def make_fastllve(domain_tag: str):
        p = os.path.join(MNX_ROOT, f"experiments/model_shootout_20261221/fastllve_{domain_tag}/best.pth")
        m = FastLLVE()
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["params"], strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 32)

    def make_l3ie(domain_tag: str):
        p = os.path.join(MNX_ROOT, f"experiments/model_shootout_20261221/l3ie_yuv_{domain_tag}/best.pth")
        m = L3IEYUV()
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["params"], strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 32)

    def make_mnx_kdv2():
        p = os.path.join(MNX_ROOT, "experiments/v22b_c16_kd_qat_g1flat_v2/best_kd.pth")
        m = v2_mod.MultinexV2(in_ch=3, out_ch=3, base_ch=16)
        ck = torch.load(p, map_location="cpu", weights_only=True)
        sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
        m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        m.eval()
        v2_mod.fold_bn_into_conv(m)
        m = m.to(device)
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 32)

    def make_retinexformer():
        rf_mod = load_mod("RF_arch_shoot", os.path.join(sota_root, "Retinexformer/basicsr/models/archs/RetinexFormer_arch.py"))
        m = rf_mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
        sd = torch.load(os.path.join(sota_root, "weights/Retinexformer_LOL_v2_real.pth"), map_location="cpu", weights_only=False)
        sd = sd.get("params", sd.get("state_dict", sd))
        m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 8)

    def make_snr_aware():
        snr_dir = os.path.join(sota_root, "snr_distill_run/snr/official")
        if snr_dir not in sys.path:
            sys.path.insert(0, snr_dir)
        from models.archs.low_light_transformer import low_light_transformer
        base = low_light_transformer(nf=64, nframes=5, groups=8, front_RBs=1, back_RBs=1, predeblur=True, HR_in=True, w_TSA=True)
        sd = torch.load(os.path.join(sota_root, "snr_distill_run/snr/LOLv2_real.pth"), map_location="cpu", weights_only=True)
        base.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
        patch_snr_attention(base)

        class SNRWrap(nn.Module):
            def __init__(self, b):
                super().__init__()
                self.base = b

            def forward(self, x):
                h, w = x.shape[-2:]
                c = x.new_tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)
                l = (x * c).sum(1, keepdim=True)
                b = F.avg_pool2d(F.pad(l, (2, 2, 2, 2), mode="reflect"), 5, 1)
                mask = (b / ((l - b).abs() + 1e-4))
                mask = (mask / (mask.amax() + 1e-4)).clamp(0, 1)
                pad = (0, (-w) % 16, 0, (-h) % 16)
                return self.base(F.pad(x, pad, mode="reflect"), F.pad(mask, pad, mode="reflect"))[:, :, :h, :w]

        m = SNRWrap(base).to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 1)

    def make_hvi_cidnet():
        cid_dir = os.path.join(sota_root, "HVI-CIDNet")
        if cid_dir not in sys.path:
            sys.path.insert(0, cid_dir)
        from net.CIDNet import CIDNet
        m = CIDNet()
        sd = torch.load(os.path.join(sota_root, "weights/CIDNet_LOLv2_real.bin"), map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("state_dict", sd), strict=False)
        m.trans.gated = True
        m.trans.gated2 = True
        m.trans.alpha = 1.0
        m.trans.alpha_s = 1.0
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 8)

    def make_darkir():
        dk_dir = os.path.join(sota_root, "DarkIR/archs")
        if dk_dir not in sys.path:
            sys.path.insert(0, dk_dir)
        dk_mod = load_mod("DarkIR_shoot", os.path.join(dk_dir, "DarkIR.py"))
        sd_raw = torch.load(os.path.join(sota_root, "weights/DarkIR_384.pt"), map_location="cpu", weights_only=False)
        sd = sd_raw.get("params", sd_raw.get("model_state_dict", sd_raw))
        clean_sd = {k.replace("module.", ""): v for k, v in sd.items()}
        w = clean_sd["intro.weight"].shape[0]
        m = dk_mod.DarkIR(
            img_channel=3, width=w, middle_blk_num_enc=2, middle_blk_num_dec=2,
            enc_blk_nums=[1, 2, 3], dec_blk_nums=[3, 1, 1], dilations=[1, 4, 9], extra_depth_wise=True
        )
        m.load_state_dict(clean_sd, strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 8)

    def make_sci():
        sci_mod = load_mod("sci_shoot", os.path.join(SA_ROOT, "TPAMI/qairt_sci_lowlight_sa8255_rework/deploy_model.py"))
        m = sci_mod.load_deploy_model(os.path.join(SA_ROOT, "TPAMI/weights/weights_1_3500.pt")).to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 4)

    def make_mobileie_orig():
        from model.lle import MobileIELLENetS
        m = MobileIELLENetS(channels=12)
        m.load_state_dict(torch.load(os.path.join(SA_ROOT, "MobileIE/pretrain/lolv2_real_best_slim.pkl"), map_location="cpu", weights_only=False), strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 4)

    def make_liteie():
        lite_mod = load_mod("lite_shoot", os.path.join(SA_ROOT, "LiteIE/model.py"))
        m = lite_mod.LiteIE()
        m.load_state_dict(torch.load(os.path.join(SA_ROOT, "LiteIE/snapshots/epoth_199.pth"), map_location="cpu", weights_only=True), strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 8)

    def make_lytnet():
        lyt_mod = load_mod("lyt_shoot", os.path.join(SA_ROOT, "LYT-Net/PyTorch/model.py"))
        m = lyt_mod.LYT()
        m.load_state_dict(torch.load(os.path.join(SA_ROOT, "LYT-Net/PyTorch/weights/best_model_LOLv2R.pth"), map_location="cpu", weights_only=True), strict=True)
        patch_lyt_attention(m)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 8, amp=True)

    def make_eld_or_led(which: str):
        import led_project_adapter as led_ad
        p_dir = os.path.join(SA_ROOT, "quzao/LED/pretrained")
        if which == "ELD":
            net = led_ad.load_led_pretrain(os.path.join(p_dir, "LED_pretrain_UNet_ELD_1-200.pth"), device)
            is_rep = True
        else:
            net = led_ad.load_led_deploy(os.path.join(p_dir, "LED_finetune_UNet_ELD_SonyA7S2_1-200.pth"), device)
            is_rep = False
        n_p = sum(x.numel() for x in net.parameters())

        def _infer(img_f32: np.ndarray) -> np.ndarray:
            h, w = img_f32.shape[:2]
            ph, pw = (-h) % 16, (-w) % 16
            pad = cv2.copyMakeBorder(img_f32, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_f32
            # Adaptive exposure ratio capped safely so bright scenes don't clip to 100% white
            mean_y = float(to_y(img_f32).mean())
            ratio = float(np.clip(78.0 / max(mean_y, 2.6), 1.0, 30.0))
            lin = led_ad.srgb_to_linear(pad / 255.0)
            srgb, _ = led_ad.run_led_single(net, lin, ratio, mode="full", device=device, return_ungained=False, is_repnr=is_rep)
            return np.clip(srgb[:h, :w] * 255.0, 0.0, 255.0).astype(np.float32)

        return net, n_p, _infer

    def make_comogan():
        import pickle
        como_root = os.path.join(SA_ROOT, "eld_comogan_back_demo")
        net_dir = os.path.join(como_root, "CoMoGAN/networks")
        if net_dir not in sys.path:
            sys.path.insert(0, net_dir)
        from backbones import comomunit as arch

        class _DummyObj(dict):
            def __init__(self, *a, **kw):
                super().__init__()
            def __setstate__(self, st):
                if isinstance(st, dict):
                    self.update(st)

        class _ComoUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith(("pytorch_lightning", "munch")):
                    return _DummyObj
                return super().find_class(module, name)

        fake_pkl = types.SimpleNamespace(
            __name__="pickle",
            Unpickler=_ComoUnpickler,
            load=pickle.load,
            loads=pickle.loads,
            dump=pickle.dump,
            dumps=pickle.dumps,
            Pickler=pickle.Pickler,
            UnpicklingError=pickle.UnpicklingError,
            HIGHEST_PROTOCOL=pickle.HIGHEST_PROTOCOL,
            DEFAULT_PROTOCOL=pickle.DEFAULT_PROTOCOL,
        )

        w_path = next(glob.iglob(os.path.join(como_root, "logs/**/*.pth"), recursive=True))
        state = torch.load(w_path, map_location="cpu", weights_only=False, pickle_module=fake_pkl)["state_dict"]

        def _load_sub(prefix, net):
            p = prefix + "."
            sd = {k[len(p):].removeprefix("module."): v for k, v in state.items() if k.startswith(p)}
            net.load_state_dict(sd, strict=True)
            return net.to(device).eval()

        enc_b = _load_sub("netG_B", arch.AdaINGen(3, 3, 64, 8, 2, 4, "relu", "reflect", 256))
        dec_a = _load_sub("netG_A", arch.AdaINGen(3, 3, 64, 8, 2, 4, "relu", "reflect", 256))
        drb = _load_sub("netDRB", arch.DRB(1, 256, "instance", "relu", "reflect"))
        torch.manual_seed(12)
        style_a = torch.zeros(1, 8, 1, 1, device=device)  # deterministic canonical daytime style
        cos0 = torch.ones(1, device=device)   # phi = 0.0 -> Daytime!
        sin0 = torch.zeros(1, device=device)
        n_p = sum(x.numel() for m in (enc_b, dec_a, drb) for x in m.parameters())

        class ComoWrap(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc_b, self.dec_a, self.drb = enc_b, dec_a, drb

            def forward(self, x):
                inp = x * 2.0 - 1.0
                content_b, _ = self.enc_b.encode(inp)
                feat = self.dec_a.assign_adain(content_b, style_a.expand(x.size(0), -1, -1, -1))
                day_feat, _ = self.drb(feat, cos0, sin0)
                out = self.dec_a.decode(day_feat)
                return ((out + 1.0) * 0.5).clamp(0.0, 1.0)

        m = ComoWrap().to(device).eval()
        return m, n_p, lambda img: infer_standard(m, img, device, 8)

    def make_lpdm():
        lpdm_dir = os.path.join(SA_ROOT, "quzao/LPDM")
        if lpdm_dir not in sys.path:
            sys.path.insert(0, lpdm_dir)
        from test_avm_lpdm import LPDMDenoiser
        mnx, p_mnx, fn_mnx = make_mnx_kdv2()
        den = LPDMDenoiser(
            os.path.join(lpdm_dir, "checkpoints/lpdm_lol.ckpt"),
            os.path.join(lpdm_dir, "checkpoints/lpdm_lol.yaml"),
            device=str(device),
        )
        n_p = p_mnx + den.n_params

        def _infer(img_f32: np.ndarray) -> np.ndarray:
            enh_u8 = np.clip(fn_mnx(img_f32) + 0.5, 0, 255).astype(np.uint8)
            drk_u8 = np.clip(img_f32 + 0.5, 0, 255).astype(np.uint8)
            res_u8, _ = den.denoise(enh_u8, drk_u8, phi=300, s=30, tile=max(img_f32.shape[:2]))
            return res_u8.astype(np.float32)

        return den.unet, n_p, _infer

    def make_multinex_orig(weight_name: str):
        import yaml
        if MNX_ROOT not in sys.path:
            sys.path.insert(0, MNX_ROOT)
        archs_dir = os.path.join(MNX_ROOT, "basicsr/models/archs")
        if archs_dir not in sys.path:
            sys.path.insert(0, archs_dir)
        if "mnx_orig_pkg" not in sys.modules:
            pkg = types.ModuleType("mnx_orig_pkg")
            pkg.__path__ = [archs_dir]
            sys.modules["mnx_orig_pkg"] = pkg
            load_mod("mnx_orig_pkg.layers", os.path.join(archs_dir, "layers.py"))
            load_mod("mnx_orig_pkg.arch_util", os.path.join(archs_dir, "arch_util.py"))
            load_mod("mnx_orig_pkg.Multinex", os.path.join(archs_dir, "Multinex_arch.py"))
        arch_cls = sys.modules["mnx_orig_pkg.Multinex"].Multinex
        with open(os.path.join(MNX_ROOT, "Options/Multinex_LOL-v2-real.yaml"), "r") as f:
            cfg = yaml.safe_load(f)["network_g"]
        cfg.pop("type", None)
        m = arch_cls(**cfg)
        ckpt = torch.load(os.path.join(MNX_ROOT, "pretrained_weights", weight_name), map_location="cpu", weights_only=False)
        sd = ckpt["params"] if isinstance(ckpt, dict) and "params" in ckpt else ckpt
        m.load_state_dict(sd, strict=True)
        m = m.to(device).eval()
        return m, sum(x.numel() for x in m.parameters()), lambda img: infer_standard(m, img, device, 32)

    return [
        {"id": "MobileIE_6Ch", "label": "MobileIE-6Ch (Stage4)", "tag": "MobileIE-6Ch (101.6K)", "group": "候选新模型", "build_avm": lambda: make_m6ch("avm_stage4"), "build_lijing": lambda: make_m6ch("lijing_stage4")},
        {"id": "FastLLVE", "label": "FastLLVE (4D IA-LUT)", "tag": "FastLLVE (4D-LUT 112K)", "group": "候选新模型", "build_avm": lambda: make_fastllve("avm_stage4"), "build_lijing": lambda: make_fastllve("lijing_stage4")},
        {"id": "L3IE_YUV", "label": "L3IE-YUV (YUV频域解耦)", "tag": "L3IE-YUV (106.5K)", "group": "候选新模型", "build_avm": lambda: make_l3ie("avm_stage4"), "build_lijing": lambda: make_l3ie("lijing_stage4")},
        {"id": "Multinex_Orig", "label": "Multinex 原版 (LOLv2R 44.6K)", "tag": "Multinex-Orig (44.6K)", "group": "Multinex原版与基线", "build_avm": lambda: make_multinex_orig("Multinex_LOL-v2-real.pth"), "build_lijing": lambda: make_multinex_orig("Multinex_LOL-v2-real.pth")},
        {"id": "Multinex_NoRef", "label": "Multinex 原版-NoRef (无参考 44.6K)", "tag": "Multinex-NoRef (44.6K)", "group": "Multinex原版与基线", "build_avm": lambda: make_multinex_orig("Multinex_dagger_NoRef.pth"), "build_lijing": lambda: make_multinex_orig("Multinex_dagger_NoRef.pth")},
        {"id": "Multinex_KDv2", "label": "MultinexV2-KD_v2 (车端微调基线)", "tag": "MultinexV2-KDv2 (169K)", "group": "Multinex原版与基线", "build_avm": make_mnx_kdv2, "build_lijing": make_mnx_kdv2},
        {"id": "Retinexformer", "label": "Retinexformer (LOLv2R)", "tag": "Retinexformer (1.61M)", "group": "已排除重型SOTA", "build_avm": make_retinexformer, "build_lijing": make_retinexformer},
        {"id": "SNR_Aware", "label": "SNR-Aware (LOLv2R)", "tag": "SNR-Aware (39.1M)", "group": "已排除重型SOTA", "build_avm": make_snr_aware, "build_lijing": make_snr_aware},
        {"id": "HVI_CIDNet", "label": "HVI-CIDNet (LOLv2R直推)", "tag": "HVI-CIDNet (1.98M)", "group": "已排除重型SOTA", "build_avm": make_hvi_cidnet, "build_lijing": make_hvi_cidnet},
        {"id": "DarkIR", "label": "DarkIR-m (CVPR25直推)", "tag": "DarkIR-m (3.32M)", "group": "已排除重型SOTA", "build_avm": make_darkir, "build_lijing": make_darkir},
        {"id": "SCI", "label": "SCI (TPAMI)", "tag": "SCI (0.3K)", "group": "已排除轻量开源", "build_avm": make_sci, "build_lijing": make_sci},
        {"id": "MobileIE_Orig", "label": "MobileIE 原版 (4.1K)", "tag": "MobileIE-Orig (4.1K)", "group": "已排除轻量开源", "build_avm": make_mobileie_orig, "build_lijing": make_mobileie_orig},
        {"id": "LiteIE", "label": "LiteIE", "tag": "LiteIE (0.1K)", "group": "已排除轻量开源", "build_avm": make_liteie, "build_lijing": make_liteie},
        {"id": "LYT_Net", "label": "LYT-Net (LOLv2R)", "tag": "LYT-Net (44.9K)", "group": "已排除轻量开源", "build_avm": make_lytnet, "build_lijing": make_lytnet},
        {"id": "ELD", "label": "ELD (物理噪声UNet)", "tag": "ELD (15.6M)", "group": "已排除物理/生成式", "build_avm": lambda: make_eld_or_led("ELD"), "build_lijing": lambda: make_eld_or_led("ELD")},
        {"id": "CoMoGAN", "label": "CoMoGAN (Night->Day)", "tag": "CoMoGAN (34.8M)", "group": "已排除物理/生成式", "build_avm": make_comogan, "build_lijing": make_comogan},
        {"id": "LED", "label": "LED (SonyA7S2 ProxyRAW)", "tag": "LED (7.76M)", "group": "已排除物理/生成式", "build_avm": lambda: make_eld_or_led("LED"), "build_lijing": lambda: make_eld_or_led("LED")},
        {"id": "LPDM", "label": "LPDM (扩散后处理)", "tag": "LPDM (96.0M)", "group": "已排除物理/生成式", "build_avm": make_lpdm, "build_lijing": make_lpdm},
    ]


# ---------------------------------------------------------------------------
# Dataset Loaders (All 5 Test Suites Across 3 Domains)
# ---------------------------------------------------------------------------
def load_all_datasets():
    # 1A. Public LOL-v2 Real_captured Test (25 evenly spaced pairs across 100 test pairs)
    low_files = sorted(glob.glob(os.path.join(LOLV2_TEST_DIR, "Low/*.png")))[::4]
    lolv2_pairs = []
    for lp in low_files:
        num = os.path.basename(lp).replace("low", "")
        gp = os.path.join(LOLV2_TEST_DIR, "Normal", f"normal{num}")
        if os.path.isfile(gp):
            lolv2_pairs.append((
                os.path.splitext(os.path.basename(lp))[0],
                np.asarray(Image.open(lp).convert("RGB"), dtype=np.float32),
                np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32),
            ))

    # 1B. Public DarkDriving (12 paired night driving scenes @ 960x768)
    dd_root = os.path.join(SA_ROOT, "darkdriving_eval")
    dd_pairs = []
    for lp in sorted(glob.glob(os.path.join(dd_root, "test_images/*.jpg"))):
        fn = os.path.basename(lp)
        gp = os.path.join(dd_root, "day_gt", fn)
        if os.path.isfile(gp):
            dd_pairs.append((
                os.path.splitext(fn)[0],
                np.asarray(Image.open(lp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR), dtype=np.float32),
                np.asarray(Image.open(gp).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR), dtype=np.float32),
            ))

    # 2A. Vehicle Paired NV12 Closed-Book `pos05` (4 views @ 960x768)
    avm_dir = os.path.join(MNX_ROOT, "datasets/avm_real_nv12_paired_20261203")
    pos05 = {}
    for c in range(4):
        low = np.asarray(Image.open(os.path.join(avm_dir, f"paired_png/low/pos05_cam{c}.png")).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR), dtype=np.float32)
        gt = np.asarray(Image.open(os.path.join(avm_dir, f"paired_png/gt/pos05_cam{c}.png")).convert("RGB").resize((960, 768), Image.Resampling.BILINEAR), dtype=np.float32)
        raw_nv = np.fromfile(os.path.join(avm_dir, f"pos05/dark/cam{c}_1920x1536_8f.nv12"), dtype=np.uint8)
        fsz = 1920 * 1536 * 3 // 2
        fr = raw_nv[: (len(raw_nv) // fsz) * fsz].reshape(-1, 1536 * 3 // 2, 1920)
        acc = []
        for f in fr:
            Y = f[:1536, :].astype(np.float32)
            uv = f[1536:, :].reshape(768, 960, 2).astype(np.float32)
            U = np.repeat(np.repeat(uv[..., 0], 2, 0), 2, 1) - 128.0
            V = np.repeat(np.repeat(uv[..., 1], 2, 0), 2, 1) - 128.0
            acc.append(np.clip(np.stack([Y + 1.402 * V, Y - 0.344136 * U - 0.714136 * V, Y + 1.772 * U], -1), 0, 255))
        d8 = cv2.resize(np.mean(acc, axis=0), (960, 768), interpolation=cv2.INTER_AREA).astype(np.float32)
        pos05[c] = {"low": low, "d8": d8, "gt": gt}

    # 2B. User's ET Car Real UYVY Captures (7 night/garage scenes resized to 960x768) + Headlight + Daytime Street
    et_in_dir = os.path.join(SA_ROOT, "quzao/lpdm_paper_avm/inputs")
    et_scenes = []
    for p in sorted(glob.glob(os.path.join(et_in_dir, "000*.png"))):
        if ":Zone" in p:
            continue
        et_scenes.append((
            os.path.splitext(os.path.basename(p))[0],
            np.asarray(Image.open(p).convert("RGB").resize((960, 768), Image.Resampling.BOX), dtype=np.float32),
        ))
    day_street = np.asarray(Image.open(os.path.join(et_in_dir, "6415817.jpg")).convert("RGB").resize((960, 768), Image.Resampling.BOX), dtype=np.float32)
    garage_dark = np.asarray(Image.open(os.path.join(et_in_dir, "01_garage_261130_front_38623077.png")).convert("RGB").resize((960, 768), Image.Resampling.BOX), dtype=np.float32)
    headlight_img = garage_dark.copy()  # Extreme-dark night road/garage + pure-white oncoming headlight core (480, 320)
    cv2.circle(headlight_img, (480, 320), 28, (255.0, 255.0, 255.0), -1)
    headlight_img = cv2.GaussianBlur(headlight_img, (15, 15), 4.0)
    cv2.circle(headlight_img, (480, 320), 14, (255.0, 255.0, 255.0), -1)

    # 3. Held-Out 12-Camera Lijing Lab Validation Set (960x540)
    lj_dir = os.path.join(MNX_ROOT, "datasets/lijing_0lc009b2_pairs_20261214/val")
    lijing_pairs = []
    for gp in sorted(glob.glob(os.path.join(lj_dir, "gt/*.png"))):
        pid = os.path.splitext(os.path.basename(gp))[0]
        lijing_pairs.append((
            pid,
            np.asarray(Image.open(os.path.join(lj_dir, "dark_1f", f"{pid}_f00.png")).convert("RGB"), dtype=np.float32),
            np.asarray(Image.open(gp).convert("RGB"), dtype=np.float32),
            np.asarray(Image.open(os.path.join(lj_dir, "mask", f"{pid}.png")).convert("L"), dtype=np.float32) / 255.0,
        ))

    print(
        f"[Datasets] LOL-v2={len(lolv2_pairs)} | DarkDriving={len(dd_pairs)} | pos05={len(pos05)} | "
        f"ET_Car={len(et_scenes)} | Lijing_Val={len(lijing_pairs)}",
        flush=True,
    )
    return {
        "lolv2": lolv2_pairs,
        "darkdriving": dd_pairs,
        "pos05": pos05,
        "et_scenes": et_scenes,
        "day_street": day_street,
        "garage_dark": garage_dark,
        "headlight_img": headlight_img,
        "lijing": lijing_pairs,
    }


def measure_latency_960x768(net_obj, infer_fn, sample_img: np.ndarray, device: torch.device, is_heavy: bool = False, mid: str = "") -> float:
    if not is_heavy and isinstance(net_obj, nn.Module) and mid not in ("ELD", "LED", "LPDM"):
        x = torch.rand(1, 3, 768, 960, device=device, dtype=torch.float32)
        with torch.inference_mode(), torch.autocast("cuda", enabled=(mid == "LYT_Net")):
            for _ in range(8):
                _ = net_obj(x)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            iters = 30
            for _ in range(iters):
                _ = net_obj(x)
            torch.cuda.synchronize(device)
        return round((time.perf_counter() - t0) * 1000.0 / iters, 2)
    _ = infer_fn(sample_img)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    iters = 2 if is_heavy else 10
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = infer_fn(sample_img)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round((time.perf_counter() - t0) * 1000.0 / iters, 2)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds = load_all_datasets()
    specs = build_all_model_runners(device)

    flat_floors = [
        ("cam0_floor_dark", 0, (460, 390, 140, 100)),
        ("cam0_floor_left", 0, (190, 390, 120, 90)),
        ("cam2_floor_flat", 2, (250, 410, 130, 100)),
        ("cam3_floor_flat", 3, (560, 430, 110, 100)),
    ]
    edge_rois = [
        ("thin_cables", 0, (110, 260, 130, 120)),
        ("dark_robot", 0, (740, 290, 130, 120)),
        ("text_zuoshi", 2, (400, 465, 110, 80)),
        ("shutter_slats", 3, (400, 165, 130, 110)),
    ]

    json_path = os.path.join(OUT_DIR, "grand_benchmark_metrics.json")
    cached_results = {}
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            cached_results = json.load(f)

    all_results = {}
    vis_cache = {
        "lolv2": {},       # low00698
        "darkdriving": {}, # 1_2_1729239273426078464
        "et_car0": {},     # 000010_1796801471584 (ET garage)
        "et_car1": {},     # 000130_1796810556847 (ET night road)
        "headlight": {},
        "daytime": {},
        "pos05_cam0": {},
        "pos05_cam2": {},
        "lijing_v0": {},   # office_02__pos01_20261212_194653_v0
        "lijing_p4": {},   # pos04_20261212_190612_v0 (marble floor)
    }

    dd_vis_item = next(x for x in ds["darkdriving"] if x[0].startswith("1_2_"))
    lj_v0_item = next(x for x in ds["lijing"] if x[0] == "office_02__pos01_20261212_194653_v0")
    lj_p4_item = next(x for x in ds["lijing"] if x[0] == "pos04_20261212_190612_v0")

    for sp in specs:
        mid = sp["id"]
        if mid in cached_results:
            print(f"\n>>> Reusing cached metrics & rendering gallery frames for [{mid}] ({sp['label']}) ...", flush=True)
            res = cached_results[mid]
            res["label"] = sp["label"]
            res["group"] = sp["group"]
            all_results[mid] = res
            _, _, fn_avm = sp["build_avm"]()
            vis_cache["lolv2"][mid] = fn_avm(ds["lolv2"][2][1])
            vis_cache["darkdriving"][mid] = fn_avm(dd_vis_item[1])
            vis_cache["pos05_cam0"][mid] = fn_avm(ds["pos05"][0]["low"])
            vis_cache["pos05_cam2"][mid] = fn_avm(ds["pos05"][2]["low"])
            vis_cache["et_car0"][mid] = fn_avm(ds["et_scenes"][0][1])
            vis_cache["et_car1"][mid] = fn_avm(ds["et_scenes"][1][1])
            vis_cache["headlight"][mid] = fn_avm(ds["headlight_img"])
            vis_cache["daytime"][mid] = fn_avm(ds["day_street"])
            del fn_avm
            gc.collect()
            torch.cuda.empty_cache()

            _, _, fn_lj = sp["build_lijing"]()
            vis_cache["lijing_v0"][mid] = fn_lj(lj_v0_item[1])
            vis_cache["lijing_p4"][mid] = fn_lj(lj_p4_item[1])
            del fn_lj
            gc.collect()
            torch.cuda.empty_cache()
            continue

        print(f"\n>>> Evaluating [{mid}] ({sp['label']}) ...", flush=True)
        net_avm, n_params, fn_avm = sp["build_avm"]()
        is_heavy = mid in ("LPDM", "SNR_Aware", "ELD", "LED", "CoMoGAN")
        lat_ms = measure_latency_960x768(net_avm, fn_avm, ds["day_street"], device, is_heavy=is_heavy, mid=mid)
        del net_avm

        # 1A. Public LOL-v2 Real Test
        lol_p, lol_s, lol_ch = [], [], []
        for sid, lq, gt in ds["lolv2"]:
            pr = fn_avm(lq)
            lol_p.append(psnr_f32(pr, gt))
            lol_s.append(ssim_gray(pr, gt))
            lol_ch.append(chroma_hf(pr))
            if sid == ds["lolv2"][2][0]:
                vis_cache["lolv2"][mid] = pr

        # 1B. Public DarkDriving
        dd_p, dd_s, dd_y, dd_w = [], [], [], []
        for sid, lq, gt in ds["darkdriving"]:
            pr = fn_avm(lq)
            dd_p.append(psnr_f32(pr, gt))
            dd_s.append(ssim_gray(pr, gt))
            yp = to_y(pr)
            dd_y.append(float(yp.mean()))
            dd_w.append(100.0 * float((yp >= 250.0).mean()))
            if sid.startswith("1_2_"):
                vis_cache["darkdriving"][mid] = pr

        # 2A. Vehicle Paired NV12 Closed-Book `pos05`
        p5_p, p5_s, p5_fch, p5_dch = [], [], [], []
        p5_preds = {}
        for c in range(4):
            pr = fn_avm(ds["pos05"][c]["low"])
            p5_preds[c] = pr
            p5_p.append(psnr_f32(pr, ds["pos05"][c]["gt"]))
            p5_s.append(ssim_gray(pr, ds["pos05"][c]["gt"]))
            p5_fch.append(chroma_hf(pr))
            p5_dch.append(chroma_hf(pr, to_y(ds["pos05"][c]["low"]) < 30.0))
        vis_cache["pos05_cam0"][mid] = p5_preds[0]
        vis_cache["pos05_cam2"][mid] = p5_preds[2]

        g_excs = []
        for _, c, (x, y, w, h) in flat_floors:
            patch = p5_preds[c][y : y + h, x : x + w]
            g_excs.append(float(patch[..., 1].mean() - 0.5 * (patch[..., 0].mean() + patch[..., 2].mean())))
        e_nccs = {}
        for ename, c, (x, y, w, h) in edge_rois:
            p_roi = p5_preds[c][y : y + h, x : x + w]
            r8_roi = ds["pos05"][c]["d8"][y : y + h, x : x + w]
            hp_p = (to_y(p_roi) - cv2.GaussianBlur(to_y(p_roi), (5, 5), 1.2)).ravel()
            hp_r = (to_y(r8_roi) - cv2.GaussianBlur(to_y(r8_roi), (5, 5), 1.2)).ravel()
            hp_p, hp_r = hp_p - hp_p.mean(), hp_r - hp_r.mean()
            e_nccs[ename] = float(np.dot(hp_p, hp_r) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_r) + 1e-8))

        # 2B. User's ET Car 7 Native Night/Garage Scenes + Headlight + Daytime Safety
        et_dy, et_ch, et_mud = [], [], []
        for idx, (sid, lq) in enumerate(ds["et_scenes"]):
            pr = fn_avm(lq)
            yin = to_y(lq)
            yout = to_y(pr)
            dm = yin <= 35.0
            et_dy.append(float(yout[dm].mean()) if dm.sum() > 100 else float(yout.mean()))
            et_ch.append(chroma_hf(pr, dm))
            et_mud.append(chroma_lf_mud(pr, dm))
            if idx == 0:
                vis_cache["et_car0"][mid] = pr
            elif idx == 1:
                vis_cache["et_car1"][mid] = pr

        pr_hl = fn_avm(ds["headlight_img"])
        hl_rgb = [round(float(v), 1) for v in pr_hl[320, 480]]
        vis_cache["headlight"][mid] = pr_hl

        pr_day = fn_avm(ds["day_street"])
        day_psnr = psnr_f32(pr_day, ds["day_street"])
        day_y = float(to_y(pr_day).mean())
        vis_cache["daytime"][mid] = pr_day

        del fn_avm
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Held-Out 12-Camera Lijing Lab Validation Set
        _, _, fn_lj = sp["build_lijing"]()
        lj_p, lj_s, lj_mch, lj_my, lj_ncc = [], [], [], [], []
        for pid, lq, gt, mask in ds["lijing"]:
            pr = fn_lj(lq)
            vm = mask > 0.5
            lj_p.append(psnr_f32(pr, gt, vm))
            lj_s.append(ssim_gray(pr, gt, vm))
            yin, ypr, ygt = to_y(lq), to_y(pr), to_y(gt)
            dm = vm & (yin < 25.0)
            lj_mch.append(chroma_lf_mud(pr, dm))
            y_lf_err = np.abs(cv2.GaussianBlur(ypr - ygt, (25, 25), 6.0))
            lj_my.append(float(y_lf_err[dm].mean()) if dm.sum() > 500 else 0.0)
            hp_p = (ypr - cv2.GaussianBlur(ypr, (5, 5), 1.2))[vm]
            hp_g = (ygt - cv2.GaussianBlur(ygt, (5, 5), 1.2))[vm]
            hp_p, hp_g = hp_p - hp_p.mean(), hp_g - hp_g.mean()
            lj_ncc.append(float(np.dot(hp_p, hp_g) / (np.linalg.norm(hp_p) * np.linalg.norm(hp_g) + 1e-8)))
            if pid == "office_02__pos01_20261212_194653_v0":
                vis_cache["lijing_v0"][mid] = pr
            elif pid == "pos04_20261212_190612_v0":
                vis_cache["lijing_p4"][mid] = pr

        del fn_lj
        gc.collect()
        torch.cuda.empty_cache()

        res = {
            "id": mid,
            "label": sp["label"],
            "group": sp["group"],
            "params": int(n_params),
            "latency_960x768_ms": lat_ms,
            "fps_960x768": round(1000.0 / max(lat_ms, 0.01), 1),
            "public_lolv2": {
                "psnr": round(float(np.mean(lol_p)), 2),
                "ssim": round(float(np.mean(lol_s)), 4),
                "chroma_hf": round(float(np.mean(lol_ch)), 3),
            },
            "public_darkdriving": {
                "psnr": round(float(np.mean(dd_p)), 2),
                "ssim": round(float(np.mean(dd_s)), 4),
                "out_y": round(float(np.mean(dd_y)), 1),
                "white_pct": round(float(np.mean(dd_w)), 3),
            },
            "et_pos05_paired": {
                "psnr": round(float(np.mean(p5_p)), 2),
                "ssim": round(float(np.mean(p5_s)), 4),
                "full_ch": round(float(np.mean(p5_fch)), 3),
                "dark30_ch": round(float(np.mean(p5_dch)), 3),
                "g_exc": round(float(np.mean(g_excs)), 2),
                "mean_edge_ncc": round(float(np.mean(list(e_nccs.values()))), 3),
                "edge_ncc": {k: round(v, 3) for k, v in e_nccs.items()},
            },
            "et_car_7scenes_safety": {
                "dark_out_y": round(float(np.mean(et_dy)), 1),
                "dark_chroma_hf": round(float(np.mean(et_ch)), 3),
                "dark_mud_lf": round(float(np.mean(et_mud)), 2),
                "headlight_core_rgb": hl_rgb,
                "headlight_min_ch": round(float(min(hl_rgb)), 1),
                "daytime_psnr": round(float(day_psnr), 2),
                "daytime_out_y": round(float(day_y), 1),
            },
            "lijing_lab_12cam": {
                "psnr": round(float(np.mean(lj_p)), 2),
                "ssim": round(float(np.mean(lj_s)), 4),
                "mud_ch": round(float(np.mean(lj_mch)), 2),
                "mud_y": round(float(np.mean(lj_my)), 2),
                "hp_ncc": round(float(np.mean(lj_ncc)), 3),
            },
        }
        all_results[mid] = res
        print(
            f"  [Summary {mid:14s}] Params={n_params/1e3:7.1f}K | 5090={lat_ms:6.2f}ms | "
            f"LOLv2={res['public_lolv2']['psnr']:.2f}dB | DD={res['public_darkdriving']['psnr']:.2f}dB | "
            f"pos05={res['et_pos05_paired']['psnr']:.2f}dB(NCC={res['et_pos05_paired']['mean_edge_ncc']:.3f}) | "
            f"ET_ch={res['et_car_7scenes_safety']['dark_chroma_hf']:.3f} HL={int(res['et_car_7scenes_safety']['headlight_min_ch'])} DayP={res['et_car_7scenes_safety']['daytime_psnr']:.1f} | "
            f"Lijing={res['lijing_lab_12cam']['psnr']:.2f}dB(mud={res['lijing_lab_12cam']['mud_ch']:.2f},NCC={res['lijing_lab_12cam']['hp_ncc']:.3f})",
            flush=True,
        )

    with open(os.path.join(OUT_DIR, "grand_benchmark_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # -----------------------------------------------------------------------
    # Build Visual Comparison Sheets (Including Multinex Original & Multinex-NoRef!)
    # -----------------------------------------------------------------------
    tag_map = {sp["id"]: sp["tag"] for sp in specs}
    key_models = [
        "MobileIE_6Ch",
        "FastLLVE",
        "L3IE_YUV",
        "Multinex_Orig",
        "Multinex_NoRef",
        "Multinex_KDv2",
        "Retinexformer",
        "HVI_CIDNet",
        "DarkIR",
        "SCI",
        "MobileIE_Orig",
        "LYT_Net",
        "LED",
        "LPDM",
    ]

    def color_for(mid: str):
        if mid == "MobileIE_6Ch":
            return (80, 255, 120)
        if mid in ("FastLLVE", "L3IE_YUV"):
            return (120, 230, 255)
        if mid in ("Multinex_Orig", "Multinex_NoRef", "Multinex_KDv2"):
            return (255, 240, 120)
        return (255, 190, 160)

    # Sheet 1: ET Car Real Captures (Garage + Night Road) + Headlight Safety + Daytime Street
    tw, th = 300, 240
    et_rows = [
        ("ET_Garage_000010", ds["et_scenes"][0][1], vis_cache["et_car0"]),
        ("ET_NightRoad_000130", ds["et_scenes"][1][1], vis_cache["et_car1"]),
        ("Headlight_255_Safety", ds["headlight_img"], vis_cache["headlight"]),
        ("Daytime_Identity", ds["day_street"], vis_cache["daytime"]),
    ]
    pil_rows = []
    for sname, inp_img, pred_map in et_rows:
        tiles = [draw_tag(inp_img, f"Input: {sname}", (255, 220, 120), (tw, th))]
        for mid in key_models:
            if mid not in pred_map:
                continue
            pr = pred_map[mid]
            short_t = tag_map[mid].split(" ")[0]
            if "Headlight" in sname:
                tag = f"{short_t} Lamp={int(all_results[mid]['et_car_7scenes_safety']['headlight_min_ch'])}"
            elif "Daytime" in sname:
                tag = f"{short_t} P={all_results[mid]['et_car_7scenes_safety']['daytime_psnr']:.1f}dB"
            else:
                tag = f"{short_t} Y={to_y(pr).mean():.0f} ch={chroma_hf(pr):.2f}"
            tiles.append(draw_tag(pr, tag, color_for(mid), (tw, th)))
        rim = Image.new("RGB", (tw * len(tiles), th))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * tw, 0))
        pil_rows.append(rim)
    sheet_et = Image.new("RGB", (pil_rows[0].width, th * len(pil_rows)))
    for i, r in enumerate(pil_rows):
        sheet_et.paste(r, (0, i * th))
    sheet_et.save(os.path.join(OUT_DIR, "01_et_car_and_safety_14models.png"))
    sheet_et.save(os.path.join(OUT_DIR, "01_et_car_and_safety_12models.png"))

    # Sheet 2: 3x Zoomed ROI Shootout on ET/SA8255P `pos05` (Thin Cables, Text "左视", Flat Dark Floor)
    zw, zh = 290, 225
    p5_rois = [
        ("Thin_Cables", 0, (110, 260, 130, 120)),
        ("Text_ZuoShi", 2, (400, 465, 110, 80)),
        ("Dark_Floor_Noise", 0, (460, 390, 140, 100)),
    ]
    p5_rows = []
    for rname, cam_idx, (x, y, w, h) in p5_rois:
        inp_c = np.clip(ds["pos05"][cam_idx]["low"][y : y + h, x : x + w] * 2.5, 0, 255)
        gt_c = ds["pos05"][cam_idx]["gt"][y : y + h, x : x + w]
        cache_k = "pos05_cam0" if cam_idx == 0 else "pos05_cam2"
        tiles = [draw_tag(inp_c, f"{rname} In(x2.5)", (255, 220, 120), (zw, zh))]
        for mid in key_models:
            if mid not in vis_cache[cache_k]:
                continue
            crop = vis_cache[cache_k][mid][y : y + h, x : x + w]
            r = all_results[mid]["et_pos05_paired"]
            short_t = tag_map[mid].split(" ")[0]
            tiles.append(draw_tag(crop, f"{short_t} P={r['psnr']:.1f} N={r['mean_edge_ncc']:.2f}", color_for(mid), (zw, zh)))
        tiles.append(draw_tag(gt_c, "Vehicle GT (3x)", (120, 230, 255), (zw, zh)))
        rim = Image.new("RGB", (zw * len(tiles), zh))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * zw, 0))
        p5_rows.append(rim)
    sheet_p5 = Image.new("RGB", (p5_rows[0].width, zh * len(p5_rows)))
    for i, r in enumerate(p5_rows):
        sheet_p5.paste(r, (0, i * zh))
    sheet_p5.save(os.path.join(OUT_DIR, "02_et_pos05_3x_zoom_14models.png"))
    sheet_p5.save(os.path.join(OUT_DIR, "02_et_pos05_3x_zoom_12models.png"))

    # Sheet 3: 3x Zoomed ROI Shootout on Lijing Lab (`Blinds_Slats` & `Marble_Floor_Mud`)
    lj_map = {pid: (lq, gt) for pid, lq, gt, _ in ds["lijing"]}
    lj_rois = [
        ("Lab_Blinds", "office_02__pos01_20261212_194653_v0", "lijing_v0", (5, 105, 145, 210)),
        ("Lab_Tape_Chair", "office_02__pos01_20261212_194653_v0", "lijing_v0", (220, 320, 360, 425)),
        ("Marble_AntiMud", "pos04_20261212_190612_v0", "lijing_p4", (310, 340, 450, 445)),
    ]
    lj_rows = []
    for rname, pid, ck_key, (x0, y0, x1, y1) in lj_rois:
        lq_f, gt_f = lj_map[pid]
        tiles = [draw_tag(np.clip(lq_f[y0:y1, x0:x1] * 3.5, 0, 255), f"{rname} In(x3.5)", (255, 220, 120), (zw, zh))]
        for mid in key_models:
            if mid not in vis_cache[ck_key]:
                continue
            crop = vis_cache[ck_key][mid][y0:y1, x0:x1]
            r = all_results[mid]["lijing_lab_12cam"]
            short_t = tag_map[mid].split(" ")[0]
            tiles.append(draw_tag(crop, f"{short_t} P={r['psnr']:.1f} mud={r['mud_ch']:.1f}", color_for(mid), (zw, zh)))
        tiles.append(draw_tag(gt_f[y0:y1, x0:x1], "Lab Lit GT (3x)", (120, 230, 255), (zw, zh)))
        rim = Image.new("RGB", (zw * len(tiles), zh))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * zw, 0))
        lj_rows.append(rim)
    sheet_lj = Image.new("RGB", (lj_rows[0].width, zh * len(lj_rows)))
    for i, r in enumerate(lj_rows):
        sheet_lj.paste(r, (0, i * zh))
    sheet_lj.save(os.path.join(OUT_DIR, "03_lijing_lab_3x_zoom_14models.png"))
    sheet_lj.save(os.path.join(OUT_DIR, "03_lijing_lab_3x_zoom_12models.png"))

    # Sheet 4: Public Benchmarks (`LOL-v2 Real` + `DarkDriving`)
    lol_sid, lol_lq, lol_gt = ds["lolv2"][2]
    dd_sid, dd_lq, dd_gt = next(x for x in ds["darkdriving"] if x[0].startswith("1_2_"))
    pub_rows = []
    for rname, lq_f, gt_f, ck_key, m_key in [
        ("LOLv2_Real", lol_lq, lol_gt, "lolv2", "public_lolv2"),
        ("DarkDriving", dd_lq, dd_gt, "darkdriving", "public_darkdriving"),
    ]:
        tiles = [draw_tag(lq_f, f"{rname} Input", (255, 220, 120), (tw, th))]
        for mid in key_models:
            if mid not in vis_cache[ck_key]:
                continue
            r = all_results[mid][m_key]
            short_t = tag_map[mid].split(" ")[0]
            tiles.append(draw_tag(vis_cache[ck_key][mid], f"{short_t} P={r['psnr']:.1f} S={r['ssim']:.2f}", color_for(mid), (tw, th)))
        tiles.append(draw_tag(gt_f, f"{rname} GT", (120, 230, 255), (tw, th)))
        rim = Image.new("RGB", (tw * len(tiles), th))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * tw, 0))
        pub_rows.append(rim)
    sheet_pub = Image.new("RGB", (pub_rows[0].width, th * len(pub_rows)))
    for i, r in enumerate(pub_rows):
        sheet_pub.paste(r, (0, i * th))
    sheet_pub.save(os.path.join(OUT_DIR, "04_public_lolv2_darkdriving_14models.png"))
    sheet_pub.save(os.path.join(OUT_DIR, "04_public_lolv2_darkdriving_12models.png"))

    # Sheet 5: Focused 6-Way Head-to-Head Zoom Gallery (MobileIE-6Ch vs FastLLVE vs L3IE-YUV vs Multinex-Orig vs Multinex-NoRef vs MultinexV2-KDv2)
    top6 = ["MobileIE_6Ch", "FastLLVE", "L3IE_YUV", "Multinex_Orig", "Multinex_NoRef", "Multinex_KDv2"]
    hw, hh = 340, 255
    h2h_rows = []
    for rname, inp_c, crops_dict, gt_c in [
        (
            "ET_pos05_Cables(3x)",
            np.clip(ds["pos05"][0]["low"][260:380, 110:240] * 2.5, 0, 255),
            {m: vis_cache["pos05_cam0"][m][260:380, 110:240] for m in top6},
            ds["pos05"][0]["gt"][260:380, 110:240],
        ),
        (
            "ET_pos05_Text(3x)",
            np.clip(ds["pos05"][2]["low"][465:545, 400:510] * 2.5, 0, 255),
            {m: vis_cache["pos05_cam2"][m][465:545, 400:510] for m in top6},
            ds["pos05"][2]["gt"][465:545, 400:510],
        ),
        (
            "ET_Garage_000010",
            ds["et_scenes"][0][1][320:560, 300:620],
            {m: vis_cache["et_car0"][m][320:560, 300:620] for m in top6},
            ds["et_scenes"][0][1][320:560, 300:620],
        ),
        (
            "Headlight_255_Core",
            ds["headlight_img"][220:420, 350:610],
            {m: vis_cache["headlight"][m][220:420, 350:610] for m in top6},
            ds["headlight_img"][220:420, 350:610],
        ),
        (
            "Lijing_Blinds(3x)",
            np.clip(lj_map["office_02__pos01_20261212_194653_v0"][0][105:210, 5:145] * 3.5, 0, 255),
            {m: vis_cache["lijing_v0"][m][105:210, 5:145] for m in top6},
            lj_map["office_02__pos01_20261212_194653_v0"][1][105:210, 5:145],
        ),
        (
            "Lijing_Marble(3x)",
            np.clip(lj_map["pos04_20261212_190612_v0"][0][340:445, 310:450] * 3.5, 0, 255),
            {m: vis_cache["lijing_p4"][m][340:445, 310:450] for m in top6},
            lj_map["pos04_20261212_190612_v0"][1][340:445, 310:450],
        ),
    ]:
        tiles = [draw_tag(inp_c, f"{rname} Input", (255, 220, 120), (hw, hh))]
        for m in top6:
            tiles.append(draw_tag(crops_dict[m], tag_map[m], color_for(m), (hw, hh)))
        tiles.append(draw_tag(gt_c, "Reference / Input", (120, 230, 255), (hw, hh)))
        rim = Image.new("RGB", (hw * len(tiles), hh))
        for i, t in enumerate(tiles):
            rim.paste(t, (i * hw, 0))
        h2h_rows.append(rim)
    sheet_h2h = Image.new("RGB", (h2h_rows[0].width, hh * len(h2h_rows)))
    for i, r in enumerate(h2h_rows):
        sheet_h2h.paste(r, (0, i * hh))
    sheet_h2h.save(os.path.join(OUT_DIR, "00_top6_with_multinex_orig_3x.png"))
    sheet_h2h.save(os.path.join(OUT_DIR, "00_top4_candidates_head2head_3x.png"))

    print(f"\n[ALL DONE] Metrics & 5 visual comparison galleries saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
