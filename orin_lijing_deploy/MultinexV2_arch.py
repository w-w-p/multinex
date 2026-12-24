import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, relu: bool = True, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """HTP-friendly residual block: pure 3x3 Conv + BN + ReLU (BN folds into Conv at export)."""
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = ConvBNReLU(ch, ch, k=3, s=1, p=1, relu=True)
        self.conv2 = ConvBNReLU(ch, ch, k=3, s=1, p=1, relu=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class LightSE(nn.Module):
    """1x1 Conv-based channel attention (zero Reshape nodes for QNN HTP)."""
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(self.pool(x)), inplace=True)))
        return x * w


class MultinexV2(nn.Module):
    """HTP/INT8-friendly multi-scale low-light enhancer for full-res 960x768 AVM fisheye.

    Key design changes vs Multinex v1:
      - Removes external 240x192/320x256 residual scaling wrapper.
      - Uses PixelUnshuffle(2) -> 3-level lightweight U-Net -> PixelShuffle(2) to keep
        full-resolution texture bandwidth while achieving large receptive field for denoising.
      - Removes ChrominanceExtractor divisions (chroma_rg, hsv_s) that explode on 1-LSB dark JPEG blocks.
      - Removes LayerNorm and unbounded feature products; uses foldable Conv+BN+ReLU only.
    """
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_ch: int = 16):
        super().__init__()
        c1 = base_ch          # 16 at 384x480
        c2 = base_ch * 2      # 32 at 192x240
        c3 = base_ch * 3      # 48 at 96x120

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)

        # Encoder Level 1 (384x480)
        self.enc1_1 = ConvBNReLU(in_ch * 4, c1, k=3, s=1, p=1, relu=True)
        self.enc1_2 = ConvBNReLU(c1, c1, k=3, s=1, p=1, relu=True)

        # Encoder Level 2 (192x240)
        self.down1 = ConvBNReLU(c1, c2, k=3, s=2, p=1, relu=True)
        self.enc2_1 = ResBlock(c2)
        self.enc2_2 = ResBlock(c2)

        # Bottleneck Level 3 (96x120)
        self.down2 = ConvBNReLU(c2, c3, k=3, s=2, p=1, relu=True)
        self.bot_1 = ResBlock(c3)
        self.bot_2 = ResBlock(c3)
        self.bot_se = LightSE(c3, reduction=4)

        # Decoder Level 2 (192x240)
        self.up2_proj = ConvBNReLU(c3, c2, k=1, s=1, p=0, relu=True)
        self.dec2 = ResBlock(c2)

        # Decoder Level 1 (384x480)
        self.up1_proj = ConvBNReLU(c2, c1, k=1, s=1, p=0, relu=True)
        self.dec1 = ConvBNReLU(c1, c1, k=3, s=1, p=1, relu=True)

        # Full-res residual head via PixelShuffle(2)
        self.head = nn.Conv2d(c1, out_ch * 4, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_un = self.unshuffle(x)               # [B, 12, H/2, W/2]

        e1 = self.enc1_2(self.enc1_1(x_un))    # [B, c1, H/2, W/2]
        e2 = self.enc2_2(self.enc2_1(self.down1(e1)))  # [B, c2, H/4, W/4]
        b = self.bot_se(self.bot_2(self.bot_1(self.down2(e2))))  # [B, c3, H/8, W/8]

        u2 = F.interpolate(b, scale_factor=2.0, mode='bilinear', align_corners=False)
        d2 = self.dec2(self.up2_proj(u2) + e2)

        u1 = F.interpolate(d2, scale_factor=2.0, mode='bilinear', align_corners=False)
        d1 = self.dec1(self.up1_proj(u1) + e1)

        delta = self.shuffle(self.head(d1))    # [B, 3, H, W]
        return torch.clamp(x + delta, 0.0, 1.0)


class DilatedContextBlockV23(nn.Module):
    """Multi-scale dilated context block (100% BN-foldable ConvBNReLU + LightSE) for global dark-floor uniformity."""
    def __init__(self, ch: int):
        super().__init__()
        b1 = ch // 3
        b2 = ch // 3
        b3 = ch - b1 - b2
        self.d1 = ConvBNReLU(ch, b1, k=3, s=1, p=1, relu=True, dilation=1)
        self.d2 = ConvBNReLU(ch, b2, k=3, s=1, p=2, relu=True, dilation=2)
        self.d4 = ConvBNReLU(ch, b3, k=3, s=1, p=4, relu=True, dilation=4)
        self.fuse = ConvBNReLU(ch, ch, k=1, s=1, p=0, relu=False)
        self.se = LightSE(ch, reduction=4)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.d1(x), self.d2(x), self.d4(x)], dim=1)
        y = self.se(self.fuse(y))
        return self.act(x + y)


class MultinexV23(nn.Module):
    """HTP/INT8-friendly MultinexV2.3 engineered for extreme-dark underground garages (Y=2..15).

    Upgrades over MultinexV2 (~202K params at base_ch=16, 100% BN-foldable):
      1. Large receptive field bottleneck (DilatedContextBlockV23: d=1,2,4 + LightSE) to eliminate
         30-100 px low-frequency brown/green "mud blobs" on dark garage floors.
      2. Full-resolution high-frequency bypass (960x768 Conv3x3 3->8->3) so thin lines/text survive
         without squeezing all high-frequency energy through PixelUnshuffle(2).
      3. Bounded gain + residual output head: clamp(x * (1 + max_gain * sigmoid(g)) + delta + hf, 0, 1)
         preserving faint dark edges cleanly while keeping activations bounded for A16W8/A8W8 HTP.
    """
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_ch: int = 16, hf_ch: int = 8, max_gain: float = 4.0):
        super().__init__()
        c1 = base_ch          # 16 at 384x480
        c2 = base_ch * 2      # 32 at 192x240
        c3 = base_ch * 3      # 48 at 96x120
        self.out_ch = out_ch
        self.max_gain = float(max_gain)

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(2)

        # Encoder Level 1 (384x480)
        self.enc1_1 = ConvBNReLU(in_ch * 4, c1, k=3, s=1, p=1, relu=True)
        self.enc1_2 = ConvBNReLU(c1, c1, k=3, s=1, p=1, relu=True)

        # Encoder Level 2 (192x240)
        self.down1 = ConvBNReLU(c1, c2, k=3, s=2, p=1, relu=True)
        self.enc2_1 = ResBlock(c2)
        self.enc2_2 = ResBlock(c2)

        # Bottleneck Level 3 (96x120) with wide dilated context
        self.down2 = ConvBNReLU(c2, c3, k=3, s=2, p=1, relu=True)
        self.bot_1 = ResBlock(c3)
        self.bot_ctx = DilatedContextBlockV23(c3)
        self.bot_2 = ResBlock(c3)
        self.bot_se = LightSE(c3, reduction=4)

        # Decoder Level 2 (192x240)
        self.up2_proj = ConvBNReLU(c3, c2, k=1, s=1, p=0, relu=True)
        self.dec2 = ResBlock(c2)

        # Decoder Level 1 (384x480)
        self.up1_proj = ConvBNReLU(c2, c1, k=1, s=1, p=0, relu=True)
        self.dec1 = ConvBNReLU(c1, c1, k=3, s=1, p=1, relu=True)

        # Full-res bounded gain + residual head via PixelShuffle(2)
        self.head = nn.Conv2d(c1, out_ch * 2 * 4, kernel_size=3, stride=1, padding=1, bias=True)

        # Full-res lightweight high-frequency bypass (960x768)
        self.hf_in = ConvBNReLU(in_ch, hf_ch, k=3, s=1, p=1, relu=True)
        self.hf_out = nn.Conv2d(hf_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        nn.init.zeros_(self.hf_out.weight)
        nn.init.zeros_(self.hf_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_un = self.unshuffle(x)

        e1 = self.enc1_2(self.enc1_1(x_un))
        e2 = self.enc2_2(self.enc2_1(self.down1(e1)))
        b = self.bot_se(self.bot_2(self.bot_ctx(self.bot_1(self.down2(e2)))))

        u2 = F.interpolate(b, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(self.up2_proj(u2) + e2)

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.dec1(self.up1_proj(u1) + e1)

        out_pair = self.shuffle(self.head(d1))   # [B, 6, H, W]
        gain_raw = out_pair[:, :self.out_ch, :, :]
        delta = out_pair[:, self.out_ch:, :, :]
        gain = 1.0 + self.max_gain * torch.sigmoid(gain_raw)

        hf = self.hf_out(self.hf_in(x))
        return torch.clamp(x * gain + delta + hf, 0.0, 1.0)


class MultinexV24(nn.Module):
    """5-scale Global-Context Illumination + Bounded-Detail U-Net (NVIDIA Orin FP16 TensorRT oriented).

    Specifically designed to eliminate BOTH chroma mud blobs AND 60px luminance blotches on
    pitch-black floors/desks (Y=4..15):
      1. 5 resolution scales (H/2 -> H/4 -> H/8 -> H/16 -> H/32 + Global AvgPool context),
         giving full-frame receptive field so uniform dark floors get globally consistent tone.
      2. Smooth Illumination & Pedestal head predicted at H/4 and bilinearly upsampled:
         - gain in [1.0, 15.0] smoothly lifts Y=5..15 without forcing an unconstrained additive head
           to hallucinate local 60px brightness islands.
         - pedestal in [-0.08, +0.18] cleanly corrects camera dark bias (e.g. Lijing magenta shift).
      3. Bounded Detail Residual (0.25 * tanh) combining d1 PixelShuffle + full-res HF bypass
         recovers fine floor seams, caution tape, and cables without blotchy artifacts.
      4. 100% ConvBNReLU / bilinear / PixelShuffle — fully BN-foldable and TRT FP16 native.
      Note: H and W must be multiples of 32 (e.g. 960x544, 1920x1088, 384x384).
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 3, base_ch: int = 24, max_gain: float = 14.0):
        super().__init__()
        self.out_ch = out_ch
        self.max_gain = float(max_gain)
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 4
        c5 = base_ch * 4

        self.unshuffle = nn.PixelUnshuffle(2)  # H/2
        self.enc1_1 = ConvBNReLU(in_ch * 4, c1, k=3, s=1, p=1)
        self.enc1_2 = ConvBNReLU(c1, c1, k=3, s=1, p=1)

        self.down1 = ConvBNReLU(c1, c2, k=3, s=2, p=1)  # H/4
        self.enc2_1 = ResBlock(c2)
        self.enc2_2 = ResBlock(c2)

        self.down2 = ConvBNReLU(c2, c3, k=3, s=2, p=1)  # H/8
        self.enc3_1 = ResBlock(c3)
        self.enc3_2 = ResBlock(c3)

        self.down3 = ConvBNReLU(c3, c4, k=3, s=2, p=1)  # H/16
        self.enc4_1 = ResBlock(c4)

        self.down4 = ConvBNReLU(c4, c5, k=3, s=2, p=1)  # H/32
        self.bot_1 = ResBlock(c5)
        self.bot_se = LightSE(c5)
        self.global_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c5, c5, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c5, c5, kernel_size=1, bias=True),
        )

        self.up4_proj = ConvBNReLU(c5, c4, k=1, s=1, p=0)
        self.dec4 = ResBlock(c4)

        self.up3_proj = ConvBNReLU(c4, c3, k=1, s=1, p=0)
        self.dec3 = ResBlock(c3)

        self.up2_proj = ConvBNReLU(c3, c2, k=1, s=1, p=0)
        self.dec2 = ResBlock(c2)

        # Smooth Illumination + Pedestal head at H/8 (from d3 with 1/16, 1/32 & global context -> zero 60px blotches!)
        self.illum_head = nn.Sequential(
            ConvBNReLU(c3, c2, k=3, s=1, p=1),
            nn.Conv2d(c2, out_ch * 2, kernel_size=3, stride=1, padding=1, bias=True),
        )
        nn.init.zeros_(self.illum_head[1].weight)
        nn.init.zeros_(self.illum_head[1].bias)

        self.up1_proj = ConvBNReLU(c2, c1, k=1, s=1, p=0)
        self.dec1 = ConvBNReLU(c1, c1, k=3, s=1, p=1)

        self.detail_head = nn.Conv2d(c1, out_ch * 4, kernel_size=3, stride=1, padding=1, bias=True)
        nn.init.zeros_(self.detail_head.weight)
        nn.init.zeros_(self.detail_head.bias)
        self.shuffle = nn.PixelShuffle(2)

        # Full-res high-frequency bypass
        hf_ch = max(12, base_ch // 2)
        self.hf_in = ConvBNReLU(in_ch, hf_ch, k=3, s=1, p=1, relu=True)
        self.hf_out = nn.Conv2d(hf_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        nn.init.zeros_(self.hf_out.weight)
        nn.init.zeros_(self.hf_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x_un = self.unshuffle(x)

        e1 = self.enc1_2(self.enc1_1(x_un))
        e2 = self.enc2_2(self.enc2_1(self.down1(e1)))
        e3 = self.enc3_2(self.enc3_1(self.down2(e2)))
        e4 = self.enc4_1(self.down3(e3))
        b = self.bot_se(self.bot_1(self.down4(e4)))
        b = b + self.global_fc(b)

        d4 = self.dec4(self.up4_proj(F.interpolate(b, size=e4.shape[-2:], mode='bilinear', align_corners=False)) + e4)
        d3 = self.dec3(self.up3_proj(F.interpolate(d4, size=e3.shape[-2:], mode='bilinear', align_corners=False)) + e3)
        d2 = self.dec2(self.up2_proj(F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)) + e2)

        # Smooth full-res illumination gain + dark pedestal from H/8 (globally consistent floor/desk tone)
        illum_8 = self.illum_head(d3)
        illum_full = F.interpolate(illum_8, size=(h, w), mode='bilinear', align_corners=False)
        gain = 1.0 + self.max_gain * torch.sigmoid(illum_full[:, :self.out_ch, :, :])
        pedestal = 0.06 + 0.16 * torch.tanh(illum_full[:, self.out_ch:, :, :])  # [-0.10, +0.22]

        # Tightly-bounded high-frequency detail + denoising residual (cannot paint large luminance clouds)
        d1 = self.dec1(self.up1_proj(F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)) + e1)
        detail = 0.15 * torch.tanh(self.shuffle(self.detail_head(d1)) + self.hf_out(self.hf_in(x)))

        return torch.clamp(x * gain + pedestal + detail, 0.0, 1.0)


def fold_bn_into_conv(module: nn.Module) -> nn.Module:
    """Fold all ConvBNReLU.bn into ConvBNReLU.conv in-place for clean ONNX/HTP export."""
    module.eval()
    for m in module.modules():
        if isinstance(m, ConvBNReLU) and isinstance(m.bn, nn.BatchNorm2d):
            conv = m.conv
            bn = m.bn
            new_conv = nn.Conv2d(
                conv.in_channels,
                conv.out_channels,
                conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                dilation=conv.dilation,
                groups=conv.groups,
                bias=True,
            ).to(conv.weight.device)
            with torch.no_grad():
                std = torch.sqrt(bn.running_var + bn.eps)
                scale = bn.weight / std
                new_conv.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
                b_c = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                new_conv.bias.copy_((b_c - bn.running_mean) * scale + bn.bias)
            m.conv = new_conv
            m.bn = nn.Identity()
    return module


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
