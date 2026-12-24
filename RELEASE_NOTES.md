# Release Notes

## 2026-12-24 · SA8295P 车机消绿保真低光增强模型（MobileIE V1-V262Color & Turbo）与多代实验归档

- **SA8295P 车端消绿光与高帧率模型**　新增 `MobileIE-6Ch V1-V262Color`（重参数化折叠后 `151,739` 参数、`0` 个 `BN`）与面向高通 `QNN GPU / HTP V68` 算子融合蒸馏的极速版 `MobileIE-6Ch V1-V262Color-Turbo`（`174,424` 参数、`0` 个 `BN`、编译后仅 `107` 个 QNN 节点）。在 ET 环视 `session_20261222_174412` 全量 96 帧盲测中压平充电桩漫射绿光（`abs_green = 1.88~2.05 DN`），保留蓝色车牌、暖色墙面、物理绿色指示灯及白天绿牌直出，同时避免单帧高频噪点放大（`y_hf = 2.35~3.74 DN`）。
- **车机实测帧率与前处理修复**　在 `SA8295P` 车机（`1920×1536 -> 960×768` 全分辨率并排实时对比）上，`QNN GPU` 单帧推理耗时由 `553.5 ms`（`1.0 FPS`）降至 `80.7 ms`（约 `11.0~11.7 FPS`）；配合 `-O3` 4 线程 `BT.601 Full-Range` 图像转换、UI 三缓冲零拷贝及左侧 `1920×1536` 原生分辨率直出解耦，彻底修复暗部 `y - 16` 黑洞截断与切模型原图变糊问题。
- **工程整理与多代脚本归档**　整理 `tools/avm`、`tools/mobileie_6ch*`、`tools/v25_lab`、`tools/v26*`、`orin_lijing_deploy` 等评测、消融、蒸馏与车端一键编译部署脚本。

[SA8295P 权重说明](pretrained_weights/sa8295_mobileie/README.md) · [车端部署脚本](tools/mobileie_6ch_v1_opt/deploy_v1_v262color_sa8295.sh)

## 2026-12-15 · 车载低光增强模型归档

本次整理本分支已训练的车载模型，保留原有 Multinex 和 Nano 权重、版本号及许可文件。

- **权重**　新增 16 份 PyTorch 快照。C16 系列覆盖 V2、V2.1、V2.2、F_realbank、F1_realcurve、G1、F050_FC、KD_v2 和 QAT_v2。丽景系列覆盖 V23-C32/C48 与 V24-C24/C32。每份权重记录原始实验路径、训练轮次、通道数、BN 折叠状态和 SHA-256。
- **推理与导出**　提供图片目录、YUYV/UYVY 和 V4L2 输入，支持自动识别架构、加载已折叠 BN 的 QAT 权重、导出 ONNX 和构建 TensorRT FP16 引擎。
- **训练与评测**　加入 V2 系列训练、蒸馏和量化感知训练脚本，丽景数据准备、单帧与 8 帧对照、pos05 和分辨率评测。保留原始采集数据在本地，推理和权重自检无需训练集。
- **选型**　丽景 12 路静态验证中，同一 8 帧平均输入下，V23-C48 的百叶窗条纹更明显，V24-C24 的平坦区域波动更小。旧版 pos05 对照中，KD_v2 和 QAT_v2 均降低了彩噪，但没有在所有边缘指标上超过 F_realbank。

[模型下载与详细对比](pretrained_weights/avm/README.md) · [来源清单](pretrained_weights/avm/checkpoints.csv) · [校验值](pretrained_weights/avm/SHA256SUMS)

## v1.0.1-license-clarification

Clarifies licensing and commercial-use terms. Multinex is source-available for non-commercial research and educational use under PolyForm Noncommercial 1.0.0. Commercial use requires separate written permission.

This clarification applies to original Multinex source code, model definitions, documentation, pretrained weights, checkpoints, configuration files, and related model materials authored by Alexandru Brateanu, unless otherwise stated. Third-party components remain under their original licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
