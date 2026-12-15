# 车载低光增强模型 · 2026-12-15

这批权重来自本分支的环视相机实验，与上游论文的 LOL 系列分开存放。C16 表示网络基础通道数为 16。V2、V23、V24 分别对应三种网络结构。KD 表示知识蒸馏，QAT 表示量化感知训练。

## 先试哪一个

| 场景 | 建议起点 | 关注点 |
| --- | --- | --- |
| 回看早期实车效果 | [F_realbank_latest](F_realbank_latest.pth) 和 [F_realbank_best](F_realbank_best.pth) | 历史 pos05 和跨数据集对比用了第 16 轮 latest，部分夜景对比用了第 12 轮 best。按 FB-Real 查找时请对照这两份文件 |
| 轻量 C16 | [KD_v2](KD_v2_c16.pth) | 保留约 16.9 万参数，适合作为轻量基线 |
| 量化评估 | [QAT_v2](QAT_v2_c16.pth) | 已折叠批归一化层（BN），仍需针对目标平台转换和验证 |
| 丽景相机，优先看纹理 | [V23-C48](v23_c48.pth) | 百叶窗条纹更突出，同时检查墙面斑块及噪点 |
| 丽景相机，优先看平坦区 | [V24-C24](v24_c24.pth) | 地面平坦区波动较小，弱条纹容易被压低 |

### 其余对照版本

| 权重 | 保留用途 |
| --- | --- |
| [V2-C16](v2_c16.pth) / [V2.1-C16](v21_c16.pth) | 早期轻量残差网络及后续训练基线 |
| [V2.2-KD](v22_kd_c16.pth) / [V2.2-QAT](v22_qat_c16.pth) | 早期蒸馏和量化实验，与后来的 KD_v2 和 QAT_v2 分开记录 |
| [F1_realcurve](F1_realcurve.pth) / [G1_flat](G1_flat.pth) / [G1_all](G1_all.pth) | 对比实测偏色曲线、平坦区域和全图噪声建模 |
| [F050_FC](F050_FC.pth) | 频域损失与平坦区域彩噪约束的组合 |
| [V23-C32](v23_c32.pth) / [V24-C32](v24_c32.pth) | 同系列不同通道数的丽景对照 |

[来源清单](checkpoints.csv) 中的 source 记录原训练目录，下载后直接使用本目录中的 file。权重为训练快照的逐字节副本。校验值见 [SHA256SUMS](SHA256SUMS)。

## 快速运行

以下命令从仓库根目录执行。验证环境为 Python 3.10 和 PyTorch 2.8。已有 PyTorch 环境可按需补齐其余依赖。

```bash
python3 -m pip install torch numpy opencv-python pillow pytest onnx
(cd pretrained_weights/avm && sha256sum -c SHA256SUMS)
OMP_NUM_THREADS=4 python3 -m pytest -q tests
```

将一组相同的暗图放在 input 目录下，文件后缀为 .png 或 .jpg。以下命令分别输出增强图和左右对比图，默认最多处理 50 张。

```bash
for model in F_realbank_latest KD_v2_c16 v23_c48 v24_c24
do
  python3 orin_lijing_deploy/infer_orin_lijing.py \
    --ckpt "pretrained_weights/avm/$model.pth" \
    --input_dir input --out_dir "video_outputs/demo/$model"
done
```

推理入口默认把图片缩放到 960×540，底部镜像补齐到 544 行，推理后裁回 540 行。5:4 环视画面可加 `--work_w 960 --work_h 768`。使用其他宽高比时也请指定相应的工作尺寸，避免拉伸。普通图片输入逐帧处理。8 帧对照实验用固定机位的连续暗帧求平均，没有做逐帧运动补偿。

### ONNX 和 Orin

```bash
python3 orin_lijing_deploy/export_onnx.py \
  --ckpt pretrained_weights/avm/v24_c24.pth \
  --h 544 --w 960 --out orin_lijing_deploy/models/v24_c24.onnx
```

在已安装 TensorRT 的目标设备上执行以下命令。构建脚本调用 trtexec 生成设备对应的 FP16 引擎。

```bash
bash orin_lijing_deploy/build_trt_engine.sh orin_lijing_deploy/models/v24_c24.onnx
python3 orin_lijing_deploy/infer_orin_lijing.py \
  --engine orin_lijing_deploy/models/v24_c24_fp16.engine \
  --input_dir input --out_dir video_outputs/orin_v24
```

本次在 CPU 上核对了 16 份权重的推理、ONNX 导出和 ONNX Runtime 输出。导出比对覆盖 96×64 测试输入，另对 F_realbank_best、KD_v2、QAT_v2、V23-C48 和 V24-C24 使用了 960×544。未在 Orin 或车机上复测延迟与量化精度。引擎、ONNX 副本和原始相机数据均未随本次提交分发。

## 同一输入下的结果

### 旧版环视 pos05，4 路单帧

| C16 权重 | PSNR ↑ | SSIM ↑ | 全图彩噪 ↓ | 暗区彩噪 ↓ |
| --- | ---: | ---: | ---: | ---: |
| F_realbank_latest | 16.69 | 0.7299 | 0.551 | 0.793 |
| F050_FC | 16.70 | 0.7370 | 0.540 | 0.777 |
| KD_v2 | 16.55 | 0.7381 | 0.511 | 0.724 |
| QAT_v2 | 16.56 | 0.7387 | 0.538 | 0.721 |

KD_v2 和 QAT_v2 都达到了本实验的两项彩噪阈值。若要求四个局部的边缘强度和纹理相关性同时超过 F_realbank，两个版本都未通过。保留 F_realbank 便于复核早期细节效果。

### 丽景 0LC009B2，3 个机位各 4 路，单帧

| 权重 | PSNR ↑ | SSIM ↑ | 纹理相关性 ↑ |
| --- | ---: | ---: | ---: |
| KD_v2-C16 | 16.31 | 0.6076 | 0.174 |
| V23-C32 | 20.15 | 0.6746 | 0.296 |
| V23-C48 | 20.28 | 0.6817 | 0.316 |
| V24-C24 | 20.05 | 0.6673 | 0.284 |
| V24-C32 | 20.08 | 0.6620 | 0.302 |

### 丽景同一组画面，固定 8 帧平均输入

| 配置 | PSNR ↑ | SSIM ↑ | 纹理相关性 ↑ | 平坦区波动 ↓ | 百叶窗条纹对比度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V23-C48 | 20.55 | 0.7120 | 0.3875 | 1.176 | 30.05 |
| V24-C24 原版 | 20.22 | 0.7146 | 0.3690 | 0.957 | 4.19 |
| V24-C24 高频分支 50% | 20.23 | 0.7160 | 0.3849 | 1.070 | 5.39 |

前四项为 12 路均值，百叶窗对比度只取一个局部。数值越大表示该区域的明暗条纹越突出，仍需检查噪点和伪纹理。50% 配置只在评测时缩放 hf_out 分支，与原版共用权重。验证集参与过选模，以上数据用于同场景比较，无法直接推断行车动态效果。

## 训练和复测

完整复测需要本地配对数据。脚本优先读取 experiments 中的对应训练文件，缺失时读取本次归档。要固定归档版本，可在新检出的仓库中挂载数据目录。

- [V2、V23、V24 训练](../../train_multinex_v2.py)和 [C16 蒸馏与量化](../../train_multinex_v22_kd_qat.py)可通过 `--help` 查看参数。训练需要白天四路图像，部分退化模式另需实测噪声库。
- [丽景数据准备](../../tools/lijing_0lc009b2/prepare_night_pairs.py)读取 `$MULTINEX_DATA_ROOT/night_pairs` 下的开关灯 YUYV 对。每次采集使用配套的 *_off 和 *_on 目录，固定验证机位见脚本的 VAL_TAKES。输出到 `datasets/lijing_0lc009b2_pairs_20261214`。
- [丽景训练入口](../../run_lijing_0lc009b2_train.sh)默认训练 V23-C32。V23-C48 和 V24-C24 的主要训练参数示例见下方。若已有同名实验，请通过 OUT_DIR 指定新的输出目录。

```bash
export MULTINEX_DATA_ROOT=/path/to/data
python3 tools/lijing_0lc009b2/prepare_night_pairs.py
ARCH=v23 BASE_CH=48 W_SNR=0.35 W_LF=0.50 W_DN=0.15 EPOCHS=40 bash run_lijing_0lc009b2_train.sh
ARCH=v24 BASE_CH=24 W_SNR=0.30 W_LF=0.45 W_LL=0.45 W_DN=0.15 EPOCHS=30 bash run_lijing_0lc009b2_train.sh
```

已有配对数据时可跳过训练。前两条评测命令分别生成单帧基线及固定 8 帧对照，第二条还需原始 YUYV 文件。最后一条使用旧版 `datasets/avm_real_nv12_paired_20261203` 下的 pos05 数据。

```bash
python3 eval_lijing_val.py
python3 eval_lijing_stage1_stage2.py
python3 eval_pos05_acceptance.py \
  --extra KD_v2=pretrained_weights/avm/KD_v2_c16.pth \
  --extra QAT_v2=pretrained_weights/avm/QAT_v2_c16.pth \
  --extra F050_FC=pretrained_weights/avm/F050_FC.pth
```

参见仓库的 [LICENSE](../../LICENSE)、[权重说明](../README.md) 与 [第三方声明](../../THIRD_PARTY_NOTICES.md)。
