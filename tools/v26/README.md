# Multinex V26 Lab 与 V26 HQ

[实测报告](../../video_outputs/v26_lab/README.md) · [逐张拖动对比](../../video_outputs/v26_lab/index.html) · [视频](../../video_outputs/v26_lab/movement.mp4)

## 版本选择

- V26 Lab 是独立模型，全部 16,350,531 个参数从头训练。最终权重位于 `experiments/v26/lab3/best.pt`，静态 ONNX 位于同目录的 `v26.onnx`。全分辨率输入 1920×1080，仅在底部复制 8 行供 5 级下采样使用。静态网络输入是 NCHW 的 7×1088×1920，输出是 RGB 3×1088×1920。
- 输入由已配准的 5 帧融合 RGB、当前帧 RGB 和 1 通道可信度组成。保留 V25 的外部光流对齐，新增局部均值不一致时的单帧回退。模型学习融合后的重建与去噪。未训练光流或直接将五张独立 RGB 帧输入网络。
- 调用 `replay.run(v26, one, fused, support)` 即可得到独立版。未传历史帧时自动走单帧。输入为 RGB float32，范围 0 到 255。返回相同格式。网络本体之外的白平衡、曝光曲线、细节与高光保护都在 `photometry.py`。原画面亮度中位数达到 82 时直接保留原图。
- V26 HQ 是画质优先的组合方案。极暗时，使用 V25 Recon 低频亮度与 V26 色彩、边缘，叠加输入方向一致且历史帧可信的纹理。V25 使用既有引擎，未重新训练。组合处理在 `quality.py`。当前帧亮度中位数达到 34 后，HQ 直接返回 V26 独立版结果。两个阈值来自实验室经验，单位为 8 位亮度码值，不能换算成 lux。

## 5090 训练复现

在 `192.168.2.17` 的 `wp_docker` 容器中，项目目录为 `/data/wwp/project/sa8255/multinex`。使用已有的 `sci` 环境，PyTorch 2.11.0+cu130、OpenCV 4.13.0。以下命令使用新目录，保留本次训练权重。

```bash
cd /data/wwp/project/sa8255/multinex
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v26:.:orin_lijing_deploy
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d /tmp/multinex26.XXXXXX)
run=$(mktemp -d experiments/v26/retrain.XXXXXX)
python -Bu tools/v26/prepare.py --cache "$cache" --jobs 6 --source /data/wwp/data/night_pairs
python -Bu tools/v26/train.py --cache "$cache" --out "$run/lab1" --steps 4500 --batch 12 --patch 320 --eval-every 150
python -Bu tools/v26/train.py --cache "$cache" --init "$run/lab1/best.pt" --out "$run/lab2" --steps 6000 --batch 12 --patch 256 --eval-every 200 --lr .00008 --detail
python -Bu tools/v26/train.py --cache "$cache" --init "$run/lab2/best.pt" --out "$run/lab3" --steps 3600 --batch 12 --patch 256 --eval-every 150 --lr .00005 --detail --mix
python -Bu tools/v26/export.py --cache "$cache" --run "$run/lab3"
python -B tools/v26/test_v26.py
```

- 第一轮学习亮度、颜色、梯度和多个尺度的纹理。第二轮加强颜色区域、局部结构和均匀区域约束。第三轮每批约三分之一使用从开灯训练图合成的中低照度输入，加入实测噪声残差和局部错位。训练不使用 GAN。合成错位不能代表全部实际运动。
- 仅使用配对数据集的分组和掩码，从原始 YUYV 读取每路最初 5 帧关灯图和 16 帧开灯图。对开灯图配准，保持关灯图的原始像素位置。32 路参与梯度更新，pos08 共 4 路固定裁块用于选点。12 路历史对比集不参与梯度更新。三轮各自的最佳 EMA 步数为 4200、5600、2250，均按该轮目标选取，未证明全局收敛。每轮加载上轮最佳权重并重启优化器，复跑可能有浮点差异。
- 最终 ONNX 的 SHA-256 为 `c2465d66e427c2491265f100422ed81df403ae4257751c8f939e4bf89d7ac402`。网络导出校验使用 PyTorch 2.8.0 的传统 ONNX 导出路径，opset 17。

## 在 .56 回放

本机已部署在 `/home/nvidia/multinex_v26_lab_1215`。实际引擎为 `models/lab3.engine`，目录中的 `v26.engine` 是第一轮试验文件。下面的命令复用已有录像，输出到新目录。

```bash
cd /home/nvidia/multinex_v26_lab_1215
out=$(mktemp -d results/check.XXXXXX)
python3 -Bu bin/replay.py --trt \
  --baseline ~/lijing_lowlight_orin_v25/models/lijing_v25_core_960x544_fp16.engine \
  --model models/lab3.engine \
  --statics ~/v25_lab_20261215_01/replay/off \
  --lit ~/v25_lab_20261215_01/captures/sceneA \
  --motion ~/lijing_lowlight_orin_v25/lab_test_live/video0_lab_test.yuyv \
  --segments 10:100,250:370 --out "$out"
```

在其他板上需用匹配的 TensorRT 工具重建引擎。实际使用 TensorRT 8.5.2 并允许 FP16，保留默认 FP32 输入输出。导出 ONNX 不包含光流融合、亮场保护或 HQ 组合层。需将 `tools/v26/{replay,photometry,quality}.py` 和 `orin_lijing_deploy/{infer_orin_v25,v25_native1080p_mf}.py` 一同放进运行目录。

```bash
/usr/src/tensorrt/bin/trtexec --onnx=models/lab3.onnx --saveEngine=models/lab3.engine --fp16 --avgTiming=1 --heuristic --timingCacheFile=models/timing --workspace=2048 --buildOnly
```

## 评估

将板端结果拷回工作站后，在项目根目录运行。将 `results` 指向回放输出目录，`cache` 指向前面生成的缓存，`font` 指向支持中文的字体文件。评分会检查单帧是否对应 5 帧中的第 5 帧，并生成对齐的 GT。组合图、网页和 PNG 使用相同的板端结果。网页中的视频文件名为 `movement.mp4`。

```bash
python3 -B tools/v26/score.py --cache "$cache" --out "$results"
python3 -B tools/v26/repeat.py --cache "$cache" --out "$results"
ffmpeg -i "$results/sequence.mp4" -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart "$results/movement.mp4"
python3 -B tools/v26/sheets.py --out "$results" --font "$font"
```

