# Multinex V26.1 五帧低光增强

本次保留原版并单独微调重建主干。见[纹理训练与复跑](TEXTURE.md)和[新旧权重实测](../../video_outputs/v261_texture/README.md)。下文记录原版 V26.1。

[画质与复核结果](../../video_outputs/v261_lab/README.md) · [几何变换示例](../../video_outputs/v261_lab/augmentation.png) · [训练覆盖审计](../../video_outputs/v261_lab/audit.json)

## 推理方式

V26.1 从旧版 V26 Lab 第三阶段的最佳权重初始化重建主干。新加的对齐与融合网络和主干一起做全参数训练，共 16,367,194 个可训练参数。部署输入按时间先后打包 5 张原生 1920×1080 全范围 YUYV 解码图，最后一张为当前帧。五帧共用当前帧的全图亮度和白平衡系数。推理不读取开灯参考、其他机位或未来帧。

- `runtime.pack5` 将五帧 RGB 组合为 15 个通道，在底部复制 8 行，转换为 NCHW 后除以 255。模型同时输出增强 RGB、融合 RGB 和历史可信度。
- `burst_net.BurstNet` 用卷积预测每张历史帧的水平和垂直位移及权重。分轴插值的范围是每轴正负 1 像素。较大差异靠局部亮度检查降低历史贡献，不能处理任意大位移。置信度包含手工阈值。
- `runtime.run_burst` 只需 V26.1，返回当前帧、融合图、历史可信度、独立版及未后处理的网络输出。独立版沿用 V26 的亮场保护、局部对比度调整和按亮度混入相机信号的处理。
- `runtime.render` 另需 V25 Recon 引擎。HQ 沿用 V26 HQ 的低频亮度修正和方向性纹理补偿，底图换成 V26.1 学习融合的结果。当前帧亮度中位数达到 34 时，HQ 与独立版一致。达到 82 时保留当前帧。阈值为 8 位灰度级。
- 单帧和五帧输入路径不同。必须使用 `runtime.py` 里的打包顺序和色彩约定。先前 7 通道 V26 引擎不能接收 V26.1 的 15 通道输入。

## 数据使用

当前数据集为 `/data/wwp/data/night_pairs` 下的 108 个 YUYV 文件。程序校验每段的格式、帧序号、写入长度、偏移和计数。每段 64 帧。训练和评估按机位拆分，保持 V26 的划分。每个暗场样本只取同一段内连续 5 帧。

| 分组 | 机位 × 相机 | 用法 |
|---|---|---|
| 真实训练 | 8 × 4 | 每路暗场 60 个起点，全 64 帧暗场均值辅助监督，全 64 帧开灯均值为亮场目标 |
| 辅助训练 | pos09 的 4 路关灯和 4 路开灯，scene01 的 4 路开灯 | pos09 开关灯机位偏移，只取关灯录像的时间残差模拟噪声。8 路亮场各用 64 帧平均，合成暗场与正常曝光图对 |
| 选权重 | 1 × 4 | pos08 的固定裁块。使用第 29–33 帧，索引从 0 开始，参考用 64 帧 |
| 历史对比 | 3 × 4 | 未更新权重。连续窗口复跑用 64 帧参考。与旧 Orin 图像对比时保留 16 帧参考和旧掩码 |

所有真实训练窗口每轮无放回抽取。旋转角为 0°、±90° 或 180° 再加 ±14° 随机扰动，缩放范围 0.80–1.28，另有水平翻转、时序反转、亮度与颜色扰动。保留一部分不变尺度和角度的样本以保持传感器像素纹理。使用同一变换网格处理 5 帧、GT、暗场均值和掩码，再单独对历史帧模拟亚像素移动和遮挡。

损失由亮度、色度、梯度、多尺度结构、低频斑块、稳定边缘、融合暗场误差、位移和置信度监督组成。未加入 GAN 或外部感知网络。仅使用已有实验室素材。走动录像保留作回放测试。

## 5090 训练复跑

在 `wp_docker` 中使用 `sci` 环境。以下命令生成新的训练目录，保留本次模型。根据数据位置调整 `MULTINEX_DATA_ROOT`，该变量指向 night_pairs 的父目录。GPU 需要容纳原始 YUYV 缓存和训练激活值。

```bash
cd /data/wwp/project/sa8255/multinex
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v261:tools/v26:.:orin_lijing_deploy
export MULTINEX_DATA_ROOT=/data/wwp/data
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d /tmp/multinex261.XXXXXX)
run=$(mktemp -d experiments/v261/run.XXXXXX)
python -Bu tools/v261/prepare_full.py --cache "$cache"
python -Bu tools/v261/fit.py --cache "$cache" --out "$run/burst" --steps 4800 --period 1200
python -Bu tools/v261/fit.py --cache "$cache" --init "$run/burst/best.pt" --out "$run/wide" --steps 3600 --period 300 --lr .000023 --patch 320
python -Bu tools/v261/export_burst.py --run "$run/wide"
python -Bu tools/v261/all_windows.py --cache "$cache" --run "$run/wide" --out "$run"
python -Bu tools/v261/stress.py --run "$run/wide" --out "$run"
python -Bu tools/v261/test_burst.py
```

第一阶段的日志记录间隔为 50 步，初始配置里填写 240 步验证，实际只在同时满足两者的 1200 步间隔评估。脚本已修正独立记录逻辑，上方命令按实际评估间隔复现。第二阶段使用 320 像素画块替代 224 画块。均使用 8 个真实样本和 2 个合成样本，使用 EMA 权重选点。额外的 `refine_motion.py` 冻结重建主干，只调整对齐网络，未通过验证，未用于最终权重。最终采用 `experiments/v261/wide/best.pt` 与同目录的 `burst.onnx`。

## 板端回放

在 .56 上，工作目录为 `/home/nvidia/multinex_v261_lab_1216`。模型文件使用 `models/v261.onnx` 和 `models/v261.engine`，`burst.engine` 为第一阶段试编译文件。编译使用设备本地 TensorRT 8.5.2，开启 FP16。脚本需要 `bin` 中的 `runtime.py`、`run_jetson.py`、旧版 `tools/v26` 的 `quality.py`、`photometry.py`、`replay.py` 和 `orin_lijing_deploy` 下的 `infer_orin_v25.py`、`v25_native1080p_mf.py`。回放脚本默认读取板端原有 YUYV 和 V25、V26 引擎，可通过参数更换路径。

```bash
cd /home/nvidia/multinex_v261_lab_1216
out=$(mktemp -d results/run.XXXXXX)
python3 -Bu bin/run_jetson.py --engine models/v261.engine --out "$out"
```

若在其他设备上部署，先重新编译引擎。

```bash
/usr/src/tensorrt/bin/trtexec --onnx=models/v261.onnx --saveEngine=models/v261.engine --fp16 --avgTiming=1 --heuristic --timingCacheFile=models/timing --workspace=2048 --buildOnly
```

## 评分与展示

使用旧 V26 的 `prepare.py` 重建同口径的 16 帧开灯参考缓存。把板端结果拉回后，将 `result` 和 `font` 分别设为结果目录与中文字体路径。旧版目录保留在 `video_outputs/v26_lab`。评分前检查输入的逐像素一致性、GT、掩码和旧版指标。视频按原速度播放，未进行推理速度验收。

```bash
oldcache=$(mktemp -d /tmp/paired16.XXXXXX)
python3 -Bu tools/v26/prepare.py --cache "$oldcache"
python3 -Bu tools/v261/compare.py --cache "$oldcache" --out "$result"
ffmpeg -i "$result/comparison.mp4" -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart "$result/movement.mp4"
python3 -Bu tools/v261/report.py --out "$result" --font "$font"
```

