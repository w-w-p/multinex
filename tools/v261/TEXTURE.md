# V26.1 纹理训练与复跑

[实测结果](../../video_outputs/v261_texture/README.md) · [局部对照](../../video_outputs/v261_texture/detail.png) · [权重和导出文件](../../experiments/v261/texture_match/)

## 如何使用

模型沿用 V26.1 的五帧输入和三路输出。用 `experiments/v261/texture_match/burst.onnx` 替换测试进程中的模型路径即可单独测试新权重。原始 `wide/best.pt` 和默认推理接口保留。引擎只包含 V26.1 神经网络。HQ 需要原有 V25 Recon 辅助引擎，额外纹理补偿是可选的 CPU 处理。

```python
from texture_quality import render_texture

# net 是新 V26.1 引擎，prior 是原 V25 Recon 引擎。
# raw 为时间升序的 5 帧全范围 YUYV，uint8，形状 (5, 4147200)。
images, support = render_texture(net, raw, prior)
direct = images["v261net"]   # 仅看学习到的重建结果
hq = images["hq261"]         # 保持原 HQ 流程
detail = images["detail"]    # 额外补偿，输入仍只有这五帧
```

## 训练改动

- 真实配对样本从同一段 64 帧关灯录像取连续五帧。每八帧为一块，剔除五帧起点所在块与后一块，按录像顺序循环取剩下的六块，构成两组互不重叠的 24 帧。直接累加原始亮度 Y。五帧输入完全排除在两组亮度参考之外。相邻帧仍可能存在时间相关性。
- `data.Bank(texture=True)` 对输入、暗场参考、开灯图、掩码应用相同的空间变换。输入的曝光和白平衡扰动不传给暗场参考。旧训练路径默认关闭这一选项。
- `texture_loss.py` 比较两组暗场在三个尺度的局部相关性，降低不稳定结构的权重，并额外抑制低可信区域的细碎噪声。真实样本用开灯图约束大范围亮度与颜色。启用 `--matched` 后，开灯图还参与校准与关灯图同向的局部对比度，增益上限为 16。细节的符号与位置取自暗场。只有已知对应的合成样本直接监督逐像素亮图和高频。
- `fit_texture.py` 从原 V26.1 最优权重出发，固定 16,663 个对齐融合参数，更新重建主干的 16,350,531 个参数。旧权重对低频亮度和色度施加约束，防止过度提亮。没有加入对抗损失、感知网络或外部数据。
- 从 32 路真实训练暗场的 1,920 个五帧窗口中无放回抽样。每批 8 个真实裁块和 2 个合成裁块。pos09 的关灯数据用于提取噪声，8 路额外亮图用作合成参考。pos08 四路各取六个固定时间起点的 384 像素裁块检验 EMA 权重。选点同时考虑暗场一致性、亮场误差、平坦区波动等，越低越好。验证损失统一用基础目标，和训练损失数值不可直接比较。
- 共跑完 3,900 步，验证综合分在 2,400 步最优。该权重看过 19,200 个真实样本和 4,800 个合成样本，每个真实窗口都出现 10 次。旋转及缩放 15,099 次，另有翻转、遮挡和亚像素移动。固定数据上的分数后期趋稳，不能据此判断其他场景也已收敛。
- `texture_quality.py` 将同一组五帧的 Y 分成两帧和三帧，两组都支持的方向性细节才会得到额外增强。亮度中位数从 24 到 34 逐渐关闭补偿，也限制检测到运动、强光处的改动。补偿以取整后的 HQ 为底图，无需训练参考。无按机位或坐标特判。

## 在 5090 上复跑

使用 wp_docker 中的 sci 环境和原项目数据布局。依赖原 V26.1 权重、V26 的机位划分和现有配对掩码。训练运行目录使用新路径。

```bash
cd /data/wwp/project/sa8255/multinex
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v261:tools/v26:.:orin_lijing_deploy
export MULTINEX_DATA_ROOT=/data/wwp/data
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cache=$(mktemp -d /tmp/multinex261.XXXXXX)
run=$(mktemp -d experiments/v261/texture_run.XXXXXX)
python -Bu -m unittest test_burst test_texture
python -Bu tools/v261/prepare_full.py --cache "$cache"
python -Bu tools/v261/fit_texture.py --cache "$cache" --out "$run" \
  --lr .00005 --steps 3900 --period 300 --patch 256 --seed 2611 \
  --preserve .70 --weight 1.6 --strength 1.28 --matched
python -Bu tools/v261/export_burst.py --run "$run"
python -Bu tools/v261/all_windows.py --cache "$cache" --run "$run" --out "$run"
python -Bu tools/v261/texture_windows.py --cache "$cache" --run "$run"
```

## Orin FP16 回放

本次在 .56 的 `/home/nvidia/multinex_v261_lab_1216/texture/texture.engine` 验证。设备已有 [V26.1 运行依赖](README.md) 和两代基线引擎。复跑时将新目录的 `burst.onnx` 放到板端工作目录的 `texture/` 下，并把 `texture_clip.py` 和 `texture_quality.py` 放进同级 `bin/`。更换设备或运行环境时重新构建引擎。以下命令使用独立路径。

```bash
cd /home/nvidia/multinex_v261_lab_1216
export PYTHONPATH="$PWD/bin"
work=$(mktemp -d texture/replay.XXXXXX)
/usr/src/tensorrt/bin/trtexec --onnx=texture/burst.onnx --saveEngine="$work/texture.engine" \
  --fp16 --avgTiming=1 --heuristic --timingCacheFile=texture/timing --workspace=2048 --buildOnly
python3 -Bu bin/run_jetson.py --engine "$work/texture.engine" --mode still --out "$work/results"
python3 -Bu bin/texture_clip.py --engine "$work/texture.engine" --baseline models/v261.engine --out "$work/results"
```

## 评分与看图

把板端结果复制到工作站的空目录，设为 `result`。按训练命令设置 PYTHONPATH、数据根目录和 `run`，把 `font` 设为中文字体文件。旧版图像在 `video_outputs/v261_lab`，位姿在 `video_outputs/isx031_static_check/registration.json`。评分会核对输入、旧版基准、亮场保护和走动帧编号。旧权重加额外补偿一栏在工作站用对应旧版 HQ 图和相同原始五帧复算。

```bash
ort=$(mktemp -d /tmp/ort261.XXXXXX)
python -Bu tools/v261/texture_ort.py --run "$run" --out "$ort"
python -Bu tools/v261/texture_eval.py --out "$result" --ort "$ort"
ffmpeg -i "$result/movement_jetson.mp4" -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart "$result/movement.mp4"
python -Bu tools/v261/texture_report.py --out "$result" --font "$font"
```

静态图用同一组开头五帧，显示原始输入时取第 5 帧。开灯参考按旧口径取 16 帧并配准。暗场参考取索引 8 至 63 的 56 帧。整段滑窗另用 48 帧暗场和 64 帧开灯参考。两种检查的掩码、频带、量化和推理后端不同，分别作前后比较。
