# V25 Lab 在 Orin .56 上的实验室验证

2026-12-15。现场两个摄像头都能拍到实验室。关灯录像在板上回放后，桌椅明显可见，百叶窗比 V24 清楚。椅背网孔和地板细纹仍缺失，地面斑块、暗部色偏和小字模糊仍可见。现阶段建议继续使用现有相机优化。没有同照度、同场景的竞品对照，无法据此认定达到深知未来 PDF 的效果。

## 先看图

- [现场开灯抓拍和保护开关](../../video_outputs/v25_lijing_lab/camera.png)
- [关灯录像与同机位开灯参考](../../video_outputs/v25_lijing_lab/night.png) · [全部 12 个视角](../../video_outputs/v25_lijing_lab/all.png)
- [百叶窗、地板和文字局部对比](../../video_outputs/v25_lijing_lab/crops.png)

## 数据和限制

- 设备为 `nvidia@192.168.2.56`，TNSPEC 为 P3767-0000，内存约 15 GiB，对应 [NVIDIA Orin NX 16GB](https://docs.nvidia.com/jetson/archives/r35.6.1/DeveloperGuide/IN/QuickStart.html)。L4T R35.4.1，TensorRT 8.5.2，CUDA 11.4。耗时仅适用于该设备当时的环境。
- 现场于 16:54 同时采集 video1 工作台和 video3 椅子、地面。两路各预热 30 帧，保存 16 帧，均为 1920×1080 YUYV，约 30 fps，丢帧和错误帧均为 0。未确认硬同步、模组序列号或实测照度。其余六个节点探测时返回驱动错误和零时间戳。[采集记录](../../video_outputs/v25_lijing_lab/captures/sceneA/manifest.json)
- 按实验室约定以 BT.601 全范围解码。现场只拍了开灯场景。另用此前录制的 3 组机位 × 4 个视角验证，每个视角取关灯连续 8 帧和开灯首帧。关灯末帧亮度均值 19.55，增强后 89.15，开灯 93.10，均按 0–255 计。颜色和纹理没有随亮度完全恢复。输出为每段一张图，未验证动态防重影。
- 现场开灯 2 路与历史开灯 12 路均自动保留 540p 输入，逐像素相同。取消保护后现场画面平均亮度从 91.44 变成 95.39。自动保护由程序实现，取中央区域亮度中位数，≤35 全增强，≥70 保留输入，中间平滑混合。目前阈值只针对实验室。
- 这版使用 960×540 输入，底部反射补至 544。约 317 万参数，冻结 V23-C48 与 V24-C24，用 36 个训练视角的单帧、4 帧、8 帧训练融合层 1000 步。推理前最多取 8 帧，局部亮度变化大时降低历史帧权重。原设想的 1080p 端到端多帧大模型未实现。静态输入占主导，简单变化检测不保证实车运动鲁棒性。
- 单路 trtexec 吞吐 12.54 次/秒，GPU 平均 78.27 ms。Python 单次调用中位数 97.28 ms，含张量整理及拷贝，未含采集、解码、融合和写盘。当前为离线验证。[测速日志](../../video_outputs/v25_lijing_lab/bench.log)

## 相同输入下的对比

12 个验证视角均使用预先配准的 8 帧均值图、开灯 64 帧均值和有效掩码。这批数据用于版本选择。对比图中直接回放的关灯录像不依赖开灯图配准。下表的百叶窗分数只测一个区域，开灯参考约 58.03。地面和墙面的斑块指标为平坦区亮度误差经过两尺度高斯差分后的均方根，越低越好。

| 模型 | PSNR | SSIM | 纹理相关性 | 平坦区细噪 | 斑块指标 | 百叶窗对比度 |
|---|---:|---:|---:|---:|---:|---:|
| V23 本地 | 20.55 | 0.7120 | 0.3875 | 1.176 | 4.653 | 30.05 |
| V24 本地 | 20.22 | 0.7146 | 0.3690 | 0.957 | 3.965 | 4.19 |
| V25 Lab 板端 | 20.83 | 0.7245 | 0.3907 | 1.138 | 3.893 | 40.15 |

TensorRT 构建时提示极小权重精度损失。实测相同输入下，板端与 ONNX FP32 的 RGB 通道平均绝对误差为 0.063 个码值。[板端汇总](../../video_outputs/v25_lijing_lab/board_summary.json) · [单视角指标](../../video_outputs/v25_lijing_lab/board_scores.csv) · [本地基线](../../video_outputs/v25_lijing_lab/validation.json)

## 在 .56 上复测

已部署到 `/home/nvidia/v25_lab_20261215_01`，模型和脚本独立存放，无常驻进程。以下三条命令分别是新采集、复用现场数据、完整回放。新采集会短暂占用 video1 和 video3，原始数据约 127 MiB。每次保存后自动释放设备。

```bash
cd ~/v25_lab_20261215_01
bash bin/snapshot.sh
bash bin/snapshot.sh sceneA
python3 -Bu bin/run_lab.py --captures captures/sceneA --replay replay --out outputs/recheck
```

每组的 `input.png` 为末帧，`output.png` 为自动模式输出。亮场额外保存强制增强结果 `unprotected.png`。暗场额外保存网络前输入 `fused.png` 和单帧对照 `single.png`。

## 复现训练和评估

从仓库根目录执行。原始数据、V23/V24 权重和已制备的训练集沿用本项目目录。更换权重或数据后用新缓存目录。

```bash
CACHE=$(mktemp -d)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python3 -B tools/v25_lab/test_lab.py
python3 -Bu tools/v25_lab/train.py --cache "$CACHE"
python3 -Bu tools/v25_lab/validate.py --cache "$CACHE"
python3 -Bu tools/v25_lab/pack.py "$CACHE"
```

将 `experiments/v25_lab/v25_lab.onnx` 放进板端 models，将三个包复制到板端工作目录，解压后校验。已部署的 bin 目录包含本目录的 run_lab.py、snapshot.sh、test_lab.py 以及仓库的 tools/capture_lijing_avm.py 和 orin_lijing_deploy/infer_orin_lijing.py。更换模型后在板上重新构建。

```bash
for f in aligned on off; do tar xf "$f.tar" && sha256sum -c "replay/$f.sha256" --quiet || exit 1; done
/usr/src/tensorrt/bin/trtexec --onnx=models/v25_lab.onnx --fp16 --workspace=2048 --saveEngine=models/v25_fp16.engine --buildOnly
python3 -Bu bin/run_lab.py --captures captures/sceneA --replay replay --out outputs/trt
```

将板端 `outputs/trt` 按原层级取回到 `video_outputs/v25_lijing_lab/outputs/trt` 后，在本地执行以下命令，字体使用本地可用的中文字体文件路径。

```bash
python3 -Bu tools/v25_lab/score_board.py
python3 -B tools/v25_lab/sheets.py --cache "$CACHE" --font /tmp/avm_figures_NotoSansCJKsc_Regular.otf
```

