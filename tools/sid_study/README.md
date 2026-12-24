# SID Sony 小样本微调

[实验结果和效果图](../../video_outputs/sid_study/README.md) · [逐场景相册](../../video_outputs/sid_study/index.html) · [训练目录](../../experiments/sid_study/)

## 复现环境

在 5090 的 wp_docker 容器、sci 环境中运行。下文以项目根目录为起点，数据放在 `/data/wwp/data/SID_Sony_20261216`，与工作区挂载下的 `/wwp/5090_remote/data/wwp/data/SID_Sony_20261216` 对应。使用 Python 3.10.19、PyTorch 2.11.0+cu130、NumPy 2.1.2 和 rawpy 0.27.1。训练需要原仓库的模型文件。相册绘制额外使用 Pillow、OpenCV、Matplotlib 和支持中文的字体。

```bash
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v261:tools/v26:.:orin_lijing_deploy
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
```

## 数据及开发

[SID 官方说明、配对规则和错位场景](https://github.com/cchen156/Learning-to-See-in-the-Dark) · [论文](https://cchen156.github.io/paper/18CVPR_SID.pdf)

直接复用现有缓存即可。首次准备时，`samples.py` 从 Sony2025.zip 的 ZIP64 目录按范围读取，已存在且 CRC 正确的照片跳过。请保留本地副本，避免反复下载。使用官方三份清单，按场景随机抽取同曝光至少 5 张的组，排除官方提醒的 10034、10045 和 10172。固定种子 1216，组内按文件名取前五张，每组共用一张长曝光。清单见数据目录的 `pairs.json` 和[配对表](../../video_outputs/sid_study/pairs.csv)。没有导入丽景照片或合成噪声。

```bash
python tools/sid_study/samples.py
python -m pip install --no-deps --target /tmp/sidraw1216 rawpy==0.27.1
PYTHONPATH=/tmp/sidraw1216:$PYTHONPATH python tools/sid_study/prepare_sid.py
```

1. RawPy 读取 4256×2848 可见阵列。按通道扣黑电平、除以白减黑电平，每个 RGGB 单元取 R、两个 G 的平均和 B。每个输出像素覆盖 2×2 感光点，不对缺失颜色做插值。短曝光和 GT 使用首张短曝光的白平衡。高精度缓存为 6×1424×2128×3 的浮点数组，保留负值。
2. 短曝光按文件名中长短曝光时间之比乘 100、250 或 300。只用了曝光信息，没有通过 GT 图像拟合增益。传给两套 RGB 网络之前，统一使用 `clip(0.07 + 0.22 * signal, 0.0001, 1)` 将黑电平附近负值映射到正区间。单帧版依次选取一张，均值版在线性信号上平均，V26.1 输入同一组五张独立照片。
3. GT 用相机颜色矩阵换算到线性 sRGB，再截幅并施加标准 sRGB 曲线。单帧和五帧直接提亮基线使用相同显色，原始短曝光预览不乘曝光比。GT 也含噪声，灯光饱和附近可能出现偏色。裁块不锐化、不二次配色。本次参考和 SID 官方全分辨率输出口径不同。
4. 这些权重针对 SID 的输入编码。直接输入车载 YUYV 转出的 RGB 会改变输入分布。原模型和 Orin 引擎保持原样。

## 训练

在独立实验目录中复跑。为保护已有结果，训练脚本遇到同名子目录会停止。也可传入 `--out` 指定新的训练根目录，评估时把 `study.py`、`report.py` 中的实验目录对应到该根目录。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/sid_study/study.py mx5,40,5000 mx5,8,1500 mx5,20,1500 &
CUDA_VISIBLE_DEVICES=1 python tools/sid_study/study.py v5,40,5000 v5,8,1500 v5,20,1500 mx1,40,5000 &
wait
```

- 每组独立从初始权重微调。Multinex 载入 `pretrained_weights/Multinex_LOL-v2-real.pth` 的 params，模型定义和官方配置由项目根目录的 `benchmark_multinex.py` 加载。V26.1 严格载入 `experiments/v261/texture_match/best.pt` 的 state，训练对齐和重建全部参数。未接 V25 辅助引擎或额外纹理后处理。配置含源权重 SHA-256。
- 训练场景按固定顺序取前 8、20、40 个。每批 8 块 192×192，按场景无放回轮转，翻转及转置同步应用到输入与 GT。相同训练规模的分支使用相同场景顺序和裁块坐标。训练中不访问测试像素。Multinex 单帧分支训练轮流选取五张中的一张，验证和测试均固定第一张。
- 采用 BF16 混合精度、AdamW、梯度裁剪和指数滑动平均。峰值学习率分别为 0.0008 和 0.00015，60 步预热，按 5000 步余弦退火。同一像素和多尺度损失监督三个分支，直接对齐同照明的长曝光。8、20、40 场景的数据量比较固定在第 1500 步。
- 验证每景固定 3 个 384×384 裁块，6 景共 18 块。选点综合分为 `PSNR + 5 × SSIM + 5 × 细纹相关性`。权重文件只保留各自最佳验证分。训练计时用 CUDA 同步，扣除验证和保存。wall_seconds 额外包含验证和存盘。都不含准备数据的时间。不同任务有短时共用 GPU，此处耗时仅代表本次训练。
- 整图测试每个场景等权，输出截到 [0,1]，不按 GT 二次匹配亮度。PSNR 按 RGB 计算，SSIM 在亮度上使用 11×11、σ=1.5 的高斯窗。细纹相关性为亮度减 5×5 局部均值后与 GT 同位置的皮尔逊相关系数，粗纹先做 4×4 平均池化。高频幅度比包含噪声，不能解释为细节恢复率。平坦区按 GT 中高频波动最低的 20% 亮度块统计。
- 评估前已约定本次接近 GT 的参考线为 PSNR ≥ 30 dB、SSIM ≥ 0.90 且细纹相关性 ≥ 0.80，三项同时满足。仅用于本次实验。每景是否通过与平均值是否通过分别统计。

## 生成输出

```bash
python tools/sid_study/evaluate.py base mx1_0 mx5_0 v5_0
python tools/sid_study/evaluate.py v5_40 v5_8 v5_20 mx5_40 mx1_40 mx5_8 mx5_20
python tools/sid_study/check_fit.py
export SID_FONT=/path/to/NotoSansCJKsc-Regular.otf
python tools/sid_study/audit_pairs.py
python tools/sid_study/registration.py
python tools/sid_study/gallery.py
python tools/sid_study/report.py
```

`check_fit.py` 重测所有 56 景并复核测试集。额外的平移诊断只用五帧平均提亮与 GT 的带通图，在横、纵 ±16 像素搜索，保留未经平移的原始得分。网页及图片从磁盘读取导出的 PNG，局部统计与网络浮点输出因 8 位取整稍有差异。
