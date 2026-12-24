# V26.2 五帧增强实验

[画质报告](../../video_outputs/v262/README.md) · [原尺寸 PNG](../../video_outputs/v262/images.md) · [样本清单](../../video_outputs/v262/pairs.csv)

本目录使用 SID Sony 的相机矩阵、白平衡和曝光比，模型输入为五帧连续排列的 RGB 张量。不能将丽景相机的 8 位 YUYV 转成 RGB 后直接交给这组权重。原始 V26.1、Multinex、丽景部署脚本和原引擎均保留。

## 模型与训练

- [model262.py](model262.py) 继承 V26.1 的 BurstNet，保留对齐、融合和主干。A 在原始采样网格上加入 24 通道亮度细节分支，参与训练的参数为 34,946 个。末层初始为零，输出修正减去局部均值，限制亮度漂移。静态指引来自未插值的五帧均值。
- B 给新增分支加入噪声与帧间差异门控。差异大时指引向原融合结果回退。主融合器原有的位移范围和拒绝阈值仍然存在。短曝光在编码前做高光压缩，三通道均接近上限时回退到中性亮色。按短曝相机颜色矩阵处理强光。B、C、C2、D 均采用此处理。
- [fit262.py](fit262.py) 使用同一参考下的像素损失、两种尺度的亮度高频残差与相关性损失、低频颜色损失。A 使用全部参考像素。从 B 开始，像素及高频监督排除长曝任意通道已达到白电平 96% 的区域，高频监督还排除相邻窗口。训练裁块 192×192，批大小 8，同步翻转和转置。从 B 开始每四步有一步在四张历史帧的局部区域模拟 3 至 26 像素水平错位。
- C 解冻所有参数，训练场景从 40 个增加到 72 个。C2 从 B 单独出发，降低主干和对齐学习率并约束输出接近 B。D 从 C 的最佳权重出发，以 96 通道瓶颈替代原来最深处的六个 352 通道残差块，保留高分辨率部分，冻结对齐网络，联合使用长曝监督与教师输出。
- 每个阶段按相同 6 个验证场景中的 18 个固定裁块选权重。分数为排除饱和像素的 PSNR 加 9 倍 SSIM 加 16 倍细纹相关性。允许选第 0 步。C 最佳为第 0 步，逐张量确认与 B 一致。C2 为单独的对照试验。A 是旧主干上的增量验证，未按截图重写原始两份网络文件。

## 复跑

在 5090 的 wp_docker 容器内，从仓库根目录开始。沿用 [SID 原实验的环境与基线](../sid_study/README.md)。原始 56 组、额外 40 组的缓存已准备好，训练前不必重新下载。首次扩充数据才需要执行样本和预处理命令。原来 40 组微调的两份基准权重分别保存在 experiments/sid_study/mx5_40 和 experiments/sid_study/v5_40。

```bash
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v262:tools/sid_study:tools/v261:tools/v26:.:orin_lijing_deploy:/tmp/sidraw1216
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
# 只在还没有扩充数据时执行
python tools/sid_study/samples.py --extra-v262
python tools/sid_study/prepare_sid.py --extra-v262
```

缺省路径指向本轮实验。以下命令将复跑结果放到独立的新目录，以免改动已交付的结果。请保持这两个环境变量在所有后续步骤中一致。训练脚本会拒绝覆盖已有同名阶段。

```bash
export V262_EXPERIMENTS=experiments/v262_repeat
export V262_REPORT=video_outputs/v262_repeat
CUDA_VISIBLE_DEVICES=0 python tools/v262/fit262.py A,3500 B,2000 C,4500 C2,3000 D,3200
python tools/v262/test_model262.py
python tools/v262/eval262.py
python tools/v262/export262.py A B C C2 D
```

## Orin 回放

导出脚本使用 10082 中间区域 1920×1080，底部复制 8 行到 1088。先把编码后的输入舍入到 FP16，再转 FP32 得到 PyTorch 参考输出，输出另存为 FP16。ONNX 为固定形状 1×15×1088×1920，模型导出三个张量，依次为增强图、融合图和历史帧支持度。输入按五张 RGB 依次拼接，最后三通道为当前帧。

板端目录为 /home/nvidia/multinex_sid262_1217。将 build_orin.sh、orin_test.py、orin_lijing_deploy 下的 infer_orin_v25.py 和 v25_native1080p_mf.py 放在同一级。从对应实验目录复制 10082_encoded.npy 与 10082_encoded_A.npy 到该目录，每个模型子目录各复制对应的 burst.onnx 和 reference.npy。A 的输入编码独立，其余模型共用同一值域。测试不需要打开相机。

```bash
# 仅在首次构建时执行
bash build_orin.sh D B A
# 复测现成引擎
python3 orin_test.py D
```

复跑时应使用新的独立板端目录。将实测产生的 orin.png、orin.json、burst.engine 和 build.log 放回各自的实验目录。TensorRT 引擎只在相同软硬件组合上验证过。其它板卡应重新构建并核对输出。

## 画册、错位测试与数据核对

SID_FONT 指向支持中文的字体。相册和画册默认保存在 video_outputs/v262，设置 V262_REPORT 后保存在指定路径，使用未调色的推理 PNG。桌面浏览器可离线打开 index.html，保留同级 full 目录。单独打开 images.md 也能逐张查看。

```bash
export SID_FONT=/tmp/sid262_font.otf
python tools/v262/gallery262.py
python tools/v262/motion262.py
python tools/v262/view262.py
python tools/v262/verify262.py
```

PDF 使用 PyMuPDF 1.28.2 和 fontTools。图注和分析针对本轮实测，重跑训练后请核对文案。确认已生成对比图、summary.json 及 D 版的 orin.json 后，可用以下命令排版。

```bash
python tools/v262/pdf262.py
```
