# 丽景五帧微调复跑

[结果和图片](../../video_outputs/v262_lijing/README.md) · [训练模型](lab_model.py) · [训练入口](train_lab.py) · [同口径评估](eval_lab.py)

使用指定 5090 的 wp_docker 容器、sci 环境。代码从项目根目录运行。训练复用 [V26.1 纹理微调的数据接口](../v261/TEXTURE.md) 和 [V26.2 的细节分支](../v262/model262.py)。原始数据来自 /data/wwp/data/night_pairs。输入按时间顺序排列，最后一帧为当前帧。五帧共用当前帧的 RGB 增益，每帧转全范围 RGB，底部复制 8 行并归一化，输出为 output、merged、support。线上输入请使用 [runtime.pack5](../v261/runtime.py)，按原 run_burst 的方式调用 finish 一次。

## 环境

```bash
export PATH=/root/miniconda3/envs/sci/bin:$PATH
export PYTHONPATH=tools/v262_lijing:tools/v262:tools/v261:tools/v26:.:orin_lijing_deploy
export MULTINEX_DATA_ROOT=/data/wwp/data
export LIJING_CACHE=/tmp/multinex_v26_1216_aezy/full
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export LAB_FONT=/tmp/sid262_font.otf
```

如需重建缓存，请把 LIJING_CACHE 换到一个新目录，并执行下行。脚本按配置检查组别。LAB_FONT 可指向任意支持中文的字体。

```bash
python tools/v261/prepare_full.py --cache "$LIJING_CACHE"
```

## 训练

旧权重为 experiments/v261/texture_match/best.pt。A2 从 experiments/v262/A/best.pt 只读出 detail 层。A1 和 A2 都锁定主干，统一使用 4e-4 峰值学习率。B 从两者中验证综合分较好的版本开始，细节支路和主干的峰值学习率分别为 1e-4、2.5e-5。D 将中心层换成 96 通道瓶颈，中心层峰值为 3e-4。D2 沿用 D 权重，以 B 的中心层特征和最终输出加强监督。Edge 和 Sharp 使用同样种子重新训练，其中 Sharp 只保存训练后且已覆盖全部窗口的候选。

为保留本次结果，训练入口遇到同名阶段会退出。复跑训练请在独立目录使用该代码和原始权重，并同步修改 calibrate.py 中的 EXP、REPORT 以及 gallery_lab.py 中的 OUT。评估可直接复用本次权重。

```bash
python tools/v262_lijing/calibrate.py
CUDA_VISIBLE_DEVICES=0 python tools/v262_lijing/train_lab.py A1 &
CUDA_VISIBLE_DEVICES=1 python tools/v262_lijing/train_lab.py A2 &
wait
(CUDA_VISIBLE_DEVICES=0 python tools/v262_lijing/train_lab.py B D && CUDA_VISIBLE_DEVICES=0 python tools/v262_lijing/train_lab.py D2 --steps 2300) &
CUDA_VISIBLE_DEVICES=1 python tools/v262_lijing/train_lab.py Edge Sharp --steps 1750 &
wait
```

D2 的实际训练使用 2300 步，单独复跑请指定 --steps 2300。每 250 步在 pos08 的 4 路、6 个时间点上做一次验证，最后一步也验证。选择准则沿用 fit_texture.select。检查点记录校准参数、结构选择、步数和状态字典。每个阶段的 config.json、metrics.jsonl、coverage.json 分别保存配置、验证过程和数据覆盖。

## 评估和导出

静态评估沿用旧实验的开灯参考、掩码和固定局部区域。比较输出来自相同的五帧。全窗口复跑独立计算 48 帧暗参考。网络 ONNX 用真实 pos08 输入做 PyTorch 和 ONNX Runtime 全图一致性校验，未编译 Orin 引擎。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/v262_lijing/eval_lab.py windows &
CUDA_VISIBLE_DEVICES=1 python tools/v262_lijing/eval_lab.py static &
wait
python tools/v262_lijing/export_lab.py
python tools/v262_lijing/motion_lab.py --raw /tmp/v262l_lab_136.yuyv
python tools/v262_lijing/gallery_lab.py
```

回放文件按顺序拼接原始录像 video0_lab_test.yuyv 中 40、147、253、332 四个零基起点，每段 34 帧，每帧 4,147,200 字节。共 564,019,200 字节，不通过压缩视频解码。每段前四帧提供历史，剩余 30 帧用于比较。相册需保留同级 full 子目录，可通过浏览器离线打开。
