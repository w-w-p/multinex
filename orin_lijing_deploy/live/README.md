# Multinex 丽景五帧对比

在 Orin 上使用丽景实验室版 V26.2 D 与 Sharp 的 TensorRT FP16 引擎。默认 video0，640×360，自动亮场保护。相机和功耗设置保持原状。

## 打开与管理

在能通过 SSH 连接 Orin 的终端获取私有链接，然后在能访问该局域网的浏览器打开完整地址。

```bash
ssh nvidia@192.168.2.56 'bash ~/multinex_live/live.sh link'
```

- 入口为 `http://192.168.2.56:8766/`。完整链接的 # 后是独立的查看密钥，可看画面和更换通道，请勿公开。首次启动会在板端生成权限 600 的 `.key`。浏览器将密钥放入当前标签页的 sessionStorage，随后清除地址栏片段。HTTP 仅用于受信任的局域网。
- 需要通过 SSH 转发时，在浏览器所在机器执行 `ssh -N -L 18766:192.168.2.56:8766 nvidia@192.168.2.56`，将完整链接的主机和端口改为 `127.0.0.1:18766`，保留 # 后面的内容。
- 在板端 `cd ~/multinex_live`，可用 `bash live.sh status`、`bash live.sh stop`、`bash live.sh start`。使用用户级临时 systemd 服务，重启设备或用户服务退出后需重新启动。无需 sudo。
- 一个服务同一时刻只采集一路。所有浏览器共享播放中的通道和模型，暂停只冻结当前浏览器的画面。无人请求视频约 8 秒后释放相机。不自动保存录像。

## 相机被占用

当其他进程正在采集时，V4L2 分配缓冲区可能返回 EBUSY。网页会显示占用提示和可识别的程序名，每 3 秒重试一次，不会抢占、停止其他进程或悄悄改播录像。可点“查看夜间录像”，之后手动切回实时相机。浏览器若仍显示旧提示，刷新一次。

2026-12-19 在 .56 实验室设备上，经明确授权，仅暂时挂起了视频模块的守护脚本，通知其子进程 SimbaStreamApp 正常退出，释放了四路相机。主控、车控及自启动配置保持原状。该操作仅针对当前运行的守护脚本，重启远控系统或板子后需重新检查设备占用。网页不会自动暂停或恢复推流。可在板端用 `python3 ~/multinex_live/media_pause.py status` 查看状态。

**恢复远控视频**时先退出对比页面，执行下列命令。脚本只恢复本次记录并校验过身份的视频守护进程。约 5 至 10 秒后核查远控平台的视频，平台可能需要重新发起推流。不要在远控使用中抢占相机。

```bash
ssh nvidia@192.168.2.56 'cd ~/multinex_live && (if systemctl --user is-active --quiet multinex-live; then bash live.sh stop; fi) && python3 media_pause.py resume'
```

## 查看差异

1. 选择实时相机 video0 至 video3，或切换到已录制的夜间录像、走动与手电视频。后一段只有 video0。回放按 30 FPS 时钟循环，重播时清空五帧历史。
2. 选择 D 或 Sharp，切换并排或滑动对比。左侧原始单帧是右侧连续五帧中的最后一帧。原始画面由相机 YUYV 转为 RGB，机内 ISP 已经生效。流传输使用质量 92 的 JPEG。实时切换会更换后续帧使用的模型。
3. 开灯时亮度中值达到 82，自动保护完整保留输入，此时两侧相同。可选网络直出跳过亮场保护及后处理，或选择夜间录像验证实际增强。
4. **精细比较**时，先用预览找到感兴趣的动作，再暂停，切换至 1920×1080，交替选择 D 和 Sharp，拖动分隔线。服务端在内存中锁定同一组原始五帧重新推理，切换分辨率也会重新处理。对比图用 PNG 传输与保存，不经过预览 JPEG。每次暂停或重算后约 3 分钟内有效，另一位用户锁定新画面可能替换旧缓存。过期会提示重新暂停，不自动使用其他帧。
5. 暂停时切换相机、视频源或点击继续会恢复播放，锁定时临时选的模型在继续播放后生效。播放时保存为 JPEG，暂停后等待“保存 PNG”再下载完整的并排画面。保存的是当前档位，原尺寸左右合计 3840×1080。

## 测试记录

2026-12-18 在 .56 的现有频率下，四路分别采集 1920×1080 YUYV，输入约 30 FPS。取最新的连续五帧，推理慢时跳过旧窗口。检测到采集序号缺失、时间间隔异常或坏帧会重新攒满五帧。显示的对比帧率来自板端完成编码的速度，浏览器实际显示还受网络和解码影响。处理耗时包含 GPU 前后处理与推理。

| 夜间 video0 | 640×360 预览 | 1920×1080 原尺寸 |
|---|---:|---:|
| V26.2 D | 13.72 FPS | 1.82 FPS |
| V26.2 Sharp | 13.80 FPS | 1.81 FPS |

预览先按 3×3 面积缩小，输入网络的分辨率和噪声分布也会变化。用原尺寸判断细节。夜间 video0 第 0 到 4 帧，原尺寸左图和 5090 离线原图逐像素相同，右图与对应离线增强图平均绝对差 D 为 0.65，Sharp 为 0.67（0 至 255，编码前）。这是实现一致性检查，未使用开灯 GT 评分。结果、截图和日志位于项目 `video_outputs/orin_live_20261218/`。

## 重新部署

本次已部署到 `/home/nvidia/multinex_live`。重新构建时，在 5090 的 wp_docker 容器中使用训练环境，从项目根目录执行以下命令导出丽景版两组权重。网络输入按高度补齐到 384 或 1088，输出裁去补齐部分。

```bash
export PYTHONPATH=tools/v262_lijing:tools/v262:tools/v261:tools/v26:.:orin_lijing_deploy
export MULTINEX_DATA_ROOT=/data/wwp/data
python orin_lijing_deploy/live/export_live.py
```

把 `orin_lijing_deploy/live/` 下的应用文件和 `models/*.onnx` 复制到板端同一目录结构，另将项目 `tools/capture_lijing_avm.py` 复制到板端应用目录。保留本机的 .key。此次目标为 Jetson Linux R35.4.1、TensorRT 8.5、CUDA 11.4、SM87、Python 3.8、OpenCV 和 NumPy。在板端应用目录运行以下命令。

```bash
bash compile.sh
bash build.sh D-640 Sharp-640 D Sharp
bash live.sh start
bash live.sh link
```

`backend.py` 的 NIGHT、MOTION 指向板上已有的原始验证录像。缺少录像不影响相机。模型文件更换后需要重新构建引擎并重启应用。测试会切换活动通道，结束时切回默认设置。

```bash
python3 test_live.py --freeze
python3 smoke.py D Sharp
```
