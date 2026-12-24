# SA8295P 车端低光增强重参数化权重（MobileIE-6Ch V1-V262Color 系列）

本目录归档已完成多分支重参数化折叠（`.slim()` 后 `0` 个 `BatchNorm2d`，纯静态 Opset-13 ONNX / 高通 QNN 原生兼容）并已在 ET `SA8295P` 车机实测验证的两份单帧环视权重：

| 权重文件 | 对应架构脚本 | 折叠后参数量 | QNN 节点数 | SA8295P QNN-GPU (`960×768`) | 96 帧盲测 `abs_green` / `y_hf` | 定位 |
|---|---|---:|---:|---:|---|---|
| `mobileie_v1_v262color_turbo_slim.pth` | `tools/mobileie_6ch_v1_opt/arch_v1_v262color_turbo.py` | `174,424` | `107` | `~80.7 ms` (`~11.7 FPS`) | `1.88 DN` / `2.35 DN` | **车机实时主力（极速高帧版）** |
| `mobileie_v1_v262color_slim.pth` | `tools/mobileie_6ch_v1_opt/arch_v1_v262color.py` | `151,739` | `~650` | `~553.5 ms` (`~1.7 FPS`) | `2.05 DN` / `3.74 DN` | **全尺寸高精度 Teacher 原版（HQ）** |

## 一键导出与上车部署

```bash
bash tools/mobileie_6ch_v1_opt/deploy_v1_v262color_sa8295.sh 192.168.2.115:5555
```
