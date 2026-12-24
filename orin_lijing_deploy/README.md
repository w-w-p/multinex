# NVIDIA Orin Deployment Package — Lijing 0LC009B2 (ISX031 + MAX9295A, FOV 195°)

Dedicated low-light enhancement inference package targeting **NVIDIA Orin (`nvidia@192.168.2.11`)** for the **Liaoning Lijing 0LC009B2-AT-V1.0** automotive fisheye camera (`1920×1080 @ 30fps`, `YUV422 8-bit Full-Range`).

## Directory Contents
- `export_onnx.py`: Exports BN-folded `MultinexV2` / `MultinexV23` checkpoints to ONNX (`960×544` or `1920×1088`).
- `build_trt_engine.sh`: Builds FP16 TensorRT `.engine` directly on Orin via `trtexec --fp16`.
- `infer_orin_lijing.py`: Runs TensorRT FP16 (zero-copy PyTorch CUDA buffers) or PyTorch FP16 on:
  - Live V4L2 camera (`/dev/video0..3`, supports both `YUYV` and `UYVY` Full-Range BT.601),
  - Offline `.yuyv` / `.uyvy` burst files,
  - Image folders.
- `deploy_to_orin.sh`: Syncs this directory to `nvidia@192.168.2.11:~/lijing_lowlight_orin`.
- `models/`: Exported ONNX & TensorRT engine weights.

## Quick Start on NVIDIA Orin (`nvidia@192.168.2.11`)
```bash
# 1. From host machine (after ssh-copy-id nvidia@192.168.2.11):
bash deploy_to_orin.sh nvidia@192.168.2.11 ~/lijing_lowlight_orin

# 2. On Orin — compile TensorRT FP16 engine:
cd ~/lijing_lowlight_orin
bash build_trt_engine.sh models/baseline_kd_v2_c16_960x544.onnx

# 3. On Orin — test live camera (/dev/video0) and save side-by-side MP4:
python3 infer_orin_lijing.py \
  --engine models/baseline_kd_v2_c16_960x544_fp16.engine \
  --v4l2 /dev/video0 --pixfmt YUYV \
  --out_video outputs/live_compare.mp4 --max_frames 300
```
