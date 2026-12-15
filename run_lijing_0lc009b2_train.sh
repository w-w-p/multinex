#!/usr/bin/env bash
# Dedicated training script for Lijing 0LC009B2-AT-V1.0 (ISX031 + MAX9295A, FOV 195°) targeting NVIDIA Orin FP16 TensorRT.
# Run on a CUDA host with the AVM training dependencies installed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PY="${PYTHON:-python3}"

ARCH="${ARCH:-v23}"
BASE_CH="${BASE_CH:-32}"
REAL_RATIO="${REAL_RATIO:-0.55}"
W_SNR="${W_SNR:-0.25}"
W_LF="${W_LF:-0.35}"
W_LL="${W_LL:-0.0}"
W_DN="${W_DN:-0.12}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/experiments/lijing_0lc009b2_${ARCH}_c${BASE_CH}}"
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

echo "[Lijing Train] PY=$PY | GPU=$GPU_ID | ARCH=$ARCH c$BASE_CH | OUT=$OUT_DIR | EPOCHS=$EPOCHS | BS=$BATCH_SIZE"

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PY" train_multinex_v2.py \
  --arch "$ARCH" \
  --base_ch "$BASE_CH" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --crop_size 384 \
  --lr 3e-4 \
  --num_workers 6 \
  --max_images 4000 \
  --seed 42 \
  --disable_block_blend \
  --disable_dark_jpeg \
  --noise_mode lijing_0lc009b2 \
  --lijing_pairs_dir "$SCRIPT_DIR/datasets/lijing_0lc009b2_pairs_20261214" \
  --real_pair_ratio "$REAL_RATIO" \
  --mfnr_prob 0.25 \
  --w_snr_edge "$W_SNR" \
  --w_fft 0.08 \
  --w_lf_chroma "$W_LF" \
  --w_lf_luma "$W_LL" \
  --w_dark_neutral "$W_DN" \
  --out_dir "$OUT_DIR"

ONNX_OUT="$SCRIPT_DIR/orin_lijing_deploy/models/lijing_0lc009b2_${ARCH}_c${BASE_CH}_960x544.onnx"
echo "[Export] Exporting BN-folded ONNX for NVIDIA Orin TensorRT FP16..."
"$PY" "$SCRIPT_DIR/orin_lijing_deploy/export_onnx.py" \
  --ckpt "$OUT_DIR/best.pth" \
  --arch "$ARCH" \
  --base_ch "$BASE_CH" \
  --h 544 \
  --w 960 \
  --out "$ONNX_OUT"

echo "[Done] Best checkpoint: $OUT_DIR/best.pth"
echo "[Done] Orin ONNX ready: $ONNX_OUT"
