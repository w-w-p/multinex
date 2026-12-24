#!/usr/bin/env bash
# Build TensorRT FP16 engine on NVIDIA Orin from exported ONNX model.
# Usage:
#   bash build_trt_engine.sh models/lijing_v23_c32_960x544.onnx models/lijing_v23_c32_960x544_fp16.engine
set -euo pipefail

ONNX_PATH="${1:-models/lijing_v23_c32_960x544.onnx}"
ENGINE_PATH="${2:-${ONNX_PATH%.onnx}_fp16.engine}"

TRTEXEC="$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)"
if [[ ! -x "$TRTEXEC" ]]; then
  echo "[Error] trtexec not found. Ensure JetPack / TensorRT is installed."
  exit 1
fi

echo "[Build] ONNX   : $ONNX_PATH"
echo "[Build] ENGINE : $ENGINE_PATH"
echo "[Build] TRTEXEC: $TRTEXEC"

"$TRTEXEC" \
  --onnx="$ONNX_PATH" \
  --saveEngine="$ENGINE_PATH" \
  --fp16 \
  --memPoolSize=workspace:512M \
  --tacticSources=-JIT_CONVOLUTIONS,-EDGE_MASK_CONVOLUTIONS \
  --minTiming=1 \
  --avgTiming=1 \
  --timingCacheFile=/tmp/trt_lijing_v25.cache \
  --buildOnly

echo "[Done] TensorRT FP16 engine ready: $ENGINE_PATH"
