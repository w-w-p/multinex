#!/usr/bin/env bash
# Sync orin_lijing_deploy/ to NVIDIA Orin (nvidia@192.168.2.11) and build TensorRT FP16 engine.
# Prerequisites: SSH key authorized on nvidia@192.168.2.11 (ssh-copy-id nvidia@192.168.2.11).
set -euo pipefail

ORIN_HOST="${1:-nvidia@192.168.2.11}"
REMOTE_DIR="${2:-/home/nvidia/lijing_lowlight_orin}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Copy MultinexV2_arch.py so PyTorch fallback works standalone on Orin
cp -f "$SCRIPT_DIR/../basicsr/models/archs/MultinexV2_arch.py" "$SCRIPT_DIR/MultinexV2_arch.py"

echo "[Deploy] Creating remote directory $ORIN_HOST:$REMOTE_DIR"
ssh "$ORIN_HOST" "mkdir -p $REMOTE_DIR/models $REMOTE_DIR/outputs"

echo "[Deploy] Syncing deployment package..."
if command -v rsync >/dev/null 2>&1; then
  rsync -avz --progress \
    --exclude 'outputs/' \
    --exclude '__pycache__/' \
    "$SCRIPT_DIR/" "$ORIN_HOST:$REMOTE_DIR/"
else
  scp -r "$SCRIPT_DIR/"*.py "$SCRIPT_DIR/"*.sh "$SCRIPT_DIR/README.md" "$ORIN_HOST:$REMOTE_DIR/"
  scp -r "$SCRIPT_DIR/models/"*.onnx "$ORIN_HOST:$REMOTE_DIR/models/"
fi

echo "[Deploy] Checking Orin TensorRT & CUDA environment..."
ssh "$ORIN_HOST" "cd $REMOTE_DIR && cat /etc/nv_tegra_release 2>/dev/null || true; command -v trtexec || ls /usr/src/tensorrt/bin/trtexec 2>/dev/null || true; ls -lh models/"
echo "[Done] Sync complete. On Orin, run: cd $REMOTE_DIR && bash build_trt_engine.sh models/<model>.onnx"
