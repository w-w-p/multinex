#!/usr/bin/env bash
# Step-2A wave 2: chain A3 (SNR+FFT) and A4 (SNR+FFT+flat-chroma) after A1/A2 finish.
# Runs inside the wp_docker container. Launched detached, no result from A1/A2 required.
set -u
cd /data/wwp/project/sa8255/multinex
PY=/root/miniconda3/envs/lle/bin/python
EXP=/data/wwp/project/sa8255/multinex/experiments
INIT=/data/wwp/project/sa8255/multinex/experiments/multinex_v21_c16_avm/best.pth
COMMON="--base_ch 16 --epochs 16 --batch_size 16 --crop_size 384 --lr 1e-4 \
--num_workers 6 --max_images 4000 --seed 42 --disable_block_blend --disable_dark_jpeg \
--noise_mode g1_flat --resume $INIT"

echo "[wave2] waiting for A1/A2 to finish"
while pgrep -f "ablation_r8_A1_snr" >/dev/null || pgrep -f "ablation_r8_A2_fft" >/dev/null; do
  sleep 20
done
echo "[wave2] A1/A2 done, launching A3/A4 at $(date -Is)"

CUDA_VISIBLE_DEVICES=0 nohup $PY train_multinex_v2.py $COMMON \
  --w_snr_edge 0.25 --w_fft 0.08 \
  --out_dir "$EXP/ablation_r8_A3_snr_fft" > "$EXP/ablation_r8_A3_snr_fft.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup $PY train_multinex_v2.py $COMMON \
  --w_snr_edge 0.25 --w_fft 0.08 --w_flat_chroma 0.10 \
  --out_dir "$EXP/ablation_r8_A4_all" > "$EXP/ablation_r8_A4_all.log" 2>&1 &

wait
echo "[wave2] A3/A4 finished at $(date -Is)"
