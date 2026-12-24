#!/usr/bin/env bash
# Step-2A corrected matrix (normalized SNR gradient loss), queued behind the running A3/A4.
# Runs inside wp_docker. Output: A1b (SNR), A2b (FFT, stronger), A3b (SNR+FFT), A4b (all three).
set -u
cd /data/wwp/project/sa8255/multinex
PY=/root/miniconda3/envs/lle/bin/python
EXP=/data/wwp/project/sa8255/multinex/experiments
INIT=$EXP/multinex_v21_c16_avm/best.pth
COMMON="--base_ch 16 --epochs 16 --batch_size 16 --crop_size 384 --lr 1e-4 \
--num_workers 6 --max_images 4000 --seed 42 --disable_block_blend --disable_dark_jpeg \
--noise_mode g1_flat --resume $INIT"

wait_gpus() {
  while pgrep -f "python .*train_multinex_v2.py" >/dev/null; do
    sleep 20
  done
}

echo "[wave3] waiting for wave-2 runs at $(date -Is)"
wait_gpus
echo "[wave3] GPUs free, launching A1b/A2b at $(date -Is)"

CUDA_VISIBLE_DEVICES=0 nohup $PY train_multinex_v2.py $COMMON \
  --w_snr_edge 0.25 \
  --out_dir "$EXP/ablation_r8b_A1_snr_norm" > "$EXP/ablation_r8b_A1_snr_norm.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup $PY train_multinex_v2.py $COMMON \
  --w_fft 0.25 \
  --out_dir "$EXP/ablation_r8b_A2_fft_w025" > "$EXP/ablation_r8b_A2_fft_w025.log" 2>&1 &

wait
echo "[wave3] A1b/A2b done, launching A3b/A4b at $(date -Is)"
wait_gpus

CUDA_VISIBLE_DEVICES=0 nohup $PY train_multinex_v2.py $COMMON \
  --w_snr_edge 0.25 --w_fft 0.25 \
  --out_dir "$EXP/ablation_r8b_A3_snr_fft" > "$EXP/ablation_r8b_A3_snr_fft.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup $PY train_multinex_v2.py $COMMON \
  --w_snr_edge 0.25 --w_fft 0.25 --w_flat_chroma 0.10 \
  --out_dir "$EXP/ablation_r8b_A4_all" > "$EXP/ablation_r8b_A4_all.log" 2>&1 &

wait
echo "[wave3] all corrected runs finished at $(date -Is)"
