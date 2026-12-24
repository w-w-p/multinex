#!/bin/bash
# Run from the Jetson with bash bin/snapshot.sh. The timestamp keeps capture files separate.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
test -s models/v25_fp16.engine || { echo "Missing models/v25_fp16.engine" >&2; exit 1; }
if [[ $# -eq 0 ]]; then
    take="lab_$(date +%Y%m%d_%H%M%S)"
    timeout -k 3s 25s python3 -Bu bin/capture_lijing_avm.py --devices 1 3 \
        --warmup-frames 30 --frames 16 --take "$take" --condition ambient --out captures --timeout 4
elif [[ $# -eq 1 && "$1" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    take="$1"
else
    echo "Usage: bash bin/snapshot.sh [existing_take_name]" >&2
    exit 2
fi
out="outputs/${take}_$(date +%Y%m%d_%H%M%S)"
python3 -Bu bin/run_lab.py --captures "captures/$take" --out "$out"
echo "$PWD/$out/$take/video{1,3}/{input,output}.png"
