#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_87 --shared -Xcompiler=-fPIC \
  --cudart=shared -Xcompiler=-Wno-deprecated-declarations -lnvinfer engine.cu -o engine.so.tmp
mv engine.so.tmp engine.so
