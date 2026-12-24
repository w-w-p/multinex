#!/usr/bin/env bash
set -eu
for model in "$@"; do
    /usr/src/tensorrt/bin/trtexec --onnx="$model/burst.onnx" --saveEngine="$model/burst.engine" \
        --fp16 --memPoolSize=workspace:512M --tacticSources=-JIT_CONVOLUTIONS,-EDGE_MASK_CONVOLUTIONS \
        --minTiming=1 --avgTiming=1 --timingCacheFile=./sid.cache --buildOnly >"$model/build.log" 2>&1 || { tail -25 "$model/build.log"; exit 1; }
    python3 orin_test.py "$model"
done
