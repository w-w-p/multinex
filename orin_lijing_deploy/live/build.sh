#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
for name in "$@"; do
  case "$name" in D-640|D|Sharp-640|Sharp) ;; *) exit 2;; esac
  base="models/$name"
  test -s "$base.onnx"
  digest=$(sha256sum "$base.onnx" | cut -d' ' -f1)
  if [[ -s $base.engine && -s $base.sha && $(cat "$base.sha") == "$digest" ]]; then continue; fi
  echo "Building $name"
  /usr/src/tensorrt/bin/trtexec --onnx="$base.onnx" --saveEngine="$base.build" --fp16 \
    --memPoolSize=workspace:1024M --minTiming=1 --avgTiming=1 --timingCacheFile=models/live.cache \
    --buildOnly > "$base.log" 2>&1 || { tail -25 "$base.log"; exit 1; }
  mv "$base.build" "$base.engine"
  echo "$digest" >"$base.sha"
  echo "Built $name"
done
