#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NDK_CXX="${NDK_CXX:-/wwp/Environment/Android/sdk/ndk/25.2.9519653/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android33-clang++}"

if [[ ! -x "$NDK_CXX" ]]; then
    echo "[ERR] NDK compiler not found: $NDK_CXX" >&2
    exit 1
fi

OUT_BIN="${SCRIPT_DIR}/et_avm_uyvy_capture"
"$NDK_CXX" -std=c++17 -O2 -Wall -Wextra -static-libstdc++ \
    "${SCRIPT_DIR}/et_avm_uyvy_capture.cpp" \
    -o "$OUT_BIN"

chmod +x "$OUT_BIN"
echo "[OK] Built ARM64 binary: $OUT_BIN ($(du -h "$OUT_BIN" | cut -f1))"
