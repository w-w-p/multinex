#!/usr/bin/env bash
# Compile SA8295P QNN-GPU shared library `libqnn_mnx_kdv2_v262d_gpu.so` & rebuild Android APK `com.sa8295.lowlight`.
set -euo pipefail

MNX_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/multinex"
APP_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/sa8295_lowlight_demo"
V68_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/sa8295_v68_models"
EXP_DIR="$MNX_ROOT/experiments/multinex_kdv2_v262d_20261229"
ONNX_IN="$EXP_DIR/multinex_kdv2_v262d_960x768.onnx"

export PATH="/tmp/qairt235_venv/bin:$PATH"
export QNN_SDK_ROOT="/wwp/5090_remote/data/wwp/Environment/v2.35.0.250530/qairt/2.35.0.250530"
NDK_BIN="/wwp/Environment/Android/sdk/ndk/25.2.9519653/toolchains/llvm/prebuilt/linux-x86_64/bin"
HELPERS="$QNN_SDK_ROOT/share/QNN/converter/jni"

echo "=== [1/2] Building QNN FP32 GPU/CPU shared library (libqnn_mnx_kdv2_v262d_gpu.so) ==="
WORK_GPU="$V68_ROOT/work_mnx_kdv2_v262d_gpu"
rm -rf "$WORK_GPU" && mkdir -p "$WORK_GPU/obj/binary"
cd "$WORK_GPU"

set +u
source "$QNN_SDK_ROOT/bin/envsetup.sh" >/dev/null
set -u

qnn-onnx-converter \
  --input_network "$ONNX_IN" \
  --input_dim input 1,3,768,960 \
  --output_path mnx_kdv2_v262d_gpu.cpp >/dev/null 2>&1

python3 - mnx_kdv2_v262d_gpu.cpp <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s2 = re.sub(r'\s*\{\.paramType=QNN_PARAMTYPE_SCALAR,\s*\.name="antialias",\s*\{\.scalarParam=\s*\(Qnn_Scalar_t\)\s*\{QNN_DATATYPE_BOOL_8,\s*\{\.bool8Value\s*=\s*0\}\}\}\},', '', s)
s2 = re.sub(r'("ResizeBilinear", // Qnn Node Type\s+params_[^\n]+,\s*// Node Params\s+)3,( // Num Node Params)', r'\g<1>2,\g<2>', s2)
open(p, "w").write(s2)
EOF

echo "Total QNN graph nodes in Multinex KD_v2-V262D: $(grep -c 'Qnn Node Type' mnx_kdv2_v262d_gpu.cpp)"

tar -xf mnx_kdv2_v262d_gpu.bin -C obj/binary
for raw in obj/binary/*.raw; do
  "$NDK_BIN/llvm-objcopy" -I binary -O elf64-littleaarch64 -B aarch64 "$raw" "${raw%.raw}.o"
done

"$NDK_BIN/aarch64-linux-android28-clang++" -shared -fPIC -static-libstdc++ -std=gnu++17 -O3 -Wno-c99-designator \
  -I"$QNN_SDK_ROOT/include/QNN" -I"$HELPERS" \
  mnx_kdv2_v262d_gpu.cpp \
  "$HELPERS/QnnModel.cpp" "$HELPERS/QnnWrapperUtils.cpp" \
  "$HELPERS/linux/QnnModelPal.cpp" obj/binary/*.o -ldl -llog \
  -o "$APP_ROOT/app/src/main/jniLibs/arm64-v8a/libqnn_mnx_kdv2_v262d_gpu.so"

ls -lh "$APP_ROOT/app/src/main/jniLibs/arm64-v8a/libqnn_mnx_kdv2_v262d_gpu.so"

echo "=== [2/2] Syncing ModelRegistry & Compiling Android APK com.sa8295.lowlight ==="
SCRATCH="/root/.gemini/antigravity/brain/64f92344-9820-43c3-86d7-c95aa70a912f/scratch"
cp "$SCRATCH/ModelRegistry.java" "$APP_ROOT/app/src/main/java/com/sa8295/lowlight/ModelRegistry.java"
cp "$SCRATCH/models_sample.json" "$APP_ROOT/models_sample.json"

set +u
source /wwp/Environment/Android/env.sh
set -u
cd "$APP_ROOT"
gradle assembleDebug --offline
APK_OUT="$APP_ROOT/app/build/outputs/apk/debug/app-debug.apk"
unzip -l "$APK_OUT" | grep -E "liblowlight_jni.so|libqnn_mnx_kdv2_v262d_gpu.so|libqnn_mobileie_v1_v262color_fast_gpu.so"
echo "=== BUILD COMPLETE: $APK_OUT ==="
