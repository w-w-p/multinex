#!/usr/bin/env bash
# End-to-End Build & High-FPS Car Deployment Script for `MobileIE-6Ch V1-V262Color-Fast` on SA8295P (`192.168.2.115`).
set -euo pipefail

ADB_TARGET="${1:-192.168.2.115:5555}"
MNX_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/multinex"
APP_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/sa8295_lowlight_demo"
V68_ROOT="/wwp/5090_remote/data/wwp/project/sa8255/sa8295_v68_models"
EXP_FAST="$MNX_ROOT/experiments/mobileie_6ch_v1_opt_20261222/step6_v262color_fast_sa8295"
ONNX_FAST="$EXP_FAST/mobileie_v1_v262color_fast_960x768.onnx"

export PATH="/tmp/qairt235_venv/bin:$PATH"
export QNN_SDK_ROOT="/wwp/5090_remote/data/wwp/Environment/v2.35.0.250530/qairt/2.35.0.250530"
NDK_BIN="/wwp/Environment/Android/sdk/ndk/25.2.9519653/toolchains/llvm/prebuilt/linux-x86_64/bin"
HELPERS="$QNN_SDK_ROOT/share/QNN/converter/jni"

echo "=== [1/4] Building QNN FP32 GPU/CPU shared library (libqnn_mobileie_v1_v262color_fast_gpu.so) ==="
WORK_GPU="$V68_ROOT/work_mobileie_v1_v262color_fast_gpu"
rm -rf "$WORK_GPU" && mkdir -p "$WORK_GPU/obj/binary"
cd "$WORK_GPU"

set +u
source "$QNN_SDK_ROOT/bin/envsetup.sh" >/dev/null
set -u

qnn-onnx-converter \
  --input_network "$ONNX_FAST" \
  --input_dim input 1,3,768,960 \
  --output_path mobileie_v1_v262color_fast_gpu.cpp >/dev/null 2>&1

python3 - mobileie_v1_v262color_fast_gpu.cpp <<'EOF'
import re, sys
p = sys.argv[1]
s = open(p).read()
s2 = re.sub(r'\s*\{\.paramType=QNN_PARAMTYPE_SCALAR,\s*\.name="antialias",\s*\{\.scalarParam=\s*\(Qnn_Scalar_t\)\s*\{QNN_DATATYPE_BOOL_8,\s*\{\.bool8Value\s*=\s*0\}\}\}\},', '', s)
s2 = re.sub(r'("ResizeBilinear", // Qnn Node Type\s+params_[^\n]+,\s*// Node Params\s+)3,( // Num Node Params)', r'\g<1>2,\g<2>', s2)
open(p, "w").write(s2)
EOF

echo "Total QNN graph nodes in fast model: $(grep -c 'Qnn Node Type' mobileie_v1_v262color_fast_gpu.cpp)"

tar -xf mobileie_v1_v262color_fast_gpu.bin -C obj/binary
for raw in obj/binary/*.raw; do
  "$NDK_BIN/llvm-objcopy" -I binary -O elf64-littleaarch64 -B aarch64 "$raw" "${raw%.raw}.o"
done

"$NDK_BIN/aarch64-linux-android28-clang++" -shared -fPIC -static-libstdc++ -std=gnu++17 -O3 -Wno-c99-designator \
  -I"$QNN_SDK_ROOT/include/QNN" -I"$HELPERS" \
  mobileie_v1_v262color_fast_gpu.cpp \
  "$HELPERS/QnnModel.cpp" "$HELPERS/QnnWrapperUtils.cpp" \
  "$HELPERS/linux/QnnModelPal.cpp" obj/binary/*.o -ldl -llog \
  -o "$APP_ROOT/app/src/main/jniLibs/arm64-v8a/libqnn_mobileie_v1_v262color_fast_gpu.so"

ls -lh "$APP_ROOT/app/src/main/jniLibs/arm64-v8a/libqnn_mobileie_v1_v262color_fast_gpu.so"

echo "=== [2/4] Compiling High-FPS Android APK com.sa8295.lowlight (-O3 Multi-Thread + Zero-Copy UI) ==="
set +u
source /wwp/Environment/Android/env.sh
set -u
cd "$APP_ROOT"
gradle assembleDebug --offline
APK_OUT="$APP_ROOT/app/build/outputs/apk/debug/app-debug.apk"
unzip -l "$APK_OUT" | grep -E "liblowlight_jni.so|libqnn_mobileie_v1_v262color"

echo "=== [3/4] Installing APK & syncing models.json to $ADB_TARGET ==="
sleep 1
adb connect "$ADB_TARGET" >/dev/null || true
adb -s "$ADB_TARGET" push "$APK_OUT" /data/local/tmp/lowlight_app.apk
adb -s "$ADB_TARGET" shell "pm install -r /data/local/tmp/lowlight_app.apk && rm -f /data/local/tmp/lowlight_app.apk"
adb -s "$ADB_TARGET" shell pm grant com.sa8295.lowlight android.permission.CAMERA || true
adb -s "$ADB_TARGET" shell "mkdir -p /sdcard/Android/data/com.sa8295.lowlight/files/models" || true
adb -s "$ADB_TARGET" push "$APP_ROOT/models_sample.json" /sdcard/Android/data/com.sa8295.lowlight/files/models/models.json
adb -s "$ADB_TARGET" push "$APP_ROOT/models_sample.json" /data/local/tmp/lowlight_models/models.json 2>/dev/null || true

echo "=== [4/4] Launching App, selecting MobileIE V1-V262Color (Side-by-Side), and measuring live FPS ==="
adb -s "$ADB_TARGET" logcat -c || true
adb -s "$ADB_TARGET" shell am force-stop com.sa8295.lowlight
adb -s "$ADB_TARGET" shell am start -n com.sa8295.lowlight/.MainActivity
sleep 3

adb -s "$ADB_TARGET" shell "uiautomator dump /data/local/tmp/lowlight_ui.xml >/dev/null && cat /data/local/tmp/lowlight_ui.xml" > /tmp/lowlight_ui_115.xml
python3 - <<'EOF' > /tmp/tap_115.sh
import re
s = open("/tmp/lowlight_ui_115.xml", encoding="utf-8", errors="ignore").read()
# Tap exact first "MobileIE V1-V262Color" (not HQ) and switch to Side-by-Side ("模式: 卷帘" -> "模式: 并排")
for target in ("极速高帧主力", "模式: 卷帘"):
    for node in s.split("<node "):
        if target in node:
            b = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
            if b:
                x = (int(b.group(1)) + int(b.group(3))) // 2
                y = (int(b.group(2)) + int(b.group(4))) // 2
                print(f"input tap {x} {y}; sleep 1;")
                break
EOF

adb -s "$ADB_TARGET" push /tmp/tap_115.sh /data/local/tmp/tap_115.sh >/dev/null
adb -s "$ADB_TARGET" shell "sh /data/local/tmp/tap_115.sh && rm -f /data/local/tmp/tap_115.sh /data/local/tmp/lowlight_ui.xml"
sleep 8

OUT_PNG="$MNX_ROOT/video_outputs/verify_20261222_174412_v262color/sa8295_car_192_168_2_115_fast_fps.png"
adb -s "$ADB_TARGET" shell "screencap -p /data/local/tmp/lowlight_fast_115.png"
adb -s "$ADB_TARGET" pull /data/local/tmp/lowlight_fast_115.png "$OUT_PNG"
adb -s "$ADB_TARGET" shell "rm -f /data/local/tmp/lowlight_fast_115.png"
rm -f /tmp/lowlight_ui_115.xml /tmp/tap_115.sh

adb -s "$ADB_TARGET" logcat -d -s SA8295LowLight SA8295QnnRunner ModelRegistry Camera2Controller | tail -n 35
echo "=== HIGH-FPS DEPLOYMENT COMPLETE ON $ADB_TARGET -> $OUT_PNG ==="
