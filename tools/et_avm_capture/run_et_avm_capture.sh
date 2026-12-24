#!/usr/bin/env bash
# ET SA8295P 4-Way AVM Lossless UYVY Offline Capture Controller
#
# Runs on PC/server via ADB to deploy, start (detached offline on car!),
# check status, cleanly stop, and pull captured sessions from SA8295P.
#
# Examples:
#   ./run_et_avm_capture.sh deploy 192.168.2.65:5555
#   ./run_et_avm_capture.sh start  192.168.2.65:5555 --fps 0.5 --duration 300
#   ./run_et_avm_capture.sh status 192.168.2.65:5555
#   ./run_et_avm_capture.sh stop   192.168.2.65:5555
#   ./run_et_avm_capture.sh pull   192.168.2.65:5555 /wwp/5090_remote/data/wwp/data/et_avm_uyvy
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BIN="${SCRIPT_DIR}/et_avm_uyvy_capture"
REMOTE_BIN="/data/local/tmp/et_avm_uyvy_capture"
REMOTE_OUT="/sdcard/et_avm_uyvy_capture"
REMOTE_PID="/data/local/tmp/et_avm_uyvy_capture.pid"
REMOTE_LOG="/data/local/tmp/et_avm_uyvy_capture.log"

CMD="${1:-help}"
SERIAL="${2:-192.168.2.65:5555}"
shift $(( $# >= 2 ? 2 : $# )) || true

adb_cmd() {
    adb -s "$SERIAL" "$@"
}

case "$CMD" in
    deploy)
        if [[ ! -x "$LOCAL_BIN" ]]; then
            echo "[INFO] Binary not found, building first..."
            bash "${SCRIPT_DIR}/build.sh"
        fi
        adb_cmd push "$LOCAL_BIN" "$REMOTE_BIN"
        adb_cmd shell "chmod +x $REMOTE_BIN"
        echo "[OK] Deployed $REMOTE_BIN to $SERIAL"
        ;;

    start)
        # Starts detached via nohup so you can disconnect laptop/ADB and drive offline!
        EXTRA_ARGS="$*"
        if [[ -z "$EXTRA_ARGS" ]]; then
            EXTRA_ARGS="--fps 1.0 --min-free-mb 5120"
        fi
        adb_cmd shell "
            if [ -f $REMOTE_PID ] && kill -0 \$(cat $REMOTE_PID) 2>/dev/null; then
                echo '[WARN] Capture already running (PID '\$(cat $REMOTE_PID)')'
                exit 0
            fi
            nohup $REMOTE_BIN --out $REMOTE_OUT $EXTRA_ARGS > $REMOTE_LOG 2>&1 </dev/null &
            echo \$! > $REMOTE_PID
            sleep 1
            echo '[OK] Started offline capture PID='\$(cat $REMOTE_PID)
            cat $REMOTE_LOG
        "
        ;;

    status)
        adb_cmd shell "
            if [ -f $REMOTE_PID ] && kill -0 \$(cat $REMOTE_PID) 2>/dev/null; then
                echo '[RUNNING] PID='\$(cat $REMOTE_PID)
                ps -p \$(cat $REMOTE_PID) -o PID,NI,PCPU,RSS,CMD
            else
                echo '[STOPPED]'
            fi
            echo '--- Recent Log ---'
            tail -n 15 $REMOTE_LOG 2>/dev/null || true
            echo '--- Sessions ---'
            ls -lh $REMOTE_OUT 2>/dev/null || true
        "
        ;;

    stop)
        adb_cmd shell "
            if [ -f $REMOTE_PID ] && kill -0 \$(cat $REMOTE_PID) 2>/dev/null; then
                PID=\$(cat $REMOTE_PID)
                kill -TERM \$PID
                sleep 1
                echo '[OK] Sent SIGTERM to PID='\$PID
            else
                pkill -TERM -f et_avm_uyvy_capture 2>/dev/null || true
                echo '[INFO] No active PID file; sent SIGTERM if any.'
            fi
            rm -f $REMOTE_PID
            tail -n 10 $REMOTE_LOG 2>/dev/null || true
        "
        ;;

    pull)
        DEST="${1:-/wwp/5090_remote/data/wwp/data/et_avm_uyvy}"
        mkdir -p "$DEST"
        adb_cmd pull "$REMOTE_OUT" "$DEST"
        echo "[OK] Pulled sessions into $DEST"
        ;;

    *)
        echo "Usage: $0 <deploy|start|status|stop|pull> [adb_serial] [extra_args...]"
        echo "  deploy [serial]                         Build & push ARM64 binary to SA8295P"
        echo "  start  [serial] [--fps 0.5 ...]         Start detached offline capture on car"
        echo "  status [serial]                         Show process CPU/RAM, log, and sessions"
        echo "  stop   [serial]                         Gracefully stop capture (SIGTERM)"
        echo "  pull   [serial] [local_dest_dir]        Pull captured UYVY sessions to PC"
        ;;
esac
