"""Manual lab-only pause of the single media watcher. No change to service files."""

import argparse
import os
from pathlib import Path
import signal
import time

ROOT = Path.home() / "simba_remotecontrol_system"
MEDIA = ROOT / "Simba_StreamApp"
WATCH = MEDIA / "start_stream_app.sh"
STATE = Path(__file__).resolve().with_name(".paused-stream")
BOOT = Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def proc(pid, entry):
    return Path("/proc") / str(pid) / entry


def fields(pid):
    return proc(pid, "stat").read_text().rsplit(")", 1)[1].split()


def watcher_id(pid):
    argv = proc(pid, "cmdline").read_bytes().split(b"\0")
    check(
        argv[:3] == [b"/bin/bash", bytes(WATCH), bytes(ROOT)],
        "Not the dedicated stream watcher",
    )
    check(proc(pid, "status").stat().st_uid == os.getuid(), "Different user")
    return f"{BOOT} {pid} {fields(pid)[19]}"


def pause(app):
    check(
        app > 1 and proc(app, "exe").resolve() == MEDIA / "SimbaStreamApp",
        "Not SimbaStreamApp",
    )
    watcher = int(fields(app)[1])
    identity = watcher_id(watcher)
    check(fields(watcher)[0] == "S", "Stream watcher is not waiting")
    check(not STATE.exists(), "Pause state exists. Check status first.")
    with STATE.open("x") as out:
        out.write(identity)
    try:
        os.kill(watcher, signal.SIGSTOP)
        for _ in range(40):
            if fields(watcher)[0] == "T":
                break
            time.sleep(0.05)
        check(
            fields(watcher)[0] == "T" and watcher_id(watcher) == identity,
            "Watcher changed",
        )
        check(
            int(fields(app)[1]) == watcher
            and proc(app, "exe").resolve() == MEDIA / "SimbaStreamApp",
            "App changed",
        )
        # Stopping the app with SIGSTOP would leave all camera buffers allocated.
        os.kill(app, signal.SIGTERM)
        for _ in range(120):
            if not proc(app, "stat").exists() or fields(app)[0] == "Z":
                print("Media paused. Watcher", watcher, "will resume via resume.")
                return
            time.sleep(0.1)
        raise SystemExit("Stream did not stop gracefully. No forced termination.")
    except BaseException:
        if watcher_id(watcher) == identity:
            os.kill(watcher, signal.SIGCONT)
            STATE.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pause", "resume", "status"))
    parser.add_argument("app_pid", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "pause":
        check(args.app_pid is not None, "Supply the verified media PID")
        pause(args.app_pid)
        return
    if not STATE.exists():
        print("No saved media pause")
        return
    identity = STATE.read_text().strip()
    boot, pid, _ = identity.split()
    watcher = int(pid)
    if boot != BOOT or not proc(watcher, "stat").exists():
        print("The old watcher no longer exists. No signal sent.")
        if args.action == "resume":
            STATE.unlink()
        return
    check(watcher_id(watcher) == identity, "Watcher identity changed. No signal sent.")
    print("Media watcher", watcher, "state", fields(watcher)[0])
    if args.action == "resume":
        os.kill(watcher, signal.SIGCONT)
        STATE.unlink()
        print("Watcher resumed. Allow 5–10 seconds for media startup.")


if __name__ == "__main__":
    main()
