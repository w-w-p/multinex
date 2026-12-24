@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
set "LOCAL_BIN=%SCRIPT_DIR%et_avm_uyvy_capture"
set "REMOTE_BIN=/data/local/tmp/et_avm_uyvy_capture"
set "REMOTE_OUT=/sdcard/et_avm_uyvy_capture"
set "REMOTE_PID=/data/local/tmp/et_avm_uyvy_capture.pid"
set "REMOTE_LOG=/data/local/tmp/et_avm_uyvy_capture.log"

set "CMD=%~1"
if "%CMD%"=="" goto :usage
shift

REM Default to USB ADB (-d). Optionally pass "-s <serial>" right after command.
set "ADB_TARGET=-d"
if /i "%~1"=="-s" (
    set "ADB_TARGET=-s %~2"
    shift
    shift
)

set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto :args_done
set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto :collect_args
:args_done

if /i "%CMD%"=="deploy" goto :do_deploy
if /i "%CMD%"=="start"  goto :do_start
if /i "%CMD%"=="status" goto :do_status
if /i "%CMD%"=="stop"   goto :do_stop
if /i "%CMD%"=="pull"   goto :do_pull
if /i "%CMD%"=="ls"     goto :do_ls
goto :usage

:do_deploy
adb %ADB_TARGET% push "%LOCAL_BIN%" %REMOTE_BIN%
adb %ADB_TARGET% shell "chmod +x %REMOTE_BIN%"
echo [OK] Deployed %REMOTE_BIN% via USB (%ADB_TARGET%)
goto :eof

:do_start
if "%EXTRA_ARGS%"=="" set "EXTRA_ARGS= --fps 0.5 --duration 600 --min-free-mb 5120"
adb %ADB_TARGET% shell "if [ -f %REMOTE_PID% ] && kill -0 $(cat %REMOTE_PID%) 2>/dev/null; then echo '[WARN] Already running PID='$(cat %REMOTE_PID%); exit 0; fi; nohup %REMOTE_BIN% --out %REMOTE_OUT%%EXTRA_ARGS% > %REMOTE_LOG% 2>&1 </dev/null & echo $! > %REMOTE_PID%; sleep 1; echo '[OK] Started offline capture PID='$(cat %REMOTE_PID%); cat %REMOTE_LOG%"
goto :eof

:do_status
adb %ADB_TARGET% shell "if [ -f %REMOTE_PID% ] && kill -0 $(cat %REMOTE_PID%) 2>/dev/null; then echo '[RUNNING] PID='$(cat %REMOTE_PID%); ps -p $(cat %REMOTE_PID%) -o PID,NI,PCPU,RSS,CMD; else echo '[STOPPED]'; fi; echo '--- Recent Log ---'; tail -n 15 %REMOTE_LOG% 2>/dev/null; echo '--- Sessions ---'; ls -lh %REMOTE_OUT% 2>/dev/null"
goto :eof

:do_stop
adb %ADB_TARGET% shell "if [ -f %REMOTE_PID% ] && kill -0 $(cat %REMOTE_PID%) 2>/dev/null; then kill -TERM $(cat %REMOTE_PID%); sleep 1; echo '[OK] Sent SIGTERM to PID='$(cat %REMOTE_PID%); else pkill -TERM -f et_avm_uyvy_capture 2>/dev/null; echo '[INFO] Stopped.'; fi; rm -f %REMOTE_PID%; tail -n 10 %REMOTE_LOG% 2>/dev/null"
goto :eof

:do_ls
adb %ADB_TARGET% shell "ls -lh %REMOTE_OUT%"
goto :eof

:do_pull
set "DEST=%EXTRA_ARGS:~1%"
if "%DEST%"=="" set "DEST=%SCRIPT_DIR%pulled_sessions"
if "%DEST:~-1%"=="\" set "DEST=%DEST:~0,-1%"
if not exist "%DEST%" mkdir "%DEST%"
adb %ADB_TARGET% pull %REMOTE_OUT% "%DEST%"
echo [OK] Pulled sessions into %DEST%
goto :eof

:usage
echo Usage (USB ADB default, no IP needed):
echo   %~nx0 deploy
echo   %~nx0 start [--fps 0.5 --duration 600 --min-free-mb 5120]
echo   %~nx0 status
echo   %~nx0 stop
echo   %~nx0 ls
echo   %~nx0 pull [D:\et_avm_capture\et_avm_uyvy]
echo.
echo Optional: pass "-s <serial>" right after command if multiple USB devices are connected.
goto :eof
