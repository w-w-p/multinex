#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=${HOST_IP:-192.168.2.56}
port=${PORT:-8766}
name=multinex-live
case "${1:-status}" in
 start)
   test -s models/D-640.engine && test -s engine.so || { echo 'Build D-640 and engine.so first'; exit 1; }
   if ! systemctl --user is-active --quiet "$name"; then
     systemd-run --user --unit="$name" --collect --property=Restart=on-failure --property=RestartSec=3 --property="WorkingDirectory=$PWD" /usr/bin/python3 -u "$PWD/server.py" --host "$host" --port "$port"
   fi
   ;;
 stop) systemctl --user stop "$name";;
 status) systemctl --user status "$name" --no-pager;;
 link) printf 'http://%s:%s/#%s\n' "$host" "$port" "$(cat .key)";;
 *) echo "Usage: $0 start|stop|status|link"; exit 2;;
esac
