#!/bin/bash
# Start or stop the HowsItGo? server in the background (used by the HowsItGo app; see tools/make_mac_app.sh).
#   tools/server_ctl.sh start   # phone mode, logs to out/server.log; returns once the page answers
#   tools/server_ctl.sh stop
#   tools/server_ctl.sh status
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8000}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"   # ffmpeg/deno for links (apps start with a bare PATH)
up() { [ "$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:$PORT/static/manifest.webmanifest")" = 200 ]; }
pids() {  # HowsItGo servers listening on the port
  for p in $(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null); do
    ps -o command= -p "$p" | grep -q "server.py" && echo "$p"
  done
}
case "$1" in
  start)
    up && exit 0
    mkdir -p "$ROOT/out"
    cd "$ROOT" || exit 1
    nohup .venv/bin/python server.py --phone --port "$PORT" >> out/server.log 2>&1 < /dev/null &
    for _ in $(seq 1 60); do up && exit 0; sleep 1; done
    echo "The server did not start. Last lines of out/server.log:"; tail -5 "$ROOT/out/server.log"; exit 1 ;;
  stop)
    p=$(pids); [ -n "$p" ] && kill $p; exit 0 ;;
  status)
    up && echo running || echo stopped ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
