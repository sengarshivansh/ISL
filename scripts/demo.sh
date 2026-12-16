#!/usr/bin/env bash
# Start both FaST-ISL demos and open them in the browser. Ctrl+C stops both.
#   replay demo (real iSign test clips, proof tab)  http://localhost:8001
#   live camera demo                                http://localhost:8000
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=/tmp/fastisl_demo
mkdir -p "$LOG"

for port in 8000 8001; do
  if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $port is already in use (an old demo still running?). Stop it, or run:"
    echo "  lsof -nP -iTCP:$port -sTCP:LISTEN     # find the PID, then: kill <PID>"
    exit 1
  fi
done

echo "Starting the replay demo (port 8001) and the live camera demo (port 8000)..."
PORT=8001 "$PY" -m app.replay > "$LOG/replay.log" 2>&1 &
P1=$!
PORT=8000 "$PY" -m app.server > "$LOG/live.log" 2>&1 &
P2=$!
trap 'echo; echo "Stopping demos..."; kill $P1 $P2 2>/dev/null; wait 2>/dev/null; exit 0' INT TERM EXIT

# wait until both answer (models load at start-up, about 10-30 s)
for i in $(seq 1 120); do
  a=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8001/api/status)
  b=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/status)
  if [ "$a" = 200 ] && [ "$b" = 200 ]; then break; fi
  if ! kill -0 $P1 2>/dev/null || ! kill -0 $P2 2>/dev/null; then
    echo "A demo failed to start. Logs:"; tail -20 "$LOG/replay.log" "$LOG/live.log"; exit 1
  fi
  sleep 1
done

echo
echo "  Replay demo (test clips, continuous signing, behind the scenes):  http://localhost:8001"
echo "  Live camera demo:                                                 http://localhost:8000"
echo
echo "Logs: $LOG/replay.log and $LOG/live.log.  Press Ctrl+C to stop both."
open http://localhost:8001 2>/dev/null
open http://localhost:8000 2>/dev/null
wait
