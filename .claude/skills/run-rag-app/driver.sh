#!/usr/bin/env bash
# Driver for the RAG web app (FastAPI + built React frontend).
# Usage: driver.sh {start|wait-ready|smoke|status|stop} [args...]
#
# Designed for Git Bash on Windows (the environment this repo is developed
# in), but resolves the venv Python across Windows/POSIX layouts so it also
# works unmodified on a Linux/macOS checkout.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
RUN_DIR="$ROOT/.tmp/run-rag-app"   # .tmp/ is already gitignored (see .gitignore)
LOG_FILE="$RUN_DIR/serve.log"
HOST="127.0.0.1"
PORT="${RAG_APP_PORT:-8000}"
BASE_URL="http://$HOST:$PORT"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  echo "No venv Python found at .venv/Scripts/python.exe or .venv/bin/python. Create it first: python -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt -r requirements-dev.txt" >&2
  exit 1
fi

# `$!` right after `nohup ... &` is NOT trustworthy here: on this Windows +
# Git Bash setup, the MSYS PID `$!` captures does not match the Windows PID
# that ends up LISTENING on the port (observed one hop apart -- a second
# python.exe, not the venv one, ends up holding the socket). netstat is the
# only thing that reliably answers "what's actually bound to the port".
pid_on_port() {
  netstat -ano 2>/dev/null | grep ":$PORT " | grep LISTENING | awk '{print $NF}' | head -1
}

cmd_start() {
  mkdir -p "$RUN_DIR"
  local existing
  existing="$(pid_on_port)"
  if [ -n "$existing" ]; then
    echo "Something is already listening on port $PORT (pid $existing). Use 'stop' first to relaunch." >&2
    exit 1
  fi
  cd "$ROOT" || exit 1
  # --no-warm-up would come up faster but then the *first* chat request pays
  # the embedding-model load (10-20s) instead of startup. Default (warm-up
  # on) is used here so 'wait-ready' == 'first request is fast'.
  nohup "$PYTHON" scripts/serve.py --port "$PORT" --verbose >"$LOG_FILE" 2>&1 &
  disown
  echo "Launched serve.py, log: $LOG_FILE (run 'wait-ready' to block until it's serving)"
}

cmd_wait_ready() {
  local timeout="${1:-90}"
  local waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -sS -m 3 "$BASE_URL/api/health" 2>/dev/null | grep -q '"ready":true'; then
      curl -sS -m 3 "$BASE_URL/api/health"
      echo
      return 0
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "Timed out after ${timeout}s waiting for $BASE_URL/api/health to report ready:true" >&2
  echo "--- last 30 lines of $LOG_FILE ---" >&2
  tail -30 "$LOG_FILE" >&2 2>/dev/null
  return 1
}

cmd_smoke() {
  local question="${1:-What is in the knowledge base?}"
  local escaped
  escaped="$(printf '%s' "$question" | "$PYTHON" -c 'import json,sys; print(json.dumps(sys.stdin.read()))')"
  echo "POST $BASE_URL/api/chat  message=\"$question\""
  curl -sS -m 60 -X POST "$BASE_URL/api/chat" \
    -H "Content-Type: application/json" \
    -d "{\"message\": $escaped}"
  echo
}

cmd_status() {
  curl -sS -m 3 "$BASE_URL/api/health"
  echo
}

cmd_stop() {
  local pid
  pid="$(pid_on_port)"
  if [ -z "$pid" ]; then
    echo "Nothing listening on port $PORT -- nothing to stop." >&2
    return 1
  fi
  taskkill //PID "$pid" //F
  echo "Stopped pid $pid"
}

case "${1:-}" in
  start) cmd_start ;;
  wait-ready) shift; cmd_wait_ready "$@" ;;
  smoke) shift; cmd_smoke "$@" ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  *)
    echo "Usage: $0 {start|wait-ready [timeout_s]|smoke [question]|status|stop}" >&2
    exit 1
    ;;
esac
