#!/usr/bin/env bash
# Stop whatever is listening on a TCP port (macOS/Linux). Use before docker compose
# when you see "port is already allocated" or when another app (e.g. IDE) holds :5173.
set -euo pipefail
PORT="${1:?usage: $0 <port>}"

if ! command -v lsof >/dev/null 2>&1; then
  echo "free-port: lsof not found; free port ${PORT} manually." >&2
  exit 1
fi

pids=$(lsof -ti "tcp:${PORT}" -sTCP:LISTEN 2>/dev/null || true)
if [[ -z "${pids}" ]]; then
  echo "free-port: nothing listening on :${PORT}"
  exit 0
fi

echo "free-port: stopping PIDs on :${PORT}: ${pids}"
# shellcheck disable=SC2086
kill ${pids} 2>/dev/null || true
sleep 0.4
pids2=$(lsof -ti "tcp:${PORT}" -sTCP:LISTEN 2>/dev/null || true)
if [[ -n "${pids2}" ]]; then
  echo "free-port: force kill: ${pids2}"
  # shellcheck disable=SC2086
  kill -9 ${pids2} 2>/dev/null || true
fi
echo "free-port: done (:${PORT})"
