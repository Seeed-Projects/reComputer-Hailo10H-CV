#!/bin/sh
set -eu

MODEL="${HAILO_OLLAMA_MODEL:-deepseek_r1_distill_qwen:1.5b}"
BASE_URL="${HAILO_OLLAMA_URL:-http://127.0.0.1:8000}"
MODE="${1:-chat}"

if [ "$#" -gt 0 ] && [ "$1" != "serve" ] && [ "$1" != "chat" ]; then
  exec "$@"
fi

mkdir -p /usr/share/hailo-ollama/models/blob
hailo-ollama &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' TERM INT

for _ in $(seq 1 60); do
  if curl -fsS --max-time 2 "$BASE_URL/api/version" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if ! curl -fsS --max-time 5 "$BASE_URL/api/version" >/dev/null 2>&1; then
  echo "ERROR: hailo-ollama did not start" >&2
  exit 1
fi

if [ "${HAILO_OLLAMA_PULL:-1}" = "1" ]; then
  if ! curl -fsS --max-time 5 "$BASE_URL/api/tags" | grep -q "$MODEL"; then
    echo "Pulling $MODEL (about 2.2 GB) into the mounted model store..."
    curl --silent --no-buffer "$BASE_URL/api/pull" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"$MODEL\",\"stream\":true}" || true
  fi
fi

echo "Hailo-Ollama ready at $BASE_URL"
echo "Model: $MODEL"

if [ "$MODE" = "chat" ]; then
  python3 /usr/local/bin/chat_cli.py
  STATUS=$?
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  exit "$STATUS"
fi

wait "$SERVER_PID"