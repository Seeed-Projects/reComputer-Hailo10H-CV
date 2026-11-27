#!/bin/sh
set -eu

MODEL="deepseek_r1_distill_qwen:1.5b"
BASE_URL="${HAILO_OLLAMA_URL:-http://127.0.0.1:8000}"

if [ ! -e /dev/hailo0 ]; then
  echo "ERROR: /dev/hailo0 not found" >&2
  exit 1
fi

if ! curl -fsS --max-time 3 "$BASE_URL/api/version" >/dev/null 2>&1; then
  echo "Starting hailo-ollama..."
  nohup hailo-ollama >/tmp/hailo-ollama.log 2>&1 &
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 "$BASE_URL/api/version" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

if ! curl -fsS --max-time 5 "$BASE_URL/api/version" >/dev/null 2>&1; then
  echo "ERROR: hailo-ollama did not start; see /tmp/hailo-ollama.log" >&2
  exit 1
fi

if ! curl -fsS --max-time 5 "$BASE_URL/api/tags" | grep -q "$MODEL"; then
  echo "Pulling $MODEL (about 2.2 GB)..."
  curl --silent --no-buffer "$BASE_URL/api/pull" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"stream\":true}"
fi

echo "Hailo-Ollama ready at $BASE_URL"
echo "Model: $MODEL"
echo "Try: curl $BASE_URL/api/chat -H 'Content-Type: application/json' -d '{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"stream\":false}'"