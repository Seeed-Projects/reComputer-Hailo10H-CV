#!/usr/bin/env bash
set -euo pipefail

HEF_PATH="${HAILO_VLM_HEF_PATH:-/models/qwen2-vl-2b-instruct.hef}"
HEF_URL="${HAILO_VLM_HEF_URL:-https://dev-public.hailo.ai/v5.1.1/blob/Qwen2-VL-2B-Instruct.hef}"
EXPECTED_BYTES="${HAILO_VLM_HEF_BYTES:-2344333123}"
PORT="${PORT:-8000}"

mkdir -p "$(dirname "$HEF_PATH")"

ACTUAL_BYTES="$(stat -c%s "$HEF_PATH" 2>/dev/null || echo 0)"
if [ "$ACTUAL_BYTES" -ne "$EXPECTED_BYTES" ]; then
  echo "[entrypoint] Downloading or resuming Qwen2-VL HEF: $HEF_PATH"
  python3 /app/download_hef.py "$HEF_URL" "$HEF_PATH" "$EXPECTED_BYTES"
fi

ACTUAL_BYTES="$(stat -c%s "$HEF_PATH")"
if [ "$ACTUAL_BYTES" -ne "$EXPECTED_BYTES" ]; then
  echo "[entrypoint] Unexpected HEF size: $ACTUAL_BYTES bytes (expected $EXPECTED_BYTES)" >&2
  exit 1
fi

echo "[entrypoint] HEF ready: $HEF_PATH ($ACTUAL_BYTES bytes)"
exec python3 /app/web_vlm.py --hef-path "$HEF_PATH" --port "$PORT"