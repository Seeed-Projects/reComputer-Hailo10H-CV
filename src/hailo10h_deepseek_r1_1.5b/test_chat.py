#!/usr/bin/env python3
"""Minimal Hailo-Ollama chat test using only the Python standard library."""

import argparse
import json
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek_r1_distill_qwen:1.5b")
    parser.add_argument("--prompt", default="用一句话介绍你自己")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "stream": False,
        "options": {"num_predict": args.tokens},
    }
    request = urllib.request.Request(
        args.url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.time()
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))
    elapsed = time.time() - start

    content = result.get("message", {}).get("content", "")
    print(content)
    print()
    print(f"elapsed={elapsed:.2f}s eval_count={result.get('eval_count')} "
          f"done_reason={result.get('done_reason')}")


if __name__ == "__main__":
    main()