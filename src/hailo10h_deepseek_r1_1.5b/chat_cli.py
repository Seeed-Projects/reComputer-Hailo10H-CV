#!/usr/bin/env python3
"""Interactive chat client for the Hailo-Ollama DeepSeek R1 image."""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def parse_args():
    parser = argparse.ArgumentParser(description="Chat with a Hailo-Ollama model")
    parser.add_argument(
        "--url",
        default=os.environ.get("HAILO_OLLAMA_URL", "http://127.0.0.1:8000"),
        help="Hailo-Ollama base URL",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("HAILO_OLLAMA_MODEL", "deepseek_r1_distill_qwen:1.5b"),
        help="Hailo-Ollama model name",
    )
    parser.add_argument("--stream", action="store_true", help="Print tokens as they arrive")
    parser.add_argument("--num-predict", type=int, default=512, help="Maximum new tokens")
    return parser.parse_args()


def chat_once(args, messages):
    payload = {
        "model": args.model,
        "messages": messages,
        "stream": args.stream,
        "options": {"num_predict": args.num_predict},
    }
    request = urllib.request.Request(
        args.url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        response = urllib.request.urlopen(request, timeout=300)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc

    with response:
        if args.stream:
            parts = []
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                content = chunk.get("message", {}).get("content", "")
                if content:
                    print(content, end="", flush=True)
                    parts.append(content)
                if chunk.get("done"):
                    break
            print()
            return "".join(parts)

        result = json.loads(response.read().decode("utf-8"))
        content = result.get("message", {}).get("content", "")
        print(content)
        return content


def main():
    args = parse_args()
    messages = []
    print("Chat demo ready")
    print(f"Model: {args.model}")
    print(f"API:   {args.url}")
    print("Commands: /reset, /help, /exit")
    print()

    while True:
        try:
            line = input("You: ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            break

        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/reset":
            messages = []
            print("Conversation reset.")
            print()
            continue
        if line == "/help":
            print("  /reset  clear the conversation")
            print("  /help   show this help")
            print("  /exit   leave the chat")
            print()
            continue

        messages.append({"role": "user", "content": line})
        try:
            reply = chat_once(args, messages)
        except Exception as exc:  # noqa: BLE001 - keep the chat loop alive
            messages.pop()
            print(f"Error: {exc}")
            print()
            continue

        if reply:
            messages.append({"role": "assistant", "content": reply})
        print()


if __name__ == "__main__":
    main()