#!/usr/bin/env python3
"""Resume a large HTTP download and verify its exact byte count."""

import os
import sys
import time
import urllib.request


def download(url: str, path: str, expected: int) -> None:
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have > expected:
        print(f"[download] {path} is larger than expected; restarting", flush=True)
        os.remove(path)
        have = 0

    attempt = 0
    stalled = 0
    while have < expected:
        attempt += 1
        before = have
        headers = {"User-Agent": "curl/8.14.1", "Accept": "*/*"}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                append = have > 0 and response.status == 206
                if have > 0 and not append:
                    print("[download] server ignored Range; restarting", flush=True)
                    have = 0
                mode = "ab" if append else "wb"
                last_report = have
                with open(path, mode) as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        have += len(chunk)
                        if have - last_report >= 100 * 1024 * 1024:
                            print(f"[download] {have / 1e9:.2f} / {expected / 1e9:.2f} GB", flush=True)
                            last_report = have
        except Exception as exc:
            print(f"[download] attempt {attempt} failed: {exc}", flush=True)
            time.sleep(3)
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have <= before:
            stalled += 1
            if stalled >= 6:
                raise SystemExit(f"[download] no progress after {stalled} attempts")
        else:
            stalled = 0
            if have < expected:
                print(f"[download] incomplete: {have} / {expected}; resuming", flush=True)
                time.sleep(2)

    actual = os.path.getsize(path)
    if actual != expected:
        raise SystemExit(f"[download] size mismatch: {actual} != {expected}")
    print(f"[download] complete: {actual} bytes", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: download_hef.py URL PATH EXPECTED_BYTES")
    download(sys.argv[1], sys.argv[2], int(sys.argv[3]))