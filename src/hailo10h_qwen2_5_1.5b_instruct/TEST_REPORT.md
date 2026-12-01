# Qwen2.5-1.5B-Instruct - Hailo-10H Test Report

**Test date:** 2026-12-01
**Device:** raspberrypi @ 192.168.3.78
**Result:** Native Hailo-Ollama, local Docker interactive chat, and `serve` REST API all work on the Hailo-10H board.

## Environment

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1 |
| Architecture | aarch64 |
| System memory | 15 GiB |
| Accelerator | Hailo-10H |
| Device node | `/dev/hailo0` |
| HailoRT CLI | 5.1.1 |
| Firmware | 5.1.1 |
| Hailo GenAI Model Zoo | 5.1.1 |
| Hailo-Ollama | 0.5.1 |
| Docker | 26.1.5 |

## Model

| Item | Value |
|---|---|
| Hailo-Ollama name | `qwen2.5-instruct:1.5b` |
| Size | 2,359,716,464 bytes |
| Blob SHA256 | `5310176848638505fbc28add04ba60c97abe345cdb0ec7e3b8ffaa4b0a8c65dd` |
| Quantization | A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0) |
| Context length | 2048 |

The model store already contained the Qwen2.5 blob and manifest. No new download
was required during this test.

## Native Hailo-Ollama

The native server was started with `hailo-ollama` and queried on port 8000.

| Request | Result |
|---|---|
| `/api/version` | `{"version":"0.5.1"}` |
| `/api/tags` | `qwen2.5-instruct:1.5b`, size `2,359,716,464` bytes |
| First chat request | 19 tokens, 3.15 s device time; 34.8 s wall time including model load |
| Second chat request | 64 tokens, about 9.6 s end-to-end |
| Third chat request | 32 tokens, about 5.0 s end-to-end |

The first response introduced itself in Chinese; the 64-token response was cut
off by `num_predict` (`done_reason: length`), which is expected.

## Docker Build

```bash
docker build \
  --build-arg TARGETARCH=arm64 \
  -t qwen2_5_1.5b_instruct:chat \
  /tmp/qwen25-build/app
```

Built image: `qwen2_5_1.5b_instruct:chat`
Image ID: `0b39abbdb1f85c9de3d72c597cad566c76dd13795be3db1abc7678e9347bd062`
Image size: 226 MB

The image uses the same Hailo-Ollama binary and `libhailort.so.5.1.1` as the
Qwen2.5 image. The 2.2GB HEF remains in the mounted host model store.

## Interactive Chat

The image defaults to interactive chat. It was tested with piped stdin:

```bash
printf '用一句话介绍你自己\n/exit\n' | docker run --rm -i \
  --name hailo-ollama-qwen25-test \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  qwen2_5_1.5b_instruct:chat
```

Observed:

```text
Chat demo ready
Model: qwen2.5-instruct:1.5b
API:   http://127.0.0.1:8000
Commands: /reset, /help, /exit

You: 用一句话介绍你自己
我是一位由阿里云开发的智能助手，专门设计来解答用户提出各种问题。无论你是关于电影、音乐还是科技相关的问题，我都能为你提供准确的答案和专业的咨询意见。

You: /exit
```

The container found the mounted model, loaded it, answered, and exited on
`/exit`.

## Serve API Mode

```bash
docker run -d \
  --name hailo-ollama-qwen25 \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  qwen2_5_1.5b_instruct:chat serve
```

Verified:

- `/api/version` returns Hailo-Ollama `0.5.1`.
- `/api/tags` shows `qwen2.5-instruct:1.5b` with size `2,359,716,464` bytes.
- `/api/chat` generated 32 tokens in 4.89 s device time; wall time 15.63 s including model load.
- The container was removed after the test so the H10 is free.

## Notes

- Native `hailo-ollama` must be stopped before starting the container because both use port 8000.
- The 2.2GB HEF remains in the mounted host model store and is not baked into the image.
- The GHCR image is built by GitHub Actions after this change is pushed.
- Do not run another LLM/VLM on the same H10 at the same time.
