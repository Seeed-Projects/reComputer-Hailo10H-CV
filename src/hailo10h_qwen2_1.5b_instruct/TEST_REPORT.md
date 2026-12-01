# Qwen2-1.5B-Instruct - Hailo-10H Test Report

**Test date:** 2026-12-01  
**Device:** raspberrypi @ 192.168.3.78  
**Result:** Interactive chat and `serve` API modes both work on the Hailo-10H board.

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
| Hailo-Ollama name | `qwen2:1.5b` |
| Size | 1,678,182,931 bytes |
| Blob SHA256 | `ab056548c60945cdf4fb30ca43fc7aeed2b9ffc751ad8d4c201dc4c4ab31e86a` |
| Quantization | A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0) |
| Context length | 2048 |

## Build

```bash
docker build \
  --build-arg TARGETARCH=arm64 \
  -f docker/hailo10h/qwen2_1.5b_instruct.dockerfile \
  -t qwen2_1.5b_instruct:chat \
  src/hailo10h_qwen2_1.5b_instruct
```

Built image: `qwen2_1.5b_instruct:chat`  
Image ID: `3e8aeb42816ac26db1715a72fbeff631243ab7cb70e8b0d107600b5a330ad5f0`

## Interactive Chat

The image defaults to interactive chat. Tested with piped stdin:

```bash
printf '用一句话介绍你自己\n/exit\n' | docker run --rm -i \
  --name hailo-ollama-qwen2-test \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  qwen2_1.5b_instruct:chat
```

Observed:

```text
Chat demo ready
Model: qwen2:1.5b
API:   http://127.0.0.1:8000
Commands: /reset, /help, /exit

You: 用一句话介绍你自己
我是一个AI助手，可以帮助您回答问题、提供信息或完成任务。

You: /exit
```

The model was loaded on the first request; `/exit` stopped the CLI and the container.

## Serve API Mode

```bash
docker run -d \
  --name hailo-ollama-qwen2 \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  qwen2_1.5b_instruct:chat serve
```

Verified:

- `/api/version` returns Hailo-Ollama `0.5.1`.
- `/api/tags` shows `qwen2:1.5b` with size 1,678,182,931 bytes.
- `/api/chat` generated 11 tokens in 1.68 s device time; wall time 11.18 s including model load.
- Container `hailo-ollama-qwen2` is running in `serve` mode after the test.

## Notes

- Native `hailo-ollama` must be stopped before starting the container because both use port 8000.
- The 1.56GB HEF remains in the mounted host model store and is not baked into the image.
- The GHCR image name in the model card still needs to be published by CI before public users can pull it.
- The new interactive image is currently local (`qwen2_1.5b_instruct:chat`) and has not been pushed to GHCR.