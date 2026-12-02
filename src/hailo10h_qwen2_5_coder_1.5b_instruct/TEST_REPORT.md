# Qwen2.5-Coder-1.5B-Instruct - Hailo-10H Test Report

**Test date:** 2026-12-02
**Device:** raspberrypi @ 192.168.3.78
**Result:** Native Hailo-Ollama, GHCR interactive chat, and `serve` REST API all work on the Hailo-10H board.

## Environment

| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1 |
| Architecture | aarch64 |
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
| Hailo-Ollama name | `qwen2.5-coder:1.5b` |
| Size | 1,756,203,793 bytes |
| Blob SHA256 | `88aa7633ebe3385452430ae19f2b459b5a00791cab035576a3262a41ec1350f5` |
| Quantization | A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0) |
| Context length | 2048 |

The model was pulled into the host store with `/api/pull`. The downloaded blob
matches the size and SHA256 above.

## Native Hailo-Ollama

The native server was started with `hailo-ollama` and queried on port 8000.

| Request | Result |
|---|---|
| `/api/version` | `{"version":"0.5.1"}` |
| `/api/tags` | `qwen2.5-coder:1.5b`, size `1,756,203,793` bytes |
| Add-two-numbers prompt | 64 tokens, 8.09 s device time; 20.83 s wall time including model load |
| Factorial prompt | 96 tokens, 12.03 s device time; 12.09 s wall time |
| List vs tuple prompt | 28 tokens, 3.77 s device time; 3.83 s wall time; `done_reason: stop` |

The add-two-numbers and factorial requests returned valid Python code blocks.
The 64- and 96-token responses stopped at `num_predict` (`done_reason: length`),
which is expected.

## GHCR Image

Image: `ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_5_coder_1.5b_instruct:latest`
About 225 MB.

The image was pulled from GHCR by tag and run with the host model store mounted.
The 1.64GB HEF remains in the host store and is not baked into the image.

### Interactive chat

The image defaults to interactive chat. The add-two-numbers prompt returned a
valid Python function, and `/exit` stopped the container normally.

### Serve mode

```bash
docker run -d \
  --name hailo-ollama-qwen25-coder \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_5_coder_1.5b_instruct:latest serve
```

Verified:

- `/api/version` returns Hailo-Ollama `0.5.1`.
- `/api/tags` shows `qwen2.5-coder:1.5b` with size `1,756,203,793` bytes.
- First 64-token request: 8.12 s device time; 17.87 s wall time including model load.
- Second 64-token request: 8.11 s device time; 8.15 s wall time.
- The container was removed after the test, and the native service was stopped.

## CI

GitHub Actions run `46786535768` built the image successfully from commit
`8fe78c5`. The GHCR image above was pulled and tested on the board.

## Notes

- Native `hailo-ollama` must be stopped before starting the container because both use port 8000.
- The 1.64GB HEF remains in the mounted host model store.
- Do not run another LLM/VLM on the same H10 at the same time.
