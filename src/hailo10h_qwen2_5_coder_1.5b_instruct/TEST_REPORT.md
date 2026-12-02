# Qwen2.5-Coder-1.5B-Instruct - Hailo-10H Test Report

**Test date:** 2026-12-02
**Device:** raspberrypi @ 192.168.3.78 (planned)
**Status:** Image implementation is complete. Runtime validation on the H10 board is pending because the board was unreachable while the image was prepared.

## Environment (planned)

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
| Official load time | 7.60 s |
| Official TTFT | 0.32 s |
| Official throughput | 8.15 tokens/s |

The official values are from the Hailo Model Zoo GenAI v5.1.1 table. They are
not a substitute for on-device verification of this image.

## Implementation

- Hailo-Ollama manifest: `manifests/qwen2.5-coder/1.5b/manifest.json`
- Default mode: interactive `chat`
- REST API mode: `serve`
- Docker image: `qwen2_5_coder_1.5b_instruct`
- Base image: Debian bookworm slim with HailoRT 5.1.1
- Model blob is mounted from the host store and is not baked into the image.

## Pending validation

The following checks must be completed when the H10 board is reachable:

- [ ] `hailortcli fw-control identify` reports Hailo-10H and firmware 5.1.1
- [ ] Pull `qwen2.5-coder:1.5b` into the mounted model store
- [ ] Build the Docker image locally
- [ ] Interactive chat returns a code answer
- [ ] `serve` mode `/api/version`, `/api/tags`, and `/api/chat` work
- [ ] Pull the GHCR image and repeat the chat and API checks
- [ ] Record measured load time, TTFT, and end-to-end latency

## Notes

- Do not commit the 1.64GB HEF or bake it into the Docker image.
- Native `hailo-ollama` must be stopped before starting the container because both use port 8000.
- Do not run another LLM/VLM on the same H10 at the same time.
- The service has no authentication or TLS; keep port 8000 on a trusted network.
