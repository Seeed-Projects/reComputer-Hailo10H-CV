# Qwen2-1.5B-Instruct - Hailo-10H Test Report

**Test date:** 2026-11-30  
**Device:** raspberrypi @ 192.168.3.78  
**Result:** Docker image built locally, Hailo-Ollama container started, and Qwen2 answered through the REST API.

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
  -t qwen2_1.5b_instruct:local \
  src/hailo10h_qwen2_1.5b_instruct
```

Built image: `qwen2_1.5b_instruct:local`  
Image ID: `96a03da3587878e5accce0ea5a741d958358b6e20480ebff7e716ddb463e6c4a`

## Run

```bash
pkill hailo-ollama || true

docker run -d \
  --name hailo-ollama-qwen2 \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  qwen2_1.5b_instruct:local
```

The container found `qwen2:1.5b` in the mounted model store and did not re-download it:

```text
list_models:got 1 models in store
list_models:model: qwen2:1.5b
Hailo-Ollama ready at http://127.0.0.1:8000
Model: qwen2:1.5b
```

## API Results

- `/api/version` returns Hailo-Ollama `0.5.1`.
- `/api/tags` shows `qwen2:1.5b` with size 1,678,182,931 bytes.
- First container request: 32 output tokens, 4.25 s device duration; wall time 13.65 s including model load.
- Second container request: 11 output tokens in 1.68 s.
- Native Hailo-Ollama test earlier: 37 tokens in 4.88 s, about 7.6 tokens/s.
- Official Hailo v5.1.1 table: load 7.37 s, TTFT 0.32 s, 8.18 tokens/s.

## Notes

- Native `hailo-ollama` must be stopped before starting the container because both use port 8000.
- The 1.56GB HEF remains in the mounted host model store and is not baked into the image.
- The image uses the same Hailo-Ollama binary and `libhailort.so.5.1.1` as the native test.
- The GHCR image name in the model card still needs to be published by CI before public users can pull it.