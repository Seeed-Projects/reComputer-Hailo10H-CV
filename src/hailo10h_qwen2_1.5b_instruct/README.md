# Qwen2-1.5B-Instruct on Hailo-10H

Run Qwen2-1.5B-Instruct locally on Hailo-10H through the official Hailo-Ollama
server. The model runs entirely on the board and does not depend on a cloud API.

## Model

| Item | Value |
|---|---|
| Model | Qwen2-1.5B-Instruct |
| Hailo-Ollama name | `qwen2:1.5b` |
| Format | HEF |
| Quantization | A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0) |
| Parameters | 1.5B |
| HEF size | 1,678,182,931 bytes (about 1.56 GB) |
| Hailo-Ollama blob SHA256 | `ab056548c60945cdf4fb30ca43fc7aeed2b9ffc751ad8d4c201dc4c4ab31e86a` |
| Context length | 2048 |
| Runtime | HailoRT / Hailo GenAI Model Zoo 5.1.1 |
| Server | Hailo-Ollama 0.5.1 |

The HEF is not committed. Hailo-Ollama downloads it to:

```text
/usr/share/hailo-ollama/models/blob/sha256_ab056548c60945cdf4fb30ca43fc7aeed2b9ffc751ad8d4c201dc4c4ab31e86a
```

## Requirements

- Hailo-10H with `/dev/hailo0`
- HailoRT / firmware 5.1.1
- At least 4GB H10 module memory; 8GB is more comfortable
- About 1.6GB free disk

```bash
hailortcli fw-control identify
ls -l /dev/hailo0
docker --version
```

## Interactive Chat (Default)

The image starts in interactive chat mode by default. The first start downloads
about 1.56GB and then opens the prompt:

```bash
sudo docker run --rm -it \
  --name hailo-ollama-qwen2 \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_1.5b_instruct:latest
```

Chat commands:

```text
/reset  clear the current conversation
/help   show help
/exit   leave the chat
```

The Qwen2 model keeps the conversation history inside this process.

## API Service Mode

Add `serve` after the image name to run the REST API server:

```bash
sudo docker run -d \
  --name hailo-ollama-qwen2 \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_1.5b_instruct:latest serve
```

The first start downloads about 1.56GB. Follow the logs with:

```bash
sudo docker logs -f hailo-ollama-qwen2
```

The GHCR image is built by GitHub Actions. For local testing, build the image
with the command below and replace the image name in the run command with
`qwen2_1.5b_instruct:local`.

The host driver and firmware must be 5.1.1 to match the runtime in the image.
Set `HAILO_OLLAMA_PULL=0` to skip the automatic download.

If a native `hailo-ollama` is already running on the host, stop it first or port
8000 will conflict:

```bash
pkill hailo-ollama || true
```

## Build Locally

From the repository root:

```bash
docker build \
  -f docker/hailo10h/qwen2_1.5b_instruct.dockerfile \
  -t qwen2_1.5b_instruct:local \
  src/hailo10h_qwen2_1.5b_instruct
```

## REST API

The API listens on `http://<board-ip>:8000`.

```bash
curl -sS http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2:1.5b",
    "messages": [{"role": "user", "content": "What is edge AI?"}],
    "stream": false,
    "options": {"num_predict": 64}
  }'
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/version` | GET | Server version |
| `/api/tags` | GET | Installed models |
| `/hailo/v1/list` | GET | Models available for download |
| `/api/pull` | POST | Download a model |
| `/api/chat` | POST | Chat completion |
| `/api/generate` | POST | Text generation |
| `/api/ps` | GET | Currently loaded model |

## Test

```bash
python3 test_chat.py --prompt "What is edge AI?" --tokens 64
```

Measured with the Docker container on HailoRT 5.1.1:

- Image `qwen2_1.5b_instruct:local` built successfully
- The container found `qwen2:1.5b` in the mounted model store without re-downloading
- First container request about 13.65 s including model load
- Second request: 11 tokens in about 1.68 s
- Native path: 37 tokens in about 4.88 s, about 7.6 tokens/s, same order as the official 8.18 tokens/s

See `TEST_REPORT.md` for details.

## Notes

- Do not commit the 1.56GB HEF or bake it into the Docker image.
- Do not run two LLM/VLM models on the same H10 at once.
- Hailo-Ollama handles one connection and one request at a time.
- The service has no authentication or TLS; keep port 8000 on a trusted network.