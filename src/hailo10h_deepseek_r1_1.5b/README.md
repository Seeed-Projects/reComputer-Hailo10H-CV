# DeepSeek-R1-Distill-Qwen-1.5B on Hailo-10H

Local Hailo-Ollama deployment for the official Hailo-10H DeepSeek 1.5B model.
The model runs entirely on the board through HailoRT GenAI; no cloud API is
required.

## Model

| Property | Value |
|---|---|
| Model | DeepSeek-R1-Distill-Qwen-1.5B |
| Hailo-Ollama name | `deepseek_r1_distill_qwen:1.5b` |
| Format | HEF |
| Quantization | Q4_0 |
| Parameters | 1.5B |
| HEF size | 2,371,044,685 bytes |
| HEF SHA256 | `9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f` |
| Context length | 2048 |
| Runtime | HailoRT / Hailo GenAI Model Zoo 5.1.1 |
| Server | Hailo-Ollama 0.5.1 |

The HEF is not stored in this repository. It is downloaded by
`hailo-ollama` into:

```text
/usr/share/hailo-ollama/models/blob/sha256_9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f
```

## Board requirements

- Hailo-10H module, `/dev/hailo0`
- HailoRT / GenAI packages 5.1.1 on this board
- Enough storage for the 2.2 GB model blob
- At least 4 GB H10 on-module DRAM (official table); 8 GB recommended for
  comfortable headroom

Check:

```bash
hailortcli fw-control identify
ls -l /dev/hailo0
hailo-ollama --version
dpkg -l | grep -E 'h10-hailort|hailo-gen-ai-model-zoo'
```

## Start

```bash
./start_hailo_ollama.sh
```

The script starts `hailo-ollama` if it is not already running, pulls the model
when it is missing, and prints the local API URL.

Manual start:

```bash
nohup hailo-ollama >/tmp/hailo-ollama.log 2>&1 &
curl http://127.0.0.1:8000/api/version
```

Pull the model:

```bash
curl --silent --no-buffer http://127.0.0.1:8000/api/pull \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek_r1_distill_qwen:1.5b","stream":true}'
```

## REST API

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek_r1_distill_qwen:1.5b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "stream": false,
    "options": {"num_predict": 64}
  }'
```

Useful endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/version` | GET | Server version |
| `/api/tags` | GET | Locally installed models |
| `/hailo/v1/list` | GET | Models available for download |
| `/api/pull` | POST | Download a model |
| `/api/chat` | POST | Chat completion |
| `/api/generate` | POST | Text generation |
| `/api/ps` | GET | Currently loaded model |

The official Hailo-Ollama server is Ollama-compatible and also exposes an
OpenAI-compatible endpoint on supported versions.

## Docker interactive mode (default)

The image starts in interactive chat mode by default. The first start downloads
about 2.2GB and then opens the prompt:

```bash
sudo docker run --rm -it \
  --name hailo-ollama \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest
```

Chat commands:

```text
/reset  clear the current conversation
/help   show help
/exit   leave the chat
```

DeepSeek-R1 is a reasoning model; it may print a reasoning prefix before the
final answer. A small `num_predict` value can cut off that prefix.

## Docker API mode

Add `serve` after the image name to run the REST API server:

```bash
sudo docker run -d \
  --name hailo-ollama \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest serve
```

The host driver and firmware must be 5.1.1 to match the pinned runtime.
Set `HAILO_OLLAMA_PULL=0` to skip the automatic model download. The API is then
available at `http://<Board_IP>:8000`.

## Test

```bash
python3 test_chat.py --prompt "用一句话介绍你自己" --tokens 64
```

Measured on the board:

- 32 generated tokens: about 5.98 s end-to-end
- 64 generated tokens on first load: about 10.6 s end-to-end
- Model remains loaded between requests; first request includes load time
- DeepSeek-R1 is a reasoning model, so short `num_predict` values can cut off
  the reasoning prefix before the final answer

See `TEST_REPORT.md` for the full record.

## Notes

- Both the native Hailo-Ollama package and the prebuilt Docker image are
  verified. The current deployment runs the container with the model store
  mounted.
- Do not commit the 2.2 GB HEF to Git.
- Do not run another LLM/VLM simultaneously on the same H10.
- The Hailo-Ollama API is single-connection/one pending request.
- `deepseek_r1_distill_qwen:1.5b` is the 5.1.1 model name; newer GenAI model
  zoo versions may use `deepseek-r1:1.5b`.