# Qwen2-VL-2B-Instruct on Hailo-10H

This module serves Qwen2-VL-2B-Instruct image question answering on a Hailo-10H accelerator through the Hailo Python GenAI API (`hailo_platform.genai.VLM`). It exposes a browser demo and a REST endpoint for one image plus one text prompt.

Qwen2-VL is not available through Hailo-Ollama: Hailo-Ollama does not expose the VLM image input. Use this module instead of the Hailo-Ollama LLM images.

## Model

| Item | Value |
| --- | --- |
| Upstream model | Qwen2-VL-2B-Instruct |
| HEF | `Qwen2-VL-2B-Instruct.hef` |
| HEF URL | https://dev-public.hailo.ai/v5.1.1/blob/Qwen2-VL-2B-Instruct.hef |
| HEF size | 2,344,333,123 bytes (2.34 GB) |
| SHA256 | `ae02a43fd4cf62ae3da4b6535cc0e2827c214635da34d4053914d9e70924a751` |
| Image input | 336x336 RGB |
| Numerical scheme | A8W4 |
| Context length | 2048 tokens |
| Runtime | HailoRT 5.1.1 |

Official Hailo Model Zoo GenAI v5.1.1 values for Hailo-10H: load 9.71 s, TTFT 0.92 s, 8.38 tokens/s.

## Requirements

- reComputer R Series with a Hailo-10H accelerator exposed as `/dev/hailo0`
- HailoRT 5.1.1 on the host
- Docker
- About 3 GB of free space for the HEF and container image

```bash
hailortcli --version
hailortcli fw-control identify
ls -l /dev/hailo0
```

## Run the prebuilt image

The first start downloads the HEF into the mounted `/models` volume and verifies its exact size. Later starts reuse the file.

```bash
sudo docker run --rm \
  --name recomputer-hailo10h-qwen2-vl \
  --privileged \
  --net=host \
  -e PYTHONUNBUFFERED=1 \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  -v /usr/share/hailo-models:/models \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_vl_2b_instruct:latest
```

Open `http://<board-ip>:8000/` for the browser demo.

The image tag above is the tag referenced by the AI Lab model card. Until it is published to GHCR, build and run the image locally from the repository root:

```bash
docker build -f docker/hailo10h/qwen2_vl_2b_instruct.dockerfile \
  -t qwen2_vl_2b_instruct:local src/hailo10h_qwen2_vl_2b_instruct

sudo docker run --rm \
  --name qwen2-vl-local \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  -v /usr/share/hailo-models:/models \
  qwen2_vl_2b_instruct:local
```

## REST API

Endpoint: `POST /api/models/qwen2_vl_2b_instruct/predict`

Multipart fields:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `image` | file | required | JPEG or PNG image |
| `prompt` | string | `Describe this image in one detail-rich paragraph.` | Question about the image |
| `max_tokens` | integer | 200 | Maximum generated tokens, clamped to 16-512 |
| `temperature` | float | 0.1 | Sampling temperature, clamped to 0.01-1.0 |

```bash
curl -sS http://<board-ip>:8000/api/models/qwen2_vl_2b_instruct/predict \
  -F "image=@image.jpg" \
  -F "prompt=Describe this image in detail." \
  -F "max_tokens=200" \
  -F "temperature=0.1"
```

```json
{
  "success": true,
  "model": "Qwen2-VL-2B-Instruct",
  "prompt": "Describe this image in detail.",
  "answer": "...",
  "inference_time_s": 3.714
}
```

Other endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Browser demo |
| GET | `/health` | Report whether the HEF is loaded |
| GET | `/api/version` | Model name and input size |

## Prompt format

Use a single `user` message with the image part first and the text part second:

```python
prompt = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "What is in this image?"},
    ]},
]
```

Do not add a `system` message. On this HEF a system message caused degenerate, repetitive output during validation; the same image with a user-only prompt produced a correct answer.

## Native Python run

Install the HailoRT 5.1.1 Python wheel and the requirements, then run the test script or the service directly:

```bash
python3 qwen2vl_native_test.py \
  --hef Qwen2-VL-2B-Instruct.hef \
  --image barcode-example.png \
  --prompt "What is in this image?" \
  --max-tokens 200
```

The model is loaded once per process. Each request is serialized with a lock, and the VLM context is cleared after generation.

## Notes and limitations

- The model accepts one image per request and uses a 336x336 center crop; small details outside the center can be lost.
- The model context is reset after every answer; this service does not implement multi-turn image chat.
- Generation is not streamed. The endpoint returns the complete answer.
- The service has no authentication or TLS. Keep port `8000` on a trusted network.
- The HEF is not committed to Git. The entrypoint downloads it from the official Hailo URL and rejects an unexpected byte count.

## Files

| File | Purpose |
| --- | --- |
| `web_vlm.py` | FastAPI service and VLM inference |
| `download_hef.py` | Resumable HEF download with exact-size verification |
| `entrypoint.sh` | Download/check the HEF and start the service |
| `requirements.txt` | Python dependencies |
| `hailort-packages/` | HailoRT 5.1.1 CP313 AArch64 wheel |
| `model/README.md` | HEF download instructions |

## Troubleshooting

```bash
curl -sS http://127.0.0.1:8000/health
hailortcli fw-control identify
docker logs <container-name>
```

If `/health` reports `starting` for a long time, check the container log for HEF download or VLM load errors. If the answer is repetitive or empty, confirm that the request does not include a system message and that the image is a decodable JPEG or PNG.