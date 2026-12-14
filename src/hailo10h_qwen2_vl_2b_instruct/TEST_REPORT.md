# Qwen2-VL-2B-Instruct Hailo-10H test report

## Environment

| Item | Value |
| --- | --- |
| Board | reComputer R Series, Raspberry Pi CM5 |
| Accelerator | Hailo-10H, `0001:01:00.0`, `/dev/hailo0` |
| Host | 192.168.3.78 |
| HailoRT | 5.1.1 |
| H10 firmware | 5.1.1 |
| Python | 3.13.5 |
| HEF | `qwen2-vl-2b-instruct.hef`, 2,344,333,123 bytes |
| HEF SHA256 | `ae02a43fd4cf62ae3da4b6535cc0e2827c214635da34d4053914d9e70924a751` |
| Sample image | Hailo Apps `barcode-example.png`, 423,330 bytes |

## Native VLM inference

Command:

```bash
python3 qwen2vl_native_test.py \
  --hef /home/raspberrypi/qwen2-vl-2b-instruct.hef \
  --image /home/raspberrypi/barcode-example.png \
  --prompt "What is in this image?" \
  --max-tokens 200
```

Result:

| Metric | Value |
| --- | ---: |
| Load time | 9.965 s |
| Generation time | 7.673 s |
| Answer | "The image shows a person wearing a red shirt and a red cap, standing next to a white van. There are several boxes in the van, and some of the boxes have labels with barcodes. The person appears to be in a casual setting, possibly delivering or receiving goods." |

A second run with a 336x336 center crop produced a correct answer in 8.040 s.

## Prompt-format finding

The first test used the official sample structure with a `system` message followed by an image + text user message. It returned only the prompt text. A debug run with the same image produced:

- `system` message + direct 336x336 resize: degenerate repetitive output with `SHARED` VDevice group, 24.974 s.
- no `system` message + direct 336x336 resize: correct answer, 7.673 s.
- no `system` message + center crop: correct answer, 8.040 s.

The service therefore sends a single user message with the image first and the question second. This is documented in the module README and the AI Lab API reference.

## REST API

The FastAPI service was started natively with the board's Python 3.13, the HailoRT 5.1.1 wheel, FastAPI 0.168.0, and uvicorn 0.56.0.

```bash
curl -sS http://127.0.0.1:8000/api/models/qwen2_vl_2b_instruct/predict \
  -F "image=@barcode-example.png" \
  -F "prompt=Describe this image in detail." \
  -F "max_tokens=200" \
  -F "temperature=0.1"
```

Result:

| Metric | Value |
| --- | ---: |
| HTTP result | `success: true` |
| Inference time | 3.714 s |
| Answer | "2. The man is wearing a red cap and a red shirt. He is also wearing a red protective mask." |

`GET /health` returned `{"status":"ok","model_loaded":true,...}` after model load.

## Docker image

The module Dockerfile was built locally on the board:

```bash
docker build -f qwen2_vl_2b_instruct.dockerfile \
  -t qwen2_vl_2b_instruct:test /home/raspberrypi/qwen2vl_build
```

Result: build succeeded. The final local image is 319 MB. It installs FastAPI 0.168.0, uvicorn 0.56.0, NumPy 2.5.5, OpenCV 5.1.0, and the HailoRT 5.1.1 CP313 wheel. The container was started with the host HailoRT libraries and the HEF mounted at `/models`:

```bash
docker run -d --name qwen2-vl-test --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  -v /home/raspberrypi:/models qwen2_vl_2b_instruct:test
```

`GET /health` returned `{"status":"ok","model_loaded":true,...}`. The same `barcode-example.png` request returned `success: true` with a 24.949 s generation time and a full description ending at the 200-token limit. A final smoke test after rebuilding the image with the stall-capped downloader returned "The person is wearing a red cap and a face mask." in 2.385 s for a 60-token limit.

The resumable HEF downloader was also tested against a 423,330-byte GitHub file starting from a 100,000-byte partial copy; the final SHA256 matched the source file.

## Not performed

- The image has not been pushed to GHCR.
- The AI Lab content has not been committed or pushed to GitLab.
- Multi-turn image chat and streaming generation are not implemented.