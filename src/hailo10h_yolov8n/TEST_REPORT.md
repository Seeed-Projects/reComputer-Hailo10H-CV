# YOLOv8n Hailo-10H Test Report

## Status

Module implementation and decoder unit tests are complete. GitHub CI image build
and real-board inference are pending.

| Item | Value |
|------|-------|
| Module | `src/hailo10h_yolov8n` |
| HEF | `yolov8n.hef`, 7,032,832 bytes |
| HEF SHA256 | `5ae5f6ff8890535248ce82b26b90efd4b5d7fb6e2ec26c4d19cde76ce0c4514b` |
| Runtime target | HailoRT 5.1.1, Python 3.13, Hailo-10H |
| HEF source | Hailo Model Zoo v5.4.0, `hailo10h/yolov8n.hef` |

## Offline checks

### HEF metadata

The HEF contains the `yolov8n/yolov8_nms_postprocess` layer and the
`HAILO_NET_FLOW_YOLOV8_NMS` flow. This confirms that NMS is compiled into the
HEF and the host decoder should consume the per-class NMS output.

### Decoder unit tests

Command:

```bash
python -m unittest discover -s tests -v
```

Result: 5 tests passed.

Covered layouts:

- Python list with one detection
- Object ndarray
- Dense `(1, 80, 100, 5)` zero-padded tensor
- Single `(5,)` detection row
- Confidence threshold and empty output

The test detects a synthetic row `[0.1, 0.2, 0.4, 0.5, 0.9]` at 640x640 and
verifies the scaled box `[128, 64, 320, 256]`, class 0, and score 0.9.

## GitHub CI

The module and workflow changes were pushed to GitHub `main` in commit
`a7f198a`. GitHub Actions run `50963082925` built and pushed the image
successfully.

| Item | Value |
|------|-------|
| Image | `ghcr.io/seeed-projects/recomputer-hailo10h-cv/yolov8n:latest` |
| Digest | `sha256:0327cdf9691b32a98900a0fdee8e47d1d737448593a721f96e23a0229fd503c0` |
| Job | `Build yolov8n`, 3m54s |

The CI build validates the Dockerfile, Python dependencies and HailoRT wheel
installation. It does not run inference because GitHub runners have no H10
device or `/dev/hailo0`.

## Real-board validation

Pending per user request. The following items must be checked on a Hailo-10H
board before the module is treated as release-ready:

1. `HailoInfer` loads the HEF with HailoRT 5.1.1.
2. First inference prints the actual output vstream name and shape.
3. The decoder produces plausible boxes on `video/test.mp4` / a still image.
4. `/api/models/yolov8/predict` returns `success: true` and non-empty
   predictions for an image with visible COCO objects.
5. MJPEG preview runs without frame-buffer deadlock.
6. Measured end-to-end FPS is recorded; do not reuse the model-only 378 FPS as
   an application rate.

## Not performed

- No real-board inference yet.
- No custom quantization or recompilation; the HEF is the official Hailo build.
- No GitLab commit.