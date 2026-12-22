# YOLOv8n - Object Detection on Hailo-10H

YOLOv8n (3.2M parameters) object detection on the Hailo-10H accelerator.

## Model

| Property | Value |
|----------|-------|
| Architecture | YOLOv8n detection, anchor-free, 80 COCO classes |
| Input | 640x640x3 RGB, letterbox pad 114 |
| HEF | `yolov8n.hef`, 7,032,832 bytes |
| HEF SHA256 | `5ae5f6ff8890535248ce82b26b90efd4b5d7fb6e2ec26c4d19cde76ce0c4514b` |
| HEF output | Built-in `yolov8_nms_postprocess`; rows are normalized `[ymin, xmin, ymax, xmax, score]` per class |
| Parameters | 3.2M |
| Operations | 8.74G |
| Hardware mAP | 36.4 (Hailo-10H, Hailo Model Zoo) |
| FPS | 375 (batch 1), 370 (batch 8), model-only |
| License | AGPL-3.0 (Ultralytics) |

The HEF includes NMS. The host does not run a second NMS pass; it filters by
confidence, scales boxes to 640x640, and un-letterboxes them to the source frame.
The decoder accepts the list, object-ndarray and dense NMS layouts used by
different HailoRT versions.

## Quick Start

Runtime baseline: Python 3.13 and HailoRT 5.1.1. Run from the repository root.

```bash
docker build -t yolov8n -f docker/hailo10h/yolov8n.dockerfile src/hailo10h_yolov8n

sudo docker run --rm --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  yolov8n
```

Open `http://<board-ip>:8000/` for the web preview.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web preview |
| `/api/video_feed` | GET | MJPEG stream |
| `/api/models/yolov8/predict` | POST | Image or video-frame detection (JSON) |

```bash
curl --fail-with-body \
  -F "file=@test.jpg" \
  "http://<board-ip>:8000/api/models/yolov8/predict"
```

The response lists `class`, `confidence`, and `box` (`x1`, `y1`, `x2`, `y2`)
in the source image coordinates.

## Source

HEF from [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) v5.4.0
(Hailo-10H):

```text
https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h/yolov8n.hef
```

Official Hailo-10H model table:
https://github.com/hailo-ai/hailo_model_zoo/blob/v5.4.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst

## Notes

- The HEF was copied from the official Hailo Model Zoo; it is not a custom compile.
- Real-board inference is pending; see `TEST_REPORT.md`.
- The web service uses `opencv-python`, not `opencv-python-headless`, matching the other H10 CV modules.