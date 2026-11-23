# YOLOv12n on CM5 + Hailo-10H

COCO 80-class object detection with the official Hailo-10H YOLOv12n HEF. The HEF
runs NMS on-chip; the application only parses the post-NMS result and serves the
FastAPI/MJPEG WebUI.

## 1. Host preparation

```bash
sudo apt update
sudo apt install hailo-h10-all -y
sudo reboot

hailortcli fw-control identify
ls /dev/hailo0

curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh --mirror Aliyun
sudo systemctl enable docker
sudo systemctl start docker
```

The container uses Python 3.13 and the bundled HailoRT 5.1.1 wheel. Keep the
host driver, `libhailort.so`, and firmware on the matching HailoRT release.

## 2. Build and run

```bash
cd src/hailo10h_yolov12n
sudo docker build -f ../../docker/hailo10h/yolov12n.dockerfile -t hailo10h-yolov12n:latest .

sudo docker run --rm --privileged --net=host   -e PYTHONUNBUFFERED=1   --device /dev/hailo0:/dev/hailo0   -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro   -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro   hailo10h-yolov12n:latest
```

The default command loops `video/test.mp4` and serves the WebUI on
`http://<Board_IP>:8000`.

## 3. Model

| Item | Value |
|---|---|
| HEF | `model/yolov12n.hef`, 5,767,168 bytes, Model Zoo v5.4.0 |
| SHA256 | `e3e891bab4466cca4c329c4ed8079dd0a493f810c7b6446f0a1b5df6cbaea21b` |
| Input | 640x640x3 |
| Post-processing | On-chip NMS (HPP) |
| COCO mAP (float / hardware) | 40.5 / 39.5 |
| FPS (batch 1 / batch 8) | 67.5 / 127 |
| Parameters / operations | 2.6M / 7.5G |

## 4. HTTP API

- `GET /` — WebUI with MJPEG preview.
- `POST /api/models/yolov12n/predict` — image or video-frame prediction.
- `POST /api/video/upload`, `POST /api/video/analyze`, `GET /api/video/status`
  — offline video analysis.
- `GET /api/video/download/{filename}` — annotated MP4 download.

## 5. Notes and limitations

- Upstream license is AGPL-3.0; review it before redistribution.
- The v5.4.0 HEF must be checked against the board's HailoRT before publishing
  performance results.
- NMS is inside the HEF; the IoU slider is display-only.
- The Web service targets a trusted LAN and has no authentication or TLS.
