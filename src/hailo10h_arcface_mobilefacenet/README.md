# ArcFace MobileFaceNet - Face Recognition

ArcFace + MobileFaceNet (2.04M params) on Hailo-10H.

## Model

| Property | Value |
|----------|-------|
| Architecture | ArcFace + MobileFaceNet |
| Input | 112×112×3 RGB |
| Output | 512-dim face embedding |
| Parameters | 2.04M |
| Accuracy | 99.4% (LFW) |
| Format | HEF (Hailo-10H) |

## Quick Start

Runtime baseline: Python 3.13 and HailoRT 5.1.1. Run the build command from the repository root.

```bash
docker build -t arcface -f docker/hailo10h/arcface_mobilefacenet.dockerfile src/hailo10h_arcface_mobilefacenet

sudo docker run --rm --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  arcface
```

Open `http://<BOARD_IP>:8000`. The default **Face Comparison** page can:

- compare Alice 1 with Alice 2 (same person);
- compare Alice 1 with Anna 1 (different people);
- compare two uploaded single-face JPEG/PNG images;
- calibrate an adjustable demo threshold from six official Hailo samples.

Calibration evaluates six same-person pairs and nine different-person pairs on
the connected Hailo-10H. The resulting “likely same/different” label is only a
demo. Do not use this small sample threshold for access control,
authentication, or production biometric decisions.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web preview |
| `/api/video_feed` | GET | MJPEG stream |
| `/api/models/arcface_mobilefacenet/predict` | POST | 512-dimensional face embedding (JSON) |
| `/api/models/arcface_mobilefacenet/compare` | POST | Cosine similarity for two face images |
| `/api/models/arcface_mobilefacenet/calibrate` | POST | Demo threshold from six official samples |

```bash
curl -X POST "http://<BOARD_IP>:8000/api/models/arcface_mobilefacenet/compare" \
  -F "reference=@face_a.jpg" \
  -F "candidate=@face_b.jpg"
```

## Source

HEF from [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo).
The Alice/Anna examples come from Hailo's official `hailo-apps` repository;
see `demo/ATTRIBUTION.md` for paths and license details.
