# YOLOv8n HEF

| Item | Value |
|------|-------|
| File | `yolov8n.hef` |
| Size | 7,032,832 bytes |
| SHA256 | `5ae5f6ff8890535248ce82b26b90efd4b5d7fb6e2ec26c4d19cde76ce0c4514b` |
| Runtime | HailoRT 5.1.1 / Hailo-10H |
| Source | Hailo Model Zoo v5.4.0 |

```text
https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h/yolov8n.hef
```

The HEF contains `yolov8_nms_postprocess`; its output rows are normalized
`[ymin, xmin, ymax, xmax, score]` per class. Refer to the upstream Ultralytics
model card for license terms.