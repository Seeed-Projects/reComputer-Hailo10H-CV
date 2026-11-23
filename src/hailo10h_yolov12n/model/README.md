# Model artifact

`yolov12n.hef` is the Hailo-10H build from Hailo Model Zoo v5.4.0:

```text
https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h/yolov12n.hef
```

- Size: `5,767,168` bytes
- SHA256: `e3e891bab4466cca4c329c4ed8079dd0a493f810c7b6446f0a1b5df6cbaea21b`
- Network: YOLOv12n, COCO 80-class object detection
- Input: 640x640x3
- Post-processing: on-chip NMS (HPP); the application only reads the
  post-NMS output
- Model Zoo metrics: 40.5 / 39.5 mAP (full precision / hardware),
  67.5 / 127 FPS (batch 1 / batch 8), 2.6M parameters, 7.5G operations
- Upstream: <https://github.com/sunsmarterjie/yolov12>, AGPL-3.0

The HEF metadata reports SDK 5.4.0 while this module bundles HailoRT 5.1.1.
Confirm the runtime loads the HEF on the board; if not, upgrade the host driver,
`libhailort.so`, wheel, and HEF together. Do not use a Hailo-8 or Hailo-15H HEF.
