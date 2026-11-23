# Model artifact

## `stark_lightning_repvgg_a0.hef` (Hailo-10H)

Published in the official Hailo Model Zoo v5.5.0 `hailo10h` prefix:

```text
https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/stark_lightning_repvgg_a0.hef
```

- Size: `6,029,312` bytes
- SHA256: `d8b4eac2ef8803b7780452b53a128aa73458795d6d954af84859893ba4fab30a`
- Network: STARK-Lightning, RepVGG-A0 backbone, single-object tracking
- Inputs: `input_layer1` template `128x128x3`, `input_layer2` search `320x320x3`
- HEF output: normalized `xyxy` box (4 values)
- Host mapping: multiply the normalized box by the search-crop scale, add the
  crop offset, and clip to the frame, matching the Model Zoo `tracker_infer.py`
  `_map_box_back` step

The HEF contains the in-network normalization used by the Model Zoo YAML:
mean `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]`, RGB order.
Feed raw RGB pixels (0-255) as float32 host buffers.

## Official metrics

Hailo-10H public single-object-tracking table (LaSOT Success-plot AUC):

| Metric | Value |
|---|---:|
| Float AUC | 56.9 |
| Hardware AUC | 54.3 |
| FPS (batch 1 / batch 8) | 396 / 1023 |
| Parameters | 4.62M |
| Operations | 3.48G |

Source: Hailo Model Zoo `HAILO10H_single_object_tracking.rst` (DFC v5.5.0).
The model is trained on LaSOT + GOT10K + COCO17 + TrackingNet and evaluated on
a partial LaSOT-extension set.

## Runtime note

The HEF metadata reports SDK 5.5.0 while this module bundles HailoRT 5.1.1.
The HEF header does not set `strict_runtime_min_version`, so the certificate
version check passes, but the board must still load and run the HEF before the
module can be described as hardware-validated. If configuration fails with an
unsupported core-op error, upgrade the host driver, `libhailort.so`, wheel, and
HEF together. Do not use a Hailo-8 or Hailo-15H HEF.

## Provenance and licensing

- Upstream source: <https://github.com/researchmm/Stark>
- License: MIT
- Pretrained archive:
  <https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/SingleObjectTracking/stark_lightning_repvgg_a0/pretrained/2026-08-03/stark_lightning_repvgg_a0.zip>