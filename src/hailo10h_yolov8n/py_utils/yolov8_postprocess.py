"""Decode the Hailo Model Zoo YOLOv8 NMS output on Hailo-10H."""

import numpy as np

_OUTPUT_LOGGED = False


def _log_output_once(hailo_output):
    global _OUTPUT_LOGGED
    if _OUTPUT_LOGGED or not isinstance(hailo_output, dict):
        return
    _OUTPUT_LOGGED = True
    for name, value in hailo_output.items():
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        print(f"[YOLOv8] output {name}: shape={shape} dtype={dtype}", flush=True)


def _iter_class_detections(hailo_output):
    """Yield (class_id, detections) for list/object/dense NMS layouts.

    HailoRT versions differ:
      - Python list: output[batch][class_id] -> (N, 5)
      - Object ndarray: output[batch][class_id] -> (N, 5)
      - Dense array: (batch, num_classes, max_dets, 5), zero-padded
    """
    if isinstance(hailo_output, dict):
        output = next(iter(hailo_output.values()))
    elif isinstance(hailo_output, (list, tuple)):
        output = hailo_output[0]
    else:
        output = hailo_output

    if isinstance(output, (list, tuple, np.ndarray)) and len(output) == 0:
        return
    per_class = output[0]
    for cls_id, dets in enumerate(per_class):
        if dets is None:
            continue
        dets = np.asarray(dets, dtype=np.float32)
        if dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if dets.size == 0 or dets.shape[-1] < 5:
            continue
        yield cls_id, dets


def post_process_hailo(hailo_output, obj_thresh, nms_thresh, input_h, input_w):
    """Return (boxes_xyxy, classes, scores) for detections in a 640x640 input.

    Each row from the HEF is [ymin, xmin, ymax, xmax, score], normalized to
    the network input. NMS is already part of the HEF, so nms_thresh is kept
    only for API compatibility with the existing web service.
    """
    if hailo_output is None:
        return None, None, None

    _log_output_once(hailo_output)
    boxes, classes, scores = [], [], []

    for cls_id, dets in _iter_class_detections(hailo_output):
        for det in dets:
            ymin, xmin, ymax, xmax, score = (float(det[0]), float(det[1]),
                                                 float(det[2]), float(det[3]),
                                                 float(det[4]))
            if score < obj_thresh:
                continue
            boxes.append([xmin * input_w, ymin * input_h,
                          xmax * input_w, ymax * input_h])
            classes.append(cls_id)
            scores.append(score)

    if not boxes:
        return None, None, None

    return (np.asarray(boxes, dtype=np.float32),
            np.asarray(classes, dtype=np.int32),
            np.asarray(scores, dtype=np.float32))