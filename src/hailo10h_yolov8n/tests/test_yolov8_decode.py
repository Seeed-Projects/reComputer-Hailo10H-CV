"""Unit tests for the Hailo-10H YOLOv8 NMS output decoder."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))

from py_utils.yolov8_postprocess import post_process_hailo

INPUT = 640
DETECTION = [0.1, 0.2, 0.4, 0.5, 0.9]  # ymin, xmin, ymax, xmax, score
EXPECTED_BOX = [128.0, 64.0, 320.0, 256.0]  # x1, y1, x2, y2


class Yolo8DetectionDecodeTest(unittest.TestCase):
    def assert_detection(self, boxes, classes, scores):
        np.testing.assert_allclose(boxes, [EXPECTED_BOX], atol=1e-5)
        np.testing.assert_array_equal(classes, [0])
        np.testing.assert_allclose(scores, [0.9], atol=1e-6)

    def test_list_layout(self):
        per_class = [np.asarray([DETECTION], dtype=np.float32)]
        output = {"yolov8n/yolov8_nms_postprocess": [per_class]}
        boxes, classes, scores = post_process_hailo(output, 0.25, 0.45, INPUT, INPUT)
        self.assert_detection(boxes, classes, scores)

    def test_object_ndarray_layout(self):
        per_class = np.empty((1,), dtype=object)
        per_class[0] = np.asarray([DETECTION], dtype=np.float32)
        output = {"y": np.asarray([per_class], dtype=object)}
        boxes, classes, scores = post_process_hailo(output, 0.25, 0.45, INPUT, INPUT)
        self.assert_detection(boxes, classes, scores)

    def test_dense_layout(self):
        output = np.zeros((1, 80, 100, 5), dtype=np.float32)
        output[0, 0, 0] = DETECTION
        boxes, classes, scores = post_process_hailo({"y": output}, 0.25, 0.45, INPUT, INPUT)
        self.assert_detection(boxes, classes, scores)

    def test_single_detection_row_is_reshaped(self):
        output = {"y": [[np.asarray(DETECTION, dtype=np.float32)]]}
        boxes, classes, scores = post_process_hailo(output, 0.25, 0.45, INPUT, INPUT)
        self.assert_detection(boxes, classes, scores)

    def test_threshold_and_empty_output(self):
        per_class = [np.asarray([[0.1, 0.2, 0.4, 0.5, 0.1]], dtype=np.float32)]
        self.assertEqual(post_process_hailo({"y": [per_class]}, 0.25, 0.45, INPUT, INPUT), (None, None, None))
        self.assertEqual(post_process_hailo(None, 0.25, 0.45, INPUT, INPUT), (None, None, None))


if __name__ == "__main__":
    unittest.main()