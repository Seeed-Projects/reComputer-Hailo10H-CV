# YOLOv8n - Hailo-10H 目标检测

YOLOv8n（3.2M 参数）在 Hailo-10H 上的目标检测模块。

## 模型

| 项目 | 值 |
|------|-----|
| 架构 | YOLOv8n detection，anchor-free，80 个 COCO 类别 |
| 输入 | 640x640x3 RGB，letterbox 填充 114 |
| HEF | `yolov8n.hef`，7,032,832 字节 |
| HEF SHA256 | `5ae5f6ff8890535248ce82b26b90efd4b5d7fb6e2ec26c4d19cde76ce0c4514b` |
| HEF 输出 | 内置 `yolov8_nms_postprocess`；每类输出归一化的 `[ymin, xmin, ymax, xmax, score]` |
| 参数量 | 3.2M |
| 运算量 | 8.74G |
| 硬件 mAP | 36.4（Hailo-10H，Hailo Model Zoo） |
| FPS | 378（batch 1）、367（batch 8），仅模型推理 |
| 许可证 | AGPL-3.0（Ultralytics） |

HEF 已包含 NMS，主机侧不再执行第二次 NMS；主机只做置信度过滤、把框缩放
到 640x640，再用 letterbox 参数映射回原图。解码器兼容 HailoRT 不同版本的
list、object ndarray 和 dense NMS 输出布局。

## 快速开始

运行时基线：Python 3.13、HailoRT 5.1.1。在仓库根目录执行：

```bash
docker build -t yolov8n -f docker/hailo10h/yolov8n.dockerfile src/hailo10h_yolov8n

sudo docker run --rm --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  yolov8n
```

浏览器打开 `http://<开发板IP>:8000/` 查看预览。

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 预览 |
| `/api/video_feed` | GET | MJPEG 视频流 |
| `/api/models/yolov8/predict` | POST | 图像或视频帧检测（JSON） |

```bash
curl --fail-with-body \
  -F "file=@test.jpg" \
  "http://<开发板IP>:8000/api/models/yolov8/predict"
```

响应包含 `class`、`confidence` 和原图坐标下的 `box`（`x1`、`y1`、`x2`、`y2`）。

## 来源

HEF 来自 [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) v5.4.0（Hailo-10H）：

```text
https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.4.0/hailo10h/yolov8n.hef
```

官方 Hailo-10H 模型表：
https://github.com/hailo-ai/hailo_model_zoo/blob/v5.4.0/docs/public_models/HAILO10H/HAILO10H_object_detection.rst

## 说明

- HEF 是 Hailo 官方编译产物，不是自定义量化版本。
- 真机推理尚未执行，见 `TEST_REPORT.md`。
- Web 服务使用 `opencv-python`，与其他 H10 CV 模块保持一致。