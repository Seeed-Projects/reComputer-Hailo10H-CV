# 基于 CM5 + Hailo-10H 的 YOLOv12n

使用 Hailo Model Zoo 官方 Hailo-10H `yolov12n` HEF 进行 COCO 80 类目标检测。NMS 在 HEF
内部执行，应用只解析 NMS 后的结果并绘制检测框。

## 1. 主机准备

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

容器使用 Python 3.13 和内置 HailoRT 5.1.1 wheel；宿主机驱动、`libhailort.so`
和固件需保持匹配。

## 2. 构建与运行

```bash
cd src/hailo10h_yolov12n
sudo docker build -f ../../docker/hailo10h/yolov12n.dockerfile -t hailo10h-yolov12n:latest .

sudo docker run --rm --privileged --net=host   -e PYTHONUNBUFFERED=1   --device /dev/hailo0:/dev/hailo0   -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro   -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro   hailo10h-yolov12n:latest
```

默认循环播放 `video/test.mp4`，WebUI 地址为 `http://<开发板IP>:8000`。

## 3. 模型

| 项目 | 值 |
|---|---|
| HEF | `model/yolov12n.hef`，5,767,168 字节，Model Zoo v5.4.0 |
| SHA256 | `e3e891bab4466cca4c329c4ed8079dd0a493f810c7b6446f0a1b5df6cbaea21b` |
| 输入 | 640×640×3 |
| 后处理 | 片上 NMS（HPP） |
| COCO mAP（全精度 / 硬件） | 40.5 / 39.5 |
| FPS（batch 1 / batch 8） | 67.5 / 127 |
| 参数量 / 运算量 | 2.6M / 7.5G |

## 4. HTTP 接口

- `GET /`：WebUI 与 MJPEG 预览。
- `POST /api/models/yolov12n/predict`：图像或视频帧预测。
- `POST /api/video/upload`、`POST /api/video/analyze`、`GET /api/video/status`：
  离线视频分析。
- `GET /api/video/download/{filename}`：下载标注 MP4。

## 5. 说明与限制

- 上游许可为 AGPL-3.0，分发前请确认合规。
- v5.4.0 HEF 与板端 HailoRT 的兼容性需要先确认，再发布性能结果。
- NMS 已在 HEF 内完成；界面的 IoU 滑块不参与 NMS。
- Web 服务面向可信局域网，默认没有身份验证或 TLS。
