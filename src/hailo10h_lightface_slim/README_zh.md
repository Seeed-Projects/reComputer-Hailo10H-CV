# LightFace Slim - 人脸检测

超轻量人脸检测（0.26M 参数），Hailo-10H 平台。

## 模型信息

| 属性 | 值 |
|------|-----|
| 架构 | Ultra-Light-Fast-Generic-Face-Detector-1MB |
| 输入 | 240×320×3 RGB |
| 输出 | 人脸边界框 |
| 参数量 | 0.26M |
| FPS | 817 |
| 格式 | HEF (Hailo-10H) |

## 快速开始

运行时基线：Python 3.13、HailoRT 5.1.1。请在仓库根目录执行构建命令。

```bash
docker build -t lightface -f docker/hailo10h/lightface_slim.dockerfile src/hailo10h_lightface_slim

sudo docker run --rm --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  lightface
```

浏览器打开 `http://<开发板IP>:8000`。默认 **Official Image Test** 页面使用
LightFace 原始仓库中的密集群体图片和四人合照。页面会把解码后的人脸框与
置信度绘制到原图上，也可以上传 JPEG/PNG，或使用保留的摄像头/视频功能。
容器默认不再播放无关的通用 `video/test.mp4`。

Hailo-10H 应用现在会完整解码八个原始输出 head：使用官方四尺度 anchors、
背景/人脸 softmax、SSD 方差 10/5 和贪心 NMS，不再把第一个输出张量错误地
当成已经解码的 `[N, 5]` 检测数组。

## API

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 预览 |
| `/api/video_feed` | GET | MJPEG 视频流 |
| `/api/models/lightface_slim/predict` | POST | 人脸框 (JSON) |

## 来源

HEF 模型来自 [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo)。
演示图片来源记录在 `demo/ATTRIBUTION.md`。
