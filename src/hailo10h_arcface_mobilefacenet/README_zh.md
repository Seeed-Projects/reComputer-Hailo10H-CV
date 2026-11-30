# ArcFace MobileFaceNet - 人脸识别

ArcFace + MobileFaceNet（2.04M 参数），Hailo-10H 平台。

## 模型信息

| 属性 | 值 |
|------|-----|
| 架构 | ArcFace + MobileFaceNet |
| 输入 | 112×112×3 RGB |
| 输出 | 512 维人脸嵌入向量 |
| 参数量 | 2.04M |
| 准确率 | 99.4% (LFW) |
| 格式 | HEF (Hailo-10H) |

## 快速开始

运行时基线：Python 3.13、HailoRT 5.1.1。请在仓库根目录执行构建命令。

```bash
docker build -t arcface -f docker/hailo10h/arcface_mobilefacenet.dockerfile src/hailo10h_arcface_mobilefacenet

sudo docker run --rm --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  arcface
```

浏览器打开 `http://<开发板IP>:8000`。默认 **Face Comparison** 页面支持：

- Alice 1 与 Alice 2（同一个人）；
- Alice 1 与 Anna 1（不同人）；
- 上传两张单人正脸 JPEG/PNG 进行比较；
- 使用六张 Hailo 官方图片生成可调节的演示阈值。

校准会在 Hailo-10H 上计算 6 组同人和 9 组异人分数。页面显示的“可能同一人/
可能不同人”仅用于演示，不能把这组小样本阈值用于门禁、身份认证或其他生产
生物识别场景。

## API

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | Web 预览 |
| `/api/video_feed` | GET | MJPEG 视频流 |
| `/api/models/arcface_mobilefacenet/predict` | POST | 512 维人脸嵌入向量 (JSON) |
| `/api/models/arcface_mobilefacenet/compare` | POST | 比较两张人脸图片的余弦相似度 |
| `/api/models/arcface_mobilefacenet/calibrate` | POST | 使用六张官方图片生成演示阈值 |

```bash
curl -X POST "http://<开发板IP>:8000/api/models/arcface_mobilefacenet/compare" \
  -F "reference=@face_a.jpg" \
  -F "candidate=@face_b.jpg"
```

## 来源

HEF 模型来自 [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo)。
Alice/Anna 示例来自 Hailo 官方 `hailo-apps` 仓库，具体路径和许可证记录在
`demo/ATTRIBUTION.md`。
