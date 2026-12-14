# 在 Hailo-10H 上运行 Qwen2-VL-2B-Instruct

本模块通过 Hailo Python GenAI API（`hailo_platform.genai.VLM`）在 Hailo-10H 上提供 Qwen2-VL-2B-Instruct 图像问答，包含浏览器演示和“一张图像 + 一个提示词”的 REST 接口。

Qwen2-VL 不能通过 Hailo-Ollama 运行：Hailo-Ollama 不提供 VLM 的图像输入。请使用本模块，不要使用 Hailo-Ollama 的 LLM 镜像。

## 模型

| 项目 | 值 |
| --- | --- |
| 上游模型 | Qwen2-VL-2B-Instruct |
| HEF | `Qwen2-VL-2B-Instruct.hef` |
| HEF 地址 | https://dev-public.hailo.ai/v5.1.1/blob/Qwen2-VL-2B-Instruct.hef |
| HEF 大小 | 2,344,333,123 字节（2.34 GB） |
| SHA256 | `ae02a43fd4cf62ae3da4b6535cc0e2827c214635da34d4053914d9e70924a751` |
| 图像输入 | 336x336 RGB |
| 数值方案 | A8W4 |
| 上下文长度 | 2048 tokens |
| 运行时 | HailoRT 5.1.1 |

Hailo Model Zoo GenAI v5.1.1 给出的 Hailo-10H 官方数据：加载 9.71 s，TTFT 0.92 s，8.38 tokens/s。

## 环境要求

- 带 Hailo-10H 加速器的 reComputer R Series，设备节点为 `/dev/hailo0`
- 主机 HailoRT 5.1.1
- Docker
- 约 3 GB 可用空间（HEF 与容器镜像）

```bash
hailortcli --version
hailortcli fw-control identify
ls -l /dev/hailo0
```

## 运行预构建镜像

首次启动会把 HEF 下载到挂载的 `/models` 卷，并校验精确字节数；后续启动直接复用。

```bash
sudo docker run --rm \
  --name recomputer-hailo10h-qwen2-vl \
  --privileged \
  --net=host \
  -e PYTHONUNBUFFERED=1 \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  -v /usr/share/hailo-models:/models \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_vl_2b_instruct:latest
```

浏览器打开 `http://<board-ip>:8000/` 即可使用演示页面。

上面的镜像是 AI Lab 卡片引用的标签。该标签尚未发布到 GHCR 时，可在仓库根目录本地构建：

```bash
docker build -f docker/hailo10h/qwen2_vl_2b_instruct.dockerfile \
  -t qwen2_vl_2b_instruct:local src/hailo10h_qwen2_vl_2b_instruct

sudo docker run --rm \
  --name qwen2-vl-local \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/lib/libhailort.so.5.1.1:/usr/lib/libhailort.so.5.1.1:ro \
  -v /usr/lib/libhailort.so:/usr/lib/libhailort.so:ro \
  -v /usr/share/hailo-models:/models \
  qwen2_vl_2b_instruct:local
```

## REST API

接口：`POST /api/models/qwen2_vl_2b_instruct/predict`

Multipart 字段：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `image` | 文件 | 必填 | JPEG 或 PNG 图像 |
| `prompt` | 字符串 | `Describe this image in one detail-rich paragraph.` | 关于图像的问题 |
| `max_tokens` | 整数 | 200 | 最大生成 token 数，限制在 16-512 |
| `temperature` | 浮点数 | 0.1 | 采样温度，限制在 0.01-1.0 |

```bash
curl -sS http://<board-ip>:8000/api/models/qwen2_vl_2b_instruct/predict \
  -F "image=@image.jpg" \
  -F "prompt=Describe this image in detail." \
  -F "max_tokens=200" \
  -F "temperature=0.1"
```

```json
{
  "success": true,
  "model": "Qwen2-VL-2B-Instruct",
  "prompt": "Describe this image in detail.",
  "answer": "...",
  "inference_time_s": 3.714
}
```

其他端点：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 浏览器演示 |
| GET | `/health` | 报告 HEF 是否加载完成 |
| GET | `/api/version` | 模型名称和输入尺寸 |

## 提示词格式

只使用一条 `user` 消息，并且图像内容放在文本之前：

```python
prompt = [
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": "What is in this image?"},
    ]},
]
```

不要添加 `system` 消息。本 HEF 在验证中加入 system 消息会产生重复、退化的输出；同一张图像改用仅 user 消息后回答正常。

## 原生 Python 运行

安装 HailoRT 5.1.1 Python wheel 和依赖后，可直接运行测试脚本或服务：

```bash
python3 qwen2vl_native_test.py \
  --hef Qwen2-VL-2B-Instruct.hef \
  --image barcode-example.png \
  --prompt "What is in this image?" \
  --max-tokens 200
```

模型在每个进程中只加载一次；请求通过锁串行执行，生成结束后会清空 VLM 上下文。

## 说明与限制

- 每次请求只接受一张图像，并使用 336x336 中心裁剪；画面边缘的小目标可能被裁掉。
- 每次回答后都会重置上下文，本服务不支持多轮图像对话。
- 生成过程不流式返回，接口在生成完成后一次性返回答案。
- 服务没有认证和 TLS；请只在可信网络中使用 `8000` 端口。
- HEF 不提交到 Git。入口脚本从 Hailo 官方地址下载，并拒绝字节数不符的文件。

## 文件

| 文件 | 用途 |
| --- | --- |
| `web_vlm.py` | FastAPI 服务和 VLM 推理 |
| `download_hef.py` | 可断点续传的 HEF 下载与精确大小校验 |
| `entrypoint.sh` | 下载/检查 HEF 并启动服务 |
| `requirements.txt` | Python 依赖 |
| `hailort-packages/` | HailoRT 5.1.1 CP313 AArch64 wheel |
| `model/README.md` | HEF 下载说明 |

## 故障排查

```bash
curl -sS http://127.0.0.1:8000/health
hailortcli fw-control identify
docker logs <container-name>
```

如果 `/health` 长时间显示 `starting`，检查容器日志中的 HEF 下载或 VLM 加载错误。如果回答重复或为空，确认请求没有 system 消息，并确认图像是可解码的 JPEG 或 PNG。