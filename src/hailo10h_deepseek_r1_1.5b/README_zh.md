# DeepSeek-R1-Distill-Qwen-1.5B（Hailo-10H）

在 Hailo-10H 上通过官方 Hailo-Ollama 本地部署 DeepSeek 1.5B。模型完全在板子上
运行，不依赖云端 API。

## 模型信息

| 项目 | 值 |
|---|---|
| 模型 | DeepSeek-R1-Distill-Qwen-1.5B |
| Hailo-Ollama 名称 | `deepseek_r1_distill_qwen:1.5b` |
| 格式 | HEF |
| 量化 | Q4_0 |
| 参数量 | 1.5B |
| HEF 大小 | 2,371,044,685 bytes |
| HEF SHA256 | `9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f` |
| 上下文长度 | 2048 |
| 运行时 | HailoRT / Hailo GenAI Model Zoo 5.1.1 |
| 服务 | Hailo-Ollama 0.5.1 |

HEF 不放进仓库，由 `hailo-ollama` 下载到：

```text
/usr/share/hailo-ollama/models/blob/sha256_9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f
```

## 板子要求

- Hailo-10H，`/dev/hailo0`
- HailoRT / GenAI 5.1.1
- 至少 4GB H10 模组内存（官方表）；8GB 更宽裕
- 约 2.2GB 以上可用磁盘

检查：

```bash
hailortcli fw-control identify
ls -l /dev/hailo0
hailo-ollama --version
```

## 启动

```bash
./start_hailo_ollama.sh
```

脚本会自动启动 `hailo-ollama`、检查服务、缺少模型时拉取，并打印 API 地址。

手动启动：

```bash
nohup hailo-ollama >/tmp/hailo-ollama.log 2>&1 &
curl http://127.0.0.1:8000/api/version
```

拉取模型：

```bash
curl --silent --no-buffer http://127.0.0.1:8000/api/pull \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek_r1_distill_qwen:1.5b","stream":true}'
```

## REST API

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek_r1_distill_qwen:1.5b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "stream": false,
    "options": {"num_predict": 64}
  }'
```

常用接口：

| 接口 | 方法 | 说明 |
|---|---|---|
| `/api/version` | GET | 服务版本 |
| `/api/tags` | GET | 本地已安装模型 |
| `/hailo/v1/list` | GET | 可下载模型 |
| `/api/pull` | POST | 下载模型 |
| `/api/chat` | POST | 对话 |
| `/api/generate` | POST | 文本生成 |
| `/api/ps` | GET | 当前已加载模型 |

## Docker 交互模式（默认）

镜像默认进入交互式 Chat。首次启动会拉取约 2.2GB 模型，然后直接进入对话：

```bash
sudo docker run --rm -it \
  --name hailo-ollama \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest
```

对话命令：

```text
/reset  清空当前对话历史
/help   查看帮助
/exit   退出
```

DeepSeek-R1 是推理模型，回答前可能先输出思考内容；`num_predict` 太小可能截断。

## Docker API 模式

需要 REST API 时，在镜像名后加 `serve`：

```bash
sudo docker run -d \
  --name hailo-ollama \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest serve
```

宿主机驱动和固件必须是 5.1.1，与镜像内运行时一致。
设置 `HAILO_OLLAMA_PULL=0` 可跳过首次自动下载。启动后 API 在
`http://<开发板IP>:8000`。

## 测试

```bash
python3 test_chat.py --prompt "用一句话介绍你自己" --tokens 64
```

实测：

- 生成 32 tokens：约 5.98 秒
- 首次加载并生成 64 tokens：约 10.6 秒
- 首次请求包含模型加载时间
- DeepSeek-R1 是推理模型，`num_predict` 太小可能截断推理内容

详见 `TEST_REPORT.md`。

## 注意

- 板子已安装 Docker，原生 Hailo-Ollama 和预构建镜像两种方式均已验证；当前运行的是容器。
- 不要把 2.2GB HEF 提交到 Git。
- 同一块 H10 不要同时跑两个 LLM/VLM。
- Hailo-Ollama 单连接、单请求处理。
- `deepseek_r1_distill_qwen:1.5b` 是 5.1.1 的模型名；更新版本可能使用 `deepseek-r1:1.5b`。