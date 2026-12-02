# Qwen2.5-Coder-1.5B-Instruct（Hailo-10H）

在 Hailo-10H 上通过官方 Hailo-Ollama 本地部署 Qwen2.5-Coder-1.5B-Instruct。模型完全在
板子上运行，不依赖云端 API，适合代码生成、补全和代码解释等编程任务。

## 模型信息

| 项目 | 值 |
|---|---|
| 模型 | Qwen2.5-Coder-1.5B-Instruct |
| Hailo-Ollama 名称 | `qwen2.5-coder:1.5b` |
| 格式 | HEF |
| 量化 | A8W4（权重 4-bit，激活 8-bit；Hailo-Ollama 标签 Q4_0） |
| 参数量 | 1.5B |
| HEF 大小 | 1,756,203,793 bytes（约 1.64 GB） |
| Hailo-Ollama blob SHA256 | `88aa7633ebe3385452430ae19f2b459b5a00791cab035576a3262a41ec1350f5` |
| 上下文长度 | 2048 |
| 运行时 | HailoRT / Hailo GenAI Model Zoo 5.1.1 |
| 服务 | Hailo-Ollama 0.5.1 |

HEF 不放进仓库，由 Hailo-Ollama 下载到：

```text
/usr/share/hailo-ollama/models/blob/sha256_88aa7633ebe3385452430ae19f2b459b5a00791cab035576a3262a41ec1350f5
```

## 板子要求

- Hailo-10H，`/dev/hailo0`
- HailoRT / firmware 5.1.1
- 至少 4GB H10 模组内存；8GB 更宽裕
- 约 1.64GB 以上可用磁盘

检查：

```bash
hailortcli fw-control identify
ls -l /dev/hailo0
docker --version
```

## 交互式对话（默认）

镜像默认进入交互式 Chat。首次启动会拉取约 1.64GB 模型，然后直接进入对话：

```bash
sudo docker run --rm -it \
  --name hailo-ollama-qwen25-coder \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_5_coder_1.5b_instruct:latest
```

对话命令：

```text
/reset  清空当前对话历史
/help   查看帮助
/exit   退出
```

模型加载后直接输入问题即可。Qwen2.5-Coder 会保留当前进程内的多轮上下文。

## API 服务模式

需要 REST API 时，在镜像名后加 `serve`：

```bash
sudo docker run -d \
  --name hailo-ollama-qwen25-coder \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/qwen2_5_coder_1.5b_instruct:latest serve
```

首次启动会下载约 1.64GB 模型。查看日志：

```bash
sudo docker logs -f hailo-ollama-qwen25-coder
```

GHCR 镜像由 GitHub Actions 构建。本地测试可以先执行下面的“本地构建”，然后把运行命令中的镜像名替换为 `qwen2_5_coder_1.5b_instruct:local`。

宿主机驱动和固件必须是 5.1.1，与镜像内运行时一致。设置
`HAILO_OLLAMA_PULL=0` 可跳过首次自动下载。

如果宿主机上已经运行原生 `hailo-ollama`，先停止它，否则 8000 端口会冲突：

```bash
pkill hailo-ollama || true
```

## 本地构建

在仓库根目录执行：

```bash
docker build \
  -f docker/hailo10h/qwen2_5_coder_1.5b_instruct.dockerfile \
  -t qwen2_5_coder_1.5b_instruct:local \
  src/hailo10h_qwen2_5_coder_1.5b_instruct
```

## REST API

服务启动后 API 在 `http://<开发板IP>:8000`。

```bash
curl -sS http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-coder:1.5b",
    "messages": [{"role": "user", "content": "写一个 Python 函数，返回两个数之和。"}],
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

## 测试

```bash
python3 test_chat.py --prompt "写一个 Python 函数，返回两个数之和。" --tokens 64
```

H10 板子实测：

- 原生首次请求：64 tokens，设备耗时 8.09 秒；包含模型加载的总耗时 20.83 秒
- 原生第二次请求：96 tokens，12.03 秒
- 原生第三次请求：28 tokens，3.77 秒，正常结束
- GHCR `serve` 首次请求：64 tokens，设备耗时 8.12 秒；包含模型加载的总耗时 17.87 秒
- GHCR `serve` 第二次请求：64 tokens，设备耗时 8.11 秒；端到端 8.15 秒
- Hailo 官方 v5.1.1 表：加载 7.60 秒，TTFT 0.32 秒，8.15 tokens/s

详见 `TEST_REPORT.md`。

## 注意

- 不要把 1.64GB HEF 提交到 Git 或打进 Docker 镜像。
- 同一块 H10 不要同时跑两个 LLM/VLM。
- Hailo-Ollama 单连接、单请求处理。
- 服务没有认证或 TLS，8000 端口应只暴露在可信网络中。
