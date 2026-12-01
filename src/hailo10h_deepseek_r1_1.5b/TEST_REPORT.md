# DeepSeek-R1-Distill-Qwen-1.5B - Hailo-10H 测试报告

**测试日期**：2026-11-27（原生/API）；2026-12-01（交互/chat 镜像）  
**测试设备**：raspberrypi @ 192.168.3.78  
**测试结论**：官方 Hailo-Ollama 原生部署、旧版 API 镜像，以及新版交互式 Chat/`serve` 镜像均验证成功；长上下文、流式和 4GB 模组未验证。

---

## 1. 环境

| 项 | 值 |
|---|---|
| 板卡 | Raspberry Pi 5 Model B Rev 1.1 |
| 架构 | aarch64 |
| 系统内存 | 15 GiB |
| 可用磁盘 | 58 GB 总量，35 GB 可用 |
| 加速器 | Hailo-10H |
| 设备节点 | `/dev/hailo0` |
| HailoRT CLI | 5.1.1 |
| 固件 | 5.1.1 |
| Hailo GenAI Model Zoo | 5.1.1 |
| Hailo-Ollama | 0.5.1 |
| Docker | 26.1.5+dfsg1，aarch64 |
| Python | 3.13.5 |
| `hailo_platform.genai` | 导入正常 |

`hailortcli fw-control identify` 输出：

```text
Device Architecture: HAILO10H
Firmware Version: 5.1.1 (release,app)
```

---

## 2. 模型

| 项 | 值 |
|---|---|
| Hailo-Ollama 名称 | `deepseek_r1_distill_qwen:1.5b` |
| 参数量 | 1.5B |
| 量化 | Q4_0 |
| HEF 大小 | 2,371,044,685 bytes |
| HEF SHA256 | `9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f` |
| 上下文长度 | 2048 |
| 模型库路径 | `/usr/share/hailo-ollama/models/blob/sha256_9c45...` |
| 下载 | `/api/pull` 成功，`verifying sha256 digest` 通过 |

拉取耗时约 3 分钟，下载速度约 12 MB/s。

---

## 3. 已通过

- `hailo-ollama` 服务启动，监听 `0.0.0.0:8000`
- `/api/version` 返回 `0.5.1`
- `/api/tags` 能看到 `deepseek_r1_distill_qwen:1.5b`
- `/hailo/v1/list` 列出可下载模型
- `/api/chat` 成功返回中文回答
- 首次加载 + 生成 64 tokens：约 10.6 秒
- 已加载状态下生成 32 tokens：约 5.98 秒
- 主机内存未见明显压力；模型运行在 H10 模组侧

API 请求示例：

```bash
curl http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek_r1_distill_qwen:1.5b",
    "messages": [{"role":"user","content":"用一句话介绍你自己"}],
    "stream": false,
    "options": {"num_predict": 64}
  }'
```

---

## 4. 观察

- DeepSeek-R1 是推理模型，会先输出推理/思考内容；`num_predict` 太小可能把最终答案截断。
- `/api/chat` 的响应只给了 `total_duration` 和 `eval_count`，没有单独的
  `load_duration` / `prompt_eval_duration`，所以 TTFT 和纯生成速度需要后续用
  其他方式测。
- 32 tokens 端到端约 5.98 秒，换算约 5.3 tokens/s；64 tokens 首次请求约
  10.6 秒，约 6 tokens/s。与官方表 7.59 TPS 同一量级，但不是严格 benchmark。
- 原生 Hailo-Ollama 和预构建 Docker 镜像两种方式均已验证。
- H10 模组 DRAM 未在系统 `free` 中单独显示，4GB/8GB 版本差异需要按官方表
  和实际模组确认。

---

## 5. 双模式镜像验证（2026-12-01）

| 项 | 值 |
|---|---|
| 镜像 | `deepseek_r1_1.5b:chat` |
| Image ID | `81f174657b6ea808d028f1c3080e7a8122583555ba006c9b1545f04e46c3a3fb` |
| 默认模式 | 交互式 Chat |
| 服务模式 | 镜像名后加 `serve` |

交互模式用管道输入测试：

```bash
printf '用一句话介绍你自己\n/exit\n' | docker run --rm -i \
  --name hailo-ollama-deepseek-test \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  deepseek_r1_1.5b:chat
```

结果：

- 进入 `Chat demo ready`，显示模型和 API 地址
- 首次请求加载模型，约 63 秒后返回推理过程和最终回答
- `/exit` 正常停止 CLI 和容器
- 返回内容包含 DeepSeek-R1 的思考前缀；这是推理模型的正常行为

`serve` 模式：

```bash
docker run -d --name hailo-ollama-deepseek \
  --privileged --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  deepseek_r1_1.5b:chat serve
```

验证：

- `/api/version` 返回 `0.5.1`
- `/api/tags` 识别到 `deepseek_r1_distill_qwen:1.5b`
- `/api/chat` 返回 32 tokens，设备耗时 5.99 秒，含加载总耗时 20.81 秒
- `done_reason: length`，说明 32 tokens 限制截断了推理内容
- 测试后已删除 DeepSeek 测试容器，并恢复 Qwen2 的 `serve` 服务

当前 `deepseek_r1_1.5b:chat` 只在板子本地构建，尚未推送到 GHCR。

---

## 6. 旧版 API 镜像验证（2026-11-27）

| 项 | 值 |
|---|---|
| 镜像 | `ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest` |
| Digest | `sha256:1db6afac7b0d459d8c36fa09f9adda3db9d4cd18f1170eabc704d0f55de71c69` |
| 镜像大小 | 187 MB |
| 容器 | `hailo-ollama`，`Up` |
| 模型卷 | `/usr/share/hailo-ollama/models/blob` |
| 设备 | `/dev/hailo0` |

已验证：

- 容器内 Hailo-Ollama 启动，监听 8000
- 容器识别到 `deepseek_r1_distill_qwen:1.5b`
- `/api/version` 返回 `0.5.1`
- `/api/tags` 返回 DeepSeek 模型
- `/api/chat` 生成 32 tokens，约 5.98 秒
- `docker restart hailo-ollama` 后 API 和模型列表恢复正常

启动命令：

```bash
sudo docker run -d \
  --name hailo-ollama \
  --privileged \
  --net=host \
  --device /dev/hailo0:/dev/hailo0 \
  -v /usr/share/hailo-ollama/models/blob:/usr/share/hailo-ollama/models/blob \
  ghcr.io/seeed-projects/recomputer-hailo10h-cv/deepseek_r1_1.5b:latest
```

---

## 7. 待验证

- [ ] 流式输出 `stream: true`
- [ ] 2048 上下文长对话
- [ ] 服务重启后模型是否自动可用
- [ ] 4GB H10 模组是否正常（官方表为 Yes）
- [ ] 同时运行 VLM/Whisper 的限制
- [ ] HailoRT/GenAI 5.5.0 下的新版 `deepseek-r1:1.5b` 模型
- [ ] 固定 systemd 服务与开机自启

---

## 8. 复现

```bash
# 检查环境
hailortcli fw-control identify
curl http://127.0.0.1:8000/api/version

# 启动并拉取
./start_hailo_ollama.sh

# 对话测试
python3 test_chat.py --prompt "用一句话介绍你自己" --tokens 64
```