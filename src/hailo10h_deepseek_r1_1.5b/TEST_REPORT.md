# DeepSeek-R1-Distill-Qwen-1.5B - Hailo-10H 测试报告

**测试日期**：2026-11-27  
**测试设备**：raspberrypi @ 192.168.3.78  
**测试结论**：官方 Hailo-Ollama 部署成功，模型可加载并通过 REST API 对话；长上下文、流式和 4GB 模组未验证。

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
| Docker | 未安装 |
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
- 当前板子没有 Docker，使用原生 `hailo-ollama`，不是 CV 模块的容器方式。
- H10 模组 DRAM 未在系统 `free` 中单独显示，4GB/8GB 版本差异需要按官方表
  和实际模组确认。

---

## 5. 待验证

- [ ] 流式输出 `stream: true`
- [ ] 2048 上下文长对话
- [ ] 服务重启后模型是否自动可用
- [ ] 4GB H10 模组是否正常（官方表为 Yes）
- [ ] 同时运行 VLM/Whisper 的限制
- [ ] HailoRT/GenAI 5.5.0 下的新版 `deepseek-r1:1.5b` 模型
- [ ] 固定 systemd 服务与开机自启

---

## 6. 复现

```bash
# 检查环境
hailortcli fw-control identify
curl http://127.0.0.1:8000/api/version

# 启动并拉取
./start_hailo_ollama.sh

# 对话测试
python3 test_chat.py --prompt "用一句话介绍你自己" --tokens 64
```