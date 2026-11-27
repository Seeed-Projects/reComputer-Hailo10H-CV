# Model artifact

## `deepseek_r1_distill_qwen:1.5b` (Hailo-10H)

This resource does not commit the model HEF. Hailo-Ollama downloads it from the
official Hailo GenAI model library into:

```text
/usr/share/hailo-ollama/models/blob/sha256_9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f
```

- Hailo-Ollama name: `deepseek_r1_distill_qwen:1.5b`
- Size: `2,371,044,685` bytes
- SHA256: `9c4506dda44d0a1730d939d4049a3cbf72d5179a88762ca551363db087adb38f`
- Quantization: Q4_0
- Parameters: 1.5B
- Context length: 2048
- Runtime: HailoRT / Hailo GenAI Model Zoo 5.1.1

The manifest is installed at:

```text
/usr/share/hailo-ollama/models/manifests/deepseek_r1_distill_qwen/1.5b/manifest.json
```

Newer Hailo GenAI model zoo versions may publish the same model under the name
`deepseek-r1:1.5b`. Do not mix manifests or HEFs across runtime versions.

Do not copy this 2.2 GB blob into Git or a Docker image. Keep it in the
Hailo-Ollama model store or a mounted volume.