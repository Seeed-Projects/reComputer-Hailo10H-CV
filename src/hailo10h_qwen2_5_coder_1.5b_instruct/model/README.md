# Model artifact

## `qwen2.5-coder:1.5b` (Hailo-10H)

This resource does not commit the model HEF. Hailo-Ollama downloads it from the
official Hailo GenAI model library into:

```text
/usr/share/hailo-ollama/models/blob/sha256_88aa7633ebe3385452430ae19f2b459b5a00791cab035576a3262a41ec1350f5
```

- Hailo-Ollama name: `qwen2.5-coder:1.5b`
- Size: `1,756,203,793` bytes
- Blob SHA256: `88aa7633ebe3385452430ae19f2b459b5a00791cab035576a3262a41ec1350f5`
- Quantization: A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0)
- Parameters: 1.5B
- Context length: 2048
- Runtime: HailoRT / Hailo GenAI Model Zoo 5.1.1

The manifest is installed at:

```text
/usr/share/hailo-ollama/models/manifests/qwen2.5-coder/1.5b/manifest.json
```

Do not copy the 1.64GB blob into Git or a Docker image. Keep it in the
Hailo-Ollama model store or a mounted volume.