# Model artifact

## `qwen2.5-instruct:1.5b` (Hailo-10H)

This resource does not commit the model HEF. Hailo-Ollama downloads it from the
official Hailo GenAI model library into:

```text
/usr/share/hailo-ollama/models/blob/sha256_5310176848638505fbc28add04ba60c97abe345cdb0ec7e3b8ffaa4b0a8c65dd
```

- Hailo-Ollama name: `qwen2.5-instruct:1.5b`
- Size: `2,359,716,464` bytes
- Blob SHA256: `5310176848638505fbc28add04ba60c97abe345cdb0ec7e3b8ffaa4b0a8c65dd`
- Quantization: A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0)
- Parameters: 1.5B
- Context length: 2048
- Runtime: HailoRT / Hailo GenAI Model Zoo 5.1.1

The manifest is installed at:

```text
/usr/share/hailo-ollama/models/manifests/qwen2.5-instruct/1.5b/manifest.json
```

Do not copy the 2.2GB blob into Git or a Docker image. Keep it in the
Hailo-Ollama model store or a mounted volume.