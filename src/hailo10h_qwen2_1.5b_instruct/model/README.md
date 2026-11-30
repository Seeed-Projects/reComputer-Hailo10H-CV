# Model artifact

## `qwen2:1.5b` (Hailo-10H)

This resource does not commit the model HEF. Hailo-Ollama downloads it from the
official Hailo GenAI model library into:

```text
/usr/share/hailo-ollama/models/blob/sha256_ab056548c60945cdf4fb30ca43fc7aeed2b9ffc751ad8d4c201dc4c4ab31e86a
```

- Hailo-Ollama name: `qwen2:1.5b`
- Size: `1,678,182,931` bytes
- Blob SHA256: `ab056548c60945cdf4fb30ca43fc7aeed2b9ffc751ad8d4c201dc4c4ab31e86a`
- Quantization: A8W4 (4-bit weights, 8-bit activations; Hailo-Ollama label Q4_0)
- Parameters: 1.5B
- Context length: 2048
- Runtime: HailoRT / Hailo GenAI Model Zoo 5.1.1

The manifest is installed at:

```text
/usr/share/hailo-ollama/models/manifests/qwen2/1.5b/manifest.json
```

Do not copy the 1.56GB blob into Git or a Docker image. Keep it in the
Hailo-Ollama model store or a mounted volume.