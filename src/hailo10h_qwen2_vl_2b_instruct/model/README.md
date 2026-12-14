# Qwen2-VL-2B-Instruct HEF

The compiled HEF is not stored in this repository.

| Item | Value |
| --- | --- |
| File | `qwen2-vl-2b-instruct.hef` |
| URL | https://dev-public.hailo.ai/v5.1.1/blob/Qwen2-VL-2B-Instruct.hef |
| Size | 2,344,333,123 bytes |
| SHA256 | `ae02a43fd4cf62ae3da4b6535cc0e2827c214635da34d4053914d9e70924a751` |
| Runtime | HailoRT 5.1.1 |
| Image input | 336x336 RGB |

Download:

```bash
curl -L --fail --retry 3 \
  -o model/qwen2-vl-2b-instruct.hef \
  https://dev-public.hailo.ai/v5.1.1/blob/Qwen2-VL-2B-Instruct.hef
```

Verify:

```bash
stat -c '%s' model/qwen2-vl-2b-instruct.hef
sha256sum model/qwen2-vl-2b-instruct.hef
```

The Docker entrypoint downloads the HEF automatically into `/models` and checks the byte count. Refer to the upstream [Qwen2-VL-2B-Instruct model card](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) for model license and usage terms.