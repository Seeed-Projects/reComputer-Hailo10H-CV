# HailoRT Python wheel directory

The module ships `hailort-5.1.1-cp313-cp313-linux_aarch64.whl`; the Dockerfile
installs whatever it finds matching `hailort-*.whl`. Keep the wheel version
aligned with the host driver and firmware reported by
`hailortcli fw-control identify`.

If you replace the wheel, use the Python 3.13 (`cp313`) build for `aarch64`;
the Hailo-10H Dockerfile is based on `python:3.13-slim`.

## Bare-metal install (no Docker)

```bash
pip install hailort-packages/hailort-*.whl
```