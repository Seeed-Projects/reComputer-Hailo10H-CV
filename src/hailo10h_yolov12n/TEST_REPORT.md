# Hailo-10H YOLOv12n 测试报告

**测试日期**：2026-11-23
**测试模块**：[src/hailo10h_yolov12n/](./)
**测试结论**：静态检查与合成后处理校验通过；实机验证待完成

## 1. 环境

| 项 | 值 |
|---|---|
| 开发主机 | Windows 11，Python 3.12，无 Hailo 设备 |
| 目标硬件 | reComputer CM5 / Raspberry Pi 5 + Hailo-10H |
| 容器 wheel | `hailort-5.1.1-cp313-cp313-linux_aarch64.whl` |
| HEF | `model/yolov12n.hef`，5,767,168 B，Model Zoo v5.4.0 |
| HEF SHA256 | `e3e891bab4466cca4c329c4ed8079dd0a493f810c7b6446f0a1b5df6cbaea21b` |

## 2. 已执行的检查

| 检查 | 方法 | 结果 |
|---|---|---|
| Python 语法 | `py_compile web_detection.py py_utils/hailo_executor.py py_utils/coco_utils.py` | 通过 |
| NMS 后处理 | 合成 object 数组与稠密 `(1,80,100,5)` 输出 | 通过：类别、框、阈值过滤正确 |
| HEF 大小/SHA | `sha256sum` | 通过 |
| Dockerfile CMD | 检查引用的 HEF 路径 | 通过：`model/yolov12n.hef` 存在 |

## 3. 待完成的实机验证

- [ ] HEF 能被板端 HailoRT 加载，打印真实的输入/输出 vstream。
- [ ] 单帧推理和视频分析能输出合理的 COCO 检测框。
- [ ] 记录推理 FPS、端到端 FPS 和内存占用。
- [ ] 确认 v5.4.0 HEF 与内置 HailoRT 5.1.1 的兼容性。

在完成上述项目之前，不得把本模块描述为“硬件验证通过”。
