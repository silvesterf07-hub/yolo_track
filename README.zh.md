# YOLO Track — ROS 2 单相机行人跟踪与重识别

基于 **YOLOv8 + DeepSort + STReID** 的实时行人检测、跟踪与重识别系统，封装为 **ROS 2 Humble** 节点，在 **NVIDIA Jetson Orin** 上通过 TensorRT 加速运行。

## 功能特性

- **YOLOv8** 行人检测 + **TensorRT FP16/INT8** 加速推理
- **DeepSort** 多目标跟踪（不使用内置特征提取器，改用 ReID 特征）
- **STReID**（时空重识别）— 余弦/欧氏混合距离匹配 + 时序特征库
- **两种输入模式**：RealSense 相机直连（SDK）或订阅 ROS 图像话题
- **ROS 2 输出**：发布带标注的跟踪图像（`/tracked_image`）和 JSON 检测结果（`/detections`）
- **内置性能分析器** — 每 30 帧输出各阶段耗时（YOLO / ReID / DeepSort / 总计）

## 项目结构

```
yolo_track/
├── config/params.yaml           # ROS 2 参数文件
├── launch/yolo_track.launch.py  # 启动文件
├── yolo_track/
│   ├── yolo_track_node.py       # 主 ROS 2 节点
│   ├── reid/
│   │   ├── st_reid.py           # 重识别引擎
│   │   ├── utils.py             # 绘图工具
│   │   └── feature_storage.py   # 特征保存/加载
│   ├── tracking/
│   │   └── realsense_camera.py  # Intel RealSense 相机封装
│   └── weights/                 # 模型文件目录
├── package.xml / setup.py       # ROS 2 包元数据
└── test/                        # Ament 测试
```

## 快速开始

### 1. 环境要求

- ROS 2 Humble（Ubuntu 22.04 / Jetson Orin）
- Python 3.10+
- NVIDIA GPU + TensorRT 10+（加速推理）

### 2. 安装依赖

```bash
pip install ultralytics deep_sort_realtime torchreid pyrealsense2
```

### 3. 编译

```bash
cd ~/yolo_ros_ws
colcon build --packages-select yolo_track --symlink-install
source install/setup.bash
```

### 4. 运行

**RealSense 相机模式**（默认）：
```bash
ros2 launch yolo_track yolo_track.launch.py
```

**话题模式**（订阅任意相机话题）：
```bash
ros2 run yolo_track yolo_track_node --ros-args \
  -p camera_mode:=topic \
  -p camera_topic:=/camera/image_raw \
  -p publish_tracked_image:=true
```

### 5. 查看结果

```bash
# 查看标注图像
ros2 run image_view image_view image:=/tracked_image

# 查看检测 JSON
ros2 topic echo /detections
```

## 参数配置

编辑 `config/params.yaml` 或通过命令行传入：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `camera_mode` | `realsense` | `realsense` 或 `topic` |
| `camera_serial` | `""` | RealSense 序列号（空=自动选择） |
| `width` / `height` | `320` / `240` | 采集分辨率 |
| `fps` | `30` | 目标帧率 |
| `yolo_model` | `yolov8s.pt` | YOLO 权重文件 |
| `imgsz` | `320` | YOLO 推理分辨率 |
| `tensorrt` | `true` | 启用 TensorRT 引擎 |
| `tensorrt_int8` | `true` | 使用 INT8 引擎（否则 FP16） |
| `reid_skip_frames` | `5` | 每 N 帧执行一次 ReID |
| `publish_skip` | `0` | 跳帧发布（0=每帧都发） |

## 性能表现（Jetson Orin）

| 配置 | YOLO 耗时 | 每帧总耗时 | FPS |
|------|-----------|-----------|-----|
| PyTorch (yolov8s, imgsz=320, FP16) | 27ms | 60ms | 10 |
| +TensorRT FP16 | 13ms | 35ms | 14.5 |
| +TensorRT INT8 | 11ms | 36ms | **20.5** |

> .engine 文件由 .pt 导出，与硬件平台绑定（Jetson Orin），更换硬件需重新导出。

## ROS 2 话题

| 话题 | 类型 | 说明 |
|------|------|------|
| `/tracked_image` | `sensor_msgs/Image` | BGR 图像，含检测框和 ID 标注 |
| `/detections` | `std_msgs/String` | JSON 格式：PID、边框坐标、人数 |

## 模型文件

模型文件放入 `yolo_track/weights/` 目录：

| 文件 | 来源 | 大小 |
|------|------|------|
| `yolov8s.pt` | [Ultralytics](https://github.com/ultralytics/assets/releases) | 22 MB |
| `osnet_x0_25_msmt17.pt` | [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) | 9 MB |
| `yolov8s.engine` | 导出生成 (TensorRT FP16) | 24 MB |
| `yolov8s_int8.engine` | 导出生成 (TensorRT INT8) | 13 MB |

导出 TensorRT 引擎：
```python
from ultralytics import YOLO
model = YOLO("weights/yolov8s.pt")
model.export(format="engine", half=True, imgsz=320)   # FP16
model.export(format="engine", int8=True, imgsz=320)    # INT8
```

## 说明

- `.pt` 和 `.engine` 等大文件已加入 `.gitignore`，不纳入版本控制
- `build/`、`install/`、`log/` 为 colcon 编译产物，同样被忽略
- 克隆仓库后需按上表手动获取模型文件
