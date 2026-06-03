# YOLO Track — ROS 2 Single-Camera Person Tracking & ReID

Real-time person detection, tracking, and re-identification using **YOLOv8 + DeepSort + STReID**, packaged as a **ROS 2 Humble** node. Runs on **NVIDIA Jetson Orin** with TensorRT acceleration.

## Features

- **YOLOv8** person detection with **TensorRT FP16/INT8** acceleration
- **DeepSort** multi-object tracking (without built-in embedder, uses ReID features)
- **STReID** (SpatioTemporal ReID) — hybrid cosine/euclidean distance matching with temporal gallery
- **Two input modes**: RealSense camera direct (SDK) or ROS image topic subscription
- **ROS 2 output**: Publishes annotated tracked image (`/tracked_image`) and JSON detections (`/detections`)
- **Built-in FPS profiler** — per-stage timing (YOLO / ReID / DeepSort / total) logged every 30 frames 

## Architecture

```
yolo_track/
├── config/params.yaml           # ROS 2 parameter file
├── launch/yolo_track.launch.py  # Launch file
├── yolo_track/
│   ├── yolo_track_node.py       # Main ROS 2 node
│   ├── reid/
│   │   ├── st_reid.py           # ReID engine
│   │   ├── utils.py             # Drawing utilities
│   │   └── feature_storage.py   # Save/load embeddings
│   ├── tracking/
│   │   └── realsense_camera.py  # Intel RealSense camera wrapper
│   └── weights/                 # Model files
├── package.xml / setup.py       # ROS 2 package metadata
└── test/                        # Ament linter tests
```

## Quick Start

### 1. Prerequisites

- ROS 2 Humble (on Ubuntu 22.04 / Jetson Orin)
- Python 3.10+
- NVIDIA GPU with TensorRT 10+ (for accelerated inference)

### 2. Install dependencies

```bash
pip install ultralytics deep_sort_realtime torchreid pyrealsense2
```

### 3. Build

```bash
cd ~/yolo_ros_ws
colcon build --packages-select yolo_track --symlink-install
source install/setup.bash
```

### 4. Run

**RealSense camera mode** (default):
```bash
ros2 launch yolo_track yolo_track.launch.py
```

**Topic mode** (subscribe to any camera topic):
```bash
ros2 run yolo_track yolo_track_node --ros-args \
  -p camera_mode:=topic \
  -p camera_topic:=/camera/image_raw \
  -p publish_tracked_image:=true
```

### 5. View results

```bash
# Annotated image
ros2 topic echo /tracked_image --once | xxd  # or use image_view:
ros2 run image_view image_view image:=/tracked_image

# Detection JSON
ros2 topic echo /detections
```

## Configuration

Edit `config/params.yaml` or pass via command line:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `camera_mode` | `realsense` | `realsense` or `topic` |
| `camera_serial` | `""` | RealSense serial number (empty = first found) |
| `width` / `height` | `320` / `240` | Capture resolution |
| `fps` | `30` | Target frame rate |
| `yolo_model` | `yolov8s.pt` | YOLO weight file |
| `imgsz` | `320` | YOLO inference resolution |
| `tensorrt` | `true` | Use TensorRT engine if available |
| `tensorrt_int8` | `true` | Use INT8 engine (vs FP16) |
| `reid_skip_frames` | `5` | Run ReID every N frames |
| `publish_skip` | `0` | Skip N frames between publishes |

## Performance (Jetson Orin)

| Config | YOLO | Total/frame | FPS |
|--------|------|-------------|-----|
| PyTorch (yolov8s, imgsz=320, FP16) | 27ms | 60ms | 10 |
| +TensorRT FP16 | 13ms | 35ms | 14.5 |
| +TensorRT INT8 | 11ms | 36ms | **20.5** |

> **Note:** The `.engine` files are generated from `.pt` using `model.export(format='engine', half=True/int8=True)`. They are platform-specific (Jetson Orin) and should be re-exported on other hardware.

## Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/tracked_image` | `sensor_msgs/Image` | BGR image with bounding boxes and IDs |
| `/detections` | `std_msgs/String` | JSON with PID, bbox, and person count |

## Model Files

Place models in `yolo_track/weights/`:

| File | Source | Size |
|------|--------|------|
| `yolov8s.pt` | [Ultralytics](https://github.com/ultralytics/assets/releases) | 22 MB |
| `osnet_x0_25_msmt17.pt` | [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) | 9 MB |
| `yolov8s.engine` | Generated (TensorRT FP16) | 24 MB |
| `yolov8s_int8.engine` | Generated (TensorRT INT8) | 13 MB |

To export TensorRT engines:
```python
from ultralytics import YOLO
model = YOLO("weights/yolov8s.pt")
model.export(format="engine", half=True, imgsz=320)       # FP16
model.export(format="engine", int8=True, imgsz=320)        # INT8
```
