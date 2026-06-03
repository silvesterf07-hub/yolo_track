import os
import json
import time
import threading

import cv2
import torch
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

from .reid.st_reid import STReID
from .reid.utils import draw_person_box
from .tracking.realsense_camera import RealSenseCamera


def cv2_to_imgmsg(cv_image, encoding='bgr8', frame_id='camera'):
    msg = Image()
    msg.height = cv_image.shape[0]
    msg.width = cv_image.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = cv_image.shape[1] * cv_image.shape[2] if len(cv_image.shape) == 3 else cv_image.shape[1]
    msg.data = cv_image.tobytes()
    return msg


def imgmsg_to_cv2(msg):
    if msg.encoding == 'bgr8':
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
    elif msg.encoding == 'rgb8':
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif msg.encoding == 'mono8':
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
    else:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")
    return img


class FPSTimer:
    def __init__(self, window=30):
        self.window = window
        self.t_start = time.time()
        self.count = 0
        self.fps = 0.0
        self.times = {}
        self.stage_start_times = {}

    def tick(self):
        self.count += 1
        if self.count >= self.window:
            elapsed = time.time() - self.t_start
            self.fps = self.count / elapsed
            self.count = 0
            self.t_start = time.time()

    def stage_start(self, name):
        self.stage_start_times[name] = time.time()

    def stage_end(self, name):
        if name in self.stage_start_times:
            elapsed = time.time() - self.stage_start_times[name]
            if name not in self.times:
                self.times[name] = []
            self.times[name].append(elapsed)

    def report(self):
        parts = []
        for name, vals in self.times.items():
            if vals:
                avg = sum(vals[-self.window:]) / min(len(vals), self.window)
                parts.append(f"{name}={avg*1000:.0f}ms")
        if self.fps > 0:
            return f"FPS={self.fps:.1f} | " + " | ".join(parts)
        return " | ".join(parts)


class YoloTrackNode(Node):
    def __init__(self):
        super().__init__('yolo_track_node')

        self._declare_params()
        params = self._get_params()

        self.reid_skip_counter = 0
        self.last_assignments = []
        self.last_bboxes = []
        self.last_embeddings = None
        self.fps_timer = FPSTimer()

        self._init_reid(params)
        self._init_yolo(params)
        self._init_tracker(params)

        self.tracked_image_pub = self.create_publisher(Image, 'tracked_image', 10)
        self.detections_pub = self.create_publisher(String, 'detections', 10)

        camera_mode = params['camera_mode']
        if camera_mode == 'realsense':
            self._init_realsense(params)
        elif camera_mode == 'topic':
            self._init_topic_mode(params)
        else:
            self.get_logger().error(f"Unknown camera_mode: {camera_mode}")
            raise RuntimeError(f"Unknown camera_mode: {camera_mode}")

        is_trt = getattr(self, 'yolo_engine_path', None) is not None
        self.get_logger().info(
            f"YoloTrackNode started | mode={camera_mode} | "
            f"yolo={'TensorRT' if is_trt else os.path.basename(params['yolo_model'])} | "
            f"reid={os.path.basename(params['reid_model'])} | "
            f"imgsz={params['imgsz']} | half={params['half']} | "
            f"reid_skip={params['reid_skip_frames']}"
        )
        if is_trt:
            self.get_logger().info(
                f"TensorRT accel enabled | int8={params['tensorrt_int8']}"
            )

    def _declare_params(self):
        self.declare_parameter('camera_mode', 'realsense')
        self.declare_parameter('camera_serial', '')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('width', 320)
        self.declare_parameter('height', 240)
        self.declare_parameter('fps', 30)

        default_weights = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'weights'
        )
        self.declare_parameter('model_dir', default_weights)
        self.declare_parameter('yolo_model', 'yolov8s.pt')
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')
        self.declare_parameter('reid_num_classes', 751)

        self.declare_parameter('confidence_threshold', 0.7)
        self.declare_parameter('imgsz', 320)
        self.declare_parameter('half', True)
        self.declare_parameter('tensorrt', True)
        self.declare_parameter('tensorrt_int8', False)

        self.declare_parameter('max_age', 30)
        self.declare_parameter('n_init', 2)
        self.declare_parameter('max_cosine_distance', 0.4)
        self.declare_parameter('nn_budget', 50)

        self.declare_parameter('reid_alpha', 0.3)
        self.declare_parameter('reid_threshold', 0.75)
        self.declare_parameter('reid_temporal_frames', 3)
        self.declare_parameter('reid_max_gallery_size', 100)
        self.declare_parameter('reid_height', 256)
        self.declare_parameter('reid_width', 128)
        self.declare_parameter('reid_skip_frames', 5)

        self.declare_parameter('publish_tracked_image', True)
        self.declare_parameter('publish_detections', True)
        self.declare_parameter('publish_skip', 0)
        self.publish_counter = 0

    def _get_params(self):
        p = {}
        for name in ['camera_mode', 'camera_serial', 'camera_topic',
                      'width', 'height', 'fps',
                      'model_dir', 'yolo_model', 'reid_model', 'reid_num_classes',
                      'confidence_threshold', 'imgsz', 'half',
                      'tensorrt', 'tensorrt_int8',
                      'max_age', 'n_init', 'max_cosine_distance', 'nn_budget',
                      'reid_alpha', 'reid_threshold', 'reid_temporal_frames',
                      'reid_max_gallery_size', 'reid_height', 'reid_width',
                      'reid_skip_frames',
                      'publish_tracked_image', 'publish_detections',
                      'publish_skip']:
            p[name] = self.get_parameter(name).value
        return p

    def _resolve_model_path(self, model_dir, model_name):
        if os.path.isabs(model_name):
            return model_name
        path = os.path.join(model_dir, model_name)
        if os.path.exists(path):
            return path
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', model_name)
        return alt if os.path.exists(alt) else path

    def _init_reid(self, params):
        model_dir = params['model_dir']
        reid_config = {
            'alpha': params['reid_alpha'],
            'threshold': params['reid_threshold'],
            'temporal_frames': params['reid_temporal_frames'],
            'max_gallery_size': params['reid_max_gallery_size'],
            'height': params['reid_height'],
            'width': params['reid_width'],
            'norm_mean': [0.485, 0.456, 0.406],
            'norm_std': [0.229, 0.224, 0.225],
            'skip_frames': params['reid_skip_frames'],
        }
        use_cuda = torch.cuda.is_available()
        reid_model_path = self._resolve_model_path(model_dir, params['reid_model'])
        models_config = {
            'reid_gpu': reid_model_path,
            'reid_cpu': reid_model_path,
            'reid_num_classes': params['reid_num_classes'],
        }
        config = {'reid': reid_config, 'models': models_config}
        self.st_reid = STReID(config)

    def _init_yolo(self, params):
        model_dir = params['model_dir']
        model_name = params['yolo_model']
        use_trt = params['tensorrt']
        trt_int8 = params['tensorrt_int8']

        self.yolo_engine_path = None
        base, ext = os.path.splitext(model_name)
        if use_trt or ext == '.engine':
            engine_name = f"{base}_int8.engine" if trt_int8 else f"{base}.engine"
            engine_path = self._resolve_model_path(model_dir, engine_name)
            if os.path.exists(engine_path):
                model_path = engine_path
                self.yolo_engine_path = model_path
                self.get_logger().info(f"Using TensorRT engine: {model_path}")
            else:
                model_path = self._resolve_model_path(model_dir, model_name)
                self.get_logger().warning(
                    f"TensorRT engine not found at {engine_path}, falling back to {model_path}"
                )
        else:
            model_path = self._resolve_model_path(model_dir, model_name)

        self.get_logger().info(f"Loading YOLO model: {model_path}")
        self.yolo = YOLO(model_path)

        if self.yolo_engine_path is None and torch.cuda.is_available():
            self.yolo.model.to(self.st_reid.device)
            if params['half']:
                self.yolo.model.half()

        self.yolo.classes = [0]
        self.conf_threshold = params['confidence_threshold']
        self.imgsz = params['imgsz']

    def _init_tracker(self, params):
        self.tracker = DeepSort(
            max_age=params['max_age'],
            n_init=params['n_init'],
            max_cosine_distance=params['max_cosine_distance'],
            nn_budget=params['nn_budget'],
            embedder=None,
        )
        self.reid_skip = params['reid_skip_frames']

    def _init_realsense(self, params):
        self.camera = RealSenseCamera(
            params['camera_serial'],
            params['width'],
            params['height'],
            params['fps'],
        )
        if not self.camera.start():
            self.get_logger().error("Failed to start RealSense camera")
            raise RuntimeError("Camera start failed")
        self.get_logger().info("RealSense camera started")
        period = 1.0 / params['fps']
        self.timer = self.create_timer(period, self._timer_callback)
        self.cam_lock = threading.Lock()

    def _init_topic_mode(self, params):
        self.camera_topic = params['camera_topic']
        self.sub = self.create_subscription(
            Image, self.camera_topic, self._image_callback, 10
        )
        self.latest_frame = None
        self.frame_lock = threading.Lock()
        period = 1.0 / params['fps']
        self.timer = self.create_timer(period, self._timer_callback)

    def _image_callback(self, msg):
        try:
            frame = imgmsg_to_cv2(msg)
            with self.frame_lock:
                self.latest_frame = frame
        except Exception as e:
            self.get_logger().error(f"Image callback error: {e}")

    def _timer_callback(self):
        if hasattr(self, 'cam_lock'):
            with self.cam_lock:
                frame = self.camera.get_frame()
        elif hasattr(self, 'frame_lock'):
            with self.frame_lock:
                frame = self.latest_frame
                self.latest_frame = None
        else:
            return

        if frame is None:
            return

        self.fps_timer.stage_start('total')
        processed, detections = self._process_frame(frame)
        self.fps_timer.stage_end('total')
        self._publish_results(processed, detections)
        self.fps_timer.tick()

        if self.fps_timer.count == 0 and self.fps_timer.fps > 0:
            self.get_logger().info(
                f"Perf: {self.fps_timer.report()} | tracked={len(self.st_reid.tracked_persons)}"
            )

    def _process_frame(self, frame):
        self.fps_timer.stage_start('yolo')
        results = self.yolo(frame, verbose=False, imgsz=self.imgsz)
        self.fps_timer.stage_end('yolo')
        result = results[0]

        raw_detections = []
        for box in result.boxes:
            if box.conf.item() > self.conf_threshold and int(box.cls.item()) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
                raw_detections.append((
                    [x1, y1, x2 - x1, y2 - y1],
                    box.conf.item(),
                    None,
                ))

        fh, fw = frame.shape[:2]
        valid_detections = []
        crops = []
        for det in raw_detections:
            x, y, w, h = det[0]
            l = max(0, x)
            t = max(0, y)
            r = min(fw, x + w)
            b = min(fh, y + h)
            if (r - l) > 10 and (b - t) > 10:
                crop = frame[t:b, l:r]
                if crop.size > 0:
                    valid_detections.append((det[0], det[1], 'person'))
                    crops.append(crop)

        self.reid_skip_counter += 1
        run_reid = (
            self.reid_skip_counter % self.reid_skip == 0
            or len(self.last_bboxes) != len(valid_detections)
        )

        self.fps_timer.stage_start('reid_feat')
        if crops:
            if run_reid:
                embeddings = self.st_reid.extract_features(crops)
                self.last_embeddings = embeddings
            else:
                embeddings = self.last_embeddings
                if embeddings is None or len(embeddings) != len(crops):
                    embeddings = self.st_reid.extract_features(crops)
                    self.last_embeddings = embeddings
        else:
            embeddings = []
        self.fps_timer.stage_end('reid_feat')

        self.fps_timer.stage_start('deepsort')
        if crops:
            tracks = self.tracker.update_tracks(
                valid_detections, embeds=embeddings, frame=frame
            )
        else:
            tracks = self.tracker.update_tracks([], embeds=[], frame=frame)
        self.fps_timer.stage_end('deepsort')

        bboxes = []
        crops_for_match = []
        for trk in tracks:
            if trk.is_confirmed() and trk.time_since_update <= 1:
                l, t, r, b = map(int, trk.to_ltrb())
                l = max(0, l)
                t = max(0, t)
                r = min(fw, r)
                b = min(fh, b)
                if (r - l) > 10 and (b - t) > 10:
                    crop = frame[t:b, l:r]
                    if crop.size > 0:
                        bboxes.append((l, t, r, b))
                        crops_for_match.append(crop)

        self.fps_timer.stage_start('reid_match')
        if crops_for_match and run_reid:
            feats = self.st_reid.extract_features(crops_for_match)
            assignments = self.st_reid.match_batch(feats)
            self.last_assignments = assignments
            self.last_bboxes = bboxes
        elif crops_for_match:
            if len(self.last_bboxes) == len(bboxes):
                assignments = self.last_assignments
            else:
                feats = self.st_reid.extract_features(crops_for_match)
                assignments = self.st_reid.match_batch(feats)
                self.last_assignments = assignments
                self.last_bboxes = bboxes
        else:
            assignments = []
        self.fps_timer.stage_end('reid_match')

        detections_list = []
        for idx, (bbox, pid) in enumerate(zip(bboxes, assignments)):
            try:
                person_data = self.st_reid.tracked_persons[pid]
                frame = draw_person_box(frame, bbox, pid, person_data)
                detections_list.append({
                    'pid': pid,
                    'bbox': [int(x) for x in bbox],
                })
            except KeyError:
                continue

        return frame, detections_list

    def _publish_results(self, frame, detections):
        publish_skip = self.get_parameter('publish_skip').value
        self.publish_counter += 1
        if publish_skip > 0 and self.publish_counter % (publish_skip + 1) != 0:
            return

        if self.get_parameter('publish_tracked_image').value:
            try:
                msg = cv2_to_imgmsg(frame, 'bgr8')
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = 'camera'
                self.tracked_image_pub.publish(msg)
            except Exception as e:
                self.get_logger().error(f"Publish image error: {e}")

        if self.get_parameter('publish_detections').value:
            info = {
                'stamp': self.get_clock().now().to_msg().sec,
                'num_persons': len(self.st_reid.tracked_persons),
                'detections': detections,
            }
            msg = String(data=json.dumps(info))
            self.detections_pub.publish(msg)

    def destroy_node(self):
        if hasattr(self, 'camera'):
            with self.cam_lock:
                self.camera.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YoloTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
