import numpy as np
import pyrealsense2 as rs


class RealSenseCamera:
    def __init__(self, serial_number, width=640, height=480, fps=30):
        self.serial = serial_number
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.config = None
        self.align = None

    def start(self):
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_device(self.serial)
            self.config.enable_stream(
                rs.stream.color,
                self.width,
                self.height,
                rs.format.bgr8,
                self.fps
            )
            self.pipeline.start(self.config)
            print(f"Camera {self.serial} started successfully")
            return True
        except Exception as e:
            print(f"Failed to start camera {self.serial}: {e}")
            return False

    def get_frame(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=5000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                return None
            return np.asanyarray(color_frame.get_data())
        except Exception as e:
            print(f"Failed to get frame from camera {self.serial}: {e}")
            return None

    def stop(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
                print(f"Camera {self.serial} stopped")
            except Exception as e:
                print(f"Error stopping camera {self.serial}: {e}")
            finally:
                self.pipeline = None

    def is_opened(self):
        return self.pipeline is not None