from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
import os


def generate_launch_description():
    pkg_dir = os.path.join(os.path.dirname(__file__), '..')

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(pkg_dir, 'config', 'params.yaml'),
            description='Path to YAML parameter file',
        ),
        DeclareLaunchArgument(
            'camera_mode',
            default_value='realsense',
            description='Camera mode: realsense or topic',
        ),
        Node(
            package='yolo_track',
            executable='yolo_track_node',
            name='yolo_track_node',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
            emulate_tty=True,
        ),
    ])
