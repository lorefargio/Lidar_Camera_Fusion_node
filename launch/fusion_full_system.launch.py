"""LiDAR perception, camera perception (needs CUDA and TensorRT) and fusion in one process.

Accepts every argument of fusion_only.launch.py.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory('lidar_camera_fusion'), 'launch')
    return LaunchDescription([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(launch_dir, 'fusion_only.launch.py')),
        launch_arguments={'with_lidar': 'true', 'with_camera': 'true'}.items())])
