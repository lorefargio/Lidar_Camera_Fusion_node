import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

def generate_launch_description():
    # 1. Path definitions
    pkg_fusion = get_package_share_directory('lidar_camera_fusion_node')
    
    # 2. Launch Arguments
    use_bag_arg = DeclareLaunchArgument(
        'use_bag', default_value='false',
        description='If true, play a rosbag instead of live sensors')
    
    bag_path_arg = DeclareLaunchArgument(
        'bag_path', default_value='',
        description='Path to the rosbag directory')

    # 3. Calibration Parameters (ZED + Lidar Calibration Output)
    fusion_params = {
        'extrinsic_rotation': [0.999743, 0.0226629, 7.2829e-10, 8.06016e-10, -3.42052e-09, -1, -0.0226629, 0.999743, -3.43791e-09],
        'extrinsic_translation': [0.0498833, -0.10403, -0.0324321],
        'projection_offset_x': 0.0,
        'projection_offset_y': 0.0,
    }

    # 4. Composable Node Container (ENABLES ZERO-COPY IPC)
    container = ComposableNodeContainer(
        name='perception_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container',
        composable_node_descriptions=[
            # Fusion Node Component
            ComposableNode(
                package='lidar_camera_fusion_node',
                plugin='fs_fusion::LidarCameraFusionNode',
                name='fusion_node',
                parameters=[fusion_params],
                extra_arguments=[{'use_intra_process_comms': True}]
            ),
        ],
        output='screen',
    )

    # 5. Rosbag Playback (Optional)
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', LaunchConfiguration('bag_path')],
        condition=IfCondition(LaunchConfiguration('use_bag')),
        output='screen'
    )

    return LaunchDescription([
        use_bag_arg,
        bag_path_arg,
        container,
        rosbag_play
    ])
