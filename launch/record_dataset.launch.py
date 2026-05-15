import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # --- 1. ARGUMENTS ---
    input_bag_arg = DeclareLaunchArgument(
        'input_bag',
        description='Path to the input rosbag (containing /lidar_points and camera topics)'
    )
    output_bag_arg = DeclareLaunchArgument(
        'output_bag',
        default_value='perception_output_dataset',
        description='Name of the output rosbag'
    )

    # --- 2. CAMERA PERCEPTION NODE ---
    # Note: Using publish_debug=True to get the debug_mask_canvas requested by user
    camera_node = Node(
        package='camera_perception',
        executable='perception_node',
        name='zed_perception_node',
        output='screen',
        parameters=[{
            'publish_debug': True,
            'use_cuda_kernels': True,
            'conf_threshold': 0.7,
        }]
    )

    # --- 3. LIDAR PERCEPTION NODE ---
    lidar_node = Node(
        package='lidar_perception',
        executable='perception_node',
        name='lidar_perception_node',
        output='screen',
        parameters=[{
            'bag_path': LaunchConfiguration('input_bag'),
            'clustering_algorithm': 'grid',
            'ground_remover_type': 'patchworkpp',
            'use_deskewing': False,
            'max_range': 25.0
        }]
    )

    # --- 4. ROSBAG PLAY ---
    # We use a slight delay or just start it. The nodes will wait for topics.
    play_bag = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', LaunchConfiguration('input_bag')],
        output='screen'
    )

    # --- 5. ROSBAG RECORD ---
    # User requested:
    # Camera: everything except debug_image -> camera_mask_canvas, debug_mask_canvas, detections
    # Lidar: /cones, /cones_vis, cone_points
    record_bag = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'record',
            '/perception/camera_mask_canvas',
            '/perception/debug_mask_canvas',
            '/perception/detections',
            '/perception/cones',
            '/perception/cones_vis',
            '/perception/cone_points',
            '-o', LaunchConfiguration('output_bag')
        ],
        output='screen'
    )

    return LaunchDescription([
        input_bag_arg,
        output_bag_arg,
        camera_node,
        lidar_node,
        # Start recording and playing with a small delay to ensure nodes are ready
        TimerAction(
            period=2.0,
            actions=[record_bag, play_bag]
        )
    ])
