import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

def generate_launch_description():
    # 1. Declare Launch Arguments (Single source of truth, no duplicate legacy arguments)
    write_video_arg = DeclareLaunchArgument(
        'write_video', default_value='true',
        description='Whether to write the debug projection visualization video locally'
    )
    
    video_output_path_arg = DeclareLaunchArgument(
        'video_output_path', default_value='./fused_deskewed_hud.mp4',
        description='Local output file path for the written video'
    )
    
    use_deskewing_arg = DeclareLaunchArgument(
        'use_deskewing', default_value='true',
        description='Whether to enable rolling-shutter LiDAR motion compensation (deskewing)'
    )

    roll_arg = DeclareLaunchArgument(
        'roll', default_value='0.0',
        description='Fine-tune roll correction for extrinsic rotation in degrees'
    )
    
    pitch_arg = DeclareLaunchArgument(
        'pitch', default_value='0.0',
        description='Fine-tune pitch correction for extrinsic rotation in degrees'
    )
    
    yaw_arg = DeclareLaunchArgument(
        'yaw', default_value='0.3',
        description='Fine-tune yaw correction for extrinsic rotation in degrees'
    )

    timeshift_arg = DeclareLaunchArgument(
        'timeshift', default_value='0.0',
        description='Temporal shift calibration between LiDAR and Camera clocks in milliseconds'
    )
    
    vio_latency_ms_arg = DeclareLaunchArgument(
        'vio_latency_ms', default_value='33.0',
        description='Tracking pose lookup delay latency in milliseconds'
    )
    
    max_depth_arg = DeclareLaunchArgument(
        'max_depth', default_value='20.0',
        description='Maximum depth limit to filter point cloud colormap rendering (meters)'
    )
    
    point_size_arg = DeclareLaunchArgument(
        'point_size', default_value='1',
        description='Base pixel radius size for projected colormapped points'
    )
    
    fallback_static_tf_arg = DeclareLaunchArgument(
        'fallback_static_tf', default_value='true',
        description='Inject dynamic static TFs into TF2 buffer if static tf node is missing'
    )
    
    video_fps_arg = DeclareLaunchArgument(
        'video_fps', default_value='10.0',
        description='Frame rate of the written output video'
    )
    
    camera_depth_clustering_tol_arg = DeclareLaunchArgument(
        'camera_depth_clustering_tol', default_value='0.6',
        description='Tolerance gap for 1D camera-only depth clustering in meters'
    )
    
    camera_depth_coherence_tol_arg = DeclareLaunchArgument(
        'camera_depth_coherence_tol', default_value='0.2',
        description='Max relative error percentage between LiDAR cluster depth and monocular expected depth (e.g. 0.2 is 20%)'
    )

    # Rosbag Playback Arguments
    use_bag_arg = DeclareLaunchArgument(
        'use_bag', default_value='false',
        description='If true, play a rosbag instead of live sensors'
    )
    
    bag_path_arg = DeclareLaunchArgument(
        'bag_path', default_value='',
        description='Path to the rosbag directory'
    )

    # 2. Composable Container (ENABLES ZERO-COPY IPC & MULTI-THREADED CALLBACKS WITH component_container_mt)
    container = ComposableNodeContainer(
        name='fusion_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            ComposableNode(
                package='lidar_camera_fusion',
                plugin='fs_fusion::LidarCameraFusionNode',
                name='lidar_camera_fusion',
                parameters=[{
                    'write_video': LaunchConfiguration('write_video'),
                    'video_output_path': LaunchConfiguration('video_output_path'),
                    'use_deskewing': LaunchConfiguration('use_deskewing'),
                    # Map the unified roll/pitch/yaw arguments to both legacy (*_adj) and new params in the node
                    'roll_adj': LaunchConfiguration('roll'),
                    'pitch_adj': LaunchConfiguration('pitch'),
                    'yaw_adj': LaunchConfiguration('yaw'),
                    'roll': LaunchConfiguration('roll'),
                    'pitch': LaunchConfiguration('pitch'),
                    'yaw': LaunchConfiguration('yaw'),
                    # Map timeshift to both timeshift_ms and timeshift to prevent C++ lookup mismatches
                    'timeshift_ms': LaunchConfiguration('timeshift'),
                    'timeshift': LaunchConfiguration('timeshift'),
                    'vio_latency_ms': LaunchConfiguration('vio_latency_ms'),
                    'max_depth': LaunchConfiguration('max_depth'),
                    'point_size': LaunchConfiguration('point_size'),
                    'fallback_static_tf': LaunchConfiguration('fallback_static_tf'),
                    'video_fps': LaunchConfiguration('video_fps'),
                    'camera_depth_clustering_tol': LaunchConfiguration('camera_depth_clustering_tol'),
                    'camera_depth_coherence_tol': LaunchConfiguration('camera_depth_coherence_tol'),
                    # Expose physical vehicle calibration matrices directly
                    'extrinsic_rotation': [0.999743, 0.0226629, 7.2829e-10, 8.06016e-10, -3.42052e-09, -1.0, -0.0226629, 0.999743, -3.43791e-09],
                    'extrinsic_translation': [0.0543494, -0.0235914, -0.0488917],
                }],
                extra_arguments=[{'use_intra_process_comms': True}]
            )
        ],
        output='screen'
    )

    # 3. Optional Rosbag Playback Process
    rosbag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', LaunchConfiguration('bag_path'), '--remap', '/tf_static:=/tf_static_bag'],
        condition=IfCondition(LaunchConfiguration('use_bag')),
        output='screen'
    )

    # 4. Compile and return LaunchDescription
    return LaunchDescription([
        write_video_arg,
        video_output_path_arg,
        use_deskewing_arg,
        roll_arg,
        pitch_arg,
        yaw_arg,
        timeshift_arg,
        vio_latency_ms_arg,
        max_depth_arg,
        point_size_arg,
        fallback_static_tf_arg,
        video_fps_arg,
        camera_depth_clustering_tol_arg,
        camera_depth_coherence_tol_arg,
        use_bag_arg,
        bag_path_arg,
        container,
        rosbag_play
    ])
