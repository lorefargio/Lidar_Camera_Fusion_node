import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

def generate_launch_description():
    # =========================================================================
    # 1. LIDAR PERCEPTION NODE PARAMETERS
    # =========================================================================
    cl_algo_arg = DeclareLaunchArgument('clustering_algorithm', default_value='grid', description='LiDAR clustering: grid, euclidean, depth, dbscan, hdbscan, voxel')
    gr_type_arg = DeclareLaunchArgument('ground_remover_type', default_value='patchworkpp', description='LiDAR ground remover: bin_based, slope_based, patchworkpp')
    estimator_type_arg = DeclareLaunchArgument('estimator_type', default_value='rule_based')
    
    sensor_z_arg = DeclareLaunchArgument('sensor_z', default_value='-0.52', description='Lidar height from ground')
    max_range_arg = DeclareLaunchArgument('max_range', default_value='25.0', description='Max processing range')
    min_cluster_arg = DeclareLaunchArgument('min_cluster_size', default_value='2', description='Min points per cluster')
    max_cluster_arg = DeclareLaunchArgument('max_cluster_size', default_value='300', description='Max points per cluster')

    # Ground Remover (Patchwork++)
    pw_iter_arg = DeclareLaunchArgument('pw_num_iter', default_value='3')
    pw_dist_arg = DeclareLaunchArgument('pw_th_dist', default_value='0.02')
    pw_seeds_arg = DeclareLaunchArgument('pw_th_seeds', default_value='0.02')
    pw_dist_v_arg = DeclareLaunchArgument('pw_th_dist_v', default_value='0.1')
    pw_seeds_v_arg = DeclareLaunchArgument('pw_th_seeds_v', default_value='0.02')
    pw_min_r_arg = DeclareLaunchArgument('pw_min_range', default_value='0.5')
    pw_upright_arg = DeclareLaunchArgument('pw_uprightness_thr', default_value='0.707')
    pw_rnr_arg = DeclareLaunchArgument('pw_enable_RNR', default_value='true')
    pw_tgr_arg = DeclareLaunchArgument('pw_enable_TGR', default_value='true')

    # Grid clustering
    grid_res_arg = DeclareLaunchArgument('grid_resolution', default_value='0.12')

    # Estimation Rules (Strictness parameters)
    pca_lin_arg = DeclareLaunchArgument('pca_max_linearity', default_value='0.88')
    pca_plan_arg = DeclareLaunchArgument('pca_max_planarity', default_value='0.8')
    pca_scat_arg = DeclareLaunchArgument('pca_min_scatter', default_value='0.02')
    pca_vert_arg = DeclareLaunchArgument('pca_min_verticality', default_value='0.65')
    rule_min_h_arg = DeclareLaunchArgument('rule_min_height', default_value='0.10')
    rule_max_h_arg = DeclareLaunchArgument('rule_max_height', default_value='0.80')
    rule_min_w_arg = DeclareLaunchArgument('rule_base_min_width', default_value='0.10')
    rule_max_w_arg = DeclareLaunchArgument('rule_max_width', default_value='0.50')
    rule_decay_arg = DeclareLaunchArgument('rule_dynamic_width_decay', default_value='0.005')
    rule_pts_arg = DeclareLaunchArgument('rule_min_points_at_10m', default_value='5')
    rule_pts_cap_arg = DeclareLaunchArgument('rule_min_points_cap', default_value='60')
    rule_int_arg = DeclareLaunchArgument('rule_min_intensity', default_value='5.0')

    # Post processing
    merge_dist_arg = DeclareLaunchArgument('merge_dist', default_value='0.25')
    tracking_match_dist_arg = DeclareLaunchArgument('tracking_match_dist', default_value='0.45')
    
    # LiDAR Deskewing Specific
    imu_topic_arg = DeclareLaunchArgument('imu_topic', default_value='/zed/zed_node/imu/data')
    imu_frame_arg = DeclareLaunchArgument('imu_frame', default_value='zed_imu_link', description='IMU frame ID for deskewing lever arm')
    world_up_axis_arg = DeclareLaunchArgument('world_up_axis', default_value='y', description='World up-axis convention ("y" or "z")')
    imu_lowpass_cutoff_arg = DeclareLaunchArgument('imu_lowpass_cutoff', default_value='15.0', description='IMU raw accelerometer/gyro low-pass cutoff frequency in Hz')
    
    lidar_roll_deg_arg = DeclareLaunchArgument('lidar_roll_deg', default_value='-0.4', description='LiDAR node roll extrinsic calibration offset in degrees')
    lidar_pitch_deg_arg = DeclareLaunchArgument('lidar_pitch_deg', default_value='0.0', description='LiDAR node pitch extrinsic calibration offset in degrees')
    lidar_yaw_deg_arg = DeclareLaunchArgument('lidar_yaw_deg', default_value='0.0', description='LiDAR node yaw extrinsic calibration offset in degrees')
    
    use_vox_filt_arg = DeclareLaunchArgument('use_voxel_filter', default_value='false')
    vox_size_arg = DeclareLaunchArgument('voxel_size', default_value='0.02')
    log_dir_arg = DeclareLaunchArgument('log_dir', default_value='log_profiler/')
    log_clusters_arg = DeclareLaunchArgument('log_clusters', default_value='false')
    log_all_clusters_arg = DeclareLaunchArgument('log_all_clusters', default_value='false')
    debug_freq_arg = DeclareLaunchArgument('debug_pub_freq', default_value='50')
    debug_arg = DeclareLaunchArgument('debug', default_value='false', description='Toggle debug visualization topics')

    # =========================================================================
    # 2. LIDAR-CAMERA FUSION NODE PARAMETERS
    # =========================================================================
    write_video_arg = DeclareLaunchArgument('write_video', default_value='false')
    video_output_path_arg = DeclareLaunchArgument('video_output_path', default_value='./fused_deskewed_hud.mp4')
    use_deskewing_arg = DeclareLaunchArgument('use_deskewing', default_value='true', description='Enable motion compensation')
    
    fusion_roll_arg = DeclareLaunchArgument('fusion_roll', default_value='-0.4', description='Fusion node roll extrinsic calibration offset in degrees')
    fusion_pitch_arg = DeclareLaunchArgument('fusion_pitch', default_value='0.0', description='Fusion node pitch extrinsic calibration offset in degrees')
    fusion_yaw_arg = DeclareLaunchArgument('fusion_yaw', default_value='0.3', description='Fusion node yaw extrinsic calibration offset in degrees')
    
    timeshift_arg = DeclareLaunchArgument('timeshift', default_value='0.0', description='LiDAR-Camera timeline synchronization offset in ms')
    vio_latency_ms_arg = DeclareLaunchArgument('vio_latency_ms', default_value='33.0')
    max_depth_arg = DeclareLaunchArgument('max_depth', default_value='20.0')
    point_size_arg = DeclareLaunchArgument('point_size', default_value='1')
    fallback_static_tf_arg = DeclareLaunchArgument('fallback_static_tf', default_value='true')
    video_fps_arg = DeclareLaunchArgument('video_fps', default_value='10.0')

    camera_depth_clustering_tol_arg = DeclareLaunchArgument(
        'camera_depth_clustering_tol', default_value='0.6',
        description='Tolerance gap for 1D camera-only depth clustering in meters'
    )
    
    camera_depth_coherence_tol_arg = DeclareLaunchArgument(
        'camera_depth_coherence_tol', default_value='0.2',
        description='Max relative error percentage between LiDAR cluster depth and monocular expected depth (e.g. 0.2 is 20%)'
    )

    # =========================================================================
    # 3. COMPOSABLE ZERO-COPY CONTAINER
    # =========================================================================
    container = ComposableNodeContainer(
        name='fs_perception_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[
            # A. LiDAR Perception Component
            ComposableNode(
                package='lidar_perception',
                plugin='lidar_perception::PerceptionNode',
                name='lidar_perception_node',
                parameters=[{
                    'clustering_algorithm': LaunchConfiguration('clustering_algorithm'),
                    'ground_remover_type': LaunchConfiguration('ground_remover_type'),
                    'estimator_type': LaunchConfiguration('estimator_type'),
                    'sensor_z': LaunchConfiguration('sensor_z'),
                    'max_range': LaunchConfiguration('max_range'),
                    'min_cluster_size': LaunchConfiguration('min_cluster_size'),
                    'max_cluster_size': LaunchConfiguration('max_cluster_size'),
                    'pw_num_iter': LaunchConfiguration('pw_num_iter'),
                    'pw_th_dist': LaunchConfiguration('pw_th_dist'),
                    'pw_th_seeds': LaunchConfiguration('pw_th_seeds'),
                    'pw_th_dist_v': LaunchConfiguration('pw_th_dist_v'),
                    'pw_th_seeds_v': LaunchConfiguration('pw_th_seeds_v'),
                    'pw_min_range': LaunchConfiguration('pw_min_range'),
                    'pw_uprightness_thr': LaunchConfiguration('pw_uprightness_thr'),
                    'pw_enable_RNR': LaunchConfiguration('pw_enable_RNR'),
                    'pw_enable_TGR': LaunchConfiguration('pw_enable_TGR'),
                    'grid_resolution': LaunchConfiguration('grid_resolution'),
                    'pca_max_linearity': LaunchConfiguration('pca_max_linearity'),
                    'pca_max_planarity': LaunchConfiguration('pca_max_planarity'),
                    'pca_min_scatter': LaunchConfiguration('pca_min_scatter'),
                    'pca_min_verticality': LaunchConfiguration('pca_min_verticality'),
                    'rule_min_height': LaunchConfiguration('rule_min_height'),
                    'rule_max_height': LaunchConfiguration('rule_max_height'),
                    'rule_base_min_width': LaunchConfiguration('rule_base_min_width'),
                    'rule_max_width': LaunchConfiguration('rule_max_width'),
                    'rule_dynamic_width_decay': LaunchConfiguration('rule_dynamic_width_decay'),
                    'rule_min_points_at_10m': LaunchConfiguration('rule_min_points_at_10m'),
                    'rule_min_points_cap': LaunchConfiguration('rule_min_points_cap'),
                    'rule_min_intensity': LaunchConfiguration('rule_min_intensity'),
                    'merge_dist': LaunchConfiguration('merge_dist'),
                    'tracking_match_dist': LaunchConfiguration('tracking_match_dist'),
                    'use_deskewing': LaunchConfiguration('use_deskewing'),
                    'imu_topic': LaunchConfiguration('imu_topic'),
                    'imu_frame': LaunchConfiguration('imu_frame'),
                    'world_up_axis': LaunchConfiguration('world_up_axis'),
                    'imu_lowpass_cutoff': LaunchConfiguration('imu_lowpass_cutoff'),
                    'roll_deg': LaunchConfiguration('lidar_roll_deg'),
                    'pitch_deg': LaunchConfiguration('lidar_pitch_deg'),
                    'yaw_deg': LaunchConfiguration('lidar_yaw_deg'),
                    'use_voxel_filter': LaunchConfiguration('use_voxel_filter'),
                    'voxel_size': LaunchConfiguration('voxel_size'),
                    'log_dir': LaunchConfiguration('log_dir'),
                    'log_clusters': LaunchConfiguration('log_clusters'),
                    'log_all_clusters': LaunchConfiguration('log_all_clusters'),
                    'debug_pub_freq': LaunchConfiguration('debug_pub_freq'),
                    'debug': LaunchConfiguration('debug'),
                    'extrinsic_rotation': [0.999743, 0.0226629, 7.2829e-10, 8.06016e-10, -3.42052e-09, -1.0, -0.0226629, 0.999743, -3.43791e-09],
                    'extrinsic_translation': [0.0543494, -0.0235914, -0.0488917],
                }],
                extra_arguments=[{'use_intra_process_comms': True}]
            ),
            # B. Lidar-Camera Fusion Component
            ComposableNode(
                package='lidar_camera_fusion',
                plugin='fs_fusion::LidarCameraFusionNode',
                name='lidar_camera_fusion',
                parameters=[{
                    'write_video': LaunchConfiguration('write_video'),
                    'video_output_path': LaunchConfiguration('video_output_path'),
                    'use_deskewing': LaunchConfiguration('use_deskewing'),
                    'roll_adj': LaunchConfiguration('fusion_roll'),
                    'pitch_adj': LaunchConfiguration('fusion_pitch'),
                    'yaw_adj': LaunchConfiguration('fusion_yaw'),
                    'roll': LaunchConfiguration('fusion_roll'),
                    'pitch': LaunchConfiguration('fusion_pitch'),
                    'yaw': LaunchConfiguration('fusion_yaw'),
                    'timeshift_ms': LaunchConfiguration('timeshift'),
                    'timeshift': LaunchConfiguration('timeshift'),
                    'vio_latency_ms': LaunchConfiguration('vio_latency_ms'),
                    'max_depth': LaunchConfiguration('max_depth'),
                    'point_size': LaunchConfiguration('point_size'),
                    'fallback_static_tf': LaunchConfiguration('fallback_static_tf'),
                    'video_fps': LaunchConfiguration('video_fps'),
                    'camera_depth_clustering_tol': LaunchConfiguration('camera_depth_clustering_tol'),
                    'camera_depth_coherence_tol': LaunchConfiguration('camera_depth_coherence_tol'),
                    'extrinsic_rotation': [0.999743, 0.0226629, 7.2829e-10, 8.06016e-10, -3.42052e-09, -1.0, -0.0226629, 0.999743, -3.43791e-09],
                    'extrinsic_translation': [0.0543494, -0.0235914, -0.0488917],
                }],
                extra_arguments=[{'use_intra_process_comms': True}]
            )
        ],
        output='screen'
    )



    return LaunchDescription([
        cl_algo_arg,
        gr_type_arg,
        estimator_type_arg,
        sensor_z_arg,
        max_range_arg,
        min_cluster_arg,
        max_cluster_arg,
        pw_iter_arg,
        pw_dist_arg,
        pw_seeds_arg,
        pw_dist_v_arg,
        pw_seeds_v_arg,
        pw_min_r_arg,
        pw_upright_arg,
        pw_rnr_arg,
        pw_tgr_arg,
        grid_res_arg,
        pca_lin_arg,
        pca_plan_arg,
        pca_scat_arg,
        pca_vert_arg,
        rule_min_h_arg,
        rule_max_h_arg,
        rule_min_w_arg,
        rule_max_w_arg,
        rule_decay_arg,
        rule_pts_arg,
        rule_pts_cap_arg,
        rule_int_arg,
        merge_dist_arg,
        tracking_match_dist_arg,
        imu_topic_arg,
        imu_frame_arg,
        world_up_axis_arg,
        imu_lowpass_cutoff_arg,
        lidar_roll_deg_arg,
        lidar_pitch_deg_arg,
        lidar_yaw_deg_arg,
        use_vox_filt_arg,
        vox_size_arg,
        log_dir_arg,
        log_clusters_arg,
        log_all_clusters_arg,
        debug_freq_arg,
        debug_arg,
        write_video_arg,
        video_output_path_arg,
        use_deskewing_arg,
        fusion_roll_arg,
        fusion_pitch_arg,
        fusion_yaw_arg,
        timeshift_arg,
        vio_latency_ms_arg,
        max_depth_arg,
        point_size_arg,
        fallback_static_tf_arg,
        video_fps_arg,
        camera_depth_clustering_tol_arg,
        camera_depth_coherence_tol_arg,
        container
    ])
