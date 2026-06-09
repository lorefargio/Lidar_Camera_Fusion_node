#include "lidar_camera_fusion_node.hpp"
#include <rclcpp_components/register_node_macro.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/segmentation/extract_clusters.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <map>
#include <thread>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "==================================================");
    RCLCPP_INFO(this->get_logger(), " FS LIDAR-CAMERA FUSION NODE (PRODUCTION C++)");
    RCLCPP_INFO(this->get_logger(), " - Sync: Async Cache-Lookup Architecture");
    RCLCPP_INFO(this->get_logger(), " - HUD: Neon G-G Diagram + Big Orange geometric filter");
    RCLCPP_INFO(this->get_logger(), "==================================================");

    // Declare ROS 2 Parameters
    this->declare_parameter<std::vector<double>>("extrinsic_rotation", {
        0.999743, 0.0226629, 7.2829e-10,
        8.06016e-10, -3.42052e-09, -1.0,
        -0.0226629, 0.999743, -3.43791e-09
    });
    this->declare_parameter<std::vector<double>>("extrinsic_translation", {0.0543494, -0.0235914, -0.0488917});
    this->declare_parameter<double>("roll_adj", 0.0);
    this->declare_parameter<double>("pitch_adj", 0.0);
    this->declare_parameter<double>("yaw_adj", 0.0);
    this->declare_parameter<double>("roll", 0.0);
    this->declare_parameter<double>("pitch", 0.0);
    this->declare_parameter<double>("yaw", 0.0);
    this->declare_parameter<double>("timeshift_ms", 0.0);
    this->declare_parameter<double>("timeshift", 0.0);
    this->declare_parameter<double>("vio_latency_ms", 33.0);
    this->declare_parameter<double>("max_depth", 20.0);
    this->declare_parameter<int>("point_size", 1);
    this->declare_parameter<bool>("write_video", false);
    this->declare_parameter<std::string>("video_output_path", "fused_deskewed_hud.mp4");
    this->declare_parameter<bool>("use_deskewing", true);
    this->declare_parameter<bool>("fallback_static_tf", true);
    this->declare_parameter<double>("video_fps", 10.0);

    // Retrieve Parameters
    auto rot = this->get_parameter("extrinsic_rotation").as_double_array();
    auto trans = this->get_parameter("extrinsic_translation").as_double_array();
    
    double r_val = this->get_parameter("roll_adj").as_double();
    roll_adj_ = (r_val != 0.0) ? r_val : this->get_parameter("roll").as_double();

    double p_val = this->get_parameter("pitch_adj").as_double();
    pitch_adj_ = (p_val != 0.0) ? p_val : this->get_parameter("pitch").as_double();

    double y_val = this->get_parameter("yaw_adj").as_double();
    yaw_adj_ = (y_val != 0.0) ? y_val : this->get_parameter("yaw").as_double();

    double ts_val = this->get_parameter("timeshift_ms").as_double();
    timeshift_ms_ = (ts_val != 0.0) ? ts_val : this->get_parameter("timeshift").as_double();

    vio_latency_ms_ = this->get_parameter("vio_latency_ms").as_double();
    max_depth_ = this->get_parameter("max_depth").as_double();
    point_size_ = this->get_parameter("point_size").as_int();
    write_video_ = this->get_parameter("write_video").as_bool();
    video_output_path_ = this->get_parameter("video_output_path").as_string();
    use_deskewing_ = this->get_parameter("use_deskewing").as_bool();
    fallback_static_tf_ = this->get_parameter("fallback_static_tf").as_bool();
    video_fps_ = this->get_parameter("video_fps").as_double();

    // 1. Initialize Modular Components
    clock_aligner_ = std::make_unique<ClockAligner>();
    data_cache_ = std::make_unique<DataCache>();
    tf_manager_ = std::make_unique<TransformManager>(
        this->get_clock(),
        rot,
        trans,
        roll_adj_,
        pitch_adj_,
        yaw_adj_
    );
    fusion_engine_ = std::make_unique<FusionEngine>();
    visualizer_hud_ = std::make_unique<VisualizerHUD>(
        this->get_logger(),
        write_video_,
        video_output_path_,
        video_fps_,
        point_size_,
        max_depth_
    );

    // Dynamic Static TF Injection fallback
    if (fallback_static_tf_) {
        tf_manager_->injectStaticTFs(this->get_clock()->now());
    }

    auto qos_driver = rclcpp::SensorDataQoS().keep_last(10);
    auto qos_sensor = rclcpp::SensorDataQoS().keep_last(10);

    // Custom reliable QoS matching the bag's offered QoS for camera and detection streams to prevent drops
    auto qos_reliable = rclcpp::QoS(rclcpp::KeepLast(30)).reliable().durability_volatile();

    // Primary driver subscription — obstacles is the master topic (10Hz)
    lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/perception/obstacles", qos_driver,
        std::bind(&LidarCameraFusionNode::lidarObstaclesCallback, this, std::placeholders::_1));

    // Cache subscriptions — large queue to buffer during heavy processing
    camera_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/perception/camera_mask_canvas", qos_reliable,
        std::bind(&LidarCameraFusionNode::cameraMaskCallback, this, std::placeholders::_1));

    detection_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
        "/perception/detections", qos_reliable,
        std::bind(&LidarCameraFusionNode::detectionCallback, this, std::placeholders::_1));

    // Regular Subscribers for Caching
    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/zed/zed_node/rgb/color/rect/camera_info", qos_reliable,
        std::bind(&LidarCameraFusionNode::cameraInfoCallback, this, std::placeholders::_1));

    raw_image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/zed/zed_node/rgb/color/rect/image", qos_reliable,
        std::bind(&LidarCameraFusionNode::rawImageCallback, this, std::placeholders::_1));

    obstacles_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/perception/cone_points", qos_sensor,
        std::bind(&LidarCameraFusionNode::conePointsCallback, this, std::placeholders::_1));

    // Publishers
    fused_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/colored_cones", qos_sensor);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/fusion/markers", qos_sensor);
    debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/fusion/debug_projection", qos_sensor);
}

LidarCameraFusionNode::~LidarCameraFusionNode() {
    // Explicitly shut down visualizer first to stop worker threads cleanly
    if (visualizer_hud_) {
        visualizer_hud_->shutdown();
    }

    if (!latency_history_.empty()) {
        double sum = 0.0;
        for (double t : latency_history_) sum += t;
        double mean = sum / latency_history_.size();
        
        double variance = 0.0;
        for (double t : latency_history_) variance += (t - mean) * (t - mean);
        double std_dev = std::sqrt(variance / latency_history_.size());
        
        std::vector<double> sorted_latencies = latency_history_;
        std::sort(sorted_latencies.begin(), sorted_latencies.end());
        int idx_99 = static_cast<int>(0.99 * sorted_latencies.size());
        double p99 = sorted_latencies[std::min(idx_99, static_cast<int>(sorted_latencies.size() - 1))];
        
        RCLCPP_INFO(this->get_logger(), 
            "\n================== FINAL PERFORMANCE PROFILE SUMMARY (%zu Scans) ==================\n"
            "  - Mean Loop Latency : %6.2f ms\n"
            "  - Std Deviation     : %6.2f ms\n"
            "  - 99th Percentile   : %6.2f ms\n"
            "==================================================================================",
            latency_history_.size(), mean, std_dev, p99);
    }

    RCLCPP_INFO(this->get_logger(),
        "\n=================== MESSAGE PROCESSING STATISTICS ===================\n"
        "  - /perception/obstacles (LiDAR master) received : %zu\n"
        "  - /perception/cone_points (LiDAR detail) received : %zu\n"
        "  - Raw images (/zed/...) received/cached          : %zu\n"
        "  - Camera masks received/cached                   : %zu\n"
        "  - YOLO detections received/cached               : %zu\n"
        "  - Total frames successfully fused & processed    : %zu\n"
        "=====================================================================",
        count_obstacles_received_, count_cone_points_received_,
        count_raw_images_received_, count_camera_masks_received_,
        count_detections_received_, count_frames_processed_);
}

void LidarCameraFusionNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (camera_info_received_) return;
    for (int i = 0; i < 12; ++i) P_rect_(i / 4, i % 4) = msg->p[i];
    camera_info_received_ = true;
    RCLCPP_INFO(this->get_logger(), "Camera intrinsics mapped successfully from CameraInfo.");
}

void LidarCameraFusionNode::rawImageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg) {
    count_raw_images_received_++;
    camera_width_ = msg->width;
    camera_height_ = msg->height;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    data_cache_->addRawImage(ts, msg);
}

void LidarCameraFusionNode::conePointsCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    count_cone_points_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    data_cache_->addConePoints(ts, msg);

    // If we have a pending obstacles message, check if its timestamp matches the newly arrived detail points
    if (pending_obstacles_msg_) {
        uint64_t t_pending = pending_obstacles_msg_->header.stamp.sec * 1000000000ULL + pending_obstacles_msg_->header.stamp.nanosec;
        if (std::abs(static_cast<int64_t>(ts) - static_cast<int64_t>(t_pending)) <= 10000000LL) { // 10 ms tolerance
            int64_t timeshift_ns = static_cast<int64_t>(timeshift_ms_ * 1e6);
            uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(t_pending) + timeshift_ns);

            sensor_msgs::msg::Image::ConstSharedPtr matched_mask = data_cache_->matchCameraMask(t_lidar_aligned, 500000000LL);
            vision_msgs::msg::Detection2DArray::ConstSharedPtr matched_det = data_cache_->matchDetection(t_lidar_aligned, 500000000LL);

            if (matched_mask && matched_det) {
                fusionCallback(pending_obstacles_msg_, matched_mask, matched_det);
            }
            pending_obstacles_msg_ = nullptr;
        }
    }
}

void LidarCameraFusionNode::cameraMaskCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg) {
    count_camera_masks_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    data_cache_->addCameraMask(ts, msg);
}

void LidarCameraFusionNode::detectionCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr msg) {
    count_detections_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    data_cache_->addDetection(ts, msg);
}

void LidarCameraFusionNode::lidarObstaclesCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    count_obstacles_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;

    // Deduplication step to discard raw message duplicates instantly
    if (ts == last_lidar_cone_ts_) {
        RCLCPP_DEBUG(this->get_logger(), "Duplicate /obstacles ts %.6f — dropped at source.", ts / 1e9);
        return;
    }
    last_lidar_cone_ts_ = ts;

    int64_t timeshift_ns = static_cast<int64_t>(timeshift_ms_ * 1e6);
    uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(ts) + timeshift_ns);

    sensor_msgs::msg::Image::ConstSharedPtr matched_mask = data_cache_->matchCameraMask(t_lidar_aligned, 500000000LL);
    vision_msgs::msg::Detection2DArray::ConstSharedPtr matched_det = data_cache_->matchDetection(t_lidar_aligned, 500000000LL);

    if (!matched_mask || !matched_det) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "Synchronized camera mask/detections missing from cache (Temporal match window: 500ms). Skipping frame...");
        return;
    }

    // Try to match detail points immediately
    auto cone_points_msg = data_cache_->matchConePoints(ts);
    if (cone_points_msg) {
        fusionCallback(msg, matched_mask, matched_det);
        pending_obstacles_msg_ = nullptr;
    } else {
        // Cache this obstacles message and wait for the detail points callback to trigger the fusion
        pending_obstacles_msg_ = msg;
    }
}

void LidarCameraFusionNode::fusionCallback(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg) {

    // Stop OpenCV calculations completely if no visualization or debug publishing is active
    const bool do_render = write_video_ || (debug_pub_->get_subscription_count() > 0);
    auto start_time = std::chrono::high_resolution_clock::now();

    if (!camera_info_received_) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Waiting for CameraInfo matrix...");
        return;
    }

    uint64_t t_lidar_ns = lidar_msg->header.stamp.sec * 1000000000ULL + lidar_msg->header.stamp.nanosec;
    uint64_t t_cam_ns   = camera_msg->header.stamp.sec * 1000000000ULL + camera_msg->header.stamp.nanosec;

    uint64_t t_lidar_aligned_ts = t_lidar_ns;
    int64_t timeshift_ns_val = static_cast<int64_t>(timeshift_ms_ * 1e6);
    uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(t_lidar_aligned_ts) + timeshift_ns_val);

    static constexpr int64_t kMatchWindowNs = 500000000LL; // 500 ms tolerance
    sensor_msgs::msg::Image::ConstSharedPtr       raw_img_msg    = nullptr;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr cone_points_msg  = nullptr;

    uint64_t t_ref = t_lidar_aligned;
    int64_t match_window = kMatchWindowNs;

    raw_img_msg = data_cache_->matchRawImage(t_ref, match_window);
    cone_points_msg = data_cache_->matchConePoints(t_lidar_aligned_ts);

    bool process_render = do_render;
    if (raw_img_msg) {
        uint64_t raw_img_ts = raw_img_msg->header.stamp.sec * 1000000000ULL + raw_img_msg->header.stamp.nanosec;
        if (raw_img_ts == last_matched_raw_img_ts_) {
            process_render = false;
        } else {
            last_matched_raw_img_ts_ = raw_img_ts;
        }
    }

    if (!cone_points_msg) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Cone points scan missing from cache. Skipping...");
        return;
    }

    if (process_render && !raw_img_msg) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "No raw camera frame within match window of LiDAR ts (%.6f s). Skipping render — fused cloud still published.",
            t_lidar_aligned / 1e9);
    }

    // Static TF injection
    if (fallback_static_tf_) {
        tf_manager_->injectStaticTFs(lidar_msg->header.stamp, lidar_msg->header.frame_id);
    }

    // Look up dynamic extrinsic transform to compensate for ego-motion during inter-sensor asynchrony
    std::string camera_frame = camera_msg->header.frame_id;
    if (camera_frame.empty()) {
        camera_frame = "zed_left_camera_frame_optical";
    }
    std::string lidar_frame = lidar_msg->header.frame_id;
    if (lidar_frame.empty()) {
        lidar_frame = "hesai_40";
    }

    // Compensate camera timestamp for visual-inertial odometry (VIO) latency
    int64_t vio_latency_ns = static_cast<int64_t>(vio_latency_ms_ * 1e6);
    rclcpp::Time camera_time_compensated(static_cast<int64_t>(t_cam_ns + vio_latency_ns));

    Eigen::Matrix4d T_lidar_to_camera_opt_dynamic = tf_manager_->lookupTransformDynamic(
        camera_frame,
        lidar_frame,
        camera_time_compensated,
        lidar_msg->header.stamp,
        this->get_logger()
    );

    // All LiDAR points are pre-deskewed at source (lidar_perception)
    Eigen::Vector3d imu_accel = Eigen::Vector3d::Zero();

    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_scan(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*lidar_msg, *deskewed_scan);

    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_cones(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*cone_points_msg, *deskewed_cones);

    int w_frame = static_cast<int>(camera_width_);
    int h_frame = static_cast<int>(camera_height_);

    cv::Mat debug_frame;
    cv::Mat mask_canvas;
    cv::Mat z_buffer;
    bool render_ok = true;

    // Load debug images only when rendering HUD is active
    if (process_render && raw_img_msg) {
        cv_bridge::CvImagePtr cv_img_ptr;
        try {
            cv_img_ptr = cv_bridge::toCvCopy(*raw_img_msg, "bgr8");
            debug_frame = cv_img_ptr->image;
            h_frame = debug_frame.rows;
            w_frame = debug_frame.cols;
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "CvBridge BGR conversion: %s", e.what());
            render_ok = false;
        }

        cv_bridge::CvImageConstPtr cv_mask_ptr;
        try {
            cv_mask_ptr = cv_bridge::toCvShare(camera_msg, "mono8");
            mask_canvas = cv_mask_ptr->image;
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "CvBridge mono8 conversion: %s", e.what());
            render_ok = false;
        }
    }

    // ─── Group Points by Cone ID (stored in intensity) ───────────────────────
    std::vector<pcl::PointIndices> cluster_indices;
    {
        std::map<int, pcl::PointIndices> cluster_map;
        int n_pts = static_cast<int>(deskewed_cones->points.size());
        for (int i = 0; i < n_pts; ++i) {
            int cone_id = static_cast<int>(std::round(deskewed_cones->points[i].intensity));
            if (cone_id > 0) {
                cluster_map[cone_id].indices.push_back(i);
            }
        }
        
        cluster_indices.reserve(cluster_map.size());
        for (auto const& [cone_id, indices] : cluster_map) {
            if (indices.indices.size() >= 3) {
                cluster_indices.push_back(indices);
            }
        }
    }

    // ─── Dual-Layer Fusion consensus classification ──────────────────────────
    std::vector<ConeDetection> final_detections;
    int out_of_fov_count = 0;

    for (const auto& indices : cluster_indices) {
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*deskewed_cones, indices, centroid);

        Eigen::Vector4d p_cent(centroid[0], centroid[1], centroid[2], 1.0);
        Eigen::Vector4d p_cam_cent = T_lidar_to_camera_opt_dynamic * p_cent;

        bool in_fov = (p_cam_cent[2] >= 0.1);
        if (in_fov) {
            Eigen::Vector3d p_2d = P_rect_ * p_cam_cent;
            int u = static_cast<int>(p_2d[0] / p_2d[2]);
            int v = static_cast<int>(p_2d[1] / p_2d[2]);
            if (u < 0 || u >= w_frame || v < 0 || v >= h_frame) in_fov = false;
        }

        if (!in_fov) { 
            out_of_fov_count++; 
            continue; 
        }

        // Run consensus voting with integrated Big Orange geometric filter and logger passing
        uint8_t class_id = fusion_engine_->classifyCluster(
            deskewed_cones, camera_msg, detection_msg, indices.indices,
            T_lidar_to_camera_opt_dynamic, P_rect_, w_frame, h_frame, this->get_logger()
        );

        if (class_id > 0) {
            ConeDetection det;
            det.x = centroid[0]; 
            det.y = centroid[1]; 
            det.z = centroid[2];
            det.class_id   = class_id;
            det.confidence = 1.0f;
            final_detections.push_back(det);
        }
    }

    // ─── Connected Components Depth Estimation & Filtering ──────────────────
    std::vector<ConeDetection> camera_only_cones;
    std::map<uint8_t, int> cam_cone_counts;
    
    // Construct the list of all LiDAR-detected cones (from deskewed_cones clusters)
    std::vector<ConeDetection> all_lidar_cones;
    all_lidar_cones.reserve(cluster_indices.size());
    for (const auto& indices : cluster_indices) {
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*deskewed_cones, indices, centroid);
        ConeDetection det;
        det.x = centroid[0]; 
        det.y = centroid[1]; 
        det.z = centroid[2];
        det.class_id   = 0; // Class doesn't matter for exclusion check
        det.confidence = 1.0f;
        all_lidar_cones.push_back(det);
    }

    // Pass all_lidar_cones to estimateCameraOnlyConeDepths so any connected components corresponding 
    // to a LiDAR-detected cone are excluded from camera-only depth estimation/counts
    fusion_engine_->estimateCameraOnlyConeDepths(
        camera_msg,
        deskewed_scan,
        T_lidar_to_camera_opt_dynamic,
        P_rect_,
        w_frame,
        h_frame,
        max_depth_,
        all_lidar_cones, // All LiDAR-detected cones passed to exclude from camera-only search
        z_buffer,
        camera_only_cones,
        cam_cone_counts
    );

    int cam_blue = cam_cone_counts[1];
    int cam_fallen = cam_cone_counts[2];
    int cam_orange = cam_cone_counts[3];
    int cam_big_orange = cam_cone_counts[4];
    int cam_yellow = cam_cone_counts[5];

    // ─── Visual HUD Rendering (VisualizerHUD) ────────────────────────────────
    if (process_render && render_ok && !debug_frame.empty() && !mask_canvas.empty()) {
        visualizer_hud_->renderHUD(
            debug_frame,
            mask_canvas,
            deskewed_scan,
            deskewed_cones,
            final_detections,
            T_lidar_to_camera_opt_dynamic,
            P_rect_,
            imu_accel,
            z_buffer
        );
    }

    // ─── Asynchronous Video Streaming ────────────────────────────────────────
    if (process_render && write_video_ && render_ok && !debug_frame.empty()) {
        visualizer_hud_->queueFrame(debug_frame);
    }

    // ─── Publish Colored Cones PointCloud ────────────────────────────────────
    pcl::PointCloud<pcl::PointXYZI> out_cloud;
    out_cloud.reserve(final_detections.size());
    for (const auto& det : final_detections) {
        pcl::PointXYZI p;
        p.x = det.x; 
        p.y = det.y; 
        p.z = det.z;
        p.intensity = static_cast<float>(det.class_id);
        out_cloud.push_back(p);
    }
    auto out_msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    pcl::toROSMsg(out_cloud, *out_msg);
    out_msg->header = lidar_msg->header;
    fused_pub_->publish(std::move(out_msg));

    // ─── Publish RViz Markers ────────────────────────────────────────────────
    publishMarkers(final_detections, lidar_msg->header);

    // ─── Publish Projection Debug Image Topic ────────────────────────────────
    if (process_render && render_ok && !debug_frame.empty() && raw_img_msg) {
        debug_pub_->publish(
            *cv_bridge::CvImage(raw_img_msg->header, "bgr8", debug_frame)
             .toImageMsg());
    }

    // ─── Profiles & Diagnostics ──────────────────────────────────────────────
    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    latency_history_.push_back(elapsed_ms);
    count_frames_processed_++;

    int blue_c=0, fallen_c=0, orange_c=0, big_orange_c=0, yellow_c=0;
    for (const auto& det : final_detections) {
        switch (det.class_id) {
            case 1: blue_c++;       break;
            case 2: fallen_c++;     break;
            case 3: orange_c++;     break;
            case 4: big_orange_c++; break;
            case 5: yellow_c++;     break;
        }
    }

    int total_cam = cam_blue + cam_fallen + cam_orange + cam_big_orange + cam_yellow;
    int cones_in_fov = static_cast<int>(cluster_indices.size()) - out_of_fov_count;
    RCLCPP_INFO(this->get_logger(),
        "CAM [%d cones: B%d Y%d O%d BO%d F%d] | "
        "FUSED [%zu: B%d Y%d O%d BO%d F%d] | "
        "%.2f ms | coni in fov : %d , coni totali %zu",
        total_cam, cam_blue, cam_yellow, cam_orange, cam_big_orange, cam_fallen,
        final_detections.size(), blue_c, yellow_c, orange_c, big_orange_c, fallen_c,
        elapsed_ms, cones_in_fov, cluster_indices.size());
}

void LidarCameraFusionNode::publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header) {
    auto markers = std::make_unique<visualization_msgs::msg::MarkerArray>();
    int id = 0;
    for (const auto& det : detections) {
        visualization_msgs::msg::Marker m;
        m.header = header; 
        m.ns = "fused_cones"; 
        m.id = id++;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = det.x; 
        m.pose.position.y = det.y; 
        m.pose.position.z = det.z;
        m.scale.x = 0.2; 
        m.scale.y = 0.2; 
        m.scale.z = 0.35;
        m.color.a = 1.0;
        
        switch (det.class_id) {
            case 1: 
                m.color.b = 1.0; 
                break; // Blue
            case 2: 
                m.color.r = 0.5; m.color.g = 0.5; m.color.b = 0.5; 
                break; // Fallen (Gray)
            case 3: 
                m.color.r = 1.0; m.color.g = 0.5; 
                break; // Orange
            case 4: 
                m.color.r = 1.0; 
                break; // Big Orange
            case 5: 
                m.color.r = 1.0; m.color.g = 1.0; 
                break; // Yellow
            default: 
                m.color.r = 0.5; m.color.g = 0.5; m.color.b = 0.5; 
                break;
        }
        markers->markers.push_back(m);
    }
    
    // Publish a deletion marker to clear previous indicators
    visualization_msgs::msg::Marker del;
    del.header = header; 
    del.ns = "fused_cones"; 
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    markers->markers.insert(markers->markers.begin(), del);
    
    marker_pub_->publish(std::move(markers));
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
