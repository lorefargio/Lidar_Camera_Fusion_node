#include "lidar_camera_fusion_node.hpp"
#include <rclcpp_components/register_node_macro.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <cv_bridge/cv_bridge.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <map>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "==================================================");
    RCLCPP_INFO(this->get_logger(), " FS LIDAR-CAMERA FUSION NODE (PRODUCTION C++)");
    RCLCPP_INFO(this->get_logger(), " - Sync: Async Cache-Lookup Architecture (Facade)");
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
    this->declare_parameter<double>("camera_depth_clustering_tol", 0.6);
    this->declare_parameter<double>("camera_depth_coherence_tol", 0.2);

    // Retrieve Parameters
    auto rot = this->get_parameter("extrinsic_rotation").as_double_array();
    auto trans = this->get_parameter("extrinsic_translation").as_double_array();
    
    double r_val = this->get_parameter("roll_adj").as_double();
    config_.roll_adj = (r_val != 0.0) ? r_val : this->get_parameter("roll").as_double();

    double p_val = this->get_parameter("pitch_adj").as_double();
    config_.pitch_adj = (p_val != 0.0) ? p_val : this->get_parameter("pitch").as_double();

    double y_val = this->get_parameter("yaw_adj").as_double();
    config_.yaw_adj = (y_val != 0.0) ? y_val : this->get_parameter("yaw").as_double();

    double ts_val = this->get_parameter("timeshift_ms").as_double();
    config_.timeshift_ms = (ts_val != 0.0) ? ts_val : this->get_parameter("timeshift").as_double();

    config_.vio_latency_ms = this->get_parameter("vio_latency_ms").as_double();
    config_.max_depth = this->get_parameter("max_depth").as_double();
    config_.point_size = this->get_parameter("point_size").as_int();
    config_.write_video = this->get_parameter("write_video").as_bool();
    config_.video_output_path = this->get_parameter("video_output_path").as_string();
    config_.use_deskewing = this->get_parameter("use_deskewing").as_bool();
    config_.fallback_static_tf = this->get_parameter("fallback_static_tf").as_bool();
    config_.video_fps = this->get_parameter("video_fps").as_double();
    config_.camera_depth_clustering_tol = this->get_parameter("camera_depth_clustering_tol").as_double();
    config_.camera_depth_coherence_tol = this->get_parameter("camera_depth_coherence_tol").as_double();

    // 1. Initialize Pipeline Facade
    pipeline_ = std::make_unique<FusionPipeline>(
        config_,
        rot,
        trans,
        this->get_logger(),
        this->get_clock()
    );

    auto qos_driver = rclcpp::SensorDataQoS().keep_last(10);
    auto qos_sensor = rclcpp::SensorDataQoS().keep_last(10);
    auto qos_reliable = rclcpp::QoS(rclcpp::KeepLast(30)).reliable().durability_volatile();

    // Subscribers
    lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/perception/obstacles", qos_driver,
        std::bind(&LidarCameraFusionNode::lidarObstaclesCallback, this, std::placeholders::_1));

    camera_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/perception/camera_mask_canvas", qos_reliable,
        std::bind(&LidarCameraFusionNode::cameraMaskCallback, this, std::placeholders::_1));

    detection_sub_ = this->create_subscription<vision_msgs::msg::Detection2DArray>(
        "/perception/detections", qos_reliable,
        std::bind(&LidarCameraFusionNode::detectionCallback, this, std::placeholders::_1));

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
    if (pipeline_) {
        pipeline_->shutdown();
    }

    if (!latency_history_.empty()) {
        // Exclude the first 5 startup frames (outliers caused by lazy memory allocation and VideoWriter initialization)
        std::vector<double> steady_state_latencies;
        if (latency_history_.size() > 10) {
            steady_state_latencies.assign(latency_history_.begin() + 5, latency_history_.end());
        } else {
            steady_state_latencies = latency_history_;
        }

        double sum = 0.0;
        for (double t : steady_state_latencies) sum += t;
        double mean = sum / steady_state_latencies.size();
        
        double variance = 0.0;
        for (double t : steady_state_latencies) variance += (t - mean) * (t - mean);
        double std_dev = std::sqrt(variance / steady_state_latencies.size());
        
        std::vector<double> sorted_latencies = steady_state_latencies;
        std::sort(sorted_latencies.begin(), sorted_latencies.end());
        int idx_99 = static_cast<int>(0.99 * sorted_latencies.size());
        double p99 = sorted_latencies[std::min(idx_99, static_cast<int>(sorted_latencies.size() - 1))];
        
        RCLCPP_INFO(this->get_logger(), 
            "\n================== FINAL PERFORMANCE PROFILE SUMMARY (%zu Scans) ==================\n"
            "  - Mean Loop Latency : %6.2f ms\n"
            "  - Std Deviation     : %6.2f ms\n"
            "  - 99th Percentile   : %6.2f ms\n"
            "==================================================================================",
            steady_state_latencies.size(), mean, std_dev, p99);
    }

    if (!fov_fused_ratio_history_.empty()) {
        double sum_ratio = 0.0;
        for (double r : fov_fused_ratio_history_) {
            sum_ratio += r;
        }
        double mean_ratio = sum_ratio / fov_fused_ratio_history_.size();

        std::vector<double> sorted_ratios = fov_fused_ratio_history_;
        std::sort(sorted_ratios.begin(), sorted_ratios.end());
        
        int idx_10 = static_cast<int>(0.10 * sorted_ratios.size());
        double p10 = sorted_ratios[std::min(idx_10, static_cast<int>(sorted_ratios.size() - 1))];

        int idx_50 = static_cast<int>(0.50 * sorted_ratios.size());
        double p50 = sorted_ratios[std::min(idx_50, static_cast<int>(sorted_ratios.size() - 1))];

        // Enhanced ratios (including camera-only reconstructed cones)
        double sum_enhanced = 0.0;
        for (double r : enhanced_fov_fused_ratio_history_) {
            sum_enhanced += r;
        }
        double mean_enhanced = sum_enhanced / enhanced_fov_fused_ratio_history_.size();

        std::vector<double> sorted_enhanced = enhanced_fov_fused_ratio_history_;
        std::sort(sorted_enhanced.begin(), sorted_enhanced.end());
        
        int idx_10_e = static_cast<int>(0.10 * sorted_enhanced.size());
        double p10_e = sorted_enhanced[std::min(idx_10_e, static_cast<int>(sorted_enhanced.size() - 1))];

        int idx_50_e = static_cast<int>(0.50 * sorted_enhanced.size());
        double p50_e = sorted_enhanced[std::min(idx_50_e, static_cast<int>(sorted_enhanced.size() - 1))];

        RCLCPP_INFO(this->get_logger(),
            "\n=================== FOV FUSED RATIO STATISTICS (THESIS REPORT) ===================\n"
            "  - Total Scans Evaluated      : %zu\n"
            "  - Mean Fused Ratio           : %6.2f %%  -->  Enhanced (with Cam-Only): %6.2f %%\n"
            "  - 10th Percentile (P10)      : %6.2f %%  -->  Enhanced (with Cam-Only): %6.2f %%\n"
            "  - 50th Percentile (P50/Med)  : %6.2f %%  -->  Enhanced (with Cam-Only): %6.2f %%\n"
            "=================================================================================",
            fov_fused_ratio_history_.size(), mean_ratio, mean_enhanced, p10, p10_e, p50, p50_e);
    }

    if (!fused_cones_count_history_.empty()) {
        size_t total_fused = 0;
        size_t total_camera_only = 0;
        double sum_increase = 0.0;
        size_t valid_increase_scans = 0;

        for (size_t i = 0; i < fused_cones_count_history_.size(); ++i) {
            size_t fused = fused_cones_count_history_[i];
            size_t cam_only = camera_only_cones_count_history_[i];
            total_fused += fused;
            total_camera_only += cam_only;
            if (fused > 0) {
                sum_increase += (static_cast<double>(cam_only) / fused * 100.0);
                valid_increase_scans++;
            }
        }

        double avg_fused = static_cast<double>(total_fused) / fused_cones_count_history_.size();
        double avg_cam_only = static_cast<double>(total_camera_only) / camera_only_cones_count_history_.size();
        double avg_total = avg_fused + avg_cam_only;
        double overall_increase = (total_fused > 0) 
            ? (static_cast<double>(total_camera_only) / total_fused * 100.0) 
            : 0.0;
        double avg_scan_increase = (valid_increase_scans > 0) 
            ? (sum_increase / valid_increase_scans) 
            : 0.0;

        RCLCPP_INFO(this->get_logger(),
            "\n=================== CAMERA-ONLY RECONSTRUCTION STATISTICS ===================\n"
            "  - Average Fused Cones / Scan : %6.2f\n"
            "  - Average Cam-Only Cones/Scan: %6.2f\n"
            "  - Average Total Cones / Scan : %6.2f\n"
            "  - Total Fused Cones Mapped   : %zu\n"
            "  - Total Cam-Only Cones Mapped: %zu\n"
            "  - Cumulative Detection Gain  : %6.2f %%\n"
            "  - Mean Scan-wise Gain        : %6.2f %%\n"
            "=============================================================================",
            avg_fused, avg_cam_only, avg_total, total_fused, total_camera_only, overall_increase, avg_scan_increase);
    }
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
    pipeline_->addRawImage(ts, msg);
}

void LidarCameraFusionNode::conePointsCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    count_cone_points_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    pipeline_->addConePoints(ts, msg);

    if (pending_obstacles_msg_) {
        uint64_t t_pending = pending_obstacles_msg_->header.stamp.sec * 1000000000ULL + pending_obstacles_msg_->header.stamp.nanosec;
        if (std::abs(static_cast<int64_t>(ts) - static_cast<int64_t>(t_pending)) <= 10000000LL) { // 10 ms tolerance
            int64_t timeshift_ns = static_cast<int64_t>(config_.timeshift_ms * 1e6);
            uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(t_pending) + timeshift_ns);

            sensor_msgs::msg::Image::ConstSharedPtr matched_mask = pipeline_->matchCameraMask(t_lidar_aligned, 500000000LL);
            vision_msgs::msg::Detection2DArray::ConstSharedPtr matched_det = pipeline_->matchDetection(t_lidar_aligned, 500000000LL);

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
    pipeline_->addCameraMask(ts, msg);
}

void LidarCameraFusionNode::detectionCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr msg) {
    count_detections_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    pipeline_->addDetection(ts, msg);
}

void LidarCameraFusionNode::lidarObstaclesCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    count_obstacles_received_++;
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;

    if (ts == last_lidar_cone_ts_) {
        RCLCPP_DEBUG(this->get_logger(), "Duplicate /obstacles ts %.6f — dropped at source.", ts / 1e9);
        return;
    }
    last_lidar_cone_ts_ = ts;

    int64_t timeshift_ns = static_cast<int64_t>(config_.timeshift_ms * 1e6);
    uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(ts) + timeshift_ns);

    sensor_msgs::msg::Image::ConstSharedPtr matched_mask = pipeline_->matchCameraMask(t_lidar_aligned, 500000000LL);
    vision_msgs::msg::Detection2DArray::ConstSharedPtr matched_det = pipeline_->matchDetection(t_lidar_aligned, 500000000LL);

    if (!matched_mask || !matched_det) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
            "Synchronized camera mask/detections missing from cache. Skipping frame...");
        return;
    }

    auto cone_points_msg = pipeline_->matchConePoints(ts);
    if (cone_points_msg) {
        fusionCallback(msg, matched_mask, matched_det);
        pending_obstacles_msg_ = nullptr;
    } else {
        pending_obstacles_msg_ = msg;
    }
}

void LidarCameraFusionNode::fusionCallback(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg) {

    if (!camera_info_received_) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Waiting for CameraInfo matrix...");
        return;
    }

    const bool do_render = config_.write_video || (debug_pub_->get_subscription_count() > 0);
    cv::Mat debug_frame;
    if (do_render) {
        debug_frame = cv::Mat::zeros(camera_height_, camera_width_, CV_8UC3);
    }

    std::vector<ConeDetection> final_detections;
    std::vector<ConeDetection> camera_only_cones;
    bool render_ok = false;
    sensor_msgs::msg::Image::ConstSharedPtr raw_img_msg = nullptr;
    double elapsed_ms = 0.0;
    double fused_percentage = 0.0;
    int cones_in_fov = 0;

    bool ok = pipeline_->process(
        lidar_msg,
        camera_msg,
        detection_msg,
        P_rect_,
        final_detections,
        camera_only_cones,
        debug_frame,
        render_ok,
        raw_img_msg,
        elapsed_ms,
        fused_percentage,
        cones_in_fov
    );

    if (!ok) return;

    fov_fused_ratio_history_.push_back(fused_percentage);

    size_t fused_count = 0;
    for (const auto& det : final_detections) {
        if (det.class_id > 0) {
            fused_count++;
        }
    }
    size_t camera_only_count = camera_only_cones.size();

    fused_cones_count_history_.push_back(fused_count);
    camera_only_cones_count_history_.push_back(camera_only_count);

    double enhanced_percentage = (cones_in_fov > 0)
        ? (static_cast<double>(fused_count + camera_only_count) / cones_in_fov * 100.0)
        : 0.0;
    enhanced_fov_fused_ratio_history_.push_back(enhanced_percentage);

    // ─── Publish Colored Cones PointCloud (Fused + Camera-Only) ──────────────
    pcl::PointCloud<pcl::PointXYZI> out_cloud;
    out_cloud.reserve(final_detections.size() + camera_only_cones.size());
    for (const auto& det : final_detections) {
        pcl::PointXYZI p;
        p.x = det.x; 
        p.y = det.y; 
        p.z = det.z;
        p.intensity = static_cast<float>(det.class_id);
        out_cloud.push_back(p);
    }
    for (const auto& det : camera_only_cones) {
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

    // ─── Publish RViz Markers (Fused + Camera-Only) ──────────────────────────
    std::vector<ConeDetection> all_cones = final_detections;
    all_cones.insert(all_cones.end(), camera_only_cones.begin(), camera_only_cones.end());
    publishMarkers(all_cones, lidar_msg->header);

    // ─── Publish Projection Debug Image Topic ────────────────────────────────
    if (do_render && render_ok && !debug_frame.empty() && raw_img_msg) {
        debug_pub_->publish(
            *cv_bridge::CvImage(raw_img_msg->header, "bgr8", debug_frame)
             .toImageMsg());
    }

    latency_history_.push_back(elapsed_ms);
    count_frames_processed_++;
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
    
    visualization_msgs::msg::Marker del;
    del.header = header; 
    del.ns = "fused_cones"; 
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    markers->markers.insert(markers->markers.begin(), del);
    
    marker_pub_->publish(std::move(markers));
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
