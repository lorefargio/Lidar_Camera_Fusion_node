#include "fusion_pipeline.hpp"
#include <pcl_conversions/pcl_conversions.h>
#include <cv_bridge/cv_bridge.h>
#include <chrono>

namespace fs_fusion {

FusionPipeline::FusionPipeline(
    const PipelineConfig& config,
    const std::vector<double>& extrinsic_rotation,
    const std::vector<double>& extrinsic_translation,
    const rclcpp::Logger& logger,
    const rclcpp::Clock::SharedPtr& clock)
    : config_(config), logger_(logger), clock_(clock) {
    
    clock_aligner_ = std::make_unique<ClockAligner>();
    data_cache_ = std::make_unique<DataCache>();
    tf_manager_ = std::make_unique<TransformManager>(
        clock_,
        extrinsic_rotation,
        extrinsic_translation,
        config_.roll_adj,
        config_.pitch_adj,
        config_.yaw_adj
    );
    fusion_engine_ = std::make_unique<FusionEngine>();
    visualizer_hud_ = std::make_unique<VisualizerHUD>(
        logger_,
        config_.write_video,
        config_.video_output_path,
        config_.video_fps,
        config_.point_size,
        config_.max_depth
    );
}

void FusionPipeline::addRawImage(uint64_t ts, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    data_cache_->addRawImage(ts, msg);
}

void FusionPipeline::addCameraMask(uint64_t ts, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    data_cache_->addCameraMask(ts, msg);
}

void FusionPipeline::addDetection(uint64_t ts, const vision_msgs::msg::Detection2DArray::ConstSharedPtr& msg) {
    data_cache_->addDetection(ts, msg);
}

void FusionPipeline::addConePoints(uint64_t ts, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
    data_cache_->addConePoints(ts, msg);
}

sensor_msgs::msg::PointCloud2::ConstSharedPtr FusionPipeline::matchConePoints(uint64_t ts) {
    return data_cache_->matchConePoints(ts);
}

sensor_msgs::msg::Image::ConstSharedPtr FusionPipeline::matchCameraMask(uint64_t ts, int64_t tolerance) {
    return data_cache_->matchCameraMask(ts, tolerance);
}

vision_msgs::msg::Detection2DArray::ConstSharedPtr FusionPipeline::matchDetection(uint64_t ts, int64_t tolerance) {
    return data_cache_->matchDetection(ts, tolerance);
}

void FusionPipeline::injectStaticTFs(const rclcpp::Time& time) {
    tf_manager_->injectStaticTFs(time);
}

void FusionPipeline::injectStaticTFs(const builtin_interfaces::msg::Time& stamp, const std::string& frame_id) {
    tf_manager_->injectStaticTFs(stamp, frame_id);
}

void FusionPipeline::shutdown() {
    if (visualizer_hud_) {
        visualizer_hud_->shutdown();
    }

    if (tf_manager_) {
        uint64_t success = tf_manager_->getSuccessCount();
        uint64_t fallback = tf_manager_->getFallbackCount();
        uint64_t total = success + fallback;
        double ratio = (total > 0) ? (static_cast<double>(success) / total * 100.0) : 0.0;
        
        RCLCPP_INFO(logger_, "=================== VIO COMPENSATOR STATISTICS ===================");
        RCLCPP_INFO(logger_, "  - Total Scans Evaluated      : %lu", total);
        RCLCPP_INFO(logger_, "  - VIO Alignment Successes    : %lu (%.2f %%)", success, ratio);
        RCLCPP_INFO(logger_, "  - Fallback to Static/Cache   : %lu (%.2f %%)", fallback, 100.0 - ratio);
        RCLCPP_INFO(logger_, "  - Mean Linear Compensation   : %.4f m", tf_manager_->getAvgLinearComp());
        RCLCPP_INFO(logger_, "  - Max Linear Compensation    : %.4f m", tf_manager_->getMaxLinearComp());
        RCLCPP_INFO(logger_, "  - Mean Angular Compensation  : %.4f deg", tf_manager_->getAvgAngularComp());
        RCLCPP_INFO(logger_, "  - Mean Estimated VIO Delay   : %.2f ms", tf_manager_->getAvgVioLatencyMs());
        RCLCPP_INFO(logger_, "==================================================================");
    }
}

bool FusionPipeline::process(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    std::vector<ConeDetection>& out_final_detections,
    std::vector<ConeDetection>& out_camera_only_detections,
    cv::Mat& out_debug_frame,
    bool& out_render_ok,
    sensor_msgs::msg::Image::ConstSharedPtr& out_raw_img_msg,
    double& out_elapsed_ms,
    double& out_fused_percentage) {

    auto start_time = std::chrono::high_resolution_clock::now();
    out_final_detections.clear();
    out_camera_only_detections.clear();
    out_render_ok = true;
    out_raw_img_msg = nullptr;

    const bool do_render = config_.write_video || out_debug_frame.cols > 0;

    uint64_t t_lidar_ns = lidar_msg->header.stamp.sec * 1000000000ULL + lidar_msg->header.stamp.nanosec;

    int64_t timeshift_ns_val = static_cast<int64_t>(config_.timeshift_ms * 1e6);
    uint64_t t_lidar_aligned = static_cast<uint64_t>(static_cast<int64_t>(t_lidar_ns) + timeshift_ns_val);

    static constexpr int64_t kMatchWindowNs = 500000000LL;
    out_raw_img_msg = data_cache_->matchRawImage(t_lidar_aligned, kMatchWindowNs);
    auto cone_points_msg = data_cache_->matchConePoints(t_lidar_ns);

    if (!cone_points_msg) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000, "Cone points scan missing from cache. Skipping...");
        return false;
    }

    bool process_render = do_render;
    if (process_render && !out_raw_img_msg) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "No raw camera frame within match window of LiDAR ts (%.6f s). Skipping render.",
            t_lidar_aligned / 1e9);
        process_render = false;
    }

    if (config_.fallback_static_tf) {
        tf_manager_->injectStaticTFs(lidar_msg->header.stamp, lidar_msg->header.frame_id);
    }

    std::string camera_frame = camera_msg->header.frame_id;
    if (camera_frame.empty()) camera_frame = "zed_left_camera_frame_optical";
    std::string lidar_frame = lidar_msg->header.frame_id;
    if (lidar_frame.empty()) lidar_frame = "hesai_40";

    Eigen::Matrix4d T_lidar_to_camera_opt = tf_manager_->lookupTransformDynamic(
        camera_frame,
        lidar_frame,
        camera_msg->header.stamp,
        lidar_msg->header.stamp,
        config_.vio_latency_ms,
        logger_
    );

    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_scan(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*lidar_msg, *deskewed_scan);

    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_cones(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*cone_points_msg, *deskewed_cones);

    int w_frame = camera_msg->width;
    int h_frame = camera_msg->height;

    cv::Mat mask_canvas;
    try {
        mask_canvas = cv::Mat(camera_msg->height, camera_msg->width, CV_8UC1, const_cast<uint8_t*>(&camera_msg->data[0]));
    } catch (const std::exception& e) {
        RCLCPP_ERROR(logger_, "Failed to wrap mask canvas in FusionPipeline::process: %s", e.what());
        return false;
    }

    cv::Mat binary_mask;
    cv::threshold(mask_canvas, binary_mask, 0, 255, cv::THRESH_BINARY);
    cv::Mat labels, stats, centroids_cc;
    int num_labels = cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids_cc);

    cv::Mat z_buffer;

    if (process_render && out_raw_img_msg) {
        cv_bridge::CvImagePtr cv_img_ptr;
        try {
            cv_img_ptr = cv_bridge::toCvCopy(*out_raw_img_msg, "bgr8");
            out_debug_frame = cv_img_ptr->image;
            h_frame = out_debug_frame.rows;
            w_frame = out_debug_frame.cols;
        } catch (cv_bridge::Exception& e) {
            RCLCPP_ERROR(logger_, "CvBridge BGR conversion: %s", e.what());
            out_render_ok = false;
        }
    }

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

    int cones_in_fov = 0;
    std::vector<bool> label_has_lidar;

    // Delegate classification, uniqueness, overlap constraints, and height upgrades to fuseClusters
    fusion_engine_->fuseClusters(
        deskewed_cones,
        cluster_indices,
        camera_msg,
        labels,
        stats,
        centroids_cc,
        num_labels,
        T_lidar_to_camera_opt,
        P_rect,
        w_frame,
        h_frame,
        logger_,
        out_final_detections,
        label_has_lidar,
        cones_in_fov
    );

    std::map<uint8_t, int> cam_cone_counts;

    // Run unconditionally so camera-only cones are always populated and published
    fusion_engine_->estimateCameraOnlyConeDepths(
        mask_canvas,
        labels,
        stats,
        centroids_cc,
        num_labels,
        label_has_lidar,
        deskewed_scan,
        T_lidar_to_camera_opt,
        P_rect,
        w_frame,
        h_frame,
        config_.max_depth,
        z_buffer,
        out_camera_only_detections,
        cam_cone_counts
    );

    if (process_render && out_render_ok && !out_debug_frame.empty() && !mask_canvas.empty()) {
        visualizer_hud_->renderHUD(
            out_debug_frame,
            mask_canvas,
            deskewed_scan,
            deskewed_cones,
            out_final_detections,
            out_camera_only_detections,
            T_lidar_to_camera_opt,
            P_rect,
            Eigen::Vector3d::Zero(),
            z_buffer,
            tf_manager_->getLastLookupSuccess(),
            tf_manager_->getLastLinearComp(),
            tf_manager_->getLastAngularComp(),
            tf_manager_->getEstimatedVioLatencyMs()
        );
    }

    if (process_render && config_.write_video && out_render_ok && !out_debug_frame.empty()) {
        visualizer_hud_->queueFrame(out_debug_frame);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    out_elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    size_t fused_count = 0;
    for (const auto& det : out_final_detections) {
        if (det.class_id > 0) {
            fused_count++;
        }
    }

    double fused_percentage = (cones_in_fov > 0)
        ? (static_cast<double>(fused_count) / cones_in_fov * 100.0)
        : 0.0;

    RCLCPP_INFO(logger_,
        "FUSED: %zu | CAM-ONLY: %zu | FOV FUSED RATIO: %.1f%% | LATENCY: %.2f ms | FOV CONES: %d",
        fused_count, out_camera_only_detections.size(),
        fused_percentage, out_elapsed_ms, cones_in_fov);

    out_fused_percentage = fused_percentage;
    return true;
}

} // namespace fs_fusion
