#ifndef LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_

#include "types.hpp"
#include "pipeline_config.hpp"
#include "clock_aligner.hpp"
#include "data_cache.hpp"
#include "transform_manager.hpp"
#include "fusion_engine.hpp"
#include "visualizer_hud.hpp"

#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Dense>

#include <memory>
#include <vector>
#include <string>

namespace fs_fusion {

/**
 * @struct ProfileStats
 * @brief Time profiling statistics for each major stage of the fusion pipeline.
 */
struct ProfileStats {
    double lookup_tf_ms{0.0};
    double conversions_ms{0.0};
    double clustering_fuse_ms{0.0};
    double camera_only_depth_ms{0.0};
    double render_hud_ms{0.0};
    double total_ms{0.0};
};

/**
 * @class FusionPipeline
 * @brief Facade class that encapsulates all core processing, motion compensation,
 *        extrinsic transformation, consensus voting, and HUD debug visualization.
 */
class FusionPipeline {
public:
    FusionPipeline(
        const PipelineConfig& config,
        const std::vector<double>& extrinsic_rotation,
        const std::vector<double>& extrinsic_translation,
        const rclcpp::Logger& logger,
        const rclcpp::Clock::SharedPtr& clock);

    ~FusionPipeline() = default;

    // Cache Delegation Interfaces
    void addRawImage(uint64_t ts, const sensor_msgs::msg::Image::ConstSharedPtr& msg);
    void addCameraMask(uint64_t ts, const sensor_msgs::msg::Image::ConstSharedPtr& msg);
    void addConePoints(uint64_t ts, const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    sensor_msgs::msg::PointCloud2::ConstSharedPtr matchConePoints(uint64_t ts);
    sensor_msgs::msg::Image::ConstSharedPtr matchCameraMask(uint64_t ts, int64_t tolerance);

    // Extrinsics TF Delegation Interfaces
    void injectStaticTFs(const rclcpp::Time& time);
    void injectStaticTFs(const builtin_interfaces::msg::Time& stamp, const std::string& frame_id);

    /**
     * @brief Executes the core fusion pipeline.
     * @return true if successfully processed.
     */
    bool process(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        std::vector<ConeDetection>& out_final_detections,
        std::vector<ConeDetection>& out_camera_only_detections,
        cv::Mat& out_debug_frame,
        bool& out_render_ok,
        sensor_msgs::msg::Image::ConstSharedPtr& out_raw_img_msg,
        double& out_elapsed_ms,
        double& out_fused_percentage,
        int& out_cones_in_fov);

    void shutdown();

private:
    PipelineConfig config_;
    rclcpp::Logger logger_;
    rclcpp::Clock::SharedPtr clock_;

    std::unique_ptr<ClockAligner> clock_aligner_;
    std::unique_ptr<DataCache> data_cache_;
    std::unique_ptr<TransformManager> tf_manager_;
    std::unique_ptr<FusionEngine> fusion_engine_;
    std::unique_ptr<VisualizerHUD> visualizer_hud_;
    std::vector<ProfileStats> profile_history_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_
