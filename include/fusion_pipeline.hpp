#ifndef LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_

#include "cone_tracker.hpp"
#include "fusion_engine.hpp"
#include "fusion_statistics.hpp"
#include "message_cache.hpp"
#include "transform_manager.hpp"
#include "visualizer_hud.hpp"

#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace fs_fusion {

/**
 * @class FusionPipeline
 * @brief Synchronises the inputs and runs the fusion of one scan at a time.
 */
class FusionPipeline {
public:
    using Image = sensor_msgs::msg::Image::ConstSharedPtr;
    using Cloud = sensor_msgs::msg::PointCloud2::ConstSharedPtr;

    struct Output {
        FusionResult result;
        std_msgs::msg::Header header;         ///< of the scan
        std_msgs::msg::Header image_header;   ///< of the debug image
        cv::Mat debug_image;                  ///< empty if it was not requested or there is no image
        std::vector<TrackedCone> tracks;
        std::string tracks_frame;             ///< empty if the tracker is off or there is no odometry
    };

    FusionPipeline(const PipelineConfig& config, const rclcpp::Logger& logger, const rclcpp::Clock::SharedPtr& clock);
    ~FusionPipeline();

    void addImage(const Image& msg);
    void addSemanticMask(const Image& msg);
    void addInstanceMask(const Image& msg);

    /// Both clouds of a scan are needed: the call that brings the second one returns the result.
    std::optional<Output> addConePoints(const Cloud& msg, const std::optional<CameraModel>& camera, bool render);
    std::optional<Output> addObstacles(const Cloud& msg, const std::optional<CameraModel>& camera, bool render);

private:
    std::optional<Output> tryFuse(int64_t stamp_ns, const std::optional<CameraModel>& camera, bool render);
    cv::Mat wrapMask(const Image& msg) const;
    void handleRestart(bool restarted);

    PipelineConfig config_;
    rclcpp::Logger logger_;
    rclcpp::Clock::SharedPtr clock_;

    MessageCache<Image> images_{60};
    MessageCache<Image> semantic_masks_{60};
    MessageCache<Image> instance_masks_{60};
    MessageCache<Cloud> cone_points_{10};
    MessageCache<Cloud> obstacles_{10};
    int64_t last_stamp_ns_ = 0;

    TransformManager transforms_;
    FusionEngine engine_;
    ConeTracker tracker_;
    VisualizerHUD hud_;
    FusionStatistics statistics_;
    size_t exact_ = 0, delayed_ = 0, uncompensated_ = 0;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_FUSION_PIPELINE_HPP_
