#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include "fusion_pipeline.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <memory>
#include <optional>

namespace fs_fusion {

/**
 * @class LidarCameraFusionNode
 * @brief ROS 2 interface: parameters, subscriptions and publishers. The work is done by FusionPipeline.
 */
class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);

private:
    PipelineConfig loadConfig();
    void onCameraInfo(const sensor_msgs::msg::CameraInfo& msg);
    bool renderRequested() const;
    void publish(const std::optional<FusionPipeline::Output>& output);
    void publishMarkers(const FusionPipeline::Output& output);
    void publishCones(const FusionPipeline::Output& output);
    void publishTracks(const FusionPipeline::Output& output);

    PipelineConfig config_;
    std::unique_ptr<FusionPipeline> pipeline_;
    std::optional<CameraModel> camera_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cone_points_sub_, obstacles_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr semantic_sub_, instance_sub_, image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cones_pub_, tracks_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_HPP_
