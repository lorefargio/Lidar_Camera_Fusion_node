#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <Eigen/Dense>

#include "types.hpp"
#include "pipeline_config.hpp"
#include "fusion_pipeline.hpp"

#include <mutex>
#include <vector>
#include <memory>
#include <string>

namespace fs_fusion {

/**
 * @class LidarCameraFusionNode
 * @brief ROS 2 wrapper orchestrator node that declares parameters, manages subscriptions,
 *        delegates execution to the FusionPipeline facade, and publishes outputs.
 */
class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);
    virtual ~LidarCameraFusionNode();

private:
    // ROS 2 Subscribers
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr camera_sub_;
    rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr detection_sub_;

    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr raw_image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles_sub_;

    // Publishers
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;

    // Configuration and Pipeline Facade
    PipelineConfig config_;
    std::unique_ptr<FusionPipeline> pipeline_;

    // Calibration & Rectification Matrices
    Eigen::Matrix<double, 3, 4> P_rect_;
    bool camera_info_received_{false};
    int camera_width_{1280};
    int camera_height_{720};

    // Deduplication & Timeline Variables
    uint64_t last_lidar_cone_ts_{0};
    uint64_t last_matched_raw_img_ts_{0};
    sensor_msgs::msg::PointCloud2::ConstSharedPtr pending_obstacles_msg_{nullptr};

    // Rolling latency and FOV fused ratio profiling history
    std::vector<double> latency_history_;
    std::vector<double> fov_fused_ratio_history_;
    std::vector<double> enhanced_fov_fused_ratio_history_;
    std::vector<size_t> fused_cones_count_history_;
    std::vector<size_t> camera_only_cones_count_history_;

    // Message counters for final statistics report
    size_t count_obstacles_received_{0};
    size_t count_cone_points_received_{0};
    size_t count_raw_images_received_{0};
    size_t count_camera_masks_received_{0};
    size_t count_detections_received_{0};
    size_t count_frames_processed_{0};

    // Callbacks
    void lidarObstaclesCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);
    void cameraMaskCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
    void detectionCallback(const vision_msgs::msg::Detection2DArray::ConstSharedPtr msg);

    void fusionCallback(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg);
    
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void rawImageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
    void conePointsCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);

    // Marker publisher helpers
    void publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header);
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_HPP_
