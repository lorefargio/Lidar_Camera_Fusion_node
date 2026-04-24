#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

namespace fs_fusion {

class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);
    virtual ~LidarCameraFusionNode() = default;

private:
    // ROS 2 Subscribers (using message_filters for sync)
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> lidar_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> camera_sub_;
    
    // Camera Info Subscriber (Normal subscriber as it's static/infrequent)
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;

    // Synchronizer Policy
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::PointCloud2, 
        sensor_msgs::msg::Image
    >;
    std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;

    // Publishers
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;

    // Cached Calibration Matrices
    Eigen::Matrix4f T_lidar_to_camera_;
    Eigen::Matrix<float, 3, 4> P_rect_;
    bool camera_info_received_{false};

    // Callbacks
    void fusionCallback(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg);
    
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);

    // Initialization methods
    void loadStaticTransforms();
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_HPP_
