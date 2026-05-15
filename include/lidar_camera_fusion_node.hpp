#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace fs_fusion {

/**
 * @struct ConeDetection
 * @brief Represents a fused cone detection with geometric and semantic data.
 */
struct ConeDetection {
    float x, y, z;
    uint8_t class_id;
    float confidence;
};

class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);
    virtual ~LidarCameraFusionNode() = default;

private:
    // ROS 2 Subscribers (using message_filters for sync)
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> lidar_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> camera_sub_;
    message_filters::Subscriber<vision_msgs::msg::Detection2DArray> detection_sub_;
    
    // Camera Info Subscriber (Normal subscriber as it's static/infrequent)
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;

    // Synchronizer Policy
    using SyncPolicy = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::PointCloud2, 
        sensor_msgs::msg::Image,
        vision_msgs::msg::Detection2DArray
    >;
    std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;

    // Publishers
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;

    // Calibration Matrices
    Eigen::Matrix4f T_lidar_to_camera_;
    Eigen::Matrix<float, 3, 4> P_rect_;
    bool camera_info_received_{false};

    // Parameters
    double projection_offset_x_{0.0};
    double projection_offset_y_{0.0};

    // Callbacks
    void fusionCallback(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg);
    
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);

    // Core Logic
    uint8_t classifyCluster(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
        const std::vector<int>& indices);

    void loadCalibration();
    
    // Utilities
    void publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header);
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_HPP_
