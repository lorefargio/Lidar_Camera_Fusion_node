#ifndef LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_

#include "types.hpp"
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/common/centroid.h>
#include <Eigen/Dense>
#include <vector>
#include <map>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>

namespace fs_fusion {

/**
 * @class FusionEngine
 * @brief Performs cluster consensus classification, Big Orange cone geometric filtering, and camera-only cone depth back-projection.
 */
class FusionEngine {
public:
    FusionEngine() = default;
    ~FusionEngine() = default;

    /**
     * @brief Performs consensus classification voting using masks and YOLO bboxes.
     *        Also incorporates the geometric upgrade heuristic to promote standard Orange cones to Big Orange.
     */
    uint8_t classifyCluster(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
        const std::vector<int>& indices,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        int camera_width, int camera_height,
        const rclcpp::Logger& logger);

    /**
     * @brief Computes estimated depth for camera-only cones via connected components.
     *        Ignores connected components corresponding to successfully fused cones.
     */
    void estimateCameraOnlyConeDepths(
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_scan,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        int camera_width, int camera_height,
        double max_depth,
        const std::vector<ConeDetection>& fused_cones,
        cv::Mat& z_buffer_out,
        std::vector<ConeDetection>& out_camera_only_cones,
        std::map<uint8_t, int>& out_cone_counts);

    /**
     * @brief (Future Expansion Hook) Validates LiDAR clusters against camera detection overlaps.
     */
    bool validateLidarCone(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
        const std::vector<int>& indices,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        int camera_width, int camera_height,
        const rclcpp::Logger& logger);
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_
