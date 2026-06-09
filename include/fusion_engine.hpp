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
     * @brief Performs uniqueness & overlap validation, classification, and handles 3D position preservation.
     */
    void fuseClusters(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_cones,
        const std::vector<pcl::PointIndices>& cluster_indices,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const cv::Mat& labels,
        const cv::Mat& stats,
        const cv::Mat& centroids_cc,
        int num_labels,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        int camera_width, int camera_height,
        const rclcpp::Logger& logger,
        std::vector<ConeDetection>& out_final_detections,
        std::vector<bool>& out_label_has_lidar,
        int& out_fov_cones_count);

    /**
     * @brief Computes estimated depth for camera-only cones via connected components.
     *        Ignores connected components corresponding to successfully fused cones.
     */
    void estimateCameraOnlyConeDepths(
        const cv::Mat& mask_canvas,
        const cv::Mat& labels,
        const cv::Mat& stats,
        const cv::Mat& centroids_cc,
        int num_labels,
        const std::vector<bool>& label_has_lidar,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_scan,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        int camera_width, int camera_height,
        double max_depth,
        double camera_depth_clustering_tol,
        double camera_depth_coherence_tol,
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
