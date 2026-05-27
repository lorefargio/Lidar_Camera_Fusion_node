#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include <message_filters/subscriber.h>
#include <message_filters/synchronizer.h>
#include <message_filters/sync_policies/approximate_time.h>

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <mutex>
#include <vector>
#include <map>
#include <string>
#include <utility>
#include <memory>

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

/**
 * @struct ImuData
 * @brief Thread-safe struct to store high-frequency IMU readings.
 */
struct ImuData {
    uint64_t ts_ns;
    Eigen::Vector3d angular_vel;  // rad/s (in local IMU/vehicle frame)
    Eigen::Vector3d linear_accel; // m/s^2 (in local frame)
};

class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);
    virtual ~LidarCameraFusionNode();

private:
    // ROS 2 Subscribers (using message_filters for synced callbacks)
    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> lidar_sub_;
    message_filters::Subscriber<sensor_msgs::msg::Image> camera_sub_;
    message_filters::Subscriber<vision_msgs::msg::Detection2DArray> detection_sub_;
    
    // Regular subscribers for high-frequency cache inputs
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr raw_image_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr raw_lidar_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;

    // TF Listener & Buffer
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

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

    // Static & Dynamic Extrinsic Transformations (Lidar to Camera Left Optical)
    Eigen::Matrix3d R_ext_;
    Eigen::Vector3d t_ext_;
    Eigen::Matrix4d T_lidar_to_camera_opt_;
    Eigen::Matrix<double, 3, 4> P_rect_;
    bool camera_info_received_{false};

    // Thread-safe Cache Mutex and Storage Maps
    std::mutex raw_data_mutex_;
    std::map<uint64_t, sensor_msgs::msg::Image::ConstSharedPtr> raw_image_cache_;
    std::map<uint64_t, sensor_msgs::msg::PointCloud2::ConstSharedPtr> raw_lidar_cache_;
    std::vector<ImuData> imu_history_;

    // Parameter Overrides and Fine-Tuning Variables
    double roll_adj_{0.0};
    double pitch_adj_{0.0};
    double yaw_adj_{0.0};
    double timeshift_ms_{0.0};
    double vio_latency_ms_{22.0};
    double max_depth_{20.0};
    int point_size_{1};
    bool write_video_{false};
    std::string video_output_path_{"/Users/m2pro/Lidar_Camera_fusion_ws/fused_deskewed_hud.mp4"};
    std::string visualization_mode_{"deskewed"};
    bool fallback_static_tf_{true};

    // Video Writer
    cv::VideoWriter video_writer_;
    bool video_writer_initialized_{false};

    // Rolling latency profiling history
    std::vector<double> latency_history_;

    // Callbacks
    void fusionCallback(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg);
    
    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
    void rawImageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
    void rawLidarCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);
    void imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr msg);

    // Advanced Coordinate transformations & Trajectory Math
    Eigen::Matrix4d lookupTransformSafe(const std::string& target, const std::string& source, uint64_t ts_ns);
    Eigen::Vector3d estimateLinearVelocity(uint64_t ts_ns, const std::string& world_frame, const std::string& body_frame);
    
    // Extrinsic Angle Correction
    Eigen::Matrix3d getEulerRotationMatrix(double roll_deg, double pitch_deg, double yaw_deg);

    // Dynamic Self-Healing Static TF Injector
    void injectStaticTFs();

    // High-Frequency IMU Interpolator
    Eigen::Vector3d getInterpolatedImuAngularVel(uint64_t ts_ns);
    Eigen::Vector3d getInterpolatedImuLinearAccel(uint64_t ts_ns);

    // Vectorized LiDAR-IMU Deskewing Engine
    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewPointCloud(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr& raw_lidar,
        uint64_t target_ts_ns,
        bool do_deskew,
        Eigen::Vector3d& out_accel);

    // OpenCV rendering HUD helper
    void drawGgDiagramHUD(cv::Mat& frame, const Eigen::Vector3d& accel);

    // Video Writer Initialization
    void initVideoWriter(int width, int height);

    // Zero-Copy and Classical Publisher Helper
    void publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header);
    
    // Core Cluster-wise Classification
    uint8_t classifyCluster(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
        const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
        const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
        const std::vector<int>& indices);
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_HPP_
