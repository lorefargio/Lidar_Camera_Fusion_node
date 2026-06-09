#ifndef LIDAR_CAMERA_FUSION_NODE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <cv_bridge/cv_bridge.h>
#include <pcl/common/centroid.h>

#include "types.hpp"
#include "clock_aligner.hpp"
#include "data_cache.hpp"
#include "transform_manager.hpp"
#include "fusion_engine.hpp"
#include "visualizer_hud.hpp"

#include <mutex>
#include <vector>
#include <memory>
#include <string>

namespace fs_fusion {

/**
 * @class LidarCameraFusionNode
 * @brief Orchestrator node that subscribes to raw sensor feeds, synchronizes them,
 *        delegates math/physics/visuals, and publishes the fused cone array.
 */
class LidarCameraFusionNode : public rclcpp::Node {
public:
    explicit LidarCameraFusionNode(const rclcpp::NodeOptions& options);
    virtual ~LidarCameraFusionNode();

private:
    // ROS 2 Subscribers (async cache-lookup architecture)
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

    // Modularized Subcomponents
    std::unique_ptr<ClockAligner> clock_aligner_;
    std::unique_ptr<DataCache> data_cache_;
    std::unique_ptr<TransformManager> tf_manager_;
    std::unique_ptr<FusionEngine> fusion_engine_;
    std::unique_ptr<VisualizerHUD> visualizer_hud_;

    // Calibration & Recitification Matrices
    Eigen::Matrix<double, 3, 4> P_rect_;
    bool camera_info_received_{false};
    int camera_width_{1280};
    int camera_height_{720};

    // Parameters & Core Fine-Tuning Variables
    double roll_adj_{0.0};
    double pitch_adj_{0.0};
    double yaw_adj_{0.0};
    double timeshift_ms_{0.0};
    double vio_latency_ms_{33.0};
    double max_depth_{20.0};
    int point_size_{1};
    bool write_video_{false};
    std::string video_output_path_{"fused_deskewed_hud.mp4"};
    bool use_deskewing_{true}; // Replaced legacy visualization_mode string
    bool fallback_static_tf_{true};
    double video_fps_{25.0};

    // Deduplication & Timeline Variables
    uint64_t last_lidar_cone_ts_{0};
    uint64_t last_matched_raw_img_ts_{0};
    uint64_t video_first_lidar_ts_ns_{0};
    int video_ts_sample_count_{0};
    sensor_msgs::msg::PointCloud2::ConstSharedPtr pending_obstacles_msg_{nullptr};

    // Rolling latency profiling history
    std::vector<double> latency_history_;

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
