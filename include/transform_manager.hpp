#ifndef LIDAR_CAMERA_FUSION_NODE_TRANSFORM_MANAGER_HPP_
#define LIDAR_CAMERA_FUSION_NODE_TRANSFORM_MANAGER_HPP_

#include "pipeline_config.hpp"

#include <Eigen/Geometry>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <memory>
#include <optional>
#include <string>

namespace fs_fusion {

/**
 * @class TransformManager
 * @brief LiDAR to camera transform, including the motion of the car between the scan and the image.
 */
class TransformManager {
public:
    enum class Motion {
        kExact,    ///< poses available at both times
        kDelayed,  ///< the odometry was late: same interval, measured slightly earlier
        kNone,     ///< no odometry: extrinsics only
    };

    struct Result {
        Eigen::Isometry3d T_camera_lidar;
        Motion motion = Motion::kNone;
        double distance = 0.0;   ///< compensated motion (m)
        double angle_deg = 0.0;
        std::optional<Eigen::Isometry3d> T_world_lidar;   ///< pose of the LiDAR at the time of the scan
        std::string world_frame;
    };

    /// Throws std::invalid_argument if the extrinsics are missing.
    TransformManager(const rclcpp::Clock::SharedPtr& clock, const PipelineConfig& config);

    /// Both times are in the clock of the camera, which is also the one of the odometry.
    Result lookup(const std::string& camera_frame, const rclcpp::Time& camera_time, const rclcpp::Time& lidar_time);

    /// Forgets the odometry, e.g. when the bag restarts.
    void clear() { tf_buffer_->clear(); }

private:
    void ensureCameraFrames();
    std::string worldFrame() const;

    rclcpp::Clock::SharedPtr clock_;
    PipelineConfig config_;
    Eigen::Isometry3d T_camera_lidar_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_TRANSFORM_MANAGER_HPP_
