#include "transform_manager.hpp"

#include <tf2_eigen/tf2_eigen.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace fs_fusion {

TransformManager::TransformManager(const rclcpp::Clock::SharedPtr& clock, const PipelineConfig& config)
    : clock_(clock), config_(config) {
    if (config.extrinsic_rotation.size() != 9 || config.extrinsic_translation.size() != 3) {
        throw std::invalid_argument(
            "extrinsic_rotation (9 values) and extrinsic_translation (3 values) are required. "
            "Load an extrinsics file made by lidar_camera_calibration, e.g. with the launch files of this package.");
    }
    Eigen::Matrix3d R;
    for (int i = 0; i < 9; ++i) R(i / 3, i % 3) = config.extrinsic_rotation[i];
    const double deg = M_PI / 180.0;
    R = R * (Eigen::AngleAxisd(config.yaw * deg, Eigen::Vector3d::UnitZ()) *
             Eigen::AngleAxisd(config.pitch * deg, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(config.roll * deg, Eigen::Vector3d::UnitX())).toRotationMatrix();
    T_camera_lidar_ = Eigen::Isometry3d::Identity();
    T_camera_lidar_.linear() = Eigen::Quaterniond(R).normalized().toRotationMatrix();
    T_camera_lidar_.translation() = Eigen::Vector3d(config.extrinsic_translation.data());

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(clock);
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
}

void TransformManager::ensureCameraFrames() {
    // Values of the ZED 2i URDF, for bags recorded without /tf_static. A real message replaces them.
    const auto add = [this](const std::string& parent, const std::string& child, const Eigen::Isometry3d& T) {
        if (tf_buffer_->canTransform(parent, child, tf2::TimePointZero)) return;
        geometry_msgs::msg::TransformStamped msg = tf2::eigenToTransform(T);
        msg.header.stamp = clock_->now();
        msg.header.frame_id = parent;
        msg.child_frame_id = child;
        tf_buffer_->setTransform(msg, "fs_fusion_static", true);
    };
    Eigen::Isometry3d center = Eigen::Isometry3d::Identity(), left = center, optical = center;
    center.translation().z() = 0.015;
    left.translation() = Eigen::Vector3d(-0.01, 0.05995845, 0.0);
    optical.linear() << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    add("zed_camera_link", "zed_camera_center", center);
    add("zed_camera_center", "zed_left_camera_frame", left);
    add("zed_left_camera_frame", config_.camera_optical_frame, optical);
}

std::string TransformManager::worldFrame() const {
    return tf_buffer_->_frameExists("odom") ? "odom" : "map";
}

TransformManager::Result TransformManager::lookup(const std::string& camera_frame, const rclcpp::Time& camera_time, const rclcpp::Time& lidar_time) {
    Result result;
    result.T_camera_lidar = T_camera_lidar_;
    if (config_.fallback_static_tf) ensureCameraFrames();

    const std::string world = worldFrame();
    const auto motion = [&](const rclcpp::Duration& delay, double timeout_s) {
        return Eigen::Isometry3d(tf2::transformToEigen(tf_buffer_->lookupTransform(
            camera_frame, camera_time - delay, camera_frame, lidar_time - delay, world, tf2::durationFromSec(timeout_s))));
    };

    const auto poseAt = [&](const rclcpp::Time& time) {
        return Eigen::Isometry3d(tf2::transformToEigen(tf_buffer_->lookupTransform(world, camera_frame, time)));
    };

    Eigen::Isometry3d T_motion = Eigen::Isometry3d::Identity();
    std::optional<Eigen::Isometry3d> T_world_camera;
    try {
        // Without a world frame there is nothing to wait for
        const double timeout = tf_buffer_->_frameExists(world) ? config_.tf_timeout_ms * 1e-3 : 0.0;
        T_motion = motion(rclcpp::Duration::from_seconds(0.0), timeout);
        T_world_camera = poseAt(lidar_time);
        result.motion = Motion::kExact;
    } catch (const tf2::TransformException&) {
        try {
            // The speed changes little in a few hundredths of a second: use the same interval, moved back
            const auto latest = tf_buffer_->lookupTransform(world, camera_frame, tf2::TimePointZero);
            const rclcpp::Time newest = std::max(camera_time, lidar_time);
            const rclcpp::Duration delay = newest - rclcpp::Time(latest.header.stamp, newest.get_clock_type());
            if (delay.seconds() > 0.0 && delay.seconds() < 0.3) {
                T_motion = motion(delay, 0.0);
                // Pose at the time of the scan: the last one, moved ahead at constant speed
                const rclcpp::Time last(latest.header.stamp, lidar_time.get_clock_type());
                const Eigen::Isometry3d last_pose = poseAt(last);
                const rclcpp::Duration ahead = lidar_time - last;
                T_world_camera = ahead.seconds() > 0.0 ? last_pose * (poseAt(last - ahead).inverse() * last_pose) : poseAt(lidar_time);
                result.motion = Motion::kDelayed;
            }
        } catch (const tf2::TransformException&) {
            // Extrinsics only
        }
    }
    result.T_camera_lidar = T_motion * T_camera_lidar_;
    if (T_world_camera) result.T_world_lidar = *T_world_camera * T_camera_lidar_;
    result.world_frame = world;
    result.distance = T_motion.translation().norm();
    result.angle_deg = std::abs(Eigen::AngleAxisd(T_motion.linear()).angle()) * 180.0 / M_PI;
    return result;
}

} // namespace fs_fusion
