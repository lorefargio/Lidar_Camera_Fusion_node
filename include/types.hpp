#ifndef LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_
#define LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_

#include <Eigen/Dense>
#include <cstdint>

namespace fs_fusion {

/**
 * @struct ConeDetection
 * @brief Represents a fused cone detection with spatial and semantic properties.
 */
struct ConeDetection {
    float x;              ///< X coordinate in the LiDAR frame (meters)
    float y;              ///< Y coordinate in the LiDAR frame (meters)
    float z;              ///< Z coordinate in the LiDAR frame (meters)
    uint8_t class_id;     ///< Class classification ID (1: Blue, 2: Fallen, 3: Orange, 4: Big Orange, 5: Yellow)
    float confidence;     ///< Classification confidence score
};

/**
 * @struct ImuData
 * @brief Thread-safe telemetry payload from a high-frequency inertial sensor.
 */
struct ImuData {
    uint64_t ts_ns;              ///< Sensor reading timestamp in nanoseconds
    Eigen::Vector3d angular_vel;  ///< Angular velocity vector (rad/s) in the local frame
    Eigen::Vector3d linear_accel; ///< Linear acceleration vector (m/s^2) in the local frame
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_
