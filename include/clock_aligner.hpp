#ifndef LIDAR_CAMERA_FUSION_NODE_CLOCK_ALIGNER_HPP_
#define LIDAR_CAMERA_FUSION_NODE_CLOCK_ALIGNER_HPP_

#include <cstdint>
#include <mutex>
#include <rclcpp/rclcpp.hpp>

namespace fs_fusion {

/**
 * @class ClockAligner
 * @brief Manages clock synchronization and timestamp alignment between camera and LiDAR streams.
 */
class ClockAligner {
public:
    ClockAligner() = default;
    ~ClockAligner() = default;

    /**
     * @brief Registers the first camera frame timestamp.
     * @param ts_ns Camera timestamp in nanoseconds.
     * @param logger ROS 2 logger for reporting status.
     */
    void updateCameraTime(uint64_t ts_ns, const rclcpp::Logger& logger);

    /**
     * @brief Registers the first camera frame's header timestamp and host arrival timestamp to compute a stable offset.
     * @param ts_header Camera header timestamp in nanoseconds.
     * @param ts_arrival Camera host PC arrival timestamp in nanoseconds.
     * @param logger ROS 2 logger for reporting status.
     */
    void updateCameraTime(uint64_t ts_header, uint64_t ts_arrival, const rclcpp::Logger& logger);

    /**
     * @brief Registers the first LiDAR scan timestamp.
     * @param ts_ns LiDAR timestamp in nanoseconds.
     * @param logger ROS 2 logger for reporting status.
     */
    void updateLidarTime(uint64_t ts_ns, const rclcpp::Logger& logger);

    /**
     * @brief Checks if clock alignment calibration has completed.
     * @return True if initialized, false otherwise.
     */
    bool isInitialized() const;

    /**
     * @brief Maps a LiDAR timestamp into the camera clock domain.
     * @param ts_ns LiDAR raw timestamp in nanoseconds.
     * @return Aligned timestamp in camera clock domain.
     */
    uint64_t alignTimestamp(uint64_t ts_ns) const;

    /**
     * @brief Gets the calculated clock offset.
     * @return Offset in nanoseconds.
     */
    int64_t getOffset() const;

private:
    mutable std::mutex mutex_;
    uint64_t first_cam_ts_{0};
    uint64_t first_lidar_ts_{0};
    int64_t initial_clock_offset_{0};
    bool clock_offset_initialized_{false};
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_CLOCK_ALIGNER_HPP_
