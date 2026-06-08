#include "clock_aligner.hpp"

namespace fs_fusion {

void ClockAligner::updateCameraTime(uint64_t ts_ns, const rclcpp::Logger& logger) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clock_offset_initialized_) return;
    if (first_cam_ts_ == 0) {
        first_cam_ts_ = ts_ns;
    }
    if (first_lidar_ts_ > 0) {
        initial_clock_offset_ = static_cast<int64_t>(first_lidar_ts_) - static_cast<int64_t>(first_cam_ts_);
        if (std::abs(initial_clock_offset_) < 10000000000LL) { // < 10s
            initial_clock_offset_ = 0;
            RCLCPP_INFO(logger, "Automatic Clock Alignment: Sensors are already in the same clock domain. Offset is 0.");
        } else {
            RCLCPP_INFO(logger, "Automatic Clock Alignment: Offset is %.3f seconds.", initial_clock_offset_ / 1e9);
        }
        clock_offset_initialized_ = true;
    }
}

void ClockAligner::updateCameraTime(uint64_t ts_header, uint64_t ts_arrival, const rclcpp::Logger& logger) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clock_offset_initialized_) return;
    initial_clock_offset_ = static_cast<int64_t>(ts_arrival) - static_cast<int64_t>(ts_header);
    if (std::abs(initial_clock_offset_) < 10000000000LL) { // < 10s
        initial_clock_offset_ = 0;
        RCLCPP_INFO(logger, "Deterministic Clock Alignment: Sensors are already in the same clock domain. Offset is 0.");
    } else {
        RCLCPP_INFO(logger, "Deterministic Clock Alignment: Offset computed from Camera Frame is %.3f seconds.", initial_clock_offset_ / 1e9);
    }
    clock_offset_initialized_ = true;
}

void ClockAligner::updateLidarTime(uint64_t ts_ns, const rclcpp::Logger& logger) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clock_offset_initialized_) return;
    if (first_lidar_ts_ == 0) {
        first_lidar_ts_ = ts_ns;
    }
    if (first_cam_ts_ > 0) {
        initial_clock_offset_ = static_cast<int64_t>(first_lidar_ts_) - static_cast<int64_t>(first_cam_ts_);
        if (std::abs(initial_clock_offset_) < 10000000000LL) { // < 10s
            initial_clock_offset_ = 0;
            RCLCPP_INFO(logger, "Automatic Clock Alignment: Sensors are already in the same clock domain. Offset is 0.");
        } else {
            RCLCPP_INFO(logger, "Automatic Clock Alignment: Offset is %.3f seconds.", initial_clock_offset_ / 1e9);
        }
        clock_offset_initialized_ = true;
    }
}

bool ClockAligner::isInitialized() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return clock_offset_initialized_;
}

uint64_t ClockAligner::alignTimestamp(uint64_t ts_ns) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (clock_offset_initialized_) {
        return static_cast<uint64_t>(static_cast<int64_t>(ts_ns) - initial_clock_offset_);
    }
    return ts_ns;
}

int64_t ClockAligner::getOffset() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return initial_clock_offset_;
}

} // namespace fs_fusion
