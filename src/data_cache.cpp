#include "data_cache.hpp"
#include <iostream>

namespace fs_fusion {

void DataCache::addRawImage(uint64_t ts, sensor_msgs::msg::Image::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    raw_image_cache_[ts] = msg;
    while (raw_image_cache_.size() > 100) {
        raw_image_cache_.erase(raw_image_cache_.begin());
    }
}

void DataCache::addConePoints(uint64_t ts, sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    cone_points_cache_[ts] = msg;
    while (cone_points_cache_.size() > 50) {
        cone_points_cache_.erase(cone_points_cache_.begin());
    }
}

void DataCache::addCameraMask(uint64_t ts, sensor_msgs::msg::Image::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    camera_mask_cache_[ts] = msg;
    while (camera_mask_cache_.size() > 100) {
        camera_mask_cache_.erase(camera_mask_cache_.begin());
    }
}

void DataCache::addDetection(uint64_t ts, vision_msgs::msg::Detection2DArray::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(mutex_);
    detection_cache_[ts] = msg;
    while (detection_cache_.size() > 100) {
        detection_cache_.erase(detection_cache_.begin());
    }
}

sensor_msgs::msg::Image::ConstSharedPtr DataCache::matchCameraMask(uint64_t t_lidar_aligned, int64_t max_window_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (camera_mask_cache_.empty()) return nullptr;

    auto it = camera_mask_cache_.lower_bound(t_lidar_aligned);
    uint64_t t_best = 0;
    sensor_msgs::msg::Image::ConstSharedPtr matched_mask = nullptr;

    if (it != camera_mask_cache_.end()) {
        t_best = it->first;
        matched_mask = it->second;
    }
    if (it != camera_mask_cache_.begin()) {
        auto prev = std::prev(it);
        if (!matched_mask || std::abs(static_cast<int64_t>(prev->first - t_lidar_aligned)) < std::abs(static_cast<int64_t>(t_best - t_lidar_aligned))) {
            matched_mask = prev->second;
            t_best = prev->first;
        }
    }

    if (std::abs(static_cast<int64_t>(t_best - t_lidar_aligned)) > max_window_ns) {
        return nullptr;
    }
    return matched_mask;
}

vision_msgs::msg::Detection2DArray::ConstSharedPtr DataCache::matchDetection(uint64_t t_lidar_aligned, int64_t max_window_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (detection_cache_.empty()) return nullptr;

    auto it = detection_cache_.lower_bound(t_lidar_aligned);
    uint64_t t_best = 0;
    vision_msgs::msg::Detection2DArray::ConstSharedPtr matched_det = nullptr;

    if (it != detection_cache_.end()) {
        t_best = it->first;
        matched_det = it->second;
    }
    if (it != detection_cache_.begin()) {
        auto prev = std::prev(it);
        if (!matched_det || std::abs(static_cast<int64_t>(prev->first - t_lidar_aligned)) < std::abs(static_cast<int64_t>(t_best - t_lidar_aligned))) {
            matched_det = prev->second;
            t_best = prev->first;
        }
    }

    if (std::abs(static_cast<int64_t>(t_best - t_lidar_aligned)) > max_window_ns) {
        return nullptr;
    }
    return matched_det;
}

sensor_msgs::msg::Image::ConstSharedPtr DataCache::matchRawImage(uint64_t t_ref, int64_t match_window) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (raw_image_cache_.empty()) return nullptr;

    auto it = raw_image_cache_.lower_bound(t_ref);
    uint64_t best_ts = 0;
    sensor_msgs::msg::Image::ConstSharedPtr best_img = nullptr;

    if (it != raw_image_cache_.end()) {
        best_ts  = it->first;
        best_img = it->second;
    }
    if (it != raw_image_cache_.begin()) {
        auto prev = std::prev(it);
        if (!best_img || std::abs(static_cast<int64_t>(prev->first) - static_cast<int64_t>(t_ref))
                    < std::abs(static_cast<int64_t>(best_ts) - static_cast<int64_t>(t_ref))) {
            best_ts  = prev->first;
            best_img = prev->second;
        }
    }

    if (best_img && std::abs(static_cast<int64_t>(best_ts) - static_cast<int64_t>(t_ref)) <= match_window) {
        return best_img;
    }
    return nullptr;
}

sensor_msgs::msg::PointCloud2::ConstSharedPtr DataCache::matchConePoints(uint64_t t_lidar_aligned_ts) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cone_points_cache_.empty()) return nullptr;

    auto it = cone_points_cache_.lower_bound(t_lidar_aligned_ts);
    uint64_t best_ts = 0;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr best_cloud = nullptr;

    if (it != cone_points_cache_.end()) {
        best_ts = it->first;
        best_cloud = it->second;
    }
    if (it != cone_points_cache_.begin()) {
        auto prev = std::prev(it);
        if (!best_cloud || std::abs(static_cast<int64_t>(prev->first) - static_cast<int64_t>(t_lidar_aligned_ts))
                    < std::abs(static_cast<int64_t>(best_ts) - static_cast<int64_t>(t_lidar_aligned_ts))) {
            best_ts = prev->first;
            best_cloud = prev->second;
        }
    }

    // Since they come from the same LiDAR scan, they must have the exact same timestamp (tolerance: 10 ms)
    static constexpr int64_t kMaxLidarWindowNs = 10000000LL; // 10 ms
    int64_t diff = std::abs(static_cast<int64_t>(best_ts) - static_cast<int64_t>(t_lidar_aligned_ts));
    if (best_cloud && diff <= kMaxLidarWindowNs) {
        return best_cloud;
    }
    
    std::cerr << "[DEBUG DATA_CACHE] Match failed! Target: " << t_lidar_aligned_ts 
              << ", Best found: " << best_ts 
              << ", Diff: " << (static_cast<int64_t>(best_ts) - static_cast<int64_t>(t_lidar_aligned_ts)) / 1e6 << " ms"
              << ", Cache size: " << cone_points_cache_.size() << std::endl;
    return nullptr;
}

} // namespace fs_fusion
