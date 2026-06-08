#ifndef LIDAR_CAMERA_FUSION_NODE_DATA_CACHE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_DATA_CACHE_HPP_

#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <mutex>
#include <map>
#include <memory>

namespace fs_fusion {

/**
 * @class DataCache
 * @brief Thread-safe sliding window caching system for raw and segmented sensor feeds.
 */
class DataCache {
public:
    DataCache() = default;
    ~DataCache() = default;

    /**
     * @brief Adds raw camera frame image.
     */
    void addRawImage(uint64_t ts, sensor_msgs::msg::Image::ConstSharedPtr msg);

    /**
     * @brief Adds pre-deskewed/pre-segmented obstacles point cloud.
     */
    void addConePoints(uint64_t ts, sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);

    /**
     * @brief Adds neural network segmented camera mask.
     */
    void addCameraMask(uint64_t ts, sensor_msgs::msg::Image::ConstSharedPtr msg);

    /**
     * @brief Adds YOLO 2D bounding box detections.
     */
    void addDetection(uint64_t ts, vision_msgs::msg::Detection2DArray::ConstSharedPtr msg);

    /**
     * @brief Matches nearest camera mask within maximum search window.
     */
    sensor_msgs::msg::Image::ConstSharedPtr matchCameraMask(uint64_t t_lidar_aligned, int64_t max_window_ns = 110000000LL);

    /**
     * @brief Matches nearest YOLO detection array within maximum search window.
     */
    vision_msgs::msg::Detection2DArray::ConstSharedPtr matchDetection(uint64_t t_lidar_aligned, int64_t max_window_ns = 110000000LL);

    /**
     * @brief Matches nearest raw camera frame within maximum search window.
     */
    sensor_msgs::msg::Image::ConstSharedPtr matchRawImage(uint64_t t_ref, int64_t match_window);

    /**
     * @brief Matches nearest cone points scan within maximum search window.
     */
    sensor_msgs::msg::PointCloud2::ConstSharedPtr matchConePoints(uint64_t t_lidar_aligned_ts);

private:
    std::mutex mutex_;
    std::map<uint64_t, sensor_msgs::msg::Image::ConstSharedPtr> raw_image_cache_;
    std::map<uint64_t, sensor_msgs::msg::PointCloud2::ConstSharedPtr> cone_points_cache_;
    std::map<uint64_t, sensor_msgs::msg::Image::ConstSharedPtr> camera_mask_cache_;
    std::map<uint64_t, vision_msgs::msg::Detection2DArray::ConstSharedPtr> detection_cache_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_DATA_CACHE_HPP_
