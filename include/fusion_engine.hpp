#ifndef LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_

#include "pipeline_config.hpp"
#include "types.hpp"

#include <opencv2/core.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <vector>

namespace fs_fusion {

/// One cone seen by the camera.
struct MaskObject {
    uint8_t class_id = kUnknown;
    int area = 0;               ///< pixels of the mask
    cv::Rect box;               ///< in mask pixels
    cv::Point2d centroid;       ///< in mask pixels
};

/// Mask split into cones: labels(v, u) is an index in objects; 0 is the background.
struct MaskSegmentation {
    cv::Mat labels;                      ///< CV_32S
    std::vector<MaskObject> objects{1};
};

/// Distance of a cone estimated from its height in the image.
struct SizeDepth {
    double depth = 0.0;   ///< along the optical axis (m)
    double sigma = 0.0;   ///< standard deviation (m)
};

struct FusionResult {
    std::vector<ConeDetection> cones;    ///< every cone, each one listed once
    int count(ConeSource source, bool only_in_fov = true) const;
};

/**
 * @class FusionEngine
 * @brief Matches the LiDAR clusters with the cones segmented by the camera. No ROS dependencies.
 */
class FusionEngine {
public:
    using Cloud = pcl::PointCloud<pcl::PointXYZI>;

    explicit FusionEngine(const PipelineConfig& config) : config_(config) {}

    /**
     * @brief Splits the mask into cones.
     * @param semantic mono8, 0 = background, otherwise ConeClass.
     * @param instance mono8, 0 = background, otherwise detection index. If it is empty, connected
     *                 components of each class are used: touching cones of the same class are merged.
     */
    MaskSegmentation segment(const cv::Mat& semantic, const cv::Mat& instance) const;

    /**
     * @brief Fuses a scan.
     * @param clusters Point indices of every LiDAR cone in cone_points.
     * @param obstacles Every non-ground point, used to place the cones seen only by the camera.
     * @param T_camera_lidar LiDAR to camera optical frame, ego motion included.
     */
    FusionResult fuse(const Cloud& cone_points, const std::vector<std::vector<int>>& clusters, const Cloud& obstacles,
                      const MaskSegmentation& mask, const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const;

    /**
     * @brief Distance of a camera object from its size, without the LiDAR.
     *
     * The relative error was measured against the LiDAR on the April bag (scripts/evaluate_distance.py):
     * 2% from the height of the cones, plus one pixel of the mask.
     */
    static SizeDepth sizeDepth(const MaskObject& object, const cv::Size& mask_size, const CameraModel& camera);

private:
    struct Match {
        int object = 0;
        double overlap = 0.0;
        double depth = 0.0;
        float height = 0.0f;
    };

    Match matchCluster(const Cloud& cloud, const std::vector<int>& indices, const MaskSegmentation& mask,
                       const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const;
    /// The whole cone is in the image: its height can be trusted.
    bool fullyVisible(size_t object, const MaskSegmentation& mask) const;
    std::vector<ConeDetection> cameraOnlyCones(const Cloud& obstacles, const std::vector<bool>& matched, const MaskSegmentation& mask,
                                               const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const;

    PipelineConfig config_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_FUSION_ENGINE_HPP_
