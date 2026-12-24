#ifndef LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_
#define LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_

#include <Eigen/Dense>
#include <cstdint>

namespace fs_fusion {

/// Values of the semantic mask: YOLO class index + 1, in the order of the names stored in the model.
enum ConeClass : uint8_t {
    kUnknown = 0,
    kBlue = 1,
    kKnockedOver = 2,
    kBigOrange = 3,
    kOrange = 4,
    kYellow = 5,
};

/// Where a cone comes from.
enum class ConeSource : uint8_t {
    kLidarOnly = 0,   ///< LiDAR cluster without a camera match: position known, class unknown
    kFused = 1,       ///< LiDAR cluster matched with a camera detection
    kCameraOnly = 2,  ///< camera detection placed with the LiDAR points inside its mask
    kCameraSize = 3,  ///< camera detection without LiDAR points: distance from its size in the image
};

struct ConeDetection {
    Eigen::Vector3f position = Eigen::Vector3f::Zero();  ///< LiDAR frame (m)
    uint8_t class_id = kUnknown;                         ///< ConeClass
    float confidence = 0.0f;                             ///< of the class, 0-1; 0 when unknown
    ConeSource source = ConeSource::kLidarOnly;
    bool in_fov = false;                                 ///< inside the camera image
    float sigma_range = 0.03f;                           ///< standard deviation along the line of sight (m)
    float sigma_lateral = 0.03f;                         ///< standard deviation across it, on the ground (m)
    int object = 0;                                      ///< index in MaskSegmentation::objects, 0 = none
};

/// Rectified camera: 3x4 projection matrix and the image size it refers to.
struct CameraModel {
    Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
    int width = 0;
    int height = 0;

    /// Pixel of a point in the optical frame. False if it is behind the camera or outside the image.
    bool project(const Eigen::Vector3d& p, Eigen::Vector2d& uv) const {
        if (p.z() < 0.1) return false;
        const Eigen::Vector3d h = P * p.homogeneous();
        uv = h.hnormalized();
        return uv.x() >= 0 && uv.x() < width && uv.y() >= 0 && uv.y() < height;
    }

    /// Point of the optical frame at a given depth on the ray of a pixel.
    Eigen::Vector3d backProject(const Eigen::Vector2d& uv, double depth) const {
        return {((uv.x() - P(0, 2)) * depth - P(0, 3)) / P(0, 0), ((uv.y() - P(1, 2)) * depth - P(1, 3)) / P(1, 1), depth};
    }
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_TYPES_HPP_
