#ifndef LIDAR_CAMERA_FUSION_NODE_CONE_TRACKER_HPP_
#define LIDAR_CAMERA_FUSION_NODE_CONE_TRACKER_HPP_

#include "pipeline_config.hpp"
#include "types.hpp"

#include <Eigen/Geometry>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace fs_fusion {

/// A cone followed over time. Cones do not move, so its position is in the frame of the odometry.
struct TrackedCone {
    uint32_t id = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();   ///< odometry frame (m)
    Eigen::Matrix2d covariance = Eigen::Matrix2d::Zero(); ///< of x and y (m^2)
    uint8_t class_id = kUnknown;                          ///< most voted ConeClass
    float confidence = 0.0f;                              ///< that it is a cone of this class, 0-1
    uint32_t observations = 0;
    int missed = 0;                                       ///< scans since the last observation
};

/**
 * @class ConeTracker
 * @brief Gives the cones a stable identity, remembers their class and bridges short gaps. No ROS dependencies.
 *
 * One Kalman filter per cone. The uncertainty of a measurement is an ellipse aligned with the line of
 * sight, so a distance estimated by the camera alone hardly moves a cone measured by the LiDAR.
 */
class ConeTracker {
public:
    /// True if the sensors should see a cone at this position of the LiDAR frame.
    using Visibility = std::function<bool(const Eigen::Vector3d&)>;

    explicit ConeTracker(const PipelineConfig& config) : config_(config) {}

    /// False for a scan older than the last one: after a delay they can arrive out of order.
    bool accepts(int64_t stamp_ns) const { return stamp_ns > last_stamp_ns_; }

    /// Adds the cones of a scan, newer than the last one. Returns the confirmed tracks, seen in the last track_max_missed scans.
    std::vector<TrackedCone> update(const std::vector<ConeDetection>& cones, const Eigen::Isometry3d& T_world_lidar,
                                    int64_t stamp_ns, const Visibility& visible);

    /// Forgets every cone. The identifiers are not used again.
    void reset();
    size_t size() const { return tracks_.size(); }
    size_t resets() const { return resets_; }
    size_t alignments() const { return alignments_; }

private:
    struct Track {
        TrackedCone cone;
        std::array<float, 6> votes{};
        int class_observations = 0;
        int unconfirmed = 0;      ///< seen by the LiDAR in the image, but not by the camera
        int64_t last_seen_ns = 0;
    };
    struct Measurement {
        Eigen::Vector3d position;
        Eigen::Vector2d ray;
        double sigma_range, sigma_lateral;
        Eigen::Matrix2d covariance;
    };

    Measurement toWorld(const ConeDetection& cone, const Eigen::Isometry3d& T_world_lidar) const;
    /// Moves the tracks when the odometry jumps: every cone seems to have moved by the same amount.
    void align(const std::vector<Measurement>& measurements);
    std::optional<double> gate(const Track& track, const Measurement& m, bool visual) const;
    void correct(Track& track, const ConeDetection& cone, const Measurement& m, int64_t stamp_ns) const;

    PipelineConfig config_;
    std::vector<Track> tracks_;
    uint32_t next_id_ = 1;
    int64_t last_stamp_ns_ = 0;
    Eigen::Isometry3d last_pose_ = Eigen::Isometry3d::Identity();
    size_t resets_ = 0;
    size_t alignments_ = 0;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_CONE_TRACKER_HPP_
