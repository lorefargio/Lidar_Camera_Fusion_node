#ifndef LIDAR_CAMERA_FUSION_NODE_FUSION_STATISTICS_HPP_
#define LIDAR_CAMERA_FUSION_NODE_FUSION_STATISTICS_HPP_

#include "fusion_engine.hpp"

#include <array>
#include <deque>
#include <string>

namespace fs_fusion {

/// Processing times of one scan (ms).
struct StageTimes {
    double tf = 0.0;
    double conversions = 0.0;
    double fusion = 0.0;
    double render = 0.0;   ///< debug image, only when somebody needs it
    double total() const { return tf + conversions + fusion + render; }
};

/**
 * @class FusionStatistics
 * @brief Collects the metrics of a run in a bounded amount of memory (the last hour at 10 Hz).
 *
 * Only scans with at least one cone in the camera view contribute to the ratios, which are always
 * between 0 and 100%:
 *   fused ratio       = fused / LiDAR cones in view
 *   classified ratio  = (fused + camera-only) / all cones in view
 * Cones placed only by their size in the image are counted apart, and are not in the ratios.
 */
class FusionStatistics {
public:
    void add(const FusionResult& result, const StageTimes& times);
    size_t scans() const { return frames_.size(); }
    std::string summary() const;
    bool saveCsv(const std::string& path) const;

    static double fusedRatio(int fused, int camera_only, int lidar_only);
    static double classifiedRatio(int fused, int camera_only, int lidar_only);

private:
    struct Frame {
        StageTimes times;
        int fused, camera_only, lidar_only, camera_size;
    };
    static constexpr size_t kMaxFrames = 36000;
    std::deque<Frame> frames_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_FUSION_STATISTICS_HPP_
