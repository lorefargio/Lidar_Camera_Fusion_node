#ifndef LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_
#define LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_

#include <string>

namespace fs_fusion {

/**
 * @struct PipelineConfig
 * @brief Parameters for configuring the Lidar-Camera Fusion Pipeline.
 */
struct PipelineConfig {
    double roll_adj{0.0};
    double pitch_adj{0.0};
    double yaw_adj{0.0};
    double timeshift_ms{0.0};
    double vio_latency_ms{33.0};
    double max_depth{20.0};
    int point_size{1};
    bool write_video{false};
    std::string video_output_path{"fused_deskewed_hud.mp4"};
    bool use_deskewing{true};
    bool fallback_static_tf{true};
    double video_fps{10.0};
    double camera_depth_clustering_tol{0.6};
    double camera_depth_coherence_tol{0.2};
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_
