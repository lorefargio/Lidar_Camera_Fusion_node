#ifndef LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_
#define LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_

#include <string>
#include <vector>

namespace fs_fusion {

/// Parameters of the fusion. See config/fusion.yaml for the description of each one.
struct PipelineConfig {
    std::vector<double> extrinsic_rotation;
    std::vector<double> extrinsic_translation;
    double roll{0.0};
    double pitch{0.0};
    double yaw{0.0};

    double timeshift_ms{0.0};
    double mask_window_ms{60.0};
    double tf_timeout_ms{30.0};
    bool fallback_static_tf{true};
    std::string camera_optical_frame{"zed_left_camera_frame_optical"};

    double max_depth{25.0};
    double max_visual_depth{30.0};
    int min_visual_height{12};
    double min_overlap{0.6};
    int min_mask_area{15};
    double merge_distance{0.5};
    double camera_depth_clustering_tol{0.6};
    double camera_depth_coherence_tol{0.1};

    bool use_tracker{true};
    int track_confirmations{3};
    int track_max_missed{3};
    double track_memory_s{10.0};

    bool write_video{false};
    std::string video_output_path{"fused_deskewed_hud.mp4"};
    double video_fps{10.0};
    int point_size{1};
    std::string profile_path;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_PIPELINE_CONFIG_HPP_
