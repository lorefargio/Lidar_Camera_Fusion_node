#include "lidar_camera_fusion_node.hpp"

#include <cv_bridge/cv_bridge.h>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options), config_(loadConfig()) {
    pipeline_ = std::make_unique<FusionPipeline>(config_, get_logger(), get_clock());

    const std::string image_topic = declare_parameter("image_topic", "/zed/zed_node/rgb/color/rect/image");
    const std::string info_topic = declare_parameter("camera_info_topic", "/zed/zed_node/rgb/color/rect/camera_info");
    const auto best_effort = rclcpp::SensorDataQoS().keep_last(10);
    const auto reliable = rclcpp::QoS(rclcpp::KeepLast(30)).reliable();

    cone_points_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>("/perception/cone_points", best_effort,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { publish(pipeline_->addConePoints(msg, camera_, renderRequested())); });
    obstacles_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>("/perception/obstacles", best_effort,
        [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) { publish(pipeline_->addObstacles(msg, camera_, renderRequested())); });
    semantic_sub_ = create_subscription<sensor_msgs::msg::Image>("/perception/camera_mask_canvas", reliable,
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { pipeline_->addSemanticMask(msg); });
    instance_sub_ = create_subscription<sensor_msgs::msg::Image>("/perception/camera_instance_mask", reliable,
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { pipeline_->addInstanceMask(msg); });
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(image_topic, reliable,
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { if (renderRequested()) pipeline_->addImage(msg); });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(info_topic, reliable,
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) { onCameraInfo(*msg); });

    cones_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/cones", rclcpp::QoS(5).reliable());
    if (config_.use_tracker) tracks_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/tracked_cones", rclcpp::QoS(5).reliable());
    markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/fusion/markers", rclcpp::QoS(5).reliable());
    debug_pub_ = create_publisher<sensor_msgs::msg::Image>("/fusion/debug_projection", best_effort);
    RCLCPP_INFO(get_logger(), "LiDAR-camera fusion ready.");
}

PipelineConfig LidarCameraFusionNode::loadConfig() {
    PipelineConfig c;
    // Defaults come from PipelineConfig. Extrinsics have none: TransformManager stops the node if they are missing.
    const auto load = [this](const char* name, auto& value) { value = declare_parameter(name, value); };
    load("extrinsic_rotation", c.extrinsic_rotation);
    load("extrinsic_translation", c.extrinsic_translation);
    load("roll", c.roll);
    load("pitch", c.pitch);
    load("yaw", c.yaw);
    load("timeshift_ms", c.timeshift_ms);
    load("mask_window_ms", c.mask_window_ms);
    load("tf_timeout_ms", c.tf_timeout_ms);
    load("fallback_static_tf", c.fallback_static_tf);
    load("camera_optical_frame", c.camera_optical_frame);
    load("max_depth", c.max_depth);
    load("max_visual_depth", c.max_visual_depth);
    load("min_visual_height", c.min_visual_height);
    load("min_overlap", c.min_overlap);
    load("min_mask_area", c.min_mask_area);
    load("merge_distance", c.merge_distance);
    load("camera_depth_clustering_tol", c.camera_depth_clustering_tol);
    load("camera_depth_coherence_tol", c.camera_depth_coherence_tol);
    load("use_tracker", c.use_tracker);
    load("track_confirmations", c.track_confirmations);
    load("track_max_missed", c.track_max_missed);
    load("track_memory_s", c.track_memory_s);
    load("write_video", c.write_video);
    load("video_output_path", c.video_output_path);
    load("video_fps", c.video_fps);
    load("point_size", c.point_size);
    load("profile_path", c.profile_path);
    return c;
}

void LidarCameraFusionNode::onCameraInfo(const sensor_msgs::msg::CameraInfo& msg) {
    CameraModel camera;
    for (int i = 0; i < 12; ++i) camera.P(i / 4, i % 4) = msg.p[i];
    camera.width = static_cast<int>(msg.width);
    camera.height = static_cast<int>(msg.height);
    if (camera.width <= 0 || camera.height <= 0 || camera.P(0, 0) <= 0.0 || camera.P(1, 1) <= 0.0) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "CameraInfo without a valid projection matrix or image size.");
        return;
    }
    if (!camera_) RCLCPP_INFO(get_logger(), "Camera %dx%d, fx %.1f", camera.width, camera.height, camera.P(0, 0));
    camera_ = camera;
}

bool LidarCameraFusionNode::renderRequested() const {
    return config_.write_video || debug_pub_->get_subscription_count() > 0;
}

void LidarCameraFusionNode::publish(const std::optional<FusionPipeline::Output>& output) {
    if (!output) return;
    publishCones(*output);
    if (tracks_pub_ && !output->tracks_frame.empty()) publishTracks(*output);
    if (markers_pub_->get_subscription_count() > 0) publishMarkers(*output);
    if (!output->debug_image.empty() && debug_pub_->get_subscription_count() > 0) {
        debug_pub_->publish(*cv_bridge::CvImage(output->image_header, "bgr8", output->debug_image).toImageMsg());
    }
}

void LidarCameraFusionNode::publishCones(const FusionPipeline::Output& output) {
    auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    msg->header = output.header;
    using Field = sensor_msgs::msg::PointField;
    sensor_msgs::PointCloud2Modifier modifier(*msg);
    modifier.setPointCloud2Fields(8, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32,
                                  "confidence", 1, Field::FLOAT32, "class_id", 1, Field::UINT8, "source", 1, Field::UINT8,
                                  "sigma_range", 1, Field::FLOAT32, "sigma_lateral", 1, Field::FLOAT32);
    modifier.resize(output.result.cones.size());
    sensor_msgs::PointCloud2Iterator<float> x(*msg, "x"), y(*msg, "y"), z(*msg, "z"), confidence(*msg, "confidence"),
        sigma_range(*msg, "sigma_range"), sigma_lateral(*msg, "sigma_lateral");
    sensor_msgs::PointCloud2Iterator<uint8_t> class_id(*msg, "class_id"), source(*msg, "source");
    for (const auto& cone : output.result.cones) {
        *x = cone.position.x();
        *y = cone.position.y();
        *z = cone.position.z();
        *confidence = cone.confidence;
        *class_id = cone.class_id;
        *source = static_cast<uint8_t>(cone.source);
        *sigma_range = cone.sigma_range;
        *sigma_lateral = cone.sigma_lateral;
        ++x; ++y; ++z; ++confidence; ++class_id; ++source; ++sigma_range; ++sigma_lateral;
    }
    cones_pub_->publish(std::move(msg));
}

void LidarCameraFusionNode::publishTracks(const FusionPipeline::Output& output) {
    auto msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    msg->header.stamp = output.header.stamp;
    msg->header.frame_id = output.tracks_frame;
    using Field = sensor_msgs::msg::PointField;
    sensor_msgs::PointCloud2Modifier modifier(*msg);
    modifier.setPointCloud2Fields(10, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32,
                                  "confidence", 1, Field::FLOAT32, "class_id", 1, Field::UINT8, "id", 1, Field::UINT32,
                                  "observations", 1, Field::UINT32, "cov_xx", 1, Field::FLOAT32, "cov_xy", 1, Field::FLOAT32,
                                  "cov_yy", 1, Field::FLOAT32);
    modifier.resize(output.tracks.size());
    sensor_msgs::PointCloud2Iterator<float> x(*msg, "x"), y(*msg, "y"), z(*msg, "z"), confidence(*msg, "confidence"),
        cov_xx(*msg, "cov_xx"), cov_xy(*msg, "cov_xy"), cov_yy(*msg, "cov_yy");
    sensor_msgs::PointCloud2Iterator<uint32_t> id(*msg, "id"), observations(*msg, "observations");
    sensor_msgs::PointCloud2Iterator<uint8_t> class_id(*msg, "class_id");
    for (const auto& track : output.tracks) {
        *x = static_cast<float>(track.position.x());
        *y = static_cast<float>(track.position.y());
        *z = static_cast<float>(track.position.z());
        *confidence = track.confidence;
        *class_id = track.class_id;
        *id = track.id;
        *observations = track.observations;
        *cov_xx = static_cast<float>(track.covariance(0, 0));
        *cov_xy = static_cast<float>(track.covariance(0, 1));
        *cov_yy = static_cast<float>(track.covariance(1, 1));
        ++x; ++y; ++z; ++confidence; ++class_id; ++id; ++observations; ++cov_xx; ++cov_xy; ++cov_yy;
    }
    tracks_pub_->publish(std::move(msg));
}

void LidarCameraFusionNode::publishMarkers(const FusionPipeline::Output& output) {
    auto markers = std::make_unique<visualization_msgs::msg::MarkerArray>();
    visualization_msgs::msg::Marker marker;
    marker.header = output.header;
    marker.ns = "fused_cones";
    marker.action = visualization_msgs::msg::Marker::DELETEALL;
    markers->markers.push_back(marker);

    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.type = visualization_msgs::msg::Marker::CYLINDER;
    marker.pose.orientation.w = 1.0;
    for (const auto& cone : output.result.cones) {
        ++marker.id;
        marker.pose.position.x = cone.position.x();
        marker.pose.position.y = cone.position.y();
        marker.pose.position.z = cone.position.z();
        marker.scale.x = marker.scale.y = 0.2;
        marker.scale.z = cone.class_id == kBigOrange ? 0.505 : cone.class_id == kKnockedOver ? 0.2 : 0.325;
        const auto color = [&marker](float r, float g, float b, float a = 1.0f) {
            marker.color.r = r; marker.color.g = g; marker.color.b = b; marker.color.a = a;
        };
        switch (cone.class_id) {
            case kBlue: color(0, 0, 1); break;
            case kKnockedOver: color(1, 0, 1); break;
            case kBigOrange: color(1, 0, 0); break;
            case kOrange: color(1, 0.5f, 0); break;
            case kYellow: color(1, 1, 0); break;
            default: color(0.75f, 0.75f, 0.75f, 0.5f); break;
        }
        if (cone.source == ConeSource::kCameraSize) marker.color.a = 0.4f;
        markers->markers.push_back(marker);
    }
    markers_pub_->publish(std::move(markers));
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
