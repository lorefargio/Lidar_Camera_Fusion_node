#include "fusion_pipeline.hpp"

#include <cv_bridge/cv_bridge.h>
#include <pcl_conversions/pcl_conversions.h>

#include <chrono>
#include <cmath>
#include <map>

namespace fs_fusion {

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr double kReliableRange = 12.0;  // (m) closer than this both sensors see a cone, if it is there

double msSince(SteadyClock::time_point& start) {
    const auto now = SteadyClock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - start).count();
    start = now;
    return ms;
}

template <typename Msg>
int64_t stampOf(const Msg& msg) {
    return static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL + msg->header.stamp.nanosec;
}

/// The LiDAR node writes the cone number, starting from 1, in the intensity.
std::vector<std::vector<int>> groupByCone(const FusionEngine::Cloud& cloud) {
    std::map<int, std::vector<int>> groups;
    for (size_t i = 0; i < cloud.size(); ++i) {
        const int cone = static_cast<int>(std::lround(cloud.points[i].intensity));
        if (cone > 0) groups[cone].push_back(static_cast<int>(i));
    }
    std::vector<std::vector<int>> clusters;
    clusters.reserve(groups.size());
    for (auto& [cone, indices] : groups) clusters.push_back(std::move(indices));
    return clusters;
}

} // namespace

FusionPipeline::FusionPipeline(const PipelineConfig& config, const rclcpp::Logger& logger, const rclcpp::Clock::SharedPtr& clock)
    : config_(config), logger_(logger), clock_(clock), transforms_(clock, config), engine_(config), tracker_(config), hud_(logger, config) {}

FusionPipeline::~FusionPipeline() {
    if (statistics_.scans() == 0) return;
    RCLCPP_INFO(logger_, "%s\n  Motion compensation: %zu exact, %zu with late odometry, %zu without odometry\n  Tracker: realigned %zu times and reset %zu times for jumps of the odometry",
                statistics_.summary().c_str(), exact_, delayed_, uncompensated_, tracker_.alignments(), tracker_.resets());
    if (!config_.profile_path.empty() && !statistics_.saveCsv(config_.profile_path)) {
        RCLCPP_ERROR(logger_, "Cannot write %s", config_.profile_path.c_str());
    }
}

void FusionPipeline::handleRestart(bool restarted) {
    if (!restarted) return;
    RCLCPP_WARN(logger_, "The time went back: clearing the caches.");
    images_.clear();
    semantic_masks_.clear();
    instance_masks_.clear();
    cone_points_.clear();
    obstacles_.clear();
    transforms_.clear();
    tracker_.reset();
    last_stamp_ns_ = 0;
}

void FusionPipeline::addImage(const Image& msg) { images_.add(stampOf(msg), msg); }
void FusionPipeline::addSemanticMask(const Image& msg) { semantic_masks_.add(stampOf(msg), msg); }
void FusionPipeline::addInstanceMask(const Image& msg) { instance_masks_.add(stampOf(msg), msg); }

std::optional<FusionPipeline::Output> FusionPipeline::addConePoints(const Cloud& msg, const std::optional<CameraModel>& camera, bool render) {
    const bool restarted = cone_points_.add(stampOf(msg), msg);
    handleRestart(restarted);
    if (restarted) cone_points_.add(stampOf(msg), msg);
    return tryFuse(stampOf(msg), camera, render);
}

std::optional<FusionPipeline::Output> FusionPipeline::addObstacles(const Cloud& msg, const std::optional<CameraModel>& camera, bool render) {
    const bool restarted = obstacles_.add(stampOf(msg), msg);
    handleRestart(restarted);
    if (restarted) obstacles_.add(stampOf(msg), msg);
    return tryFuse(stampOf(msg), camera, render);
}

cv::Mat FusionPipeline::wrapMask(const Image& msg) const {
    if (!msg) return {};
    if (msg->encoding != "mono8" || msg->width == 0 || msg->height == 0 || msg->step < msg->width ||
        msg->data.size() < static_cast<size_t>(msg->step) * msg->height) {
        RCLCPP_ERROR_THROTTLE(logger_, *clock_, 2000, "Invalid mask: %s %ux%u, step %u, %zu bytes",
                              msg->encoding.c_str(), msg->width, msg->height, msg->step, msg->data.size());
        return {};
    }
    return cv::Mat(static_cast<int>(msg->height), static_cast<int>(msg->width), CV_8UC1, const_cast<uint8_t*>(msg->data.data()), msg->step);
}

std::optional<FusionPipeline::Output> FusionPipeline::tryFuse(int64_t stamp_ns, const std::optional<CameraModel>& camera, bool render) {
    const Cloud cone_msg = cone_points_.closest(stamp_ns, 0);
    const Cloud obstacle_msg = obstacles_.closest(stamp_ns, 0);
    if (!cone_msg || !obstacle_msg || stamp_ns == last_stamp_ns_) return std::nullopt;
    last_stamp_ns_ = stamp_ns;

    Output out;
    out.header = cone_msg->header;
    StageTimes times;
    auto clock = SteadyClock::now();

    // Scan time in the clock of the camera
    const int64_t scan_ns = stamp_ns + static_cast<int64_t>(config_.timeshift_ms * 1e6);
    const Image mask_msg = semantic_masks_.closest(scan_ns, static_cast<int64_t>(config_.mask_window_ms * 1e6));
    const cv::Mat semantic = wrapMask(mask_msg);

    FusionEngine::Cloud cone_points, obstacles;
    pcl::fromROSMsg(*cone_msg, cone_points);
    pcl::fromROSMsg(*obstacle_msg, obstacles);
    const auto clusters = groupByCone(cone_points);

    if (semantic.empty() || !camera) {
        // The position of the cones is still useful without their colour
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000, "%s: publishing the LiDAR cones without class.",
                             camera ? "No camera mask close to the scan" : "No CameraInfo yet");
        out.result = engine_.fuse(cone_points, clusters, obstacles, MaskSegmentation{}, Eigen::Isometry3d::Identity(), CameraModel{});
        return out;
    }
    times.conversions = msSince(clock);

    const std::string frame = mask_msg->header.frame_id.empty() ? config_.camera_optical_frame : mask_msg->header.frame_id;
    const auto transform = transforms_.lookup(frame, mask_msg->header.stamp, rclcpp::Time(scan_ns, rclcpp::Time(mask_msg->header.stamp).get_clock_type()));
    switch (transform.motion) {
        case TransformManager::Motion::kExact: ++exact_; break;
        case TransformManager::Motion::kDelayed: ++delayed_; break;
        case TransformManager::Motion::kNone:
            ++uncompensated_;
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "No odometry in TF: the motion between scan and image is not compensated.");
            break;
    }
    times.tf = msSince(clock);

    const int64_t mask_ns = stampOf(mask_msg);
    const MaskSegmentation mask = engine_.segment(semantic, wrapMask(instance_masks_.closest(mask_ns, 0)));
    out.result = engine_.fuse(cone_points, clusters, obstacles, mask, transform.T_camera_lidar, *camera);
    if (config_.use_tracker && transform.T_world_lidar && tracker_.accepts(stamp_ns)) {
        out.tracks = tracker_.update(out.result.cones, *transform.T_world_lidar, stamp_ns, [&](const Eigen::Vector3d& p) {
            Eigen::Vector2d uv;
            return p.head<2>().norm() < kReliableRange && camera->project(transform.T_camera_lidar * p, uv);
        });
        out.tracks_frame = transform.world_frame;
    }
    times.fusion = msSince(clock);

    if (render || config_.write_video) {
        // The image the mask was computed from, not the one closest to the scan
        const Image image_msg = images_.closest(mask_ns, 5000000);
        if (image_msg) {
            try {
                out.debug_image = cv_bridge::toCvCopy(*image_msg, "bgr8")->image;
                out.image_header = image_msg->header;
                hud_.render(out.debug_image, mask, obstacles, out.result, transform, *camera);
                if (config_.write_video) hud_.queueFrame(out.debug_image);
            } catch (const cv_bridge::Exception& e) {
                RCLCPP_ERROR_THROTTLE(logger_, *clock_, 2000, "Debug image: %s", e.what());
                out.debug_image.release();
            }
        }
        times.render = msSince(clock);
    }

    statistics_.add(out.result, times);
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000, "In view: %d fused, %d camera-only, %d LiDAR-only, %d by size | %zu tracks | %.2f ms (+%.2f ms rendering)",
                         out.result.count(ConeSource::kFused), out.result.count(ConeSource::kCameraOnly),
                         out.result.count(ConeSource::kLidarOnly), out.result.count(ConeSource::kCameraSize), out.tracks.size(), times.total() - times.render, times.render);
    return out;
}

} // namespace fs_fusion
