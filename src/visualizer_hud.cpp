#include "visualizer_hud.hpp"

#include <algorithm>
#include <cmath>

namespace fs_fusion {

namespace {

cv::Scalar classColor(uint8_t class_id) {
    switch (class_id) {
        case kBlue: return {255, 90, 0};
        case kKnockedOver: return {255, 0, 255};
        case kBigOrange: return {0, 0, 255};
        case kOrange: return {0, 165, 255};
        case kYellow: return {0, 255, 255};
        default: return {190, 190, 190};
    }
}

} // namespace

VisualizerHUD::VisualizerHUD(const rclcpp::Logger& logger, const PipelineConfig& config)
    : logger_(logger), config_(config), video_path_(config.video_output_path) {
    if (config_.write_video) thread_ = std::thread(&VisualizerHUD::writerLoop, this);
}

VisualizerHUD::~VisualizerHUD() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    condition_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void VisualizerHUD::queueFrame(const cv::Mat& frame) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push(frame.clone());
        if (queue_.size() > kMaxQueue) {
            queue_.pop();
            ++dropped_;
        }
    }
    condition_.notify_one();
}

bool VisualizerHUD::openWriter(const cv::Size& size) {
    if (writer_.open(video_path_, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), config_.video_fps, size)) return true;
    const size_t dot = video_path_.find_last_of('.');
    video_path_ = video_path_.substr(0, dot) + ".avi";
    RCLCPP_WARN(logger_, "MP4 encoder not available, trying MJPG: %s", video_path_.c_str());
    return writer_.open(video_path_, cv::CAP_OPENCV_MJPEG, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), config_.video_fps, size);
}

void VisualizerHUD::writerLoop() {
    size_t written = 0;
    while (true) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) break;
            frame = queue_.front();
            queue_.pop();
        }
        if (!writer_.isOpened() && !openWriter(frame.size())) {
            RCLCPP_ERROR(logger_, "Cannot write the video %s", config_.video_output_path.c_str());
            return;
        }
        writer_.write(frame);
        ++written;
    }
    if (written == 0) return;
    writer_.release();
    RCLCPP_INFO(logger_, "Video saved: %s (%zu frames, %zu dropped)", video_path_.c_str(), written, dropped_);
}

void VisualizerHUD::render(cv::Mat& image, const MaskSegmentation& mask, const FusionEngine::Cloud& obstacles, const FusionResult& result,
                           const TransformManager::Result& transform, const CameraModel& camera) const {
    const double image_x = static_cast<double>(image.cols) / camera.width, image_y = static_cast<double>(image.rows) / camera.height;
    const double mask_x = static_cast<double>(image.cols) / mask.labels.cols, mask_y = static_cast<double>(image.rows) / mask.labels.rows;

    const auto pixelOf = [&](const Eigen::Vector3f& p, cv::Point& pixel, double max_depth) {
        const Eigen::Vector3d in_camera = transform.T_camera_lidar * p.cast<double>();
        Eigen::Vector2d uv;
        if (in_camera.z() > max_depth || !camera.project(in_camera, uv)) return false;
        pixel = cv::Point(static_cast<int>(uv.x() * image_x), static_cast<int>(uv.y() * image_y));
        return true;
    };

    // LiDAR points that fall on a cone
    for (const auto& point : obstacles.points) {
        cv::Point pixel;
        if (!pixelOf(point.getVector3fMap(), pixel, config_.max_depth)) continue;
        const int label = mask.labels.at<int>(static_cast<int>(pixel.y / mask_y), static_cast<int>(pixel.x / mask_x));
        if (label > 0) cv::circle(image, pixel, config_.point_size, classColor(mask.objects[label].class_id), -1);
    }

    for (const auto& cone : result.cones) {
        cv::Point pixel;
        if (!cone.in_fov || !pixelOf(cone.position, pixel, std::max(config_.max_depth, config_.max_visual_depth) + 5.0)) continue;
        const cv::Scalar color = classColor(cone.class_id);
        cv::circle(image, pixel, 5, color, cone.source == ConeSource::kLidarOnly ? 1 : -1, cv::LINE_AA);
        cv::circle(image, pixel, 6, {255, 255, 255}, 1, cv::LINE_AA);

        cv::Point corner(pixel.x - 8, pixel.y - 10);
        if (cone.object > 0) {
            const cv::Rect& box = mask.objects[cone.object].box;
            const cv::Rect scaled(static_cast<int>(box.x * mask_x), static_cast<int>(box.y * mask_y),
                                  static_cast<int>(box.width * mask_x), static_cast<int>(box.height * mask_y));
            cv::rectangle(image, scaled, color, 2, cv::LINE_AA);
            corner = scaled.tl();
        }
        static const char* const kSources[] = {"L", "F", "CAM", "VIS"};
        const char* source = kSources[static_cast<int>(cone.source)];
        const std::string text = cone.source == ConeSource::kCameraSize
            ? cv::format("%.0f+-%.0fm [%s]", cone.position.norm(), std::ceil(cone.sigma_range), source)
            : cv::format("%.1fm [%s]", cone.position.norm(), source);
        const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.4, 1, nullptr);
        corner.y = std::max(size.height + 6, corner.y);
        cv::rectangle(image, cv::Rect(corner.x, corner.y - size.height - 6, size.width + 4, size.height + 6), {15, 15, 15}, -1);
        cv::putText(image, text, {corner.x + 2, corner.y - 4}, cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv::LINE_AA);
    }
}

} // namespace fs_fusion
