#ifndef LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_
#define LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_

#include "fusion_engine.hpp"
#include "transform_manager.hpp"

#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>

#include <condition_variable>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

namespace fs_fusion {

/**
 * @class VisualizerHUD
 * @brief Draws the result on the camera image and records it to a video in a background thread.
 */
class VisualizerHUD {
public:
    VisualizerHUD(const rclcpp::Logger& logger, const PipelineConfig& config);
    /// Writes the frames still in the queue (at most kMaxQueue) and closes the file.
    ~VisualizerHUD();

    void render(cv::Mat& image, const MaskSegmentation& mask, const FusionEngine::Cloud& obstacles, const FusionResult& result,
                const TransformManager::Result& transform, const CameraModel& camera) const;

    /// Never blocks: if the encoder is slower than the fusion, the oldest frame is dropped.
    void queueFrame(const cv::Mat& frame);

private:
    void writerLoop();
    bool openWriter(const cv::Size& size);

    static constexpr size_t kMaxQueue = 30;

    rclcpp::Logger logger_;
    PipelineConfig config_;
    cv::VideoWriter writer_;
    std::string video_path_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::queue<cv::Mat> queue_;
    bool stop_ = false;
    size_t dropped_ = 0;
    std::thread thread_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_
