#ifndef LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_
#define LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_

#include "types.hpp"
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <vector>
#include <mutex>
#include <queue>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <string>
#include <utility>

namespace fs_fusion {

/**
 * @class VisualizerHUD
 * @brief Manages the debug HUD overlays, glassmorphic G-G diagrams, and multi-threaded video stream encoding.
 */
class VisualizerHUD {
public:
    /**
     * @brief Initializes color lookup tables and background worker thread for asynchronous video encoding.
     */
    VisualizerHUD(const rclcpp::Logger& logger,
                  bool write_video,
                  const std::string& video_output_path,
                  double video_fps,
                  int point_size,
                  double max_depth);

    /**
     * @brief Cleans up threads and flushes remaining video frame queue.
     */
    ~VisualizerHUD();

    /**
     * @brief Stops worker thread and writes remaining frames.
     */
    void shutdown();

    /**
     * @brief Self-healing VideoWriter initialization with CAP_OPENCV_MJPEG software fallbacks.
     */
    void initVideoWriter(int width, int height);

    /**
     * @brief Draws Concentric Neon G-G acceleration vector circle meters.
     */
    void drawGgDiagramHUD(cv::Mat& frame, const Eigen::Vector3d& accel);

    /**
     * @brief Background worker thread that compresses queued video frames at precise calibrated FPS.
     */
    void videoWriterWorker();

    /**
     * @brief Queues visual mat array frames asynchronously.
     */
    void queueFrame(const cv::Mat& frame);

    /**
     * @brief Triggers video stream reset (resets writer backends).
     */
    void resetVideoWriter();

    /**
     * @brief Sets calibrated FPS and enables encoding pipeline.
     */
    void setVideoFps(double fps);

    bool isVideoFpsReady() const;

    /**
     * @brief Renders the entire debug frame with projections, connected components, G-G diagram, and connected component bounding boxes.
     */
    void renderHUD(
        cv::Mat& debug_frame,
        const cv::Mat& mask_canvas,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_scan,
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_cones,
        const std::vector<ConeDetection>& final_detections,
        const std::vector<ConeDetection>& camera_only_detections,
        const Eigen::Matrix4d& T_lidar_to_camera_opt,
        const Eigen::Matrix<double, 3, 4>& P_rect,
        const Eigen::Vector3d& imu_accel,
        const cv::Mat& z_buffer,
        bool vio_active = false,
        double vio_linear_comp = 0.0,
        double vio_angular_comp = 0.0,
        double estimated_vio_latency_ms = 0.0);

private:
    rclcpp::Logger logger_;
    bool write_video_;
    std::string video_output_path_;
    double video_fps_;
    int point_size_;
    double max_depth_;

    std::vector<cv::Scalar> color_lut_;

    cv::VideoWriter video_writer_;
    bool video_writer_initialized_{false};
    std::atomic<bool> video_fps_ready_{false};

    std::mutex video_queue_mutex_;
    std::condition_variable video_queue_cv_;
    std::queue<cv::Mat> video_queue_;
    std::thread video_writer_thread_;
    std::atomic<bool> video_writer_running_{false};
    std::atomic<int> video_frames_written_{0};
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_VISUALIZER_HUD_HPP_
