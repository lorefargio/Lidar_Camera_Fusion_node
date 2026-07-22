#include "visualizer_hud.hpp"
#include <map>
#include <set>
#include <pcl/common/centroid.h>
#include <pcl/common/impl/centroid.hpp>

namespace fs_fusion {

VisualizerHUD::VisualizerHUD(const rclcpp::Logger& logger,
                             bool write_video,
                             const std::string& video_output_path,
                             double video_fps,
                             int point_size,
                             double max_depth)
    : logger_(logger),
      write_video_(write_video),
      video_output_path_(video_output_path),
      video_fps_(video_fps),
      point_size_(point_size),
      max_depth_(max_depth) {
    
    color_lut_.resize(256);
    for (int i = 0; i < 256; ++i) {
        uint8_t hue = static_cast<uint8_t>(120.0 * (i / 255.0));
        cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 255, 255));
        cv::Mat bgr;
        cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
        cv::Vec3b p = bgr.at<cv::Vec3b>(0, 0);
        color_lut_[i] = cv::Scalar(p[0], p[1], p[2]);
    }

    if (write_video_) {
        video_writer_running_ = true;
        video_writer_thread_ = std::thread(&VisualizerHUD::videoWriterWorker, this);
        RCLCPP_INFO(logger_, "Spawned background video writer thread (Target FPS: %.2f).", video_fps_);
    }
}

VisualizerHUD::~VisualizerHUD() {
    shutdown();
}

void VisualizerHUD::shutdown() {
    if (video_writer_running_) {
        int remaining;
        {
            std::lock_guard<std::mutex> lock(video_queue_mutex_);
            remaining = video_queue_.size();
        }
        RCLCPP_INFO(logger_, "Shutting down video writer. Flushing %d remaining frames...", remaining);
        video_writer_running_ = false;
        video_queue_cv_.notify_all();
        if (video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
        RCLCPP_INFO(logger_, "Video Writer: wrote %d total frames at %.1f FPS -> expected duration: %.1f seconds.",
            video_frames_written_.load(), video_fps_, video_frames_written_.load() / video_fps_);
    }
}

void VisualizerHUD::initVideoWriter(int width, int height) {
    if (video_writer_initialized_) return;
    
    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    video_writer_.open(video_output_path_, fourcc, video_fps_, cv::Size(width, height), true);
    
    if (video_writer_.isOpened()) {
        RCLCPP_INFO(logger_, "Initialized C++ Video Writer (MP4V) at %.2f FPS: %s", video_fps_, video_output_path_.c_str());
        video_writer_initialized_ = true;
        return;
    }

    std::string fallback_path = video_output_path_;
    size_t ext_pos = fallback_path.find_last_of('.');
    if (ext_pos != std::string::npos) {
        fallback_path = fallback_path.substr(0, ext_pos) + ".avi";
    } else {
        fallback_path += ".avi";
    }
    
    RCLCPP_WARN(logger_, "MP4V writer failed. Trying highly compatible native software backend (MJPG): %s", fallback_path.c_str());
    int fourcc_fallback = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    
    video_writer_.open(fallback_path, cv::CAP_OPENCV_MJPEG, fourcc_fallback, video_fps_, cv::Size(width, height), true);
    
    if (video_writer_.isOpened()) {
        RCLCPP_INFO(logger_, "Initialized Fallback C++ Video Writer (MJPG/Native) at %.2f FPS: %s", video_fps_, fallback_path.c_str());
        video_writer_initialized_ = true;
        video_output_path_ = fallback_path;
    } else {
        RCLCPP_ERROR(logger_, "ALL Video Writer backends failed to open! Check folder permissions.");
        write_video_ = false;
    }
}

void VisualizerHUD::drawGgDiagramHUD(cv::Mat& frame, const Eigen::Vector3d& accel) {
    int h = frame.rows;
    int w = frame.cols;

    cv::Point center(w - 110, h - 110);
    int hud_radius = 50;

    cv::Mat overlay = frame.clone();
    cv::circle(overlay, center, hud_radius + 15, cv::Scalar(15, 15, 15), -1);
    cv::addWeighted(overlay, 0.6, frame, 0.4, 0, frame);

    double g_long = accel.x() / 9.80665;
    double g_lat = accel.y() / 9.80665;

    g_long = std::max(-2.0, std::min(2.0, g_long));
    g_lat = std::max(-2.0, std::min(2.0, g_lat));

    cv::circle(frame, center, 25, cv::Scalar(100, 100, 100), 1, cv::LINE_AA); // 1.0G
    cv::circle(frame, center, 50, cv::Scalar(150, 150, 150), 1, cv::LINE_AA); // 2.0G

    cv::line(frame, cv::Point(center.x - 60, center.y), cv::Point(center.x + 60, center.y), cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
    cv::line(frame, cv::Point(center.x, center.y - 60), cv::Point(center.x, center.y + 60), cv::Scalar(80, 80, 80), 1, cv::LINE_AA);

    cv::putText(frame, "2G", cv::Point(center.x - 8, center.y - 52), cv::FONT_HERSHEY_SIMPLEX, 0.25, cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
    cv::putText(frame, "1G", cv::Point(center.x - 8, center.y - 27), cv::FONT_HERSHEY_SIMPLEX, 0.25, cv::Scalar(120, 120, 120), 1, cv::LINE_AA);

    // Corrected sign coordinates for G-force visual displacement:
    // Longitudinal (X): positive acceleration pushes dot backward (+Y in image frame), braking pushes forward (-Y).
    // Lateral (Y): turning right (ay < 0) pushes dot left (-X in image frame), turning left (ay > 0) pushes dot right (+X).
    cv::Point dot_pos(center.x + static_cast<int>(g_lat * 25.0), center.y + static_cast<int>(g_long * 25.0));
    
    cv::circle(frame, dot_pos, 7, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    cv::circle(frame, dot_pos, 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA);

    std::string lat_str = (g_lat >= 0 ? "+" : "") + cv::format("%.2fG LAT", g_lat);
    std::string lng_str = (g_long >= 0 ? "+" : "") + cv::format("%.2fG LNG", g_long);

    cv::putText(frame, lat_str, cv::Point(center.x - 45, center.y + 72), cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    cv::putText(frame, lng_str, cv::Point(center.x - 45, center.y + 84), cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);

    int lat_bar_w = static_cast<int>(std::abs(g_lat) * 20.0);
    cv::Scalar bar_color = (std::abs(g_lat) > 1.2) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
    if (g_lat < 0) { // Turning Right (G-force Left) -> draw bar to the left
        cv::rectangle(frame, cv::Point(center.x - lat_bar_w, center.y + 57), cv::Point(center.x, center.y + 60), bar_color, -1);
    } else { // Turning Left (G-force Right) -> draw bar to the right
        cv::rectangle(frame, cv::Point(center.x, center.y + 57), cv::Point(center.x + lat_bar_w, center.y + 60), bar_color, -1);
    }
}

void VisualizerHUD::videoWriterWorker() {
    while (video_writer_running_ || !video_queue_.empty()) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lock(video_queue_mutex_);
            video_queue_cv_.wait(lock, [this] {
                return !video_queue_.empty() || !video_writer_running_;
            });

            // If we are shutting down, discard ALL remaining frames in the queue
            // to ensure instant exit (< 50ms) and prevent SIGTERM / SIGKILL.
            if (!video_writer_running_ && !video_queue_.empty()) {
                RCLCPP_WARN(logger_, "Shutting down: discarding %zu excess frames from queue to ensure instant exit.", 
                            video_queue_.size());
                while (!video_queue_.empty()) {
                    video_queue_.pop();
                }
            }

            if (video_queue_.empty() && !video_writer_running_) {
                break;
            }
            frame = video_queue_.front();
            video_queue_.pop();
        }

        if (!frame.empty()) {
            initVideoWriter(frame.cols, frame.rows);
            if (video_writer_initialized_ && video_writer_.isOpened()) {
                video_writer_.write(frame);
                video_frames_written_++;
            }
        } else {
            if (video_writer_initialized_ && video_writer_.isOpened()) {
                video_writer_.release();
            }
            video_writer_initialized_ = false;
            RCLCPP_INFO(logger_, "Reset video writer in background thread.");
        }
    }
    if (video_writer_initialized_ && video_writer_.isOpened()) {
        video_writer_.release();
        RCLCPP_INFO(logger_, "Successfully released Video Writer in background thread.");
    }
}

void VisualizerHUD::queueFrame(const cv::Mat& frame) {
    if (!write_video_) return;
    std::lock_guard<std::mutex> lock(video_queue_mutex_);
    video_queue_.push(frame.clone());
    video_queue_cv_.notify_one();
}

void VisualizerHUD::resetVideoWriter() {
    if (!write_video_) return;
    std::lock_guard<std::mutex> lock(video_queue_mutex_);
    video_queue_.push(cv::Mat());
    video_queue_cv_.notify_one();
}

void VisualizerHUD::setVideoFps(double fps) {
    video_fps_ = fps;
    video_fps_ready_ = true;
}

bool VisualizerHUD::isVideoFpsReady() const {
    return video_fps_ready_;
}

void VisualizerHUD::renderHUD(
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
    bool vio_active,
    double vio_linear_comp,
    double vio_angular_comp,
    double estimated_vio_latency_ms) {
    (void)imu_accel;

    int w_frame = debug_frame.cols;
    int h_frame = debug_frame.rows;

    double scale_x = (w_frame > 0) ? (static_cast<double>(mask_canvas.cols) / w_frame) : 1.0;
    double scale_y = (h_frame > 0) ? (static_cast<double>(mask_canvas.rows) / h_frame) : 1.0;

    // Precompute connected components in mask canvas to associate projected points with labels
    cv::Mat binary_mask;
    cv::threshold(mask_canvas, binary_mask, 0, 255, cv::THRESH_BINARY);
    cv::Mat labels, stats, centroids_cc;
    int num_labels = cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids_cc);

    std::vector<std::vector<double>> depths_per_label(num_labels);
    std::vector<uint8_t> class_per_label(num_labels, 0);

    static const std::map<int, cv::Scalar> class_colors = {
        {1, cv::Scalar(255,   0,   0)},   // Blue cone
        {2, cv::Scalar(128, 128, 128)},   // Fallen cone (gray)
        {3, cv::Scalar(  0, 165, 255)},   // Orange cone
        {4, cv::Scalar(  0,   0, 255)},   // Big Orange cone
        {5, cv::Scalar(  0, 255, 255)}    // Yellow cone
    };

    // 1. Draw raw point cloud projected on image (ONLY for points falling inside a camera-detected cone mask)
    int n_pts = static_cast<int>(deskewed_scan->points.size());
    for (int i = 0; i < n_pts; ++i) {
        const auto& p = deskewed_scan->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

        Eigen::Vector4d p_l(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
        double z = p_cam[2];
        if (z < 0.1 || z > max_depth_) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);
        if (u < 0 || u >= w_frame || v < 0 || v >= h_frame) continue;

        if (static_cast<float>(z) > z_buffer.at<float>(v, u) + 0.05f) continue;

        int u_mask = static_cast<int>(u * scale_x);
        int v_mask = static_cast<int>(v * scale_y);
        
        int label = 0;
        uint8_t c_val = 0;
        if (u_mask >= 0 && u_mask < mask_canvas.cols &&
            v_mask >= 0 && v_mask < mask_canvas.rows) {
            c_val = mask_canvas.at<uint8_t>(v_mask, u_mask);
            label = labels.at<int>(v_mask, u_mask);
        }

        // Only draw points that belong to cones found by the camera (inside a valid mask)
        if (c_val == 0 || !class_colors.count(c_val)) continue;

        cv::Scalar color = class_colors.at(c_val);
        int sz = point_size_ + 1;

        if (sz == 1) {
            debug_frame.at<cv::Vec3b>(v, u) = cv::Vec3b(
                static_cast<uint8_t>(color[0]),
                static_cast<uint8_t>(color[1]),
                static_cast<uint8_t>(color[2]));
        } else {
            cv::circle(debug_frame, cv::Point(u, v), sz, color, -1);
        }

        // Accumulate depth and class information for this label
        if (label > 0 && label < num_labels) {
            double range = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            depths_per_label[label].push_back(range);
            class_per_label[label] = c_val;
        }
    }

    // Group deskewed_cones by cone_id (intensity) to check validity against final_detections
    std::set<int> valid_cone_ids;
    {
        std::map<int, std::vector<int>> cluster_map;
        int n_pts = static_cast<int>(deskewed_cones->points.size());
        for (int i = 0; i < n_pts; ++i) {
            int cone_id = static_cast<int>(std::round(deskewed_cones->points[i].intensity));
            if (cone_id > 0) {
                cluster_map[cone_id].push_back(i);
            }
        }

        for (const auto& [cone_id, indices] : cluster_map) {
            if (indices.size() < 3) continue;

            pcl::PointIndices pcl_indices;
            pcl_indices.indices = indices;
            Eigen::Vector4f centroid;
            pcl::compute3DCentroid(*deskewed_cones, pcl_indices, centroid);

            bool matched = false;
            for (const auto& det : final_detections) {
                double dx = det.x - centroid[0];
                double dy = det.y - centroid[1];
                double dz = det.z - centroid[2];
                if (dx*dx + dy*dy + dz*dz < 0.05 * 0.05) {
                    matched = true;
                    break;
                }
            }

            if (matched) {
                valid_cone_ids.insert(cone_id);
            }
        }
    }

    // 2. Draw deskewed cone centroids projected on image
    int n_cones = static_cast<int>(deskewed_cones->points.size());
    for (int i = 0; i < n_cones; ++i) {
        const auto& p = deskewed_cones->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

        int cone_id = static_cast<int>(std::round(p.intensity));
        if (cone_id > 0 && !valid_cone_ids.count(cone_id)) continue;

        Eigen::Vector4d p_l(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
        double z = p_cam[2];
        if (z < 0.1 || z > max_depth_) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);
        if (u < 0 || u >= w_frame || v < 0 || v >= h_frame) continue;

        int u_mask = static_cast<int>(u * scale_x);
        int v_mask = static_cast<int>(v * scale_y);
        uint8_t c_val = 0;
        if (u_mask >= 0 && u_mask < mask_canvas.cols &&
            v_mask >= 0 && v_mask < mask_canvas.rows) {
            c_val = mask_canvas.at<uint8_t>(v_mask, u_mask);
        }

        // Only draw cone centroids that project onto a valid camera mask (exclude Lidar-only centroids)
        if (c_val == 0 || !class_colors.count(c_val)) continue;

        cv::Scalar color_cone = class_colors.at(c_val);
        int sz = point_size_ + 2;

        cv::circle(debug_frame, cv::Point(u, v), sz, color_cone, -1, cv::LINE_AA);
    }

    // 3. Draw class-colored dots over validated fused centroids
    for (const auto& det : final_detections) {
        if (det.class_id == 0 || !class_colors.count(det.class_id)) continue;

        Eigen::Vector4d p_l(det.x, det.y, det.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
        if (p_cam[2] > 0.1) {
            Eigen::Vector3d p_2d = P_rect * p_cam;
            int u = static_cast<int>(p_2d[0] / p_2d[2]);
            int v = static_cast<int>(p_2d[1] / p_2d[2]);
            if (u >= 0 && u < w_frame && v >= 0 && v < h_frame) {
                cv::Scalar color_det = class_colors.at(det.class_id);
                cv::circle(debug_frame, cv::Point(u, v), 6, color_det, -1, cv::LINE_AA);
                cv::circle(debug_frame, cv::Point(u, v), 6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA); // nice white outline
            }
        }
    }

    // 4. Draw bounding boxes around camera connected components
    for (int label = 1; label < num_labels; ++label) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < 15) continue;

        int x_box = static_cast<int>(stats.at<int>(label, cv::CC_STAT_LEFT)   / scale_x);
        int y_box = static_cast<int>(stats.at<int>(label, cv::CC_STAT_TOP)    / scale_y);
        int w_box = static_cast<int>(stats.at<int>(label, cv::CC_STAT_WIDTH)  / scale_x);
        int h_box = static_cast<int>(stats.at<int>(label, cv::CC_STAT_HEIGHT) / scale_y);

        x_box = std::max(0, std::min(x_box, w_frame - 1));
        y_box = std::max(0, std::min(y_box, h_frame - 1));
        w_box = std::min(w_box, w_frame - x_box);
        h_box = std::min(h_box, h_frame - y_box);

        // Robust matching of 3D fused cone projections to this camera mask label
        int fused_idx = -1;
        double min_depth = 999999.0;

        int left = stats.at<int>(label, cv::CC_STAT_LEFT);
        int top = stats.at<int>(label, cv::CC_STAT_TOP);
        int width = stats.at<int>(label, cv::CC_STAT_WIDTH);
        int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
        
        // Define a dynamic tolerance margin based on the size of the camera connected component
        int margin_x = std::max(6, static_cast<int>(width * 0.15));
        int margin_y = std::max(6, static_cast<int>(height * 0.15));

        for (size_t idx = 0; idx < final_detections.size(); ++idx) {
            const auto& fused = final_detections[idx];
            if (fused.class_id == 0) continue; 

            Eigen::Vector4d p_l(fused.x, fused.y, fused.z, 1.0);
            Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
            double depth = p_cam[2];
            if (depth < 0.1) continue;

            Eigen::Vector3d p_2d = P_rect * p_cam;
            int u = static_cast<int>(p_2d[0] / p_2d[2]);
            int v = static_cast<int>(p_2d[1] / p_2d[2]);

            int u_mask = static_cast<int>(u * scale_x);
            int v_mask = static_cast<int>(v * scale_y);

            bool matched = false;
            // 1. Try exact label match at the projected pixel coordinate
            if (u_mask >= 0 && u_mask < mask_canvas.cols &&
                v_mask >= 0 && v_mask < mask_canvas.rows) {
                if (labels.at<int>(v_mask, u_mask) == label) {
                    matched = true;
                }
            }

            // 2. If exact match fails (due to minor calibration/sync offsets), check if the projection falls within the bounding box (with margin)
            if (!matched) {
                if (u_mask >= left - margin_x && u_mask < left + width + margin_x &&
                    v_mask >= top - margin_y && v_mask < top + height + margin_y) {
                    matched = true;
                }
            }

            if (matched) {
                if (depth < min_depth) {
                    min_depth = depth;
                    fused_idx = static_cast<int>(idx);
                }
            }
        }

        // Match against precomputed camera-only detections
        int cam_only_idx = -1;
        if (fused_idx < 0) {
            double min_depth_cam = 999999.0;
            for (size_t idx = 0; idx < camera_only_detections.size(); ++idx) {
                const auto& cam_cone = camera_only_detections[idx];
                Eigen::Vector4d p_l(cam_cone.x, cam_cone.y, cam_cone.z, 1.0);
                Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
                double depth = p_cam[2];
                if (depth < 0.1) continue;

                Eigen::Vector3d p_2d = P_rect * p_cam;
                int u = static_cast<int>(p_2d[0] / p_2d[2]);
                int v = static_cast<int>(p_2d[1] / p_2d[2]);

                int u_mask = static_cast<int>(u * scale_x);
                int v_mask = static_cast<int>(v * scale_y);

                bool matched = false;
                // 1. Try exact label match
                if (u_mask >= 0 && u_mask < mask_canvas.cols &&
                    v_mask >= 0 && v_mask < mask_canvas.rows) {
                    if (labels.at<int>(v_mask, u_mask) == label) {
                        matched = true;
                    }
                }

                // 2. Try bounding box match with tolerance
                if (!matched) {
                    if (u_mask >= left - margin_x && u_mask < left + width + margin_x &&
                        v_mask >= top - margin_y && v_mask < top + height + margin_y) {
                        matched = true;
                    }
                }

                if (matched) {
                    if (depth < min_depth_cam) {
                        min_depth_cam = depth;
                        cam_only_idx = static_cast<int>(idx);
                    }
                }
            }
        }

        double depth_val = 0.0;
        uint8_t class_val = 0;
        std::string txt_val;

        if (fused_idx >= 0) {
            const auto& det = final_detections[fused_idx];
            class_val = det.class_id;
            depth_val = std::sqrt(det.x * det.x + det.y * det.y + det.z * det.z);
            txt_val = cv::format("%.2fm [F]", depth_val);
        } else if (cam_only_idx >= 0) {
            const auto& det = camera_only_detections[cam_only_idx];
            class_val = det.class_id;
            depth_val = std::sqrt(det.x * det.x + det.y * det.y + det.z * det.z);
            txt_val = cv::format("%.2fm [CAM]", depth_val);
        } else {
            // No node detection matches this camera connected component. Skip drawing!
            continue;
        }

        cv::Scalar box_color = class_colors.count(class_val)
            ? class_colors.at(class_val)
            : cv::Scalar(0, 255, 0);

        cv::rectangle(debug_frame,
                      cv::Point(x_box, y_box),
                      cv::Point(x_box + w_box, y_box + h_box),
                      box_color, 2, cv::LINE_AA);

        int base_line = 0;
        cv::Size txt_sz = cv::getTextSize(txt_val, cv::FONT_HERSHEY_SIMPLEX, 0.4, 1, &base_line);

        int lx = x_box;
        int ly = std::max(txt_sz.height + 6, y_box);
        
        // Draw dark glassmorphic label background
        cv::rectangle(debug_frame,
                      cv::Point(lx, ly - txt_sz.height - 6),
                      cv::Point(lx + txt_sz.width + 4, ly),
                      cv::Scalar(15, 15, 15), -1);

        // Draw outline on the label background using the class color
        cv::rectangle(debug_frame,
                      cv::Point(lx, ly - txt_sz.height - 6),
                      cv::Point(lx + txt_sz.width + 4, ly),
                      box_color, 1, cv::LINE_AA);

        // Draw text using the exact class color!
        cv::putText(debug_frame, txt_val,
                    cv::Point(lx + 2, ly - 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4,
                    box_color, 1, cv::LINE_AA);
    }

    // 5. Draw G-G Acceleration HUD diagram
    // drawGgDiagramHUD(debug_frame, imu_accel);
}

} // namespace fs_fusion
