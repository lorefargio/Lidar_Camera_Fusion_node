#include "fusion_engine.hpp"

namespace fs_fusion {

uint8_t FusionEngine::classifyCluster(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
    const std::vector<int>& indices,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    const rclcpp::Logger& logger) {
    
    std::map<uint8_t, int> votes;
    int valid_points = 0;
    Eigen::Vector2f min_uv(9999.0f, 9999.0f), max_uv(-9999.0f, -9999.0f);

    double scale_x = (camera_width > 0) ? (static_cast<double>(camera_msg->width) / camera_width) : 1.0;
    double scale_y = (camera_height > 0) ? (static_cast<double>(camera_msg->height) / camera_height) : 1.0;

    float cluster_min_z = 9999.0f;
    float cluster_max_z = -9999.0f;

    for (int idx : indices) {
        const auto& p = pcl_cloud->points[idx];
        
        // Track 3D heights for geometric heuristic
        if (p.z < cluster_min_z) cluster_min_z = p.z;
        if (p.z > cluster_max_z) cluster_max_z = p.z;

        Eigen::Vector4d p_lidar(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_lidar;
        if (p_cam[2] < 0.1) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        float u = static_cast<float>(p_2d[0] / p_2d[2]);
        float v = static_cast<float>(p_2d[1] / p_2d[2]);

        int u_mask = static_cast<int>(u * scale_x);
        int v_mask = static_cast<int>(v * scale_y);

        if (u_mask >= 0 && u_mask < static_cast<int>(camera_msg->width) &&
            v_mask >= 0 && v_mask < static_cast<int>(camera_msg->height)) {
            uint8_t class_id = camera_msg->data[v_mask * camera_msg->width + u_mask];
            if (class_id > 0) { 
                votes[class_id]++; 
                valid_points++; 
            }
            min_uv[0] = std::min(min_uv[0], u); 
            min_uv[1] = std::min(min_uv[1], v);
            max_uv[0] = std::max(max_uv[0], u); 
            max_uv[1] = std::max(max_uv[1], v);
        }
    }

    uint8_t best_mask_class = 0;
    int max_votes = 0;
    for (auto const& [cls, count] : votes) {
        if (count > max_votes) { 
            max_votes = count; 
            best_mask_class = cls; 
        }
    }

    uint8_t best_bb_class = 0;
    float max_iou = 0.0f;
    float matched_bb_height_pixels = 0.0f;
    
    for (const auto& det : detection_msg->detections) {
        float bb_x = det.bbox.center.position.x - det.bbox.size_x / 2.0f;
        float bb_y = det.bbox.center.position.y - det.bbox.size_y / 2.0f;
        float bb_w = det.bbox.size_x;
        float bb_h = det.bbox.size_y;

        float inter_x1 = std::max(min_uv[0], bb_x);
        float inter_y1 = std::max(min_uv[1], bb_y);
        float inter_x2 = std::min(max_uv[0], bb_x + bb_w);
        float inter_y2 = std::min(max_uv[1], bb_y + bb_h);

        if (inter_x2 > inter_x1 && inter_y2 > inter_y1) {
            float inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1);
            if (inter_area > max_iou) {
                max_iou = inter_area;
                matched_bb_height_pixels = bb_h;
                if (!det.results.empty()) {
                    best_bb_class = static_cast<uint8_t>(std::stoi(det.results[0].hypothesis.class_id)) + 1;
                }
            }
        }
    }

    float proj_box_area = (max_uv[0] - min_uv[0]) * (max_uv[1] - min_uv[1]);
    float overlap_ratio = (proj_box_area > 0.0f) ? (max_iou / proj_box_area) : 0.0f;

    uint8_t final_class = 0;

    // Consensus Voting Heuristics
    if (best_mask_class == best_bb_class && best_mask_class > 0) {
        final_class = best_mask_class;
    } else if (best_mask_class > 0 && (max_votes >= 2 || max_votes > static_cast<int>(indices.size() * 0.25))) {
        final_class = best_mask_class;
    } else if (best_bb_class > 0 && (max_iou > 15.0f || overlap_ratio > 0.3f)) {
        final_class = best_bb_class;
    }

    // Geometric Upgrading Filter for Big Orange Cones
    if (final_class == 3 || final_class == 4) { // Orange or Big Orange candidate
        // 1. Calculate physical height of 3D cluster
        float physical_cluster_height = cluster_max_z - cluster_min_z;
        
        // 2. Calculate estimated physical height of 2D bounding box
        float physical_bb_height = 0.0f;
        bool has_bb = false;
        if (matched_bb_height_pixels > 0.0f && P_rect(1, 1) > 0.0) {
            Eigen::Vector4f centroid;
            pcl::compute3DCentroid(*pcl_cloud, indices, centroid);
            Eigen::Vector4d p_cent(centroid[0], centroid[1], centroid[2], 1.0);
            Eigen::Vector4d p_cam_cent = T_lidar_to_camera_opt * p_cent;
            double z_depth = p_cam_cent[2];
            double fy = P_rect(1, 1);
            physical_bb_height = static_cast<float>((matched_bb_height_pixels * z_depth) / fy);
            has_bb = true;
        }

        // Print physical metrics as requested for orange cones
        RCLCPP_INFO(logger, 
            "Orange Cone candidate details -> 3D cluster height: %.3f m | 2D projected bbox height: %.3f m (has_bb: %s)", 
            physical_cluster_height, physical_bb_height, has_bb ? "true" : "false");

        // Rely MORE on camera dimensions (bounding box height) if available
        if (has_bb) {
            // Prioritize camera-derived bounding box size (dense pixel information)
            if (physical_bb_height > 0.40f) {
                final_class = 4; // Big Orange
            } else {
                final_class = 3; // Standard Orange
            }
        } else {
            // Fallback to LiDAR cluster height if no bounding box was matched (sparse representation)
            if (physical_cluster_height > 0.38f) {
                final_class = 4; // Big Orange
            } else {
                final_class = 3; // Standard Orange
            }
        }
    }

    return final_class;
}

void FusionEngine::estimateCameraOnlyConeDepths(
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_scan,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    double max_depth,
    const std::vector<ConeDetection>& fused_cones,
    cv::Mat& z_buffer_out,
    std::vector<ConeDetection>& out_camera_only_cones,
    std::map<uint8_t, int>& out_cone_counts) {

    out_camera_only_cones.clear();
    out_cone_counts.clear();
    
    cv::Mat mask_canvas;
    try {
        mask_canvas = cv::Mat(camera_msg->height, camera_msg->width, CV_8UC1, const_cast<uint8_t*>(&camera_msg->data[0]));
    } catch (const std::exception& e) {
        return;
    }

    double scale_x = (camera_width > 0) ? (static_cast<double>(mask_canvas.cols) / camera_width) : 1.0;
    double scale_y = (camera_height > 0) ? (static_cast<double>(mask_canvas.rows) / camera_height) : 1.0;

    // Fill Z-Buffer with raw points
    cv::Mat z_buffer(camera_height, camera_width, CV_32F, cv::Scalar(std::numeric_limits<float>::infinity()));
    int n_pts = static_cast<int>(deskewed_scan->points.size());
    
    for (int i = 0; i < n_pts; ++i) {
        const auto& p = deskewed_scan->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

        Eigen::Vector4d p_l(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
        double z = p_cam[2];
        if (z < 0.1 || z > max_depth) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);
        if (u >= 0 && u < camera_width && v >= 0 && v < camera_height) {
            float& cur = z_buffer.at<float>(v, u);
            if (static_cast<float>(z) < cur) cur = static_cast<float>(z);
        }
    }
    
    z_buffer_out = z_buffer.clone();

    // Extract Connected Components
    cv::Mat binary_mask;
    cv::threshold(mask_canvas, binary_mask, 0, 255, cv::THRESH_BINARY);
    cv::Mat labels, stats, centroids_cc;
    int num_labels = cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids_cc);

    // Track which components overlap with already fused cones
    std::vector<bool> label_is_fused(num_labels, false);
    for (const auto& fused : fused_cones) {
        Eigen::Vector4d p_l(fused.x, fused.y, fused.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_l;
        if (p_cam[2] < 0.1) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);

        int u_mask = static_cast<int>(u * scale_x);
        int v_mask = static_cast<int>(v * scale_y);

        if (u_mask >= 0 && u_mask < mask_canvas.cols &&
            v_mask >= 0 && v_mask < mask_canvas.rows) {
            int label = labels.at<int>(v_mask, u_mask);
            if (label > 0 && label < num_labels) {
                label_is_fused[label] = true;
            }
        }
    }

    for (int label = 1; label < num_labels; ++label) {
        // EXCLUDE components that were successfully fused from CAM metric counts
        if (label_is_fused[label]) continue;

        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < 15) continue;

        // Extract median depth of LiDAR points within mask component
        std::vector<float> depths;
        depths.reserve(area);
        for (int v = 0; v < mask_canvas.rows; ++v) {
            for (int u = 0; u < mask_canvas.cols; ++u) {
                if (labels.at<int>(v, u) != label) continue;
                int uf = static_cast<int>(u / scale_x);
                int vf = static_cast<int>(v / scale_y);
                if (uf >= 0 && uf < camera_width && vf >= 0 && vf < camera_height) {
                    float z = z_buffer.at<float>(vf, uf);
                    if (std::isfinite(z)) depths.push_back(z);
                }
            }
        }
        if (depths.empty()) continue;

        std::sort(depths.begin(), depths.end());
        float median_depth = depths[depths.size() / 2];

        // Resolve classification class
        int cx_m = static_cast<int>(centroids_cc.at<double>(label, 0));
        int cy_m = static_cast<int>(centroids_cc.at<double>(label, 1));
        uint8_t class_val = 0;
        if (cx_m >= 0 && cx_m < mask_canvas.cols &&
            cy_m >= 0 && cy_m < mask_canvas.rows) {
            class_val = mask_canvas.at<uint8_t>(cy_m, cx_m);
        }
        if (class_val == 0) {
            std::vector<uint8_t> vals;
            vals.reserve(area);
            for (int v = 0; v < mask_canvas.rows; ++v) {
                for (int u = 0; u < mask_canvas.cols; ++u) {
                    if (labels.at<int>(v, u) == label) {
                        vals.push_back(mask_canvas.at<uint8_t>(v, u));
                    }
                }
            }
            if (!vals.empty()) {
                std::sort(vals.begin(), vals.end());
                class_val = vals[vals.size() / 2];
            }
        }

        if (class_val > 0) {
            out_cone_counts[class_val]++;
            
            // Back-project camera centroid to 3D space using estimated median depth
            if (cx_m >= 0 && cy_m >= 0 && P_rect(0, 0) > 0.0 && P_rect(1, 1) > 0.0) {
                double u_f = cx_m / scale_x;
                double v_f = cy_m / scale_y;
                
                double fx = P_rect(0, 0);
                double fy = P_rect(1, 1);
                double cx = P_rect(0, 2);
                double cy = P_rect(1, 2);
                double tx = P_rect(0, 3);
                double ty = P_rect(1, 3);

                double z_c = median_depth;
                double x_c = ((u_f - cx) * z_c - tx) / fx;
                double y_c = ((v_f - cy) * z_c - ty) / fy;

                Eigen::Vector4d p_cam(x_c, y_c, z_c, 1.0);
                Eigen::Matrix4d T_cam_to_lidar = T_lidar_to_camera_opt.inverse();
                Eigen::Vector4d p_l = T_cam_to_lidar * p_cam;

                ConeDetection camera_cone;
                camera_cone.x = static_cast<float>(p_l[0]);
                camera_cone.y = static_cast<float>(p_l[1]);
                camera_cone.z = static_cast<float>(p_l[2]);
                camera_cone.class_id = class_val;
                camera_cone.confidence = 0.8f;
                
                out_camera_only_cones.push_back(camera_cone);
            }
        }
    }
}

bool FusionEngine::validateLidarCone(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const std::vector<int>& indices,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    const rclcpp::Logger& logger) {
    
    uint8_t cls = classifyCluster(pcl_cloud, camera_msg, detection_msg, indices, 
                                  T_lidar_to_camera_opt, P_rect, camera_width, camera_height, logger);
    return (cls > 0);
}

} // namespace fs_fusion
