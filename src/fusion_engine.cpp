#include "fusion_engine.hpp"

namespace fs_fusion {

uint8_t FusionEngine::classifyCluster(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const std::vector<int>& indices,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    const rclcpp::Logger& logger) {

    cv::Mat mask_canvas;
    try {
        mask_canvas = cv::Mat(camera_msg->height, camera_msg->width, CV_8UC1, const_cast<uint8_t*>(&camera_msg->data[0]));
    } catch (const std::exception& e) {
        RCLCPP_ERROR(logger, "Failed to wrap mask canvas in classifyCluster: %s", e.what());
        return 0;
    }

    double scale_x = (camera_width > 0) ? (static_cast<double>(mask_canvas.cols) / camera_width) : 1.0;
    double scale_y = (camera_height > 0) ? (static_cast<double>(mask_canvas.rows) / camera_height) : 1.0;

    int points_inside_mask = 0;
    std::map<uint8_t, int> votes;
    float cluster_min_z = 9999.0f;
    float cluster_max_z = -9999.0f;

    for (int idx : indices) {
        const auto& p = pcl_cloud->points[idx];
        if (p.z < cluster_min_z) cluster_min_z = p.z;
        if (p.z > cluster_max_z) cluster_max_z = p.z;

        Eigen::Vector4d p_lidar(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_lidar;
        if (p_cam[2] < 0.1) continue;

        Eigen::Vector3d p_2d = P_rect * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);

        int u_mask = static_cast<int>(u * scale_x);
        int v_mask = static_cast<int>(v * scale_y);

        if (u_mask >= 0 && u_mask < mask_canvas.cols &&
            v_mask >= 0 && v_mask < mask_canvas.rows) {
            uint8_t class_id = mask_canvas.at<uint8_t>(v_mask, u_mask);
            if (class_id > 0) {
                votes[class_id]++;
                points_inside_mask++;
            }
        }
    }

    double overlap_ratio = static_cast<double>(points_inside_mask) / indices.size();
    if (overlap_ratio < 0.60) {
        return 0; // Fails overlap check
    }

    uint8_t best_class = 0;
    int max_votes = 0;
    for (auto const& [cls, count] : votes) {
        if (count > max_votes) {
            max_votes = count;
            best_class = cls;
        }
    }

    // Discriminate standard orange vs big orange using LiDAR physical dimensions
    if (best_class == 3 || best_class == 4) {
        float physical_height = cluster_max_z - cluster_min_z;
        if (physical_height > 0.38f) {
            best_class = 4; // Big Orange
        } else {
            best_class = 3; // Orange
        }
    }

    return best_class;
}

void FusionEngine::fuseClusters(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_cones,
    const std::vector<pcl::PointIndices>& cluster_indices,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const cv::Mat& labels,
    const cv::Mat& stats,
    const cv::Mat& centroids_cc,
    int num_labels,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    const rclcpp::Logger& logger,
    std::vector<ConeDetection>& out_final_detections,
    std::vector<bool>& out_label_has_lidar,
    int& out_fov_cones_count) {

    out_final_detections.clear();
    out_label_has_lidar.assign(num_labels, false);
    out_fov_cones_count = 0;

    cv::Mat mask_canvas;
    try {
        mask_canvas = cv::Mat(camera_msg->height, camera_msg->width, CV_8UC1, const_cast<uint8_t*>(&camera_msg->data[0]));
    } catch (const std::exception& e) {
        RCLCPP_ERROR(logger, "Failed to wrap mask canvas in fuseClusters: %s", e.what());
        return;
    }

    double scale_x = (camera_width > 0) ? (static_cast<double>(mask_canvas.cols) / camera_width) : 1.0;
    double scale_y = (camera_height > 0) ? (static_cast<double>(mask_canvas.rows) / camera_height) : 1.0;

    int valid_camera_detections_count = 0;
    for (int label = 1; label < num_labels; ++label) {
        if (stats.at<int>(label, cv::CC_STAT_AREA) >= 15) {
            valid_camera_detections_count++;
        }
    }

    struct ClusterCandidate {
        size_t cluster_idx;
        Eigen::Vector4f centroid;
        double depth;
        int candidate_label;
        float min_z;
        float max_z;
        bool in_fov;
    };

    std::vector<ClusterCandidate> candidates;
    candidates.reserve(cluster_indices.size());

    for (size_t i = 0; i < cluster_indices.size(); ++i) {
        const auto& indices = cluster_indices[i];
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*deskewed_cones, indices, centroid);

        Eigen::Vector4d p_cent(centroid[0], centroid[1], centroid[2], 1.0);
        Eigen::Vector4d p_cam_cent = T_lidar_to_camera_opt * p_cent;
        double depth = p_cam_cent[2];

        bool in_fov = (depth >= 0.1);
        int u = 0, v = 0;
        if (in_fov) {
            Eigen::Vector3d p_2d = P_rect * p_cam_cent;
            u = static_cast<int>(p_2d[0] / p_2d[2]);
            v = static_cast<int>(p_2d[1] / p_2d[2]);
            if (u < 0 || u >= camera_width || v < 0 || v >= camera_height) {
                in_fov = false;
            }
        }

        if (in_fov && valid_camera_detections_count == 0) {
            // Discard LiDAR detection as a false positive in the camera FOV when camera sees 0 cones
            continue;
        }

        if (in_fov) {
            out_fov_cones_count++;
        }

        ClusterCandidate cand;
        cand.cluster_idx = i;
        cand.centroid = centroid;
        cand.depth = depth;
        cand.candidate_label = 0;
        cand.min_z = 9999.0f;
        cand.max_z = -9999.0f;
        cand.in_fov = in_fov;

        if (!in_fov) {
            candidates.push_back(cand);
            continue;
        }

        // Collect point heights and project to count overlap
        int points_inside_mask = 0;
        std::map<int, int> label_votes;

        for (int idx : indices.indices) {
            const auto& p = deskewed_cones->points[idx];
            if (p.z < cand.min_z) cand.min_z = p.z;
            if (p.z > cand.max_z) cand.max_z = p.z;

            Eigen::Vector4d p_lidar(p.x, p.y, p.z, 1.0);
            Eigen::Vector4d p_cam = T_lidar_to_camera_opt * p_lidar;
            double depth = p_cam[2];
            if (depth < 0.1) continue;

            Eigen::Vector3d p_2d = P_rect * p_cam;
            int uf = static_cast<int>(p_2d[0] / p_2d[2]);
            int vf = static_cast<int>(p_2d[1] / p_2d[2]);

            int u_mask = static_cast<int>(uf * scale_x);
            int v_mask = static_cast<int>(vf * scale_y);

            if (u_mask >= 0 && u_mask < labels.cols &&
                v_mask >= 0 && v_mask < labels.rows) {
                int label = labels.at<int>(v_mask, u_mask);

                // If exact pixel is empty, search in a small 5x5 neighborhood (tolerance of +/- 2 pixels)
                if (label == 0) {
                    bool found = false;
                    for (int dy = -2; dy <= 2 && !found; ++dy) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (dy == 0 && dx == 0) continue;
                            int ny = v_mask + dy;
                            int nx = u_mask + dx;
                            if (nx >= 0 && nx < labels.cols && ny >= 0 && ny < labels.rows) {
                                int nearby_label = labels.at<int>(ny, nx);
                                if (nearby_label > 0 && nearby_label < num_labels) {
                                    label = nearby_label;
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                }

                if (label > 0 && label < num_labels) {
                    // Check if point depth is physically consistent with this component's height!
                    double fy = P_rect(1, 1);
                    double height_comp = stats.at<int>(label, cv::CC_STAT_HEIGHT) / scale_y;
                    double max_allowed_z = (0.55 * fy) / height_comp + 2.0;

                    if (depth <= max_allowed_z) {
                        points_inside_mask++;
                        label_votes[label]++;
                    }
                }
            }
        }

        double overlap_ratio = static_cast<double>(points_inside_mask) / indices.indices.size();
        if (overlap_ratio >= 0.60) {
            int best_label = 0;
            int max_v = 0;
            for (const auto& [label, count] : label_votes) {
                if (count > max_v) {
                    max_v = count;
                    best_label = label;
                }
            }
            cand.candidate_label = best_label;
        }

        candidates.push_back(cand);
    }

    // Resolve Uniqueness Constraint: 1-to-1 association
    // Group candidate indices by their matched label
    std::map<int, std::vector<size_t>> label_to_candidates;
    for (size_t k = 0; k < candidates.size(); ++k) {
        if (candidates[k].candidate_label > 0) {
            label_to_candidates[candidates[k].candidate_label].push_back(k);
        }
    }

    for (const auto& [label, cand_indices] : label_to_candidates) {
        if (cand_indices.size() > 1) {
            // Find candidate with minimum depth (closest cluster)
            size_t best_k = cand_indices[0];
            double min_d = candidates[best_k].depth;
            for (size_t idx : cand_indices) {
                if (candidates[idx].depth < min_d) {
                    min_d = candidates[idx].depth;
                    best_k = idx;
                }
            }
            // Invalidate others
            for (size_t idx : cand_indices) {
                if (idx != best_k) {
                    candidates[idx].candidate_label = 0;
                }
            }
        }
    }

    // Finalize classification and populate outputs
    for (const auto& cand : candidates) {
        ConeDetection det;
        det.x = cand.centroid[0];
        det.y = cand.centroid[1];
        det.z = cand.centroid[2];
        det.confidence = 1.0f;
        det.class_id = 0; // Default: unclassified

        if (cand.candidate_label > 0) {
            int label = cand.candidate_label;
            int cx_m = static_cast<int>(centroids_cc.at<double>(label, 0));
            int cy_m = static_cast<int>(centroids_cc.at<double>(label, 1));
            uint8_t class_val = 0;

            if (cx_m >= 0 && cx_m < mask_canvas.cols &&
                cy_m >= 0 && cy_m < mask_canvas.rows) {
                class_val = mask_canvas.at<uint8_t>(cy_m, cx_m);
            }
            if (class_val == 0) {
                std::map<uint8_t, int> class_votes;
                for (int v = 0; v < mask_canvas.rows; ++v) {
                    for (int u = 0; u < mask_canvas.cols; ++u) {
                        if (labels.at<int>(v, u) == label) {
                            uint8_t val = mask_canvas.at<uint8_t>(v, u);
                            if (val > 0) class_votes[val]++;
                        }
                    }
                }
                int max_votes = 0;
                for (const auto& [cls, count] : class_votes) {
                    if (count > max_votes) {
                        max_votes = count;
                        class_val = cls;
                    }
                }
            }

            if (class_val == 3 || class_val == 4) {
                float physical_height = cand.max_z - cand.min_z;
                if (physical_height > 0.38f) {
                    class_val = 4; // Big Orange
                } else {
                    class_val = 3; // Orange
                }
            }

            if (class_val > 0) {
                det.class_id = class_val;
                out_label_has_lidar[label] = true;
            }
        }

        out_final_detections.push_back(det);
    }
}

void FusionEngine::estimateCameraOnlyConeDepths(
    const cv::Mat& mask_canvas,
    const cv::Mat& labels,
    const cv::Mat& stats,
    const cv::Mat& centroids_cc,
    int num_labels,
    const std::vector<bool>& label_has_lidar,
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& deskewed_scan,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    double max_depth,
    double camera_depth_clustering_tol,
    double camera_depth_coherence_tol,
    cv::Mat& z_buffer_out,
    std::vector<ConeDetection>& out_camera_only_cones,
    std::map<uint8_t, int>& out_cone_counts) {

    out_camera_only_cones.clear();
    out_cone_counts.clear();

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

    for (int label = 1; label < num_labels; ++label) {
        // EXCLUDE components that have LiDAR coverage
        if (label < static_cast<int>(label_has_lidar.size()) && label_has_lidar[label]) continue;

        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < 15) continue;

        // Extract bounding box dimensions
        int left = stats.at<int>(label, cv::CC_STAT_LEFT);
        int top = stats.at<int>(label, cv::CC_STAT_TOP);
        int width = stats.at<int>(label, cv::CC_STAT_WIDTH);
        int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);

        // Clamp boundaries to prevent out-of-bounds access
        int start_x = std::max(0, left);
        int start_y = std::max(0, top);
        int end_x = std::min(left + width, mask_canvas.cols);
        int end_y = std::min(top + height, mask_canvas.rows);

        // Resolve classification class FIRST to know the expected physical height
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
            for (int v = start_y; v < end_y; ++v) {
                for (int u = start_x; u < end_x; ++u) {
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

        if (class_val == 0) continue;

        double H_phys = (class_val == 4) ? 0.505 : 0.325;

        // Extract all valid LiDAR depths within mask component
        std::vector<float> depths;
        depths.reserve(area);
        for (int v = start_y; v < end_y; ++v) {
            for (int u = start_x; u < end_x; ++u) {
                if (labels.at<int>(v, u) != label) continue;
                int uf = static_cast<int>(u / scale_x);
                int vf = static_cast<int>(v / scale_y);
                if (uf >= 0 && uf < camera_width && vf >= 0 && vf < camera_height) {
                    float z = z_buffer.at<float>(vf, uf);
                    if (std::isfinite(z) && z <= max_depth) {
                        depths.push_back(z);
                    }
                }
            }
        }
        if (depths.empty()) continue;

        // Sort depths to enable 1D clustering
        std::sort(depths.begin(), depths.end());

        // Group depths into 1D clusters where adjacent points are separated by <= camera_depth_clustering_tol
        std::vector<std::vector<float>> depth_clusters;
        std::vector<float> current_cluster;
        current_cluster.push_back(depths[0]);

        for (size_t i = 1; i < depths.size(); ++i) {
            if (depths[i] - depths[i - 1] > camera_depth_clustering_tol) {
                depth_clusters.push_back(current_cluster);
                current_cluster.clear();
            }
            current_cluster.push_back(depths[i]);
        }
        depth_clusters.push_back(current_cluster);

        // Pick the closest cluster (the first one)
        const auto& closest_cluster = depth_clusters[0];

        // Compute median depth of the closest cluster
        float estimated_depth = closest_cluster[closest_cluster.size() / 2];

        if (estimated_depth >= max_depth) continue;

        // Verify estimated depth against monocular expected distance
        double fy = P_rect(1, 1);
        double height_comp = stats.at<int>(label, cv::CC_STAT_HEIGHT) / scale_y;
        if (height_comp <= 0.0) continue;
        double d_expected = (H_phys * fy) / height_comp;
        if (d_expected <= 0.0) continue;
        double relative_error = std::abs(estimated_depth - d_expected) / d_expected;

        if (relative_error > camera_depth_coherence_tol) {
            continue; // Reject depth due to coherence mismatch
        }

        // Keep track of counts
        out_cone_counts[class_val]++;
        
        // Back-project camera centroid to 3D space using estimated depth
        if (cx_m >= 0 && cy_m >= 0 && P_rect(0, 0) > 0.0 && P_rect(1, 1) > 0.0) {
            double u_f = cx_m / scale_x;
            double v_f = cy_m / scale_y;
            
            double fx = P_rect(0, 0);
            double cx = P_rect(0, 2);
            double cy = P_rect(1, 2);
            double tx = P_rect(0, 3);
            double ty = P_rect(1, 3);

            double z_c = estimated_depth;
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

bool FusionEngine::validateLidarCone(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const std::vector<int>& indices,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const Eigen::Matrix4d& T_lidar_to_camera_opt,
    const Eigen::Matrix<double, 3, 4>& P_rect,
    int camera_width, int camera_height,
    const rclcpp::Logger& logger) {
    
    uint8_t cls = classifyCluster(pcl_cloud, camera_msg, indices, 
                                  T_lidar_to_camera_opt, P_rect, camera_width, camera_height, logger);
    return (cls > 0);
}

} // namespace fs_fusion
