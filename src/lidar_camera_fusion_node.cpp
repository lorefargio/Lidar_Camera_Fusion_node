#include "lidar_camera_fusion_node.hpp"
#include <rclcpp_components/register_node_macro.hpp>
#include <pcl/common/centroid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/extract_clusters.h>
#include <tf2_eigen/tf2_eigen.hpp>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "--------------------------------------------------");
    RCLCPP_INFO(this->get_logger(), " FS LIDAR-CAMERA FUSION NODE (PhD VERSION)");
    RCLCPP_INFO(this->get_logger(), " - Sync Policy: 3-Way ApproximateTime (Lidar/Mask/BB)");
    RCLCPP_INFO(this->get_logger(), " - Logic: Multi-Modal Probabilistic Voting");
    RCLCPP_INFO(this->get_logger(), "--------------------------------------------------");

    // Declare Parameters
    this->declare_parameter<std::vector<double>>("extrinsic_rotation", {0.999743, 0.0226629, 7.2829e-10, 8.06016e-10, -3.42052e-09, -1, -0.0226629, 0.999743, -3.43791e-09});
    this->declare_parameter<std::vector<double>>("extrinsic_translation", {0.0498833, -0.10403, -0.0324321});
    this->declare_parameter<double>("projection_offset_x", 0.0);
    this->declare_parameter<double>("projection_offset_y", 0.0);

    loadCalibration();

    auto qos = rclcpp::SensorDataQoS();

    // Initialize Message Filters Subscribers
    lidar_sub_.subscribe(this, "/perception/cone_points", qos.get_rmw_qos_profile());
    camera_sub_.subscribe(this, "/perception/camera_mask_canvas", qos.get_rmw_qos_profile());
    detection_sub_.subscribe(this, "/perception/detections", qos.get_rmw_qos_profile());

    // Initialize Synchronizer (3-way)
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(30), lidar_sub_, camera_sub_, detection_sub_);
    sync_->registerCallback(std::bind(&LidarCameraFusionNode::fusionCallback, this, 
        std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    // Regular Subscriber for Camera Info
    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/zed/zed_node/rgb/color/rect/camera_info", qos,
        std::bind(&LidarCameraFusionNode::cameraInfoCallback, this, std::placeholders::_1));

    // Publishers
    fused_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/colored_cones", qos);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/fusion/markers", qos);
    debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/fusion/debug_projection", qos);
}

void LidarCameraFusionNode::loadCalibration() {
    auto rot = this->get_parameter("extrinsic_rotation").as_double_array();
    auto trans = this->get_parameter("extrinsic_translation").as_double_array();
    projection_offset_x_ = this->get_parameter("projection_offset_x").as_double();
    projection_offset_y_ = this->get_parameter("projection_offset_y").as_double();

    T_lidar_to_camera_ = Eigen::Matrix4f::Identity();
    if (rot.size() == 9) {
        for (int i = 0; i < 9; ++i) T_lidar_to_camera_(i / 3, i % 3) = static_cast<float>(rot[i]);
    }
    if (trans.size() == 3) {
        for (int i = 0; i < 3; ++i) T_lidar_to_camera_(i, 3) = static_cast<float>(trans[i]);
    }
}

void LidarCameraFusionNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (camera_info_received_) return;
    for (int i = 0; i < 12; ++i) P_rect_(i / 4, i % 4) = msg->p[i];
    camera_info_received_ = true;
}

void LidarCameraFusionNode::fusionCallback(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg) {
    
    if (!camera_info_received_) return;

    pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_cloud(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*lidar_msg, *pcl_cloud);
    if (pcl_cloud->empty()) return;

    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
    ec.setClusterTolerance(0.5); 
    ec.setMinClusterSize(3);
    ec.setInputCloud(pcl_cloud);
    ec.extract(cluster_indices);

    std::vector<ConeDetection> final_detections;
    bool publish_debug = (debug_pub_->get_subscription_count() > 0);
    cv::Mat debug_img;
    if (publish_debug) {
        cv::Mat mask(camera_msg->height, camera_msg->width, CV_8U, const_cast<uint8_t*>(&camera_msg->data[0]));
        cv::cvtColor(mask, debug_img, cv::COLOR_GRAY2BGR);
        debug_img *= 50;
    }

    for (const auto& indices : cluster_indices) {
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*pcl_cloud, indices, centroid);

        uint8_t class_id = classifyCluster(pcl_cloud, camera_msg, detection_msg, indices.indices);

        if (class_id > 0) {
            ConeDetection det;
            det.x = centroid[0]; det.y = centroid[1]; det.z = centroid[2];
            det.class_id = class_id;
            final_detections.push_back(det);

            if (publish_debug) {
                Eigen::Vector4f p_lidar(det.x, det.y, det.z, 1.0f);
                Eigen::Vector4f p_cam = T_lidar_to_camera_ * p_lidar;
                if (p_cam[2] > 0.1f) {
                    Eigen::Vector3f p_2d = P_rect_ * p_cam;
                    int u = static_cast<int>(p_2d[0] / p_2d[2] + projection_offset_x_);
                    int v = static_cast<int>(p_2d[1] / p_2d[2] + projection_offset_y_);
                    if (u >= 0 && u < debug_img.cols && v >= 0 && v < debug_img.rows) {
                        cv::circle(debug_img, cv::Point(u, v), 5, cv::Scalar(0, 255, 0), -1);
                    }
                }
            }
        }
    }

    pcl::PointCloud<pcl::PointXYZI> out_cloud;
    for (const auto& det : final_detections) {
        pcl::PointXYZI p;
        p.x = det.x; p.y = det.y; p.z = det.z; p.intensity = static_cast<float>(det.class_id);
        out_cloud.push_back(p);
    }
    auto out_msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    pcl::toROSMsg(out_cloud, *out_msg);
    out_msg->header = lidar_msg->header;
    fused_pub_->publish(std::move(out_msg));
    publishMarkers(final_detections, lidar_msg->header);

    if (publish_debug) {
        debug_pub_->publish(*cv_bridge::CvImage(camera_msg->header, "bgr8", debug_img).toImageMsg());
    }
}

uint8_t LidarCameraFusionNode::classifyCluster(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
    const std::vector<int>& indices) {
    
    std::map<uint8_t, int> votes;
    int valid_points = 0;
    Eigen::Vector2f min_uv(9999, 9999), max_uv(-9999, -9999);

    for (int idx : indices) {
        const auto& p = pcl_cloud->points[idx];
        Eigen::Vector4f p_lidar(p.x, p.y, p.z, 1.0f);
        Eigen::Vector4f p_cam = T_lidar_to_camera_ * p_lidar;
        if (p_cam[2] < 0.1f) continue;

        Eigen::Vector3f p_2d = P_rect_ * p_cam;
        float u = p_2d[0] / p_2d[2] + static_cast<float>(projection_offset_x_);
        float v = p_2d[1] / p_2d[2] + static_cast<float>(projection_offset_y_);

        if (u >= 0 && u < camera_msg->width && v >= 0 && v < camera_msg->height) {
            uint8_t class_id = camera_msg->data[static_cast<int>(v) * camera_msg->width + static_cast<int>(u)];
            if (class_id > 0) { votes[class_id]++; valid_points++; }
            min_uv[0] = std::min(min_uv[0], u); min_uv[1] = std::min(min_uv[1], v);
            max_uv[0] = std::max(max_uv[0], u); max_uv[1] = std::max(max_uv[1], v);
        }
    }

    uint8_t best_mask_class = 0;
    int max_votes = 0;
    for (auto const& [cls, count] : votes) {
        if (count > max_votes) { max_votes = count; best_mask_class = cls; }
    }

    // BB Integration: Check if the cluster projection overlaps with a BB
    uint8_t best_bb_class = 0;
    float max_iou = 0.0f;
    for (const auto& det : detection_msg->detections) {
        float bb_x = det.bbox.center.position.x - det.bbox.size_x/2.0f;
        float bb_y = det.bbox.center.position.y - det.bbox.size_y/2.0f;
        float bb_w = det.bbox.size_x;
        float bb_h = det.bbox.size_y;

        // Simple Intersection over Cluster projection
        float inter_x1 = std::max(min_uv[0], bb_x);
        float inter_y1 = std::max(min_uv[1], bb_y);
        float inter_x2 = std::min(max_uv[0], bb_x + bb_w);
        float inter_y2 = std::min(max_uv[1], bb_y + bb_h);

        if (inter_x2 > inter_x1 && inter_y2 > inter_y1) {
            float inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1);
            if (inter_area > max_iou) {
                max_iou = inter_area;
                if (!det.results.empty()) best_bb_class = std::stoi(det.results[0].hypothesis.class_id) + 1;
            }
        }
    }

    if (best_mask_class == best_bb_class && best_mask_class > 0) return best_mask_class;
    if (max_votes > indices.size() * 0.4) return best_mask_class; 
    if (best_bb_class > 0 && max_iou > 100.0) return best_bb_class; 

    return 0;
}

void LidarCameraFusionNode::publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header) {
    auto markers = std::make_unique<visualization_msgs::msg::MarkerArray>();
    int id = 0;
    for (const auto& det : detections) {
        visualization_msgs::msg::Marker m;
        m.header = header; m.ns = "fused_cones"; m.id = id++;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = det.x; m.pose.position.y = det.y; m.pose.position.z = det.z;
        m.scale.x = 0.2; m.scale.y = 0.2; m.scale.z = 0.35;
        m.color.a = 1.0;
        switch (det.class_id) {
            case 1: m.color.b = 1.0; break;
            case 2: m.color.r = 1.0; m.color.g = 1.0; break;
            case 3: m.color.r = 1.0; m.color.g = 0.5; break;
            case 4: m.color.r = 1.0; break;
            default: m.color.r = 0.5; m.color.g = 0.5; m.color.b = 0.5; break;
        }
        markers->markers.push_back(m);
    }
    visualization_msgs::msg::Marker del;
    del.header = header; del.ns = "fused_cones"; del.action = visualization_msgs::msg::Marker::DELETEALL;
    markers->markers.insert(markers->markers.begin(), del);
    marker_pub_->publish(std::move(markers));
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
