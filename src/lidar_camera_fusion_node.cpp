#include "lidar_camera_fusion_node.hpp"
#include <rclcpp_components/register_node_macro.hpp>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "Initializing Lidar-Camera Fusion Node (Thesis Prototype)");

    // 1. Declare Parameters for Extrinsic Calibration
    this->declare_parameter<std::vector<double>>("extrinsic_translation", {0.0, 0.0, 0.0});
    this->declare_parameter<std::vector<double>>("extrinsic_rotation_rpy", {0.0, 0.0, 0.0});

    // 2. Setup QoS (SensorData for high bandwidth)
    auto qos = rclcpp::SensorDataQoS();

    // 3. Initialize Message Filters Subscribers
    lidar_sub_.subscribe(this, "/perception/cone_points", qos.get_rmw_qos_profile());
    camera_sub_.subscribe(this, "/perception/camera_mask_canvas", qos.get_rmw_qos_profile());

    // 4. Initialize Synchronizer (ApproximateTime)
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(10), lidar_sub_, camera_sub_);
    sync_->registerCallback(std::bind(&LidarCameraFusionNode::fusionCallback, this, std::placeholders::_1, std::placeholders::_2));

    // 5. Regular Subscriber for Camera Info (cached once)
    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/zed/zed_node/rgb/color/rect/camera_info", qos,
        std::bind(&LidarCameraFusionNode::cameraInfoCallback, this, std::placeholders::_1));

    // 6. Publishers
    fused_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/colored_cones", qos);
    debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/fusion/debug_projection", qos);

    loadStaticTransforms();
}

void LidarCameraFusionNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (camera_info_received_) return;

    for (int i = 0; i < 12; ++i) {
        P_rect_(i / 4, i % 4) = msg->p[i];
    }

    camera_info_received_ = true;
    RCLCPP_INFO(this->get_logger(), "Camera Intrinsics cached. P matrix initialized.");
}

void LidarCameraFusionNode::loadStaticTransforms() {
    auto trans = this->get_parameter("extrinsic_translation").as_double_array();
    auto rot = this->get_parameter("extrinsic_rotation_rpy").as_double_array();

    Eigen::Translation3f translation(trans[0], trans[1], trans[2]);
    Eigen::AngleAxisf roll(rot[0], Eigen::Vector3f::UnitX());
    Eigen::AngleAxisf pitch(rot[1], Eigen::Vector3f::UnitY());
    Eigen::AngleAxisf yaw(rot[2], Eigen::Vector3f::UnitZ());

    Eigen::Quaternionf q = yaw * pitch * roll;
    T_lidar_to_camera_ = (translation * q).matrix();

    RCLCPP_INFO(this->get_logger(), "Extrinsic Calibration Loaded from Parameters.");
}

void LidarCameraFusionNode::fusionCallback(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg) {
    
    if (!camera_info_received_) return;

    // Convert ROS PointCloud2 to Eigen Matrix (Pre-allocated memory pool)
    const size_t num_points = lidar_msg->width * lidar_msg->height;
    if (num_points == 0) return;

    // We use a static local matrix to reuse memory (Real-time safety)
    static Eigen::MatrixXf pts_lidar;
    if (static_cast<size_t>(pts_lidar.rows()) < num_points) {
        pts_lidar.resize(num_points, 4);
    }
    
    // Efficiently fill the matrix
    for (size_t i = 0; i < num_points; ++i) {
        const float* p = reinterpret_cast<const float*>(&lidar_msg->data[i * lidar_msg->step]);
        pts_lidar(i, 0) = p[0];
        pts_lidar(i, 1) = p[1];
        pts_lidar(i, 2) = p[2];
        pts_lidar(i, 3) = 1.0f;
    }

    // PHASE 1: Transform to Camera Frame (Vectorized)
    static Eigen::MatrixXf pts_camera;
    if (static_cast<size_t>(pts_camera.rows()) < num_points) {
        pts_camera.resize(num_points, 4);
    }
    pts_camera = (T_lidar_to_camera_ * pts_lidar.topRows(num_points).transpose()).transpose();

    // PHASE 2: Project to Image Plane
    // Project only points in front of the camera
    static std::vector<int> valid_indices;
    valid_indices.clear();
    valid_indices.reserve(num_points);
    
    for (size_t i = 0; i < num_points; ++i) {
        if (pts_camera(i, 2) > 0.1f) {
            valid_indices.push_back(i);
        }
    }

    if (valid_indices.empty()) return;

    // Project valid points (Vectorized)
    static Eigen::MatrixXf valid_pts_camera;
    if (static_cast<size_t>(valid_pts_camera.rows()) < valid_indices.size()) {
        valid_pts_camera.resize(valid_indices.size(), 4);
    }
    for (size_t i = 0; i < valid_indices.size(); ++i) {
        valid_pts_camera.row(i) = pts_camera.row(valid_indices[i]);
    }

    Eigen::MatrixXf pts_2d_homo = (P_rect_ * valid_pts_camera.topRows(valid_indices.size()).transpose()).transpose();
    
    // Normalize (Divide by Z)
    Eigen::VectorXf u = pts_2d_homo.col(0).cwiseQuotient(pts_2d_homo.col(2));
    Eigen::VectorXf v = pts_2d_homo.col(1).cwiseQuotient(pts_2d_homo.col(2));

    // PHASE 3: Mask Sampling & Color Assignment
    // Zero-Copy Publish: Using unique_ptr
    auto fused_cloud = std::make_unique<sensor_msgs::msg::PointCloud2>(*lidar_msg);
    
    cv::Mat debug_mask;
    bool publish_debug = (debug_pub_->get_subscription_count() > 0);
    if (publish_debug) {
        cv::Mat raw_mask(camera_msg->height, camera_msg->width, CV_8U, const_cast<uint8_t*>(&camera_msg->data[0]));
        cv::cvtColor(raw_mask, debug_mask, cv::COLOR_GRAY2BGR);
        debug_mask *= 50; 
    }

    for (size_t i = 0; i < valid_indices.size(); ++i) {
        int img_u = static_cast<int>(u(i));
        int img_v = static_cast<int>(v(i));

        if (img_u >= 0 && img_u < static_cast<int>(camera_msg->width) &&
            img_v >= 0 && img_v < static_cast<int>(camera_msg->height)) {
            
            uint8_t class_id = camera_msg->data[img_v * camera_msg->width + img_u];

            if (class_id > 0) { 
                size_t original_idx = valid_indices[i];
                float* intensity_ptr = reinterpret_cast<float*>(&fused_cloud->data[original_idx * fused_cloud->step + 12]);
                *intensity_ptr = static_cast<float>(class_id);

                if (publish_debug) {
                    cv::circle(debug_mask, cv::Point(img_u, img_v), 2, cv::Scalar(0, 255, 0), -1);
                }
            }
        }
    }

    fused_pub_->publish(std::move(fused_cloud));

    if (publish_debug) {
        auto debug_msg = std::make_unique<sensor_msgs::msg::Image>();
        cv_bridge::CvImage(camera_msg->header, "bgr8", debug_mask).toImageMsg(*debug_msg);
        debug_pub_->publish(std::move(debug_msg));
    }
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
