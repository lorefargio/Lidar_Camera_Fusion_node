#include "lidar_camera_fusion_node.hpp"
#include <rclcpp_components/register_node_macro.hpp>
#include <pcl/common/centroid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/segmentation/extract_clusters.h>
#include <tf2_eigen/tf2_eigen.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <cmath>
#include <algorithm>

namespace fs_fusion {

LidarCameraFusionNode::LidarCameraFusionNode(const rclcpp::NodeOptions& options)
    : Node("lidar_camera_fusion_node", options) {
    
    RCLCPP_INFO(this->get_logger(), "==================================================");
    RCLCPP_INFO(this->get_logger(), " FS LIDAR-CAMERA FUSION NODE (PRODUCTION C++)");
    RCLCPP_INFO(this->get_logger(), " - Sync: 3-Way message_filters (Cone Centroids/Mask/BB)");
    RCLCPP_INFO(this->get_logger(), " - HUD: Neon G-G Diagram + Real-time Accel (IMU)");
    RCLCPP_INFO(this->get_logger(), "==================================================");

    // Declare ROS 2 Parameters
    this->declare_parameter<std::vector<double>>("extrinsic_rotation", {
        0.999766,  0.0214689,  0.00256401,
        0.00322988,-0.0310385, -0.999513,
        -0.0213789,  0.999288,  -0.0311006
    });
    this->declare_parameter<std::vector<double>>("extrinsic_translation", {0.0543494, -0.0235914, -0.0488917});
    this->declare_parameter<double>("roll_adj", 0.0);
    this->declare_parameter<double>("pitch_adj", 0.0);
    this->declare_parameter<double>("yaw_adj", 0.0);
    this->declare_parameter<double>("timeshift_ms", 0.0);
    this->declare_parameter<double>("vio_latency_ms", 22.0);
    this->declare_parameter<double>("max_depth", 20.0);
    this->declare_parameter<int>("point_size", 1);
    this->declare_parameter<bool>("write_video", false);
    this->declare_parameter<std::string>("video_output_path", "/Users/m2pro/Lidar_Camera_fusion_ws/fused_deskewed_hud.mp4");
    this->declare_parameter<std::string>("visualization_mode", "deskewed");
    this->declare_parameter<bool>("fallback_static_tf", true);

    // Retrieve Parameters
    auto rot = this->get_parameter("extrinsic_rotation").as_double_array();
    auto trans = this->get_parameter("extrinsic_translation").as_double_array();
    roll_adj_ = this->get_parameter("roll_adj").as_double();
    pitch_adj_ = this->get_parameter("pitch_adj").as_double();
    yaw_adj_ = this->get_parameter("yaw_adj").as_double();
    timeshift_ms_ = this->get_parameter("timeshift_ms").as_double();
    vio_latency_ms_ = this->get_parameter("vio_latency_ms").as_double();
    max_depth_ = this->get_parameter("max_depth").as_double();
    point_size_ = this->get_parameter("point_size").as_int();
    write_video_ = this->get_parameter("write_video").as_bool();
    video_output_path_ = this->get_parameter("video_output_path").as_string();
    visualization_mode_ = this->get_parameter("visualization_mode").as_string();
    fallback_static_tf_ = this->get_parameter("fallback_static_tf").as_bool();

    // 1. Calculate static extrinsic calibration matrices with RPY fine-tuning
    Eigen::Matrix3d R_ext_base;
    if (rot.size() == 9) {
        for (int i = 0; i < 9; ++i) R_ext_base(i / 3, i % 3) = rot[i];
    } else {
        R_ext_base = Eigen::Matrix3d::Identity();
    }
    t_ext_ = (trans.size() == 3) ? Eigen::Vector3d(trans[0], trans[1], trans[2]) : Eigen::Vector3d::Zero();

    Eigen::Matrix3d R_correction = getEulerRotationMatrix(roll_adj_, pitch_adj_, yaw_adj_);
    R_ext_ = R_ext_base * R_correction;

    T_lidar_to_camera_opt_ = Eigen::Matrix4d::Identity();
    T_lidar_to_camera_opt_.block<3, 3>(0, 0) = R_ext_;
    T_lidar_to_camera_opt_.block<3, 1>(0, 3) = t_ext_;

    // Setup TF2 Listener & Buffer
    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // Optionally inject standard static TFs to connect coordinate trees
    if (fallback_static_tf_) {
        injectStaticTFs();
    }

    auto qos = rclcpp::SensorDataQoS();

    // Synced Message Filters Subscribers
    lidar_sub_.subscribe(this, "/perception/cone_points", qos.get_rmw_qos_profile());
    camera_sub_.subscribe(this, "/perception/camera_mask_canvas", qos.get_rmw_qos_profile());
    detection_sub_.subscribe(this, "/perception/detections", qos.get_rmw_qos_profile());

    // 3-way approximate time synchronization
    sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
        SyncPolicy(30), lidar_sub_, camera_sub_, detection_sub_);
    sync_->registerCallback(std::bind(&LidarCameraFusionNode::fusionCallback, this, 
        std::placeholders::_1, std::placeholders::_2, std::placeholders::_3));

    // Regular Subscribers for Caching
    info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/zed/zed_node/rgb/color/rect/camera_info", qos,
        std::bind(&LidarCameraFusionNode::cameraInfoCallback, this, std::placeholders::_1));

    raw_image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/zed/zed_node/rgb/color/rect/image", qos,
        std::bind(&LidarCameraFusionNode::rawImageCallback, this, std::placeholders::_1));

    raw_lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "/lidar_points", qos,
        std::bind(&LidarCameraFusionNode::rawLidarCallback, this, std::placeholders::_1));

    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
        "/zed/zed_node/imu/data", qos,
        std::bind(&LidarCameraFusionNode::imuCallback, this, std::placeholders::_1));

    // Publishers
    fused_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/fusion/colored_cones", qos);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/fusion/markers", qos);
    debug_pub_ = this->create_publisher<sensor_msgs::msg::Image>("/fusion/debug_projection", qos);
}

LidarCameraFusionNode::~LidarCameraFusionNode() {
    if (video_writer_initialized_ && video_writer_.isOpened()) {
        video_writer_.release();
        RCLCPP_INFO(this->get_logger(), "Successfully released Video Writer.");
    }

    if (!latency_history_.empty()) {
        double sum = 0.0;
        for (double t : latency_history_) sum += t;
        double mean = sum / latency_history_.size();
        
        double variance = 0.0;
        for (double t : latency_history_) variance += (t - mean) * (t - mean);
        double std_dev = std::sqrt(variance / latency_history_.size());
        
        std::vector<double> sorted_latencies = latency_history_;
        std::sort(sorted_latencies.begin(), sorted_latencies.end());
        int idx_99 = static_cast<int>(0.99 * sorted_latencies.size());
        double p99 = sorted_latencies[std::min(idx_99, static_cast<int>(sorted_latencies.size() - 1))];
        
        RCLCPP_INFO(this->get_logger(), 
            "\n================== FINAL PERFORMANCE PROFILE SUMMARY (%zu Scans) ==================\n"
            "  - Mean Loop Latency : %6.2f ms\n"
            "  - Std Deviation     : %6.2f ms\n"
            "  - 99th Percentile   : %6.2f ms\n"
            "==================================================================================",
            latency_history_.size(), mean, std_dev, p99);
    }
}

Eigen::Matrix3d LidarCameraFusionNode::getEulerRotationMatrix(double roll_deg, double pitch_deg, double yaw_deg) {
    double r = roll_deg * M_PI / 180.0;
    double p = pitch_deg * M_PI / 180.0;
    double y = yaw_deg * M_PI / 180.0;

    Eigen::AngleAxisd roll(r, Eigen::Vector3d::UnitX());
    Eigen::AngleAxisd pitch(p, Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd yaw(y, Eigen::Vector3d::UnitZ());

    return (yaw * pitch * roll).matrix();
}

void LidarCameraFusionNode::injectStaticTFs() {
    // Standard ZED left optical camera to hesai_40 link
    geometry_msgs::msg::TransformStamped t_ext_msg;
    t_ext_msg.header.stamp = this->get_clock()->now();
    t_ext_msg.header.frame_id = "zed_left_camera_frame_optical";
    t_ext_msg.child_frame_id = "hesai_40";

    Eigen::Quaterniond q(R_ext_);
    t_ext_msg.transform.translation.x = t_ext_.x();
    t_ext_msg.transform.translation.y = t_ext_.y();
    t_ext_msg.transform.translation.z = t_ext_.z();
    t_ext_msg.transform.rotation.x = q.x();
    t_ext_msg.transform.rotation.y = q.y();
    t_ext_msg.transform.rotation.z = q.z();
    t_ext_msg.transform.rotation.w = q.w();

    tf_buffer_->setTransform(t_ext_msg, "fs_fusion_static", true);

    // Standard structural links of ZED2i camera link chains to allow optical mapping
    geometry_msgs::msg::TransformStamped t_cam1;
    t_cam1.header.stamp = t_ext_msg.header.stamp;
    t_cam1.header.frame_id = "zed_camera_link";
    t_cam1.child_frame_id = "zed_camera_center";
    t_cam1.transform.translation.z = 0.015;
    t_cam1.transform.rotation.w = 1.0;
    tf_buffer_->setTransform(t_cam1, "fs_fusion_static", true);

    geometry_msgs::msg::TransformStamped t_cam2;
    t_cam2.header.stamp = t_ext_msg.header.stamp;
    t_cam2.header.frame_id = "zed_camera_center";
    t_cam2.child_frame_id = "zed_left_camera_frame";
    t_cam2.transform.translation.x = -0.01;
    t_cam2.transform.translation.y = 0.05995845;
    t_cam2.transform.rotation.w = 1.0;
    tf_buffer_->setTransform(t_cam2, "fs_fusion_static", true);

    geometry_msgs::msg::TransformStamped t_cam3;
    t_cam3.header.stamp = t_ext_msg.header.stamp;
    t_cam3.header.frame_id = "zed_left_camera_frame";
    t_cam3.child_frame_id = "zed_left_camera_frame_optical";
    t_cam3.transform.translation.x = 0.0;
    t_cam3.transform.translation.y = 0.0;
    t_cam3.transform.translation.z = 0.0;
    t_cam3.transform.rotation.x = 0.5;
    t_cam3.transform.rotation.y = -0.5;
    t_cam3.transform.rotation.z = 0.5;
    t_cam3.transform.rotation.w = -0.5;
    tf_buffer_->setTransform(t_cam3, "fs_fusion_static", true);

    RCLCPP_INFO(this->get_logger(), "Injected dynamic fallback static TFs into TF2 buffer.");
}

void LidarCameraFusionNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    if (camera_info_received_) return;
    for (int i = 0; i < 12; ++i) P_rect_(i / 4, i % 4) = msg->p[i];
    camera_info_received_ = true;
    RCLCPP_INFO(this->get_logger(), "Camera intrinsics mapped successfully from CameraInfo.");
}

void LidarCameraFusionNode::rawImageCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(raw_data_mutex_);
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    raw_image_cache_[ts] = msg;
    while (raw_image_cache_.size() > 100) {
        raw_image_cache_.erase(raw_image_cache_.begin());
    }
}

void LidarCameraFusionNode::rawLidarCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(raw_data_mutex_);
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;
    raw_lidar_cache_[ts] = msg;
    while (raw_lidar_cache_.size() > 50) {
        raw_lidar_cache_.erase(raw_lidar_cache_.begin());
    }
}

void LidarCameraFusionNode::imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr msg) {
    std::lock_guard<std::mutex> lock(raw_data_mutex_);
    uint64_t ts = msg->header.stamp.sec * 1000000000ULL + msg->header.stamp.nanosec;

    ImuData data;
    data.ts_ns = ts;
    data.angular_vel << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z;
    data.linear_accel << msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z;

    imu_history_.push_back(data);
    while (imu_history_.size() > 2000) {
        imu_history_.erase(imu_history_.begin());
    }
}

Eigen::Matrix4d LidarCameraFusionNode::lookupTransformSafe(const std::string& target, const std::string& source, uint64_t ts_ns) {
    try {
        rclcpp::Time rcl_time(static_cast<int64_t>(ts_ns));
        geometry_msgs::msg::TransformStamped tf_msg = tf_buffer_->lookupTransform(target, source, rcl_time);
        return tf2::transformToEigen(tf_msg.transform).matrix();
    } catch (const tf2::TransformException& ex) {
        // Fallback to latest available transform if time lookup fails
        try {
            geometry_msgs::msg::TransformStamped tf_msg = tf_buffer_->lookupTransform(target, source, tf2::TimePointZero);
            return tf2::transformToEigen(tf_msg.transform).matrix();
        } catch (const tf2::TransformException& ex2) {
            return Eigen::Matrix4d::Identity();
        }
    }
}

Eigen::Vector3d LidarCameraFusionNode::estimateLinearVelocity(uint64_t ts_ns, const std::string& world_frame, const std::string& body_frame) {
    // 5-point symmetric local polynomial sliding window linear regression
    // delta_t = 25 ms
    uint64_t dt_ns = 25000000ULL;
    std::vector<double> u_sec = {-0.05, -0.025, 0.0, 0.025, 0.05};
    std::vector<Eigen::Vector3d> p(5);

    bool all_ok = true;
    for (int i = 0; i < 5; ++i) {
        int64_t t_i = static_cast<int64_t>(ts_ns) + (i - 2) * static_cast<int64_t>(dt_ns);
        Eigen::Matrix4d T = lookupTransformSafe(world_frame, body_frame, t_i);
        if (T == Eigen::Matrix4d::Identity()) {
            all_ok = false;
            break;
        }
        p[i] = T.block<3, 1>(0, 3);
    }

    if (all_ok) {
        // Linear regression: slope b = sum(u_i * p_i) / sum(u_i^2)
        // sum(u_i^2) = 0.00625
        Eigen::Vector3d slope = Eigen::Vector3d::Zero();
        for (int i = 0; i < 5; ++i) {
            slope += u_sec[i] * p[i];
        }
        return slope / 0.00625;
    }

    // Simple backward difference fallback
    Eigen::Matrix4d T0 = lookupTransformSafe(world_frame, body_frame, ts_ns - 20000000ULL);
    Eigen::Matrix4d T1 = lookupTransformSafe(world_frame, body_frame, ts_ns);
    if (T0 != Eigen::Matrix4d::Identity() && T1 != Eigen::Matrix4d::Identity()) {
        return (T1.block<3, 1>(0, 3) - T0.block<3, 1>(0, 3)) / 0.02;
    }

    return Eigen::Vector3d::Zero();
}

Eigen::Vector3d LidarCameraFusionNode::getInterpolatedImuAngularVel(uint64_t ts_ns) {
    std::lock_guard<std::mutex> lock(raw_data_mutex_);
    if (imu_history_.empty()) return Eigen::Vector3d::Zero();
    if (ts_ns <= imu_history_.front().ts_ns) return imu_history_.front().angular_vel;
    if (ts_ns >= imu_history_.back().ts_ns) return imu_history_.back().angular_vel;

    auto it = std::lower_bound(imu_history_.begin(), imu_history_.end(), ts_ns,
        [](const ImuData& a, uint64_t t) { return a.ts_ns < t; });

    if (it == imu_history_.begin()) return it->angular_vel;
    auto prev = it - 1;
    double alpha = static_cast<double>(ts_ns - prev->ts_ns) / static_cast<double>(it->ts_ns - prev->ts_ns);
    return (1.0 - alpha) * prev->angular_vel + alpha * it->angular_vel;
}

Eigen::Vector3d LidarCameraFusionNode::getInterpolatedImuLinearAccel(uint64_t ts_ns) {
    std::lock_guard<std::mutex> lock(raw_data_mutex_);
    if (imu_history_.empty()) return Eigen::Vector3d::Zero();
    if (ts_ns <= imu_history_.front().ts_ns) return imu_history_.front().linear_accel;
    if (ts_ns >= imu_history_.back().ts_ns) return imu_history_.back().linear_accel;

    auto it = std::lower_bound(imu_history_.begin(), imu_history_.end(), ts_ns,
        [](const ImuData& a, uint64_t t) { return a.ts_ns < t; });

    if (it == imu_history_.begin()) return it->linear_accel;
    auto prev = it - 1;
    double alpha = static_cast<double>(ts_ns - prev->ts_ns) / static_cast<double>(it->ts_ns - prev->ts_ns);
    return (1.0 - alpha) * prev->linear_accel + alpha * it->linear_accel;
}

pcl::PointCloud<pcl::PointXYZI>::Ptr LidarCameraFusionNode::deskewPointCloud(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& raw_lidar,
    uint64_t target_ts_ns,
    bool do_deskew,
    Eigen::Vector3d& out_accel) {

    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*raw_lidar, *cloud);

    // Look up fields
    int ts_offset = -1;
    for (const auto& field : raw_lidar->fields) {
        if (field.name == "timestamp" || field.name == "time" || field.name == "t") {
            ts_offset = field.offset;
            break;
        }
    }

    // Extract VIO Trajectory linear velocity at target_ts_ns
    std::string world_frame = tf_buffer_->_frameExists("odom") ? "odom" : "map";
    Eigen::Vector3d v_world = estimateLinearVelocity(target_ts_ns, world_frame, "zed_camera_link");
    Eigen::Matrix4d T_w_cl = lookupTransformSafe(world_frame, "zed_camera_link", target_ts_ns);
    Eigen::Matrix3d R_w_cl = T_w_cl.block<3, 3>(0, 0);
    
    // Rotate linear velocity into local zed_camera_link frame
    Eigen::Vector3d v_cl = R_w_cl.transpose() * v_world;

    // Static lever-arm mapping between hesai_40 and zed_camera_link
    Eigen::Matrix4d T_cl_l = lookupTransformSafe("zed_camera_link", raw_lidar->header.frame_id, target_ts_ns);
    Eigen::Matrix3d R_cl_l = T_cl_l.block<3, 3>(0, 0);
    Eigen::Vector3d t_cl_l = T_cl_l.block<3, 1>(0, 3);

    // Interpolate IMU linear acceleration vector for HUD diagram representation
    out_accel = getInterpolatedImuLinearAccel(target_ts_ns);

    if (!do_deskew) return cloud;

    int points_num = cloud->points.size();
    uint8_t* raw_data_ptr = const_cast<uint8_t*>(&raw_lidar->data[0]);

    #pragma omp parallel for
    for (int i = 0; i < points_num; ++i) {
        auto& p = cloud->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

        // Retrieve point timestamp offset from raw binary buffer
        double pt_time_offset = 0.0;
        if (ts_offset >= 0) {
            float* f_t = reinterpret_cast<float*>(raw_data_ptr + i * raw_lidar->point_step + ts_offset);
            pt_time_offset = static_cast<double>(*f_t);
        }

        // Convert to nanoseconds and relative time difference delta_t
        uint64_t pt_ts_ns = target_ts_ns + static_cast<uint64_t>(pt_time_offset * 1e9);
        double dt = (static_cast<double>(pt_ts_ns) - static_cast<double>(target_ts_ns)) / 1e9;

        // 1. Transform raw points from LiDAR frame to zed_camera_link
        Eigen::Vector3d p_l(p.x, p.y, p.z);
        Eigen::Vector3d p_cl = R_cl_l * p_l + t_cl_l;

        // 2. High-Frequency IMU Angular velocity interpolation and exact rotation
        Eigen::Vector3d omega_lidar = getInterpolatedImuAngularVel(pt_ts_ns);
        // Rotate angular velocity to camera frame using static extrinsics
        Eigen::Vector3d omega_cl = R_cl_l * omega_lidar;

        // 3. Rodrigues vector rotation inside camera link frame
        double theta = dt * omega_cl.norm();
        Eigen::Vector3d p_rotated = p_cl;
        if (theta > 1e-6) {
            Eigen::Vector3d axis = omega_cl.normalized();
            p_rotated = p_cl * std::cos(theta) + axis.cross(p_cl) * std::sin(theta) +
                        axis * axis.dot(p_cl) * (1.0 - std::cos(theta));
        }

        // 4. Smooth translation shift addition
        Eigen::Vector3d p_deskewed_cl = p_rotated + dt * v_cl;

        // 5. Transform deskewed point back to hesai_40
        Eigen::Vector3d p_deskewed_l = R_cl_l.transpose() * (p_deskewed_cl - t_cl_l);

        p.x = p_deskewed_l.x();
        p.y = p_deskewed_l.y();
        p.z = p_deskewed_l.z();
    }

    return cloud;
}

void LidarCameraFusionNode::drawGgDiagramHUD(cv::Mat& frame, const Eigen::Vector3d& accel) {
    int h = frame.rows;
    int w = frame.cols;

    // HUD position coordinates (Bottom right corner)
    cv::Point center(w - 110, h - 110);
    int hud_radius = 50;

    // Overlay visual container with glassmorphic transparency
    cv::Mat overlay = frame.clone();
    cv::circle(overlay, center, hud_radius + 15, cv::Scalar(15, 15, 15), -1);
    cv::addWeighted(overlay, 0.6, frame, 0.4, 0, frame);

    // Dynamic scale mappings (G forces)
    // 1G = 9.80665 m/s^2, mapped to 25 pixels
    // ZED conventional coordinate directions: x is forward (longitudinal), y is left (lateral)
    double g_long = accel.x() / 9.80665;
    double g_lat = accel.y() / 9.80665;

    // Bound values inside boundaries
    g_long = std::max(-2.0, std::min(2.0, g_long));
    g_lat = std::max(-2.0, std::min(2.0, g_lat));

    // Concentric grid circles
    cv::circle(frame, center, 25, cv::Scalar(100, 100, 100), 1, cv::LINE_AA); // 1.0G
    cv::circle(frame, center, 50, cv::Scalar(150, 150, 150), 1, cv::LINE_AA); // 2.0G

    // Grid axis lines
    cv::line(frame, cv::Point(center.x - 60, center.y), cv::Point(center.x + 60, center.y), cv::Scalar(80, 80, 80), 1, cv::LINE_AA);
    cv::line(frame, cv::Point(center.x, center.y - 60), cv::Point(center.x, center.y + 60), cv::Scalar(80, 80, 80), 1, cv::LINE_AA);

    // Cross-axis label markings
    cv::putText(frame, "2G", cv::Point(center.x - 8, center.y - 52), cv::FONT_HERSHEY_SIMPLEX, 0.25, cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
    cv::putText(frame, "1G", cv::Point(center.x - 8, center.y - 27), cv::FONT_HERSHEY_SIMPLEX, 0.25, cv::Scalar(120, 120, 120), 1, cv::LINE_AA);

    // Dynamic glowing Neon dot rendering representing acceleration vector
    // Longitudinal positive -> forward (Up in HUD: center.y - pixel), Lateral positive -> Left (Left in HUD: center.x - pixel)
    cv::Point dot_pos(center.x - static_cast<int>(g_lat * 25.0), center.y - static_cast<int>(g_long * 25.0));
    
    // Draw neon outer glow and inner solid spot
    cv::circle(frame, dot_pos, 7, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);  // Neon Red outer glow
    cv::circle(frame, dot_pos, 3, cv::Scalar(0, 255, 255), -1, cv::LINE_AA); // Solid Yellow center spot

    // Draw dynamic HUD digital values below
    std::string lat_str = (g_lat >= 0 ? "+" : "") + cv::format("%.2fG LAT", g_lat);
    std::string lng_str = (g_long >= 0 ? "+" : "") + cv::format("%.2fG LNG", g_long);

    cv::putText(frame, lat_str, cv::Point(center.x - 45, center.y + 72), cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    cv::putText(frame, lng_str, cv::Point(center.x - 45, center.y + 84), cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);

    // Acceleration G-bars on the side
    // Lateral bar (Horizontal)
    int lat_bar_w = static_cast<int>(std::abs(g_lat) * 20.0);
    cv::Scalar bar_color = (std::abs(g_lat) > 1.2) ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);
    if (g_lat > 0) {
        cv::rectangle(frame, cv::Point(center.x - lat_bar_w, center.y + 57), cv::Point(center.x, center.y + 60), bar_color, -1);
    } else {
        cv::rectangle(frame, cv::Point(center.x, center.y + 57), cv::Point(center.x + lat_bar_w, center.y + 60), bar_color, -1);
    }
}

void LidarCameraFusionNode::initVideoWriter(int width, int height) {
    if (video_writer_initialized_) return;
    
    // 1. Try original path with MP4V codec (default backend)
    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    video_writer_.open(video_output_path_, fourcc, 10.0, cv::Size(width, height), true);
    
    if (video_writer_.isOpened()) {
        RCLCPP_INFO(this->get_logger(), "Initialized C++ Video Writer (MP4V): %s", video_output_path_.c_str());
        video_writer_initialized_ = true;
        return;
    }

    // 2. Self-Healing Fallback: Try MJPEG AVI using explicit native software backend cv::CAP_OPENCV_MJPEG!
    std::string fallback_path = video_output_path_;
    size_t ext_pos = fallback_path.find_last_of('.');
    if (ext_pos != std::string::npos) {
        fallback_path = fallback_path.substr(0, ext_pos) + ".avi";
    } else {
        fallback_path += ".avi";
    }
    
    RCLCPP_WARN(this->get_logger(), "MP4V writer failed. Trying highly compatible native software backend (MJPG): %s", fallback_path.c_str());
    int fourcc_fallback = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    
    // Explicitly pass cv::CAP_OPENCV_MJPEG to completely bypass broken GStreamer/FFMPEG codecs!
    video_writer_.open(fallback_path, cv::CAP_OPENCV_MJPEG, fourcc_fallback, 10.0, cv::Size(width, height), true);
    
    if (video_writer_.isOpened()) {
        RCLCPP_INFO(this->get_logger(), "Initialized Fallback C++ Video Writer (MJPG/Native): %s", fallback_path.c_str());
        video_writer_initialized_ = true;
        video_output_path_ = fallback_path; // update path
    } else {
        RCLCPP_ERROR(this->get_logger(), "ALL Video Writer backends failed to open! Check folder permissions.");
        write_video_ = false; // Disable writing to prevent spamming
    }
}

void LidarCameraFusionNode::fusionCallback(
    const sensor_msgs::msg::PointCloud2::ConstSharedPtr& lidar_msg,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg) {

    // Start high-resolution execution timer
    auto start_time = std::chrono::high_resolution_clock::now();

    if (!camera_info_received_) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Waiting for CameraInfo matrix...");
        return;
    }

    uint64_t t_cam_ns = camera_msg->header.stamp.sec * 1000000000ULL + camera_msg->header.stamp.nanosec;
    uint64_t t_lidar_ns = lidar_msg->header.stamp.sec * 1000000000ULL + lidar_msg->header.stamp.nanosec;

    // Apply temporal timeshift calibration
    uint64_t t_lidar_aligned = t_lidar_ns + static_cast<uint64_t>(timeshift_ms_ * 1e6);

    // Retrieve raw high-density original scans and RGB camera images from local thread-safe caches
    sensor_msgs::msg::Image::ConstSharedPtr raw_img_msg = nullptr;
    sensor_msgs::msg::PointCloud2::ConstSharedPtr raw_lidar_msg = nullptr;

    {
        std::lock_guard<std::mutex> lock(raw_data_mutex_);
        
        // Match closest raw camera frame
        if (!raw_image_cache_.empty()) {
            auto it = raw_image_cache_.lower_bound(t_cam_ns);
            if (it != raw_image_cache_.end()) {
                raw_img_msg = it->second;
            } else {
                raw_img_msg = raw_image_cache_.rbegin()->second;
            }
        }

        // Match closest raw LiDAR point cloud scan
        if (!raw_lidar_cache_.empty()) {
            auto it = raw_lidar_cache_.lower_bound(t_lidar_aligned);
            if (it != raw_lidar_cache_.end()) {
                raw_lidar_msg = it->second;
            } else {
                raw_lidar_msg = raw_lidar_cache_.rbegin()->second;
            }
        }
    }

    if (!raw_img_msg || !raw_lidar_msg) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000, "Synchronized raw frames missing from cache. Skipping...");
        return;
    }

    // Convert raw LiDAR scan and execute precise level-arm IMU Rodrigues deskewing
    Eigen::Vector3d imu_accel = Eigen::Vector3d::Zero();
    bool do_deskew = (visualization_mode_ != "raw");
    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_scan = deskewPointCloud(raw_lidar_msg, t_lidar_aligned, do_deskew, imu_accel);

    // Construct OpenCV raw canvas to construct debug video projection frames
    cv_bridge::CvImagePtr cv_img_ptr;
    try {
        cv_img_ptr = cv_bridge::toCvCopy(*raw_img_msg, "bgr8");
    } catch (cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "CvBridge conversion exception: %s", e.what());
        return;
    }

    cv::Mat debug_frame = cv_img_ptr->image;
    int h_frame = debug_frame.rows;
    int w_frame = debug_frame.cols;

    // OpenCV Z-Buffer implementation for occlusion checking
    cv::Mat z_buffer = cv::Mat(h_frame, w_frame, CV_32F, cv::Scalar(std::numeric_limits<float>::infinity()));

    // Project raw high-density deskewed points into the Z-Buffer
    int deskewed_points_num = deskewed_scan->points.size();
    for (int i = 0; i < deskewed_points_num; ++i) {
        const auto& p = deskewed_scan->points[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;

        // Project point from hesai_40 to Camera Left Optical
        Eigen::Vector4d p_l(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt_ * p_l;

        double z = p_cam[2];
        if (z < 0.1 || z > max_depth_) continue;

        // Map to 2D Pixel plane using projection matrix
        Eigen::Vector3d p_2d = P_rect_ * p_cam;
        int u = static_cast<int>(p_2d[0] / p_2d[2]);
        int v = static_cast<int>(p_2d[1] / p_2d[2]);

        if (u >= 0 && u < w_frame && v >= 0 && v < h_frame) {
            float& current_z = z_buffer.at<float>(v, u);
            if (z < current_z) {
                current_z = static_cast<float>(z);
            }
        }
    }

    // PCL clustering on synchronized LiDAR cone points `/perception/cone_points`
    pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_cone_points(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::fromROSMsg(*lidar_msg, *pcl_cone_points);

    // Apply the exact deskew transformation on synced cone points for pinpoint projection accuracy!
    Eigen::Vector3d cone_imu_accel = Eigen::Vector3d::Zero();
    pcl::PointCloud<pcl::PointXYZI>::Ptr deskewed_cones = deskewPointCloud(lidar_msg, t_lidar_aligned, do_deskew, cone_imu_accel);

    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
    ec.setClusterTolerance(0.5); 
    ec.setMinClusterSize(3);
    ec.setInputCloud(deskewed_cones);
    ec.extract(cluster_indices);

    // Dual-Layer Fusion classification
    std::vector<ConeDetection> final_detections;
    int out_of_fov_count = 0;
    for (const auto& indices : cluster_indices) {
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*deskewed_cones, indices, centroid);

        // Project centroid to verify if it lies in the camera's Field of View (FoV)
        Eigen::Vector4d p_cent(centroid[0], centroid[1], centroid[2], 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt_ * p_cent;
        
        bool in_fov = true;
        if (p_cam[2] < 0.1) {
            in_fov = false;
        } else {
            Eigen::Vector3d p_2d = P_rect_ * p_cam;
            int u = static_cast<int>(p_2d[0] / p_2d[2]);
            int v = static_cast<int>(p_2d[1] / p_2d[2]);
            if (u < 0 || u >= w_frame || v < 0 || v >= h_frame) {
                in_fov = false;
            }
        }

        if (!in_fov) {
            out_of_fov_count++;
            continue;
        }

        uint8_t class_id = classifyCluster(deskewed_cones, camera_msg, detection_msg, indices.indices);

        if (class_id > 0) {
            ConeDetection det;
            det.x = centroid[0]; 
            det.y = centroid[1]; 
            det.z = centroid[2];
            det.class_id = class_id;
            det.confidence = 1.0f;
            final_detections.push_back(det);

            // Project final fused con detection to raw debug canvas
            Eigen::Vector4d p_lidar(det.x, det.y, det.z, 1.0);
            Eigen::Vector4d p_cam = T_lidar_to_camera_opt_ * p_lidar;
            if (p_cam[2] > 0.1) {
                Eigen::Vector3d p_2d = P_rect_ * p_cam;
                int u = static_cast<int>(p_2d[0] / p_2d[2]);
                int v = static_cast<int>(p_2d[1] / p_2d[2]);
                if (u >= 0 && u < w_frame && v >= 0 && v < h_frame) {
                    cv::circle(debug_frame, cv::Point(u, v), 6, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
                }
            }
        }
    }

    // Recover 3D coordinates directly using Connected Components over the camera semantic mask
    cv_bridge::CvImageConstPtr cv_mask_ptr;
    try {
        cv_mask_ptr = cv_bridge::toCvShare(camera_msg, "mono8");
    } catch (cv_bridge::Exception& e) {
        RCLCPP_ERROR(this->get_logger(), "CvBridge mask conversion failed: %s", e.what());
        return;
    }

    cv::Mat mask_canvas = cv_mask_ptr->image;
    cv::Mat binary_mask;
    cv::threshold(mask_canvas, binary_mask, 0, 255, cv::THRESH_BINARY);

    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(binary_mask, labels, stats, centroids);

    std::map<int, cv::Scalar> class_colors = {
        {1, cv::Scalar(255, 0, 0)},     // Blue
        {2, cv::Scalar(128, 128, 128)}, // SWAPPED -> Fallen (Fallen Cone)
        {3, cv::Scalar(0, 165, 255)},   // Orange
        {4, cv::Scalar(0, 0, 255)},     // Big Orange
        {5, cv::Scalar(0, 255, 255)}    // SWAPPED -> Yellow (Yellow Cone)
    };

    std::map<int, std::string> class_names = {
        {1, "Blue"}, {2, "Fallen"}, {3, "Orange"}, {4, "Big Org"}, {5, "Yellow"}
    };

    // Camera 3D detection accumulators
    int cam_blue = 0, cam_fallen = 0, cam_orange = 0, cam_big_orange = 0, cam_yellow = 0;

    for (int label = 1; label < num_labels; ++label) {
        int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < 15) continue; // Skip tiny noises

        // Find median depth of projected points inside the component mask
        std::vector<float> component_depths;
        for (int v = 0; v < h_frame; ++v) {
            for (int u = 0; u < w_frame; ++u) {
                if (labels.at<int>(v, u) == label) {
                    float z = z_buffer.at<float>(v, u);
                    if (std::isfinite(z)) {
                        component_depths.push_back(z);
                    }
                }
            }
        }

        if (!component_depths.empty()) {
            std::sort(component_depths.begin(), component_depths.end());
            float median_depth = component_depths[component_depths.size() / 2];

            // Centroid pixel coordinate values
            int cx_c = static_cast<int>(centroids.at<double>(label, 0));
            int cy_c = static_cast<int>(centroids.at<double>(label, 1));

            // Query component class
            uint8_t class_val = mask_canvas.at<uint8_t>(cy_c, cx_c);
            if (class_val == 0) {
                // Fetch median mask value
                std::vector<uint8_t> vals;
                for (int v = 0; v < h_frame; ++v) {
                    for (int u = 0; u < w_frame; ++u) {
                        if (labels.at<int>(v, u) == label) vals.push_back(mask_canvas.at<uint8_t>(v, u));
                    }
                }
                if (!vals.empty()) {
                    std::sort(vals.begin(), vals.end());
                    class_val = vals[vals.size() / 2];
                }
            }

            // Accumulate counts for synthetic summary print
            if (class_val == 1) cam_blue++;
            else if (class_val == 2) cam_fallen++;
            else if (class_val == 3) cam_orange++;
            else if (class_val == 4) cam_big_orange++;
            else if (class_val == 5) cam_yellow++;

            // Draw premium annotations (neat bounding box and colored texts)
            int x_box = stats.at<int>(label, cv::CC_STAT_LEFT);
            int y_box = stats.at<int>(label, cv::CC_STAT_TOP);
            int w_box = stats.at<int>(label, cv::CC_STAT_WIDTH);
            int h_box = stats.at<int>(label, cv::CC_STAT_HEIGHT);

            cv::Scalar box_color = class_colors.count(class_val) ? class_colors[class_val] : cv::Scalar(0, 255, 0);
            cv::rectangle(debug_frame, cv::Point(x_box, y_box), cv::Point(x_box + w_box, y_box + h_box), box_color, 2, cv::LINE_AA);

            std::string c_name = class_names.count(class_val) ? class_names[class_val] : "Cone";
            std::string text_val = cv::format("%s: %.2fm", c_name.c_str(), median_depth);
            
            int base_line;
            cv::Size txt_sz = cv::getTextSize(text_val, cv::FONT_HERSHEY_SIMPLEX, 0.4, 1, &base_line);
            cv::rectangle(debug_frame, cv::Point(x_box, y_box - txt_sz.height - 6), cv::Point(x_box + txt_sz.width + 4, y_box), cv::Scalar(0, 0, 0), -1);
            cv::putText(debug_frame, text_val, cv::Point(x_box + 2, y_box - 4), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        }
    }

    int total_cam_cones = cam_blue + cam_fallen + cam_orange + cam_big_orange + cam_yellow;
    RCLCPP_INFO(this->get_logger(), 
        "CAMERA 3D SCAN: Fused %d cones [Blue: %d, Yellow: %d, Orange: %d, Big Org: %d, Fallen: %d]",
        total_cam_cones, cam_blue, cam_yellow, cam_orange, cam_big_orange, cam_fallen);

    // Draw the custom circular HUD G-G Diagram overlay
    drawGgDiagramHUD(debug_frame, imu_accel);

    // Save frame to Workspace output path if write_video parameter is set
    if (write_video_) {
        initVideoWriter(w_frame, h_frame);
        if (video_writer_initialized_ && video_writer_.isOpened()) {
            video_writer_.write(debug_frame);
        }
    }

    // Compile point cloud representing the output colored points
    pcl::PointCloud<pcl::PointXYZI> out_cloud;
    for (const auto& det : final_detections) {
        pcl::PointXYZI p;
        p.x = det.x; p.y = det.y; p.z = det.z;
        p.intensity = static_cast<float>(det.class_id);
        out_cloud.push_back(p);
    }

    auto out_msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    pcl::toROSMsg(out_cloud, *out_msg);
    out_msg->header = lidar_msg->header;
    fused_pub_->publish(std::move(out_msg));

    // Publish visual markers
    publishMarkers(final_detections, lidar_msg->header);

    // Publish OpenCV raw frame to debug topic
    debug_pub_->publish(*cv_bridge::CvImage(raw_img_msg->header, "bgr8", debug_frame).toImageMsg());

    // Calculate execution times and collect stats
    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    // Accumulate all frame latencies for final comprehensive statistics summary in the destructor
    latency_history_.push_back(elapsed_ms);

    // 1. Synthetic cone counts summary print
    int blue_count = 0, fallen_count = 0, orange_count = 0, big_orange_count = 0, yellow_count = 0;
    for (const auto& det : final_detections) {
        if (det.class_id == 1) blue_count++;
        else if (det.class_id == 2) fallen_count++;
        else if (det.class_id == 3) orange_count++;
        else if (det.class_id == 4) big_orange_count++;
        else if (det.class_id == 5) yellow_count++;
    }
    
    RCLCPP_INFO(this->get_logger(), 
        "Fused %zu cones [Blue: %d, Yellow: %d, Orange: %d, Big Org: %d, Fallen: %d] in %.2f ms (LiDAR detected: %zu total, %d out of camera FoV)",
        final_detections.size(), blue_count, yellow_count, orange_count, big_orange_count, fallen_count, elapsed_ms, cluster_indices.size(), out_of_fov_count);
}

uint8_t LidarCameraFusionNode::classifyCluster(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& pcl_cloud,
    const sensor_msgs::msg::Image::ConstSharedPtr& camera_msg,
    const vision_msgs::msg::Detection2DArray::ConstSharedPtr& detection_msg,
    const std::vector<int>& indices) {
    
    std::map<uint8_t, int> votes;
    int valid_points = 0;
    Eigen::Vector2f min_uv(9999.0f, 9999.0f), max_uv(-9999.0f, -9999.0f);

    for (int idx : indices) {
        const auto& p = pcl_cloud->points[idx];
        Eigen::Vector4d p_lidar(p.x, p.y, p.z, 1.0);
        Eigen::Vector4d p_cam = T_lidar_to_camera_opt_ * p_lidar;
        if (p_cam[2] < 0.1) continue;

        Eigen::Vector3d p_2d = P_rect_ * p_cam;
        float u = static_cast<float>(p_2d[0] / p_2d[2]);
        float v = static_cast<float>(p_2d[1] / p_2d[2]);

        if (u >= 0.0f && u < camera_msg->width && v >= 0.0f && v < camera_msg->height) {
            uint8_t class_id = camera_msg->data[static_cast<int>(v) * camera_msg->width + static_cast<int>(u)];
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

    // Bounding Box (BB) Integration
    uint8_t best_bb_class = 0;
    float max_iou = 0.0f;
    for (const auto& det : detection_msg->detections) {
        float bb_x = det.bbox.center.position.x - det.bbox.size_x / 2.0f;
        float bb_y = det.bbox.center.position.y - det.bbox.size_y / 2.0f;
        float bb_w = det.bbox.size_x;
        float bb_h = det.bbox.size_y;

        // Check intersection bounding box and cluster projection
        float inter_x1 = std::max(min_uv[0], bb_x);
        float inter_y1 = std::max(min_uv[1], bb_y);
        float inter_x2 = std::min(max_uv[0], bb_x + bb_w);
        float inter_y2 = std::min(max_uv[1], bb_y + bb_h);

        if (inter_x2 > inter_x1 && inter_y2 > inter_y1) {
            float inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1);
            if (inter_area > max_iou) {
                max_iou = inter_area;
                if (!det.results.empty()) {
                    // Offset +1 is mandatory to align 0-indexed YOLO classes to 1-indexed mask canvas classes!
                    best_bb_class = static_cast<uint8_t>(std::stoi(det.results[0].hypothesis.class_id)) + 1;
                }
            }
        }
    }

    // Advanced relative overlap evaluation
    float proj_box_area = (max_uv[0] - min_uv[0]) * (max_uv[1] - min_uv[1]);
    float overlap_ratio = (proj_box_area > 0.0f) ? (max_iou / proj_box_area) : 0.0f;

    // SOTA Fusion voting heuristics:
    // Rule 1: High confidence direct consensus agreement (Mask Class == Bounding Box Class)
    if (best_mask_class == best_bb_class && best_mask_class > 0) return best_mask_class;
    
    // Rule 2: Sparse/distant LiDAR point-cloud projection consensus (max_votes threshold)
    if (best_mask_class > 0 && (max_votes >= 2 || max_votes > static_cast<int>(indices.size() * 0.25))) return best_mask_class; 
    
    // Rule 3: YOLO Bounding box high-confidence overlap consensus (fallback if mask has edge noise)
    if (best_bb_class > 0 && (max_iou > 15.0f || overlap_ratio > 0.3f)) return best_bb_class; 

    return 0;
}

void LidarCameraFusionNode::publishMarkers(const std::vector<ConeDetection>& detections, const std_msgs::msg::Header& header) {
    auto markers = std::make_unique<visualization_msgs::msg::MarkerArray>();
    int id = 0;
    for (const auto& det : detections) {
        visualization_msgs::msg::Marker m;
        m.header = header; 
        m.ns = "fused_cones"; 
        m.id = id++;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = det.x; 
        m.pose.position.y = det.y; 
        m.pose.position.z = det.z;
        m.scale.x = 0.2; 
        m.scale.y = 0.2; 
        m.scale.z = 0.35;
        m.color.a = 1.0;
        
        switch (det.class_id) {
            case 1: 
                m.color.b = 1.0; 
                break; // Blue
            case 2: 
                m.color.r = 0.5; m.color.g = 0.5; m.color.b = 0.5; 
                break; // SWAPPED -> Fallen (Gray)
            case 3: 
                m.color.r = 1.0; m.color.g = 0.5; 
                break; // Orange
            case 4: 
                m.color.r = 1.0; 
                break; // Big Orange
            case 5: 
                m.color.r = 1.0; m.color.g = 1.0; 
                break; // SWAPPED -> Yellow
            default: 
                m.color.r = 0.5; m.color.g = 0.5; m.color.b = 0.5; 
                break;
        }
        markers->markers.push_back(m);
    }
    
    // Publish a deletion marker to clear previous indicators
    visualization_msgs::msg::Marker del;
    del.header = header; 
    del.ns = "fused_cones"; 
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    markers->markers.insert(markers->markers.begin(), del);
    
    marker_pub_->publish(std::move(markers));
}

} // namespace fs_fusion

RCLCPP_COMPONENTS_REGISTER_NODE(fs_fusion::LidarCameraFusionNode)
