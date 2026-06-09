cmake_minimum_required(VERSION 3.8)
project(lidar_camera_fusion)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)

include_directories(
  include
  ${EIGEN3_INCLUDE_DIRS}
)

# Optional OpenMP support
find_package(OpenMP QUIET)

# Create Shared Library for ROS 2 Component
add_library(lidar_camera_fusion_component SHARED
  src/lidar_camera_fusion_node.cpp
  src/fusion_pipeline.cpp
  src/clock_aligner.cpp
  src/data_cache.cpp
  src/transform_manager.cpp
  src/fusion_engine.cpp
  src/visualizer_hud.cpp
)
target_compile_definitions(lidar_camera_fusion_component
  PRIVATE "LIDAR_CAMERA_FUSION_NODE_BUILDING_DLL")
if(OpenMP_FOUND)
  target_link_libraries(lidar_camera_fusion_component OpenMP::OpenMP_CXX)
endif()

ament_target_dependencies(lidar_camera_fusion_component
  rclcpp
  rclcpp_components
  sensor_msgs
  vision_msgs
  visualization_msgs
  cv_bridge
  message_filters
  pcl_conversions
  pcl_ros
  tf2
  tf2_ros
  tf2_eigen
  OpenCV
)

# Register as Component
rclcpp_components_register_node(lidar_camera_fusion_component
  PLUGIN "fs_fusion::LidarCameraFusionNode"
  EXECUTABLE lidar_camera_fusion_node_main
)

install(TARGETS
  lidar_camera_fusion_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
