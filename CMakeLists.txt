cmake_minimum_required(VERSION 3.8)
project(lidar_camera_fusion)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)

add_library(lidar_camera_fusion_component SHARED
  src/lidar_camera_fusion_node.cpp
  src/fusion_pipeline.cpp
  src/fusion_statistics.cpp
  src/transform_manager.cpp
  src/fusion_engine.cpp
  src/cone_tracker.cpp
  src/visualizer_hud.cpp
)
target_include_directories(lidar_camera_fusion_component PUBLIC include)
ament_target_dependencies(lidar_camera_fusion_component PUBLIC
  rclcpp
  rclcpp_components
  sensor_msgs
  visualization_msgs
  geometry_msgs
  cv_bridge
  pcl_conversions
  tf2
  tf2_ros
  tf2_eigen
  Eigen3
  OpenCV
)

rclcpp_components_register_node(lidar_camera_fusion_component
  PLUGIN "fs_fusion::LidarCameraFusionNode"
  EXECUTABLE lidar_camera_fusion_node_main
)

install(TARGETS lidar_camera_fusion_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/plot_performance.py scripts/evaluate_distance.py DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_fusion test/test_fusion.cpp)
  target_link_libraries(test_fusion lidar_camera_fusion_component)
  ament_add_gtest(test_tracker test/test_tracker.cpp)
  target_link_libraries(test_tracker lidar_camera_fusion_component)
endif()

ament_package()
