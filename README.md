# Formula Student: Lidar-Camera Fusion Node (Thesis Project)

![ROS 2](https://img.shields.io/badge/ros2-humble-blue.svg)
![Language](https://img.shields.io/badge/language-C%2B%2B17-green.svg)


This package implements a high-performance, real-time sensory fusion node designed for Formula Student Driverless vehicles. The system integrates geometric 3D data from a LiDAR with dense semantic information from a Camera (e.g., ZED) to precisely classify and estimate the 3D position and color of track boundary cones.

---

## 🚀 Key Technical Features

- **Flat Architecture (C++ Production-Grade):** Purely decoupled C++ implementation separating declarations in `include/*.hpp` and definitions in `src/*.cpp` for clean maintenance and high compiler optimization.
- **Zero-Copy IPC via ROS 2 Components:** Leveraging ROS 2 Composable Node components inside a single shared memory process space. It passes pointer references instead of copying heavy topics (such as 1.2 MB ZED semantic mask images), reducing inter-process latency to near-zero.
- **Multi-Core Parallel Execution:** Runs within a multi-threaded component container (`component_container_mt`) driven by a ROS 2 `MultiThreadedExecutor` to ensure parallel callback execution.
- **Precise Semantic Mask Consensus Matching:** Projects 3D LiDAR cluster centroids directly into the camera's semantic mask connected components (avoiding single-pixel lookup errors by checking neighborhood overlaps).
- **Geometric Class Promotion ("Big Orange Cones"):** Automatically detects and promotes Standard Orange cones to Big Orange cones by comparing their 3D LiDAR cluster heights and dense 2D camera physical projection heights:
  
  $$
  H_{\text{phys}} = \frac{h_{\text{pixels}} \cdot d_{\text{fused}}}{f_y} > 0.40\text{ m}
  $$
- **Ultra-Lightweight Video HUD Projection:** Speeds up video generation by projecting and rendering only LiDAR points that fall inside a camera-detected mask canvas, completely bypassing background scenery point projections.

---

## 📂 Project Structure

```text
Lidar_Camera_Fusion_node/
├── CMakeLists.txt              # Build configuration with -O3 AVX optimizations
├── package.xml                 # ROS 2 package dependencies specification
├── include/                    # Decoupled C++ headers
│   ├── clock_aligner.hpp
│   ├── data_cache.hpp
│   ├── fusion_engine.hpp
│   ├── fusion_pipeline.hpp
│   ├── pipeline_config.hpp
│   ├── transform_manager.hpp
│   ├── types.hpp
│   ├── visualizer_hud.hpp
│   └── lidar_camera_fusion_node.hpp
├── src/                        # C++ Source implementations
│   ├── clock_aligner.cpp
│   ├── data_cache.cpp
│   ├── fusion_engine.cpp
│   ├── fusion_pipeline.cpp
│   ├── transform_manager.cpp
│   ├── visualizer_hud.cpp
│   └── lidar_camera_fusion_node.cpp
├── launch/                     # Unified multi-threaded Python launch files
│   ├── fusion_only.launch.py   # Launch only the fusion container
│   ├── fusion_full_system.launch.py # Launch fusion + camera + LiDAR nodes
│   └── fusion_lidar_zero_copy.launch.py # Launch zero-copy component container
└── docs/                       # Comprehensive academic thesis sheets
    └── fusion_pipeline.md      # Consolidated sensory fusion pipeline spec
```

---

## ⚙️ Core Launch Parameters

The following parameters are declared inside the C++ node and can be set in launch files or via ROS 2 CLI:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `extrinsic_rotation` | `double_array` | `{0.999743, ...}` | Camera-to-LiDAR extrinsic rotation matrix (flattened row-major). |
| `extrinsic_translation`| `double_array` | `{0.0543494, ...}` | Camera-to-LiDAR extrinsic translation vector [x, y, z]. |
| `roll` | `double` | `0.0` | Roll extrinsic rotation correction in degrees. |
| `pitch`| `double` | `0.0` | Pitch extrinsic rotation correction in degrees. |
| `yaw` | `double` | `0.0` | Yaw extrinsic rotation correction in degrees. |
| `timeshift_ms` (or `timeshift`) | `double` | `0.0` | Temporal synchronization shift offset in milliseconds. |
| `vio_latency_ms` | `double` | `33.0` | Baseline latency delay parameter of the VIO sensor (ms). |
| `max_depth` | `double` | `20.0` | Maximum distance range (meters) for LiDAR projection and fusion. |
| `point_size` | `int` | `1` | Size of projected LiDAR points rendered in the visualizer HUD. |
| `write_video` | `bool` | `false` | When true, encodes the HUD-projected video and writes it asynchronously to disk. |
| `video_output_path`| `string` | `"fused_deskewed_hud.mp4"`| File path where the output MP4 debug video is written. |
| `video_fps` | `double` | `10.0` | Frame rate at which the OpenCV VideoWriter encodes frames (matches LiDAR frequency). |
| `fallback_static_tf` | `bool` | `true` | Enables static calibration fallback when dynamic VIO transforms fail. |
| `camera_depth_clustering_tol` | `double` | `0.6` | Depth gap threshold in meters for 1D camera-only point clustering. |
| `camera_depth_coherence_tol` | `double` | `0.2` | Max relative error margin between estimated and pinhole expected depth (e.g. 0.2 = 20%). |
| `use_deskewing` | `bool` | `true` | Declare launch parameter for deskewing integration (relocated to LiDAR node). |

---

## 🛠️ Requirements & Installation

- **ROS 2 Humble** (Ubuntu 22.04 LTS)
- **Eigen3** (AVX2 vectorization support)
- **OpenCV 4**
- **PCL (Point Cloud Library) 1.12+**
- **cv_bridge**

### Build Configuration

Run the release-optimized build inside your ROS 2 workspace:

```bash
colcon build --packages-select lidar_camera_fusion_node --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

---

## 🏁 Execution Guide

### 1. Run Fusion Only (e.g., Playing a ROS 2 Bag)
To play a bag file and perform online fusion while writing the HUD video at 10Hz:

```bash
ros2 launch lidar_camera_fusion_node fusion_only.launch.py \
    write_video:=true \
    video_fps:=10.0 \
    video_output_path:="./fused_deskewed_hud.mp4"
```

### 2. Run the Full Perception Stack
To launch camera, LiDAR, and fusion component nodes in a single shared-memory component container:

```bash
ros2 launch lidar_camera_fusion_node fusion_full_system.launch.py
```

---

## 📘 Thesis Technical Sheets

For a rigorous, mathematical explanation of our software and engineering choices, please check the consolidated sensory fusion specification in the `docs/` folder:
* **[Consolidated Sensory Fusion Specification](docs/fusion_pipeline.md)** - Explains the entire multi-sensor pipeline, detailing:
  - **System Architecture & Temporal Sync** (Section 1)
  - **Spatial Projection & Coordinate Calibration** (Section 2)
  - **Mask-Only Consensus Matching & Overlap Checks** (Section 3)
  - **Geometric Big Orange Cone Promotion** (Section 4)
  - **Single-Pass Connected Components (CC) Optimization & Camera-Only Depth Reconstruction** (Section 5)
  - **High-Performance Debug Visualizer HUD & Physics-Aligned G-G Diagram** (Section 6)
  - **Dynamic VIO Motion Compensation & Adaptive Latency Estimation** (Section 7)

---

## 🎓 Academic License & Attribution
Developed as part of an advanced sensory fusion engineering thesis project for Formula Student Driverless.
**Author:** Formula Student Perception Team.
