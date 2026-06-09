# Formula Student: Lidar-Camera Fusion Node (Thesis Project)

![ROS 2](https://img.shields.io/badge/ros2-humble-blue.svg)
![Language](https://img.shields.io/badge/language-C%2B%2B17-green.svg)
![Build](https://img.shields.io/badge/build-colcon-orange.svg)

This package implements a high-performance, real-time sensory fusion node designed for Formula Student Driverless vehicles. The system integrates geometric 3D data from a LiDAR with dense semantic information from a Camera (e.g., ZED) to precisely classify and estimate the 3D position and color of track boundary cones.

---

## 🚀 Key Technical Features

- **Flat Architecture (C++ Production-Grade):** Purely decoupled C++ implementation separating declarations in `include/*.hpp` and definitions in `src/*.cpp` for clean maintenance and high compiler optimization.
- **Zero-Copy IPC via ROS 2 Components:** Leveraging ROS 2 Composable Node components inside a single shared memory process space. It passes pointer references instead of copying heavy topics (such as 1.2 MB ZED semantic mask images), reducing inter-process latency to near-zero.
- **Multi-Core Parallel Execution:** Runs within a multi-threaded component container (`component_container_mt`) driven by a ROS 2 `MultiThreadedExecutor` to ensure parallel callback execution.
- **Kinematic Rolling-Shutter Motion Compensation (Deskewing):** Compiles high-rate IMU data using a sliding window 5-point polynomial linear regression for accurate rigid-body angular and linear velocity estimation. Motion distortion (skewing) is resolved via Rodrigues' rotation formula.
- **Robust Bounding Box Intersection Matching:** Maps 3D fused cone centroids directly to camera-detected YOLO 2D bounding boxes using a robust box-intersection heuristic with pixel-tolerance padding (avoiding single-pixel projected lookup failures).
- **Geometric Class Promotion ("Big Orange Cones"):** Automatically detects and promotes Standard Orange cones to Big Orange cones by comparing their 3D LiDAR cluster heights and dense 2D camera physical projection heights:
  
  $$
  H_{\text{phys}} = \frac{\text{bbox}_h \cdot d_{\text{fused}}}{f_y} > 0.40\text{ m}
  $$
- **Ultra-Lightweight Video HUD Projection:** Speeds up video generation by projecting and rendering only LiDAR points that fall inside a camera-detected mask canvas, completely bypassing background scenery point projections.
- **Deterministic 1-to-1 Video Encoding:** Couples exactly one LiDAR sweep to one video frame at a static parameter FPS (default `10.0` Hz) to match the LiDAR scanning frequency, eliminating frame drops or time drift.
- **Physics-Aligned G-G Diagram:** Renders a G-G inertial diagram in the HUD with correct kinematic displacement directions (accelerating forward pushes the dot backward; turning right pushes the dot left).

---

## 📂 Project Structure

```text
Lidar_Camera_Fusion_node/
├── CMakeLists.txt              # Build configuration with -O3 AVX optimizations
├── package.xml                 # ROS 2 package dependencies specification
├── include/                    # Decoupled C++ headers
│   ├── clock_aligner.hpp
│   ├── data_cache.hpp
│   ├── deskew_engine.hpp
│   ├── fusion_engine.hpp
│   ├── imu_interpolator.hpp
│   ├── transform_manager.hpp
│   ├── types.hpp
│   ├── visualizer_hud.hpp
│   └── lidar_camera_fusion_node.hpp
├── src/                        # C++ Source implementations
│   ├── clock_aligner.cpp
│   ├── data_cache.cpp
│   ├── deskew_engine.cpp
│   ├── fusion_engine.cpp
│   ├── imu_interpolator.cpp
│   ├── transform_manager.cpp
│   ├── visualizer_hud.cpp
│   └── lidar_camera_fusion_node.cpp
├── launch/                     # Unified multi-threaded Python launch files
│   ├── fusion_only.launch.py   # Launch only the fusion container
│   ├── fusion_full_system.launch.py # Launch fusion + camera + LiDAR nodes
│   └── fusion_launch.py        # Backward compatible launch wrapper
└── docs/                       # Comprehensive academic thesis sheets
    ├── 1_components_ipc.md     # Software architecture & pointer passing
    ├── 2_temporal_sync.md      # Multi-sensor clock alignment & caching
    ├── 3_kinematics_deskewing.md # High-speed motion distortion compensation
    ├── 4_consensus_voting.md   # LiDAR-Camera voting & Big Orange promozione
    └── 5_rendering_hud.md      # OpenCV HUD overlays & background thread writing
```

---

## ⚙️ Core Launch Parameters

The following parameters are declared inside the C++ node and can be set in launch files or via ROS 2 CLI:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `use_deskewing` | `bool` | `true` | Enables/Disables IMU-based motion distortion deskewing (replaced legacy `visualization_mode`). |
| `timeshift` | `double` | `0.0` | Calibration clock drift offset in milliseconds to align different hardware clocks. |
| `roll` | `double` | `0.0` | Camera-to-LiDAR extrinsic roll calibration adjustment in degrees. |
| `pitch` | `double` | `0.0` | Camera-to-LiDAR extrinsic pitch calibration adjustment in degrees. |
| `yaw` | `double` | `0.0` | Camera-to-LiDAR extrinsic yaw calibration adjustment in degrees. |
| `write_video` | `bool` | `false` | When true, encodes the HUD-projected video and writes it asynchronously to disk. |
| `video_fps` | `double` | `10.0` | Frame rate at which the OpenCV VideoWriter encodes frames (matches LiDAR frequency). |
| `video_output_path`| `string` | `"fused_deskewed_hud.mp4"` | File path where the output MP4/AVI debug video is written. |
| `max_depth` | `double` | `20.0` | Maximum distance (meters) for LiDAR projection and fusion. |
| `point_size` | `int` | `1` | Size of projected LiDAR points rendered in the visualizer HUD. |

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
To launch camera nodes, LiDAR nodes, and the fusion container together for live vehicle operation:

```bash
ros2 launch lidar_camera_fusion_node fusion_full_system.launch.py \
    use_deskewing:=true \
    timeshift:=0.0
```

---

## 📘 Thesis Technical Sheets

For a rigorous, mathematical explanation of our software and engineering choices, please check the dedicated sheets in the `docs/` folder:
1. **[Composable Component IPC](docs/1_components_ipc.md)** - Intracontainer memory sharing and thread safety.
2. **[Multi-Sensor Temporal Sync & Caching](docs/2_temporal_sync.md)** - Approximate time matching and clock drift compensation.
3. **[Rigidbody Kinematics & Point Cloud Deskewing](docs/3_kinematics_deskewing.md)** - Rodrigues' rotations and velocity polynomials.
4. **[Consensus Voting & Geometric Promotion](docs/4_consensus_voting.md)** - Overlap IoU mapping and "Big Orange" promoting.
5. **[High-Performance HUD Visualization](docs/5_rendering_hud.md)** - OpenCV background thread encoding and physics G-G plotting.
6. **[Pipeline Optimization Proposal](docs/6_deskewing_pipeline_optimization.md)** - Relocating deskewing and ground removal to the LiDAR node for zero-copy and sub-millisecond execution.

---

## 🎓 Academic License & Attribution
Developed as part of an advanced sensory fusion engineering thesis project for Formula Student Driverless.
**Author:** Formula Student Perception Team.
