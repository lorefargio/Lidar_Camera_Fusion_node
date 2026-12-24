# LiDAR-Camera Fusion Node

![ROS 2](https://img.shields.io/badge/ros2-humble-blue.svg)
![Language](https://img.shields.io/badge/language-C%2B%2B17-green.svg)

Fuses the cone clusters of the LiDAR (position) with the segmentation of the camera (class) for a Formula Student
Driverless car. Bachelor thesis project. ROS 2 package `lidar_camera_fusion`.

- Association on the instances of the segmentation, one cluster per cone
- Compensation of the car motion between scan and image
- Cones missed by the LiDAR clustering recovered from the camera mask and the raw points
- Cones without a camera match kept as unclassified
- Far cones without LiDAR points placed by their size in the image, with their uncertainty
- Tracker with stable identifiers, robust to the jumps of the odometry: `/fusion/tracked_cones`
- ROS 2 component: LiDAR, camera and fusion can share a process without copying the messages

The algorithm, topics, message layout and results are in [docs/fusion_pipeline.md](docs/fusion_pipeline.md).

## Build

```bash
colcon build --packages-up-to lidar_camera_fusion --cmake-args -DCMAKE_BUILD_TYPE=Release
```

`lidar_camera_calibration` is needed because it holds the extrinsics. `camera_perception` needs CUDA and TensorRT.

## Run

```bash
# LiDAR + fusion; the masks come from the bag or from another node
ros2 launch lidar_camera_fusion fusion_lidar_zero_copy.launch.py bag:=<bag>

# LiDAR + camera + fusion in one process (NVIDIA GPU)
ros2 launch lidar_camera_fusion fusion_full_system.launch.py

# Fusion only, with the video of the HUD
ros2 launch lidar_camera_fusion fusion_only.launch.py write_video:=true video_output_path:=hud.mp4
```

Without an NVIDIA GPU the masks can be computed with the PyTorch model (needs `pip install ultralytics`):

```bash
ros2 run camera_perception pytorch_mask_node.py --ros-args -p model_path:=best_yolo26.pt
```

On a CPU it processes about 7 images per second, too slow for real time: play the bag with `--rate 0.2`, together with
`--clock` and `use_sim_time:=true`.

## Parameters

The defaults, with a description, are in [config/fusion.yaml](config/fusion.yaml). Every parameter of the fusion, LiDAR
and camera nodes is also a launch argument.

The extrinsics are only in `lidar_camera_calibration/config/extrinsics.yaml`; use `extrinsics_file:=<file>` for another
calibration.

| Launch argument | Default | |
| :--- | :--- | :--- |
| `with_lidar`, `with_camera` | `false` | add the other nodes to the process |
| `extrinsics_file` | shared file | output of `lidar_camera_calibration` |
| `bag` | | bag to play after 3 s |
| `use_sim_time` | `false` | with `ros2 bag play --clock` |

## Tests and timing

```bash
colcon test --packages-select lidar_camera_fusion && colcon test-result --verbose

ros2 launch lidar_camera_fusion fusion_only.launch.py profile_path:=profile.csv
ros2 run lidar_camera_fusion plot_performance.py profile.csv

# Distance estimated by the camera against the LiDAR, on a bag with masks and /perception/cone_points
ros2 run lidar_camera_fusion evaluate_distance.py <bag>
```
