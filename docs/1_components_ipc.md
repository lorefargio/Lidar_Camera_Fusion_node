# Composable Component Architecture & Zero-Copy IPC

In Formula Student Driverless vehicles, minimizing sensory processing latency is critical for keeping the vehicle stable at high speeds. This document details the software design of the Lidar-Camera Fusion Node as a ROS 2 Composable Component and explains the mechanics of Zero-Copy Intra-Process Communication (IPC).

---

## 1. Composable Node Architecture

Rather than compiling the fusion pipeline as a standalone executable node, we implement it as a **Composable Component** (`fs_fusion::LidarCameraFusionNode`), subclassing `rclcpp::Node`. 

```mermaid
graph TD
    subgraph Component Container (Single OS Process)
        ZED[zed_camera_component] -->|std::unique_ptr<sensor_msgs::msg::Image>| Fusion[LidarCameraFusionNode]
        LiDAR[lidar_driver_component] -->|std::unique_ptr<sensor_msgs::msg::PointCloud2>| Fusion
    end
    
    Fusion -->|std::unique_ptr<sensor_msgs::msg::PointCloud2>| Control[control_component]
```

### Advantages of Composable Components:
1. **Single OS Process space:** Allows multiple nodes (camera drivers, LiDAR drivers, and the fusion engine) to load into a single component container process at runtime.
2. **Dynamic Deployment:** Gives us the flexibility to run the nodes as individual processes during testing (using standard executables) or inside a single container for maximum performance during racing.
3. **Flat File Layout:** Clean Separation of Concerns where class interfaces reside in `include/*.hpp` and implementation definitions reside in `src/*.cpp` for fast compiling and direct optimization.

---

## 2. Zero-Copy IPC Mechanics

Traditional ROS 2 nodes communicate over network sockets (DDS middlewares). When a camera publishes a 1.2 MB semantic image mask at 30Hz:
1. The publisher **serializes** the C++ structure into a CDR byte buffer.
2. The operating system **copies** the buffer over network sockets or local loopback.
3. The subscriber **deserializes** the byte buffer back into a C++ object.

This process introduces substantial CPU serialization overhead and latency (~5-12ms depending on CPU load), which causes time drift in high-speed perception loops.

### The Composable Pointer-Passing Solution:
By loading both the publisher (camera node) and the subscriber (fusion node) inside the same **Component Container**, ROS 2 bypasses DDS serialization entirely if **Intra-Process Communication** is enabled.

When the camera publishes a message wrapped in a `std::unique_ptr`:
```cpp
auto msg = std::make_unique<sensor_msgs::msg::Image>();
// Fill image buffer...
pub_->publish(std::move(msg));
```
ROS 2 intercepts the publisher and hands the exact **memory pointer** (`std::shared_ptr` containing the moved data) directly to our subscriber callback:
```cpp
void cameraMaskCallback(const sensor_msgs::msg::Image::ConstSharedPtr msg);
```
- **Serialization Overhead:** 0% (completely bypassed).
- **Memory Allocation Copying:** 0% (pointer is passed).
- **Latency:** < 0.05 milliseconds.

---

## 3. Parallel Execution via MultiThreadedExecutor

By default, ROS 2 nodes use a `SingleThreadedExecutor`, processing callbacks sequentially. If the LiDAR scan processing takes 15ms, the camera callback will stall, causing a packet queue backlog.

To maximize multicore CPU utility, the fusion node is loaded into a **Multi-Threaded Component Container** (`component_container_mt`):

```python
# From launch/fusion_only.launch.py
container = ComposableNodeContainer(
    name='fusion_container',
    namespace='',
    package='rclcpp_components',
    executable='component_container_mt', # Multi-threaded container
    composable_node_descriptions=[
        ComposableNode(
            package='lidar_camera_fusion_node',
            plugin='fs_fusion::LidarCameraFusionNode',
            name='lidar_camera_fusion_node_main',
            extra_arguments=[{'use_intra_process_comms': True}] # Enable Zero-Copy
        )
    ]
)
```

Inside the C++ node, we protect shared state (caches, alignment metrics, transform matrices) using `std::mutex` and double-buffer cache locking, ensuring thread-safe access from the container’s thread pool.
