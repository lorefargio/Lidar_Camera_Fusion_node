# Multi-Sensor Temporal Synchronization & Caching

In robotic systems, sensors operate in different clock domains and publish at disparate frequencies (e.g., LiDAR at 10Hz, Camera at 30Hz, IMU at 200Hz). Achieving pixel-perfect spatial projection requires strict temporal synchronization. This sheet explains the node's hardware clock alignment and asynchronous data caching pipeline.

---

## 1. Sensor Frequency & Triggering Strategy

The fusion node implements an **asynchronous cache-lookup architecture**. Rather than blocking threads waiting for a matched message pair, it caches sensor data on receipt and triggers the core fusion algorithm when a new LiDAR cone detection point cloud is received.

| Sensor | Frequency | Data Role |
| :--- | :--- | :--- |
| **LiDAR Scans** | 10 Hz (raw sweeps) | Rigid-body deskewing base |
| **LiDAR Cones** | 10 Hz (extracted centroids) | Core fusion trigger |
| **Camera Images** | 30 Hz (BGR raw frame) | Visualization frame backdrop |
| **Camera Masks** | 30 Hz (semantic mono8) | Direct pixel classification lookup |
| **YOLO Detections** | 30 Hz (2D bounding boxes) | Bounding box validation and promoting |
| **IMU Data** | 200 Hz (linear accel & angular vel) | Kinematic rolling-shutter deskewing |

By using the LiDAR cones point cloud as the **active trigger**, the fusion node maintains a strict real-time rate of **10Hz** corresponding to the scanning frequency of the physical sensor.

---

## 2. Hardware Clock Domain Alignment

Sensors often report timestamps in different bases:
- **LiDAR:** System host timestamp or hardware epoch time derived from a PTP (Precision Time Protocol) grandmaster clock.
- **Camera:** Camera driver starting timestamp (relative to driver bootup).

To resolve this clock discrepancy and align their timelines, the `ClockAligner` computes a static time-offset ($\Delta t_{offset}$) upon the arrival of the first messages:

$$ \Delta t_{offset} = t_{camera\_first} - t_{lidar\_first} $$

Any subsequent incoming LiDAR timestamp is adjusted into the camera's clock domain as follows:

$$ t_{lidar\_aligned} = t_{lidar} + \Delta t_{offset} + t_{shift\_param} $$

Where $t_{shift\_param}$ is a user-configurable parameter (`timeshift`) to compensate for dynamic latency or clock drift in hardware pipelines.

---

## 3. Asynchronous Cache Pipeline (`DataCache`)

All incoming sensor callbacks write their payloads immediately into thread-safe sliding buffers. The caches are protected by mutual exclusions (`std::mutex`) and automatically drop outdated records to prevent memory leak accumulation.

```mermaid
sequenceDiagram
    participant LiDAR as LiDAR Topic (10Hz)
    participant Cam as Camera Topic (30Hz)
    participant Cache as Thread-Safe DataCache
    participant Main as Fusion Engine

    Cam->>Cache: addRawImage(t_cam, Image)
    Cam->>Cache: addCameraMask(t_cam, Mask)
    LiDAR->>Cache: lidarConeCallback(t_lidar)
    Note over LiDAR, Cache: LiDAR stamp is aligned to camera clock
    
    Cache->>Cache: Align clock: t_aligned = t_lidar + dt
    LiDAR->>Main: Trigger Callback
    
    Main->>Cache: getClosestImageAndMask(t_aligned)
    Cache-->>Main: Return closest matches (jitter < 15ms)
    Main->>Main: Run Fusion & HUD Render
```

### Match Selection Bounds

When the LiDAR cone trigger arrives at time $t_{lidar\_aligned}$, the cache searches for the closest camera frame $t_{cam}$ within a strict temporal tolerance:

$$ |t_{lidar\_aligned} - t_{cam}| < \tau_{tolerance} \quad (\tau_{tolerance} = 50.0\text{ ms}) $$

If a match is found, the maximum possible temporal jitter between the LiDAR physical scan and the closest camera frame is half the frame period:

$$\text{Jitter}_{\text{max}} = \frac{1}{2 \times 30\text{ Hz}} \approx 16.6\text{ ms}$$

At vehicle racing speeds of up to $20\text{ m/s}$, a $16.6\text{ ms}$ jitter results in a maximum physical displacement of:

$$ d_{\text{displacement}} = 20\text{ m/s} \times 0.0166\text{ s} \approx 0.33\text{ m} $$

This displacement is small enough to be fully corrected by our robust **bounding box intersection matching** and motion-distortion deskewing pipelines.
