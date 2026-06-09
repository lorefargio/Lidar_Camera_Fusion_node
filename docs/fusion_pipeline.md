# Lidar-Camera Sensory Fusion Specification

This document provides a comprehensive technical breakdown of the multi-sensor fusion pipeline. The system integrates geometric 3D data from a mechanical rotating LiDAR with semantic masks and bounding boxes from a stereoscopic camera (e.g., ZED) to detect, classify, and track boundary cones for Formula Student Driverless vehicles.

---

## 1. System Architecture & Frequency Logic

### 1.1 Triggering Strategy
To avoid blocking callback threads while waiting for matched sensor pairs, the node implements an **asynchronous cache-lookup architecture**:
*   All incoming sensor feeds (LiDAR points, Camera masks, YOLO detections, IMU data) are written immediately into thread-safe sliding buffers.
*   The execution of the core fusion pipeline is **actively triggered** only by the arrival of a new LiDAR cluster point cloud (`/perception/obstacles`), which operates at **10Hz** (or **20Hz** depending on LiDAR configuration). This ensures that the perception output rate matches the physical scanning frequency of the primary geometry sensor.

### 1.2 Temporal Jitter & Physical Displacement Bounds
When the LiDAR trigger arrives at time $`t_{\text{lidar}}`$, we adjust it into the camera's clock domain:
$$
t_{\text{lidar\_aligned}} = t_{\text{lidar}} + \Delta t_{\text{offset}} + t_{\text{shift}}
$$

where $`\Delta t_{\text{offset}} = t_{\text{cam\_first}} - t_{\text{lidar\_first}}`$ matches clock epochs, and $`t_{\text{shift}}`$ compensates for hardware pipeline latencies. 

The pipeline searches the cache for the closest camera mask and bounding box frame captured within a temporal tolerance:
$$
|t_{\text{lidar\_aligned}} - t_{\text{cam}}| < \tau_{\text{tolerance}} \quad (\tau_{\text{tolerance}} = 50.0\text{ ms})
$$

With a camera rate of **30Hz** (frame interval $\approx 33.3\text{ ms}$), the maximum matching jitter is half the frame period:
$$
\text{Jitter}_{\text{max}} = \frac{1}{2 \times 30\text{ Hz}} \approx 16.6\text{ ms}
$$

At a high-speed vehicle cornering velocity of **20 m/s** (~72 km/h), this maximum temporal jitter translates to a physical displacement error of:
$$
d_{\text{displacement}} = 20\text{ m/s} \times 0.0166\text{ s} \approx 0.33\text{ meters}
$$

This geometric error is fully resolved by our 2D/3D bounding box projection search.

---

## 2. Spatial Projection & Calibration

To match 3D LiDAR point coordinates to 2D image coordinates, points are projected using the extrinsic calibration matrix $`\mathbf{T}_{\text{lidar}\to\text{camera}}`$ and the camera intrinsic matrix $`\mathbf{P}_{\text{rect}}`$.

For each LiDAR point $`P_L = [X_L, Y_L, Z_L, 1]^T`$:
1.  **Transform to Camera Coordinate Frame**:
    $$
    P_C = \mathbf{T}_{\text{lidar}\to\text{camera}} \cdot P_L
    $$
2.  **Project to 2D Image Plane**:
    $$
    s \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \mathbf{P}_{\text{rect}} \cdot P_C
    $$
    where $`(u, v)`$ are the projected pixel coordinates on the image, and $`s`$ is the scaling factor equivalent to the camera-coordinate depth $`Z_C = P_{C,z}`$.

---

## 3. Mask-Only Association & SOTA Constraints

To achieve state-of-the-art robustness against background noise and occlusions, the fusion engine bypasses bounding box classification entirely and matches 3D LiDAR clusters to pixel-precise semantic segmentation masks under strict overlap and uniqueness constraints:

```mermaid
graph TD
    LiDAR[3D LiDAR Cluster] -->|Project Points| Proj[Projected Pixels]
    Proj -->|Filter by Image Bounds| FOV{In Camera FOV?}
    
    FOV -->|No| OutFOV[Publish Geometry: Class 0 - Gray]
    FOV -->|Yes| Mask[Compare with Semantic Mask]
    
    Mask -->|Count Pixels Inside Mask| Overlap{Overlap >= 60%?}
    Overlap -->|No| Reject[Publish Geometry: Class 0 - Gray]
    Overlap -->|Yes| Group[Group by Connected Component Label]
    
    Group -->|Multiple Clusters per Label| Unique{Min Depth Check}
    Unique -->|Closest Cluster| Classify[Classify: Class 1-5]
    Unique -->|Other Clusters| Reject
    
    Classify -->|Class 3 / 4| HCheck{LiDAR Cluster Height}
    HCheck -->|Height > 0.38m| Big["Class 4: Big Orange"]
    HCheck -->|Height <= 0.38m| Std["Class 3: Orange"]
```

### 3.1 Overlap Constraint
For each LiDAR cluster in the camera field of view, we project all points to the 2D image plane. We sample the semantic mask value at each point's projected pixel coordinate. 
A point is considered inside the segmentation mask if its sampled value is non-zero ($`\text{class\_id} > 0`$). We enforce that **at least 60% of all cluster points** must project inside the semantic segmentation mask to be eligible for classification:
$$
\frac{N_{\text{inside\_mask}}}{N_{\text{total\_cluster}}} \ge 0.60
$$
Clusters failing this check are marked as unclassified ($`\text{class\_id} = 0`$).

### 3.2 Uniqueness Constraint (1-to-1 Association)
Multiple distinct LiDAR clusters projection-overlapping with the same camera connected component label is a common source of depth contamination. To resolve this, we enforce a strict **1-to-1 mapping**:
*   If multiple clusters project onto the same connected component label, only the closest cluster (minimizing camera depth $`Z_C = \min P_{C,z}`$) retains the association.
*   All other farther clusters are stripped of their candidate label and marked as unclassified ($`\text{class\_id} = 0`$).

### 3.3 Geometry Preservation & False Positive Filtering
To guarantee the vehicle always has correct track boundary coordinates, LiDAR clusters are generally published even if they fail classification checks:
*   If a cluster is outside the camera FOV, fails the 60% overlap constraint, or loses the uniqueness check, it is published with $`\text{class\_id} = 0`$ (rendered as a grey cylinder in RViz) rather than being discarded.
*   **False Positive Filtering**: An exception is made if the camera reports **zero valid cone detections** (no connected components in the mask with an area $\ge 15$). In this scenario, any LiDAR clusters projected inside the camera FOV are discarded as false positives (e.g., ground reflections, fence posts, dust, or visual clutter) and are not published or rendered. Clusters outside the camera FOV are preserved.

---

## 4. Geometric Class Promotion ("Big Orange" Cones)

Track classification models cannot reliably distinguish standard orange track markers (height $\approx 30.5\text{ cm}$) from big orange boundary markers (height $\approx 50.5\text{ cm}$) using 2D projections alone. We resolve this by discriminating standard vs big orange cones strictly using the 3D LiDAR cluster's physical height measurement:

### Physical Height Discrimination
For any cluster successfully associated with an orange ($`\text{class\_id} = 3`$) or big orange ($`\text{class\_id} = 4`$) mask connected component, we evaluate its physical height range along the vertical LiDAR axis:
$$
H_{\text{phys}} = Z_{\text{max}} - Z_{\text{min}}
$$

*   **Class 4 (Big Orange)**: If $`H_{\text{phys}} > 0.38\text{ meters}`$.
*   **Class 3 (Standard Orange)**: If $`H_{\text{phys}} \leq 0.38\text{ meters}`$.

By utilizing raw LiDAR metrics directly, we eliminate dependence on camera bounding box dimensions and projection inaccuracies.

---

## 5. Single-Pass Execution & Depth Reconstruction

To eliminate computational bottlenecks and depth contamination, the pipeline integrates connected components analysis and camera-only back-projection:

### 5.1 Single-Pass Connected Components Optimization
Connected component analysis is computationally expensive. Rather than double-calculating it in different pipeline stages, the `FusionPipeline` executes `cv::connectedComponentsWithStats` **once** per frame on the semantic mask unconditionally. The resulting matrices (`labels`, `stats`, `centroids_cc`) are passed directly down to:
1.  The 60% overlap and 1-to-1 uniqueness check inside `fuseClusters`.
2.  The camera-only depth estimation inside `estimateCameraOnlyConeDepths`.

### 5.2 Expected-Depth Constraint for Camera-Only Cones
For camera-only cones (detected by the camera but not matched to a LiDAR cluster), the system projects all raw LiDAR points to a Z-buffer and computes the median depth of points that fall within the camera mask. To prevent distant background depth contamination and incorrect measurements:
*   The engine calculates a conservative maximum physical depth limit ($`Z_{\text{max}}`$) based on the connected component's pixel height ($`h_{\text{pixels}}`$):
    $$
    Z_{\text{max}} = \frac{0.55 \cdot f_y}{h_{\text{pixels}}} + 2.0\text{ meters}
    $$
*   Any LiDAR points in the Z-buffer with depth $`z > Z_{\text{max}}`$ are filtered out. If all points are filtered out, the component is skipped.
*   **Distance Constraint**: Camera-only cones are strictly validated to ensure their estimated depth is **less than 10.0 meters**. Cones with an estimated depth of 10.0m or greater are discarded, as sparse or noisy measurements in the background tend to contaminate depth estimations at longer ranges.
*   Camera-only cones passing all validation checks are back-projected in 3D using the median depth and published to the `/fusion/colored_cones` point cloud and `/fusion/markers` array.
*   To prevent duplication, any connected component matching a LiDAR-detected cluster is immediately flagged. These components skip the camera-only depth search, ensuring LiDAR geometry is never overridden.

### 5.3 Diagnostics & Statistical Logging
On every processed frame, the pipeline prints a single-line profile summary:
`FUSED: <count> | CAM-ONLY: <count> | FOV FUSED RATIO: <fused_percentage>% | LATENCY: <elapsed_ms> ms | FOV CONES: <count>`
This provides clear real-time diagnostics on sensor consensus and processing time.

At node shutdown, the destructor calculates and logs comprehensive cumulative metrics of the **FOV Fused Ratio** across all processed scans. This thesis-ready report includes:
*   **Total Scans Evaluated**: The total number of LiDAR trigger frames.
*   **Mean Fused Ratio (%)**: The average percentage of LiDAR cones in the FOV that were successfully matched and color-classified.
*   **Worst Case (Min Ratio) (%)**: The worst-case fusion rate observed (useful for safety margin limits).
*   **Best Case (Max Ratio) (%)**: The maximum fusion rate observed.
*   **Standard Deviation (%)**: The variability of the fusion performance.
*   **10th, 50th (Median), and 90th Percentiles**: To profile performance distributions under transient occlusions or fast corners.

---

## 6. High-Performance Visualizer HUD

### 6.1 Lightweight Mask Projection
Projecting and rendering an entire LiDAR scan (20,000+ points) onto a high-definition image frame takes **15-25ms**, bottlenecking the 20Hz pipeline.
*   The visualizer applies an **exclusive semantic mask filter**: points are projected, and their corresponding pixel value in the camera mask is inspected.
*   If the pixel value is `0` (background), the point is discarded. If it is $>0$ (cone), it is rendered.
*   This drops the point count to under 200 per frame, reducing projection latency to **< 1.5ms** ($10\times$ speedup).

### 6.2 Physics-Aligned G-G Diagram
The HUD renders a G-G diagram illustrating longitudinal and lateral G-forces. Raw accelerations ($`a_x, a_y`$) are normalized by standard gravity ($`g = 9.80665\text{ m/s}^2`$):
$$
G_{\text{long}} = \frac{a_x}{9.80665}, \quad G_{\text{lat}} = \frac{a_y}{9.80665}
$$

To match physical inertial dynamics, the G-force dot position is mapped as follows:
*   **Accelerating Forward ($`a_x > 0`$)**: Inertia pushes the dot **downward** (driver pushed back: $+G_{\text{long}}$).
*   **Braking ($`a_x < 0`$)**: Inertia pushes the dot **upward** (driver pushed forward: $-G_{\text{long}}$).
*   **Turning Right ($`a_y < 0`$)**: Inertia pushes the dot **leftward** ($+G_{\text{lat}}$).
*   **Turning Left ($`a_y > 0`$)**: Inertia pushes the dot **rightward** ($-G_{\text{lat}}$).

### 6.3 Asynchronous Producer-Consumer Encoding
Writing video frames to disk via OpenCV `VideoWriter` is a blocking CPU-heavy operation taking **10-15ms**. The visualizer decouples this completely by queuing completed HUD frames into a thread-safe queue (`std::queue<cv::Mat>`) and compressing them on a background worker thread.
To ensure zero frame drift during variable-rate bag replay, a strict **1-to-1 frame sync** is enforced, matching the LiDAR trigger frequency.

### 6.4 Pixel-Precise HUD Projection Matching
To prevent distant background or occluded cones from matching foreground bounding boxes in the visualizer HUD:
*   Centroid projections are mapped to mask labels by looking up the pixel value in `labels` using a small $5 \times 5$ neighborhood window.
*   Only successfully fused cones ($`\text{class\_id} > 0`$) are associated with camera connected components, ensuring raw unclassified geometries ($`\text{class\_id} = 0`$) do not corrupt HUD distance displays.

### 6.5 False Positive Cluster Point Filtering
If a LiDAR cluster is discarded as a false positive (when the camera detects zero cones in its field of view), all its constituent points and centroids are completely excluded from the visualizer HUD. This is done by matching each cluster's centroid against the `final_detections` array. If no match is found (meaning the cluster was discarded), the points are skipped during HUD projection rendering, ensuring no pink points are rendered on the image plane.

---

## 7. Dynamic VIO Motion Compensation & Real-Time Latency Estimation

Ego-motion compensation is critical to prevent misalignment (spatial drift) between the 3D LiDAR geometry and the 2D camera semantic features during high-speed vehicle maneuvers. Because Visual Inertial Odometry (VIO) pose estimation introduces a processing delay (latency), querying coordinate transformations at the exact message capture time without dynamic compensation leads to coordinate projection misalignment.

### 7.1 Real-Time VIO Latency Estimation Model
Rather than utilizing a static, hardcoded latency parameter, the pipeline implements an adaptive, real-time VIO latency estimator.
Every time a new frame is processed, the system queries the TF2 buffer for the most recent odometric transform available between the camera frame ($`\text{target\_frame}`$) and the world inertial frame ($`\text{fixed\_frame}`$, typically `odom` or `map`) by passing `tf2::TimePointZero`.

Let $`t_{\text{cam}}`$ be the acquisition timestamp of the current camera frame, and $`t_{\text{latest\_VIO}}`$ be the timestamp of the most recent VIO pose recorded in the TF2 buffer. The instantaneous latency $`D_k`$ is computed as:
$$
D_k = t_{\text{cam}} - t_{\text{latest\_VIO}}
$$

To eliminate jitter and packet noise, this raw estimate is filtered using a low-pass Exponential Moving Average (EMA) with a smoothing factor $`\alpha = 0.05`$:
$$
\tau_{\text{estimated}}^{(k)} = \alpha \cdot D_k + (1 - \alpha) \cdot \tau_{\text{estimated}}^{(k-1)}
$$

To prevent initialization anomalies or sensor drops from corrupting the lookup, the estimated latency is clamped to a safety envelope:
$$
\tau_{\text{estimated}} \in [5.0\text{ ms}, 200.0\text{ ms}]
$$

### 7.2 Adaptive TF2 Lookup Timeout
The estimated latency is then used to dynamically adjust the TF2 lookup timeout for the dynamic time-travel transformation. A safety margin of $`15.0\text{ ms}`$ is added to the running estimate to account for transient network jitter:
$$
\text{Timeout}_{\text{TF2}} = \max\left(\tau_{\text{config}}, \tau_{\text{estimated}} + 15.0\text{ ms}\right)
$$

This adaptive timeout ensures that:
*   If VIO processing lags behind, TF2 waits slightly longer for the pose to arrive, preserving $100\%$ motion alignment success.
*   If VIO latency drops, the timeout decreases, drastically reducing the thread blocking time in case of actual sensor failures.

### 7.3 Benchmark Performance Comparison
The active VIO motion compensation with real-time latency estimation was benchmarked against the legacy static-fallback baseline over $409$ LiDAR scans:

| Performance Metric | Legacy Static-Fallback | Dynamic VIO (Real-Time Latency) | Improvement |
| :--- | :---: | :---: | :---: |
| **VIO Alignment Success Rate** | $0.0\%$ (Fixed Fallback) | **$100.0\%$** | **$+100.0\%$** |
| **Mean Fused Ratio** | $47.35\%$ | **$54.18\%$** | **$+6.83\%$ (absolute)** |
| **Median Fused Ratio (P50)** | $53.33\%$ | **$63.64\%$** | **$+10.31\%$ (absolute)** |
| **Mean Loop Processing Latency**| $5.80\text{ ms}$ | **$4.57\text{ ms}$** | **$-1.23\text{ ms}$ ($21.2\%$ speedup)** |
| **99th Percentile Loop Latency**| $14.50\text{ ms}$ | **$10.24\text{ ms}$** | **$-4.26\text{ ms}$** |
| **Mean Estimated VIO Delay** | N/A | **$32.59\text{ ms}$** | Validated ZED2i delay |

