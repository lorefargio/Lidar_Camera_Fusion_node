# Lidar-Camera Sensory Fusion Specification

This document provides a comprehensive technical breakdown of the multi-sensor fusion pipeline. The system integrates geometric 3D data from a mechanical rotating LiDAR with semantic masks and bounding boxes from a stereoscopic camera (e.g., ZED) to detect, classify, and track boundary cones for Formula Student Driverless vehicles.

---

## 1. System Architecture & Frequency Logic

### 1.1 Triggering Strategy
To avoid blocking callback threads while waiting for matched sensor pairs, the node implements an **asynchronous cache-lookup architecture**:
*   All incoming sensor feeds (LiDAR points, Camera masks, IMU data) are written immediately into thread-safe sliding buffers.
*   The execution of the core fusion pipeline is **actively triggered** only by the arrival of a new LiDAR cluster point cloud (`/perception/obstacles`), which operates at **10Hz** (or **20Hz** depending on LiDAR configuration). This ensures that the perception output rate matches the physical scanning frequency of the primary geometry sensor.

### 1.2 Temporal Jitter & Physical Displacement Bounds
When the LiDAR trigger arrives at time $`t_{\text{lidar}}`$, we adjust it into the camera's clock domain:
$$
t_{\text{lidar\_aligned}} = t_{\text{lidar}} + \Delta t_{\text{offset}} + t_{\text{shift}}
$$

where $`\Delta t_{\text{offset}} = t_{\text{cam\_first}} - t_{\text{lidar\_first}}`$ matches clock epochs, and $`t_{\text{shift}}`$ compensates for hardware pipeline latencies. 

The pipeline searches the cache for the closest camera mask frame captured within a temporal tolerance:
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

## 3. Mask-Only Association 

To achieve state-of-the-art robustness against background noise and occlusions, the fusion engine bypasses bounding box classification entirely and matches 3D LiDAR clusters to pixel-precise semantic segmentation masks under strict overlap and uniqueness constraints:

```mermaid
graph TD
    %% Subgraph Sensor Inputs
    subgraph Subscriptions ["1. Topic Subscriptions"]
        T_Obstacles["/perception/obstacles (LiDAR Trigger Clusters)"]
        T_ConePts["/perception/cone_points (Raw Obstacle Scan)"]
        T_Mask["/perception/camera_mask_canvas (Semantic Mask)"]
    end

    %% Subgraph Sync
    subgraph Sync ["2. Synchronisation & Alignment"]
        Cache["DataCache sliding buffers"]
        T_Obstacles --> Cache
        T_ConePts --> Cache
        T_Mask --> Cache
        
        Trigger["LiDAR obstacles trigger pipeline (10Hz)"]
        Trigger --> Match["Match nearest Mask in cache (max window 50ms)"]
        Cache --> Match
    end

    %% Subgraph LiDAR Fusion
    subgraph LiDAR_Fusion ["3. Standard 3D LiDAR-Camera Sensory Fusion"]
        P_Proj["Project LiDAR Cluster points to 2D image plane"]
        Match --> P_Proj
        
        FP_Check["False Positive? Mask empty?"]
        P_Proj --> FP_Check
        FP_Check -->|Yes| FP_Discard["Discard clusters in FOV"]
        
        FP_Check -->|No| SoftMatch["Soft Proximity Matching: check 5x5 neighborhood if label=0"]
        
        SoftMatch --> OverlapCheck["Overlap check: >= 60% points in mask?"]
        
        OverlapCheck -->|No| Class0_Out["Unclassified (Class 0 - Gray)"]
        
        OverlapCheck -->|Yes| CC_Group["Group by Connected Component Label"]
        
        CC_Group --> UniqueCheck["1-to-1 Uniqueness: Multiple clusters per CC?"]
        UniqueCheck -->|No| Consensus["Majority Consensus Voting"]
        UniqueCheck -->|Yes| MinDepth["Keep closest cluster (min Z_C), others -> Class 0"]
        MinDepth --> Consensus
        
        Consensus --> HeightCheck["Orange Cone? Class 3/4?"]
        HeightCheck -->|No| FusedOut["Classified Cone (Class 1, 2, 5)"]
        
        HeightCheck -->|Yes| HRange["Physical Height H_phys > 0.38m?"]
        HRange -->|Yes| Promote["Promote to Class 4 (Big Orange)"]
        HRange -->|No| KeepStd["Keep Class 3 (Standard Orange)"]
    end

    %% Subgraph Camera-Only
    subgraph Cam_Only ["4. Camera-Only Depth Reconstruction (Unmatched CCs)"]
        FindUnmatched["Find connected components (CC) with no matched LiDAR cluster"]
        Match & CC_Group --> FindUnmatched
        
        ZBuf["Project raw scan points to image plane Z-buffer"]
        T_ConePts --> ZBuf
        
        ExtractDepths["Extract Z-depths within CC mask bounds"]
        ZBuf & FindUnmatched --> ExtractDepths
        
        Clustering["1D Depth Clustering: group depths by gap < camera_depth_clustering_tol (0.6m)"]
        ExtractDepths --> Clustering
        
        SelectClosest["Select closest cluster & calculate median depth as estimated_depth"]
        Clustering --> SelectClosest
        
        Coherence["Monocular Coherence: E_relative <= camera_depth_coherence_tol (0.2)?"]
        SelectClosest --> Coherence
        
        Coherence -->|No| DiscardCam["Discard (Incoherent background)"]
        
        Coherence -->|Yes| RangeLimit["depth < max_depth?"]
        RangeLimit -->|No| DiscardCam
        RangeLimit -->|Yes| BackProject["Back-project 3D position and assign CC class ID"]
    end

    %% Outputs
    subgraph Outputs ["5. Output Generation"]
        Pub_Markers["/fusion/markers (visualization_msgs/MarkerArray)"]
    end

    FusedOut & Promote & KeepStd & Class0_Out & FP_Discard --> Pub_Markers
    BackProject --> Pub_Markers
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

### 3.4 Soft Neighborhood Pixel Matching & Collision Mitigation
To compensate for structural sensor-bracket flex (up to $0.5^\circ$ deformation) and sub-frame integration jitter under high lateral/longitudinal G-forces, a **Soft Neighborhood Pixel Matching** heuristic is applied at the point projection level:
*   **Neighborhood Expansion**: If a projected LiDAR point coordinate $(u_{\text{mask}}, v_{\text{mask}})$ falls on an empty camera mask pixel (`label == 0`), the algorithm evaluates a small $5 \times 5$ square neighborhood ($\pm 2$ pixels) around it. If a non-zero label is found, the point is considered a match.
*   **Collision Prevention (Consensus Voting)**: Because this local search expands the matching boundary, there is a theoretical risk of a point near the border of cluster A matching the label of an adjacent cone B. This is prevented by the **Consensus Voting** design: each cluster accumulates votes for candidates, and only the label with the absolute majority of votes wins. A few boundary-scattered points matching a neighboring label will be ignored in favor of the main cluster's consensus.
*   **Double-Association Prevention (Uniqueness Constraint)**: If two clusters both vote for the same label as their majority choice, the **Uniqueness Constraint** (described in Section 3.2) resolves the conflict by assigning the label solely to the cluster with the lower depth $Z_C$, stripping the association from the other. This ensures zero multi-association, even under aggressive perspective occlusion.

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

### 5.2 Expected-Depth Constraint and 1D Clustering for Camera-Only Cones
For camera-only cones (detected by the camera but not matched to a LiDAR cluster), the system projects all raw LiDAR points to a Z-buffer and extracts the depths falling within the projected camera mask. To prevent distant background depth contamination (e.g., from concrete jerseys or guardrails) and incorrect measurements:
*   **1D Depth Clustering**: Rather than computing a simple median over all mask depths (which can include background clutter), the engine sorts the depth values and groups them into 1D clusters. A new cluster is started whenever the difference between adjacent sorted depths exceeds the configurable threshold `camera_depth_clustering_tol` (default `0.6`m). The closest cluster (first group) is selected, and its median is calculated as the candidate `estimated_depth`.
*   **Monocular Coherence Verification**: The `estimated_depth` is verified against the expected physical distance ($d_{\text{expected}}$) derived from camera pinhole geometry:
    $$
    d_{\text{expected}} = \frac{H_{\text{phys}} \cdot f_y}{h_{\text{pixels}}}
    $$
    where $f_y$ is the camera vertical focal length, $h_{\text{pixels}}$ is the connected component's pixel height, and the expected physical height $H_{\text{phys}}$ is resolved dynamically using the class ID detected in the semantic mask:
    *   **Big Orange Cones (Class 4)**: $H_{\text{phys}} = 0.505\text{ meters}$
    *   **Standard Cones (Class 1, 2, 3, 5)**: $H_{\text{phys}} = 0.325\text{ meters}$
    
    If the relative error ratio:
    $$
    E_{\text{relative}} = \frac{| \text{estimated\_depth} - d_{\text{expected}} |}{d_{\text{expected}}}
    $$
    exceeds the configurable threshold `camera_depth_coherence_tol` (default `0.2`, representing a 20% margin of error), the detection is rejected as incoherent background contamination.
*   **Configurable Range Limit**: Instead of a hardcoded 10.0m threshold, the candidate depth must simply be less than the configurable `max_depth` parameter (e.g., `20.0`m).
*   Camera-only cones passing all validation checks are back-projected in 3D using the estimated depth and published to the `/fusion/markers` array.
*   To prevent duplication, any connected component matching a LiDAR-detected cluster is immediately flagged. These components skip the camera-only depth search, ensuring LiDAR geometry is never overridden.

### 5.3 Diagnostics & Statistical Logging
On every processed frame, the pipeline prints a single-line profile summary:
`FUSED: <count> | CAM-ONLY: <count> | FOV FUSED RATIO: <fused_percentage>% | LATENCY: <elapsed_ms> ms | FOV CONES: <count>`
This provides clear real-time diagnostics on sensor consensus and processing time.

At node shutdown, the destructor calculates and logs two thesis-ready reports of the pipeline's cumulative performance:

1. **FOV Fused Ratio Statistics**:
   - **Total Scans Evaluated**: The total number of LiDAR trigger frames.
   - **Mean, 10th (P10) and 50th (P50/Median) Percentiles**: Reported side-by-side for both the **Baseline Fused Ratio** (LiDAR master only) and the **Enhanced Fused Ratio** (which includes camera-only reconstructed cones). This highlights the recovery of critical cones in the vehicle's field of view.

2. **Camera-Only Reconstruction Statistics**:
   - **Average Fused Cones / Scan**: The average number of cones mapped per scan via standard fusion.
   - **Average Cam-Only Cones / Scan**: The average number of cones mapped per scan via camera-only depth reconstruction.
   - **Average Total Cones / Scan**: The combined average of mapped cones.
   - **Total Cones Mapped**: The overall cumulative number of standard fused and camera-only cones mapped during the run.
   - **Cumulative Detection Gain (%)**: The total percentage increase in mapped cones due to camera-only reconstruction over the entire run.
   - **Mean Scan-wise Gain (%)**: The average of the percentage gains computed on a frame-by-frame basis (excluding frames with zero baseline detections).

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
The sensory fusion pipeline was benchmarked across $400+$ LiDAR scans under three configurations:
1.  **Legacy Static-Fallback**: Motion compensation is disabled due to zero-timeout TF lookups, falling back to static extrinsics.
2.  **Dynamic VIO (Adaptive Time)**: Active VIO motion compensation with real-time latency estimation, but using exact single-pixel mask overlap matching.
3.  **Dynamic VIO + Soft Neighborhood Matching**: Dynamic VIO motion compensation coupled with a $5\times5$ pixel soft proximity matching window to absorb structural sensor-bracket flex and sub-frame integration jitter.

| Performance Metric | Legacy Static-Fallback | Dynamic VIO (Adaptive Time) | Dynamic VIO + Soft Neighborhood | Cumulative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **VIO Alignment Success Rate** | $0.0\%$ (Fixed Fallback) | $100.0\%$ | **$99.75\%$** | $+99.75\%$ |
| **Mean Fused Ratio** | $47.35\%$ | $54.18\%$ | **$63.80\%$** | **$+16.45\%$ (absolute)** |
| **Median Fused Ratio (P50)** | $53.33\%$ | $63.64\%$ | **$75.00\%$** | **$+21.67\%$ (absolute)** |
| **90th Percentile Fused (P90)**| $83.33\%$ | $83.33\%$ | **$90.91\%$** | **$+7.58\%$ (absolute)** |
| **10th Percentile Fused (P10)**| $0.00\%$ | $0.00\%$ | **$8.33\%$** | Critical frames recovered |
| **Mean Loop Processing Latency**| $5.80\text{ ms}$ | $4.57\text{ ms}$ | **$4.85\text{ ms}$** | **$-0.95\text{ ms}$ ($16.4\%$ speedup)** |
| **99th Percentile Loop Latency**| $14.50\text{ ms}$ | $10.24\text{ ms}$ | **$12.36\text{ ms}$** | **$-2.14\text{ ms}$** |
| **Mean Estimated VIO Delay** | N/A | $32.59\text{ ms}$ | **$33.61\text{ ms}$** | Validated ZED2i delay |


