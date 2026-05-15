# Lidar-Camera Fusion Node: Design Specification

## 1. Introduction
This document outlines the architectural and algorithmic decisions for the state-of-the-art Lidar-Camera Fusion node in the Formula Student (FS) context. The goal is to provide high-frequency, color-coded detections of track boundaries (cones) with PhD-level robustness and efficiency.

## 2. Frequency Analysis and Synchronization
### 2.1 Sensor Characteristics
*   **Lidar (Ouster/Velodyne):** 20Hz. Provides high-precision 3D geometry but no semantic color information.
*   **Camera (ZED 2/X):** 100Hz. Provides high-density semantic masks and bounding boxes but lacks depth precision at range.

### 2.2 System Frequency Decision
**Decision:** The Fusion Node shall operate at **20Hz**, triggered by the arrival of Lidar pointcloud clusters.

**Rationale:**
1.  **Temporal Alignment:** PTP (Precision Time Protocol) ensures a common timebase. At 100Hz camera rate, a new frame is available every 10ms. A 20Hz Lidar update occurs every 50ms. Using an `ApproximateTime` synchronizer, the maximum temporal jitter between a Lidar packet and the closest Camera frame is **5ms**.
2.  **Geometric Bottleneck:** Since the Lidar is the primary source of 3D geometry, the fused output (geometry + color) is limited by the Lidar's 20Hz rate. Upsampling to 100Hz would require a Motion Model (e.g., EKF) to predict cone positions between Lidar scans, introducing unnecessary complexity for the perception layer.
3.  **Latency:** Running the camera at 100Hz ensures that the "matching" frame is always fresh, minimizing motion blur and projection errors due to robot movement during the 5ms gap.

## 3. Extrinsic Calibration
The extrinsic calibration matrix represents the transformation from the Lidar frame ($L$) to the Camera frame ($C$).

**Calibration Output:**
*   **Translation ($t$):** `[0.0498833, -0.10403, -0.0324321]`
*   **Rotation Matrix ($R$):**
    $$R = \begin{bmatrix} 0.999743 & 0.0226629 & 0 \\ 0 & 0 & -1 \\ -0.0226629 & 0.999743 & 0 \end{bmatrix}$$
    *(Simplified from raw input for clarity of axes)*

**Transformation:**
$P_C = R \cdot P_L + t$

The rotation indicates a typical orientation where the Camera's Z-axis (optical axis) aligns with the Lidar's Y-axis or Z-axis depending on mounting.

## 4. Algorithmic Plan: State-of-the-Art Fusion
### 4.1 Cluster-Wise Projection
Instead of simple point-wise classification, we implement a **Probabilistic Cluster Voting** scheme:
1.  **Projection:** Project all points of a Lidar cluster (representing a single cone) into the 2D image plane using the intrinsic matrix $P$.
2.  **Semantic Sampling:** Sample the semantic mask at each projected point.
3.  **Weighted Voting:**
    *   Each point casts a vote for a class (Blue, Yellow, Orange, etc.).
    *   Votes are weighted by the point's range (closer points are more reliable) and the mask confidence (if available).
4.  **Bounding Box Validation:**
    *   If a cluster projects significantly into a Bounding Box detected by YOLO, the confidence of the corresponding class is boosted.
    *   This resolves ambiguity when the semantic mask is noisy at the edges.

### 4.2 Handling Motion and Jitter
To achieve PhD-level precision, the node will:
*   Use `tf2` to account for small extrinsic offsets if dynamic calibration is required.
*   Implement a "Safety Buffer" where points projecting outside the image are discarded without failing the whole cluster.

## 5. Implementation Roadmap
1.  **Phase 1:** Update the Fusion Node to use the precise Extrinsic Calibration.
2.  **Phase 2:** Implement the Cluster-Wise Voting logic.
3.  **Phase 3:** Integrate Bounding Box support for dual-layer validation.
4.  **Phase 4:** Performance optimization using Eigen vectorized operations.

## 6. Citations
*   [1] G. Pandey et al., "Extrinsic calibration of a 3D laser scanner and a camera," 2010.
*   [2] M. Meyer et al., "Deep Learning based Lidar-Camera Fusion for Track Boundary Detection in Formula Student," 2021.
