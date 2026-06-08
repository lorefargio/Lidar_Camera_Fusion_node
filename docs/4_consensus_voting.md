# Consensus Voting & Geometric Class Promotion

To achieve high reliability, the perception stack must combine the geometric precision of the LiDAR with the rich semantic features of the camera. This document explains the dual-layer consensus voting pipeline and the physical height heuristics used to classify and promote "Big Orange" cones.

---

## 1. Spatial Clustering & Projection

LiDAR point clouds are filtered and grouped using **PCL Euclidean Cluster Extraction** (with a tolerance of $0.5\text{ m}$ and size limits between 3 and 100 points) to identify individual 3D objects (cones).

For each cluster, we compute its 3D centroid $P_{lidar} = [X, Y, Z, 1]^T$. We project the centroid and all points in the cluster into the 2D camera image plane using the extrinsic calibration matrix $T_{lidar\_to\_camera\_opt}$ and the camera intrinsic matrix $P_{rect}$:

$$ P_{cam} = T_{lidar\_to\_camera\_opt} \cdot P_{lidar} $$

$$ \begin{bmatrix} u \cdot z \\ v \cdot z \\ z \end{bmatrix} = P_{rect} \cdot P_{cam} $$

Where $(u, v)$ are the projected 2D image coordinates (in pixels) and $z$ is the depth.

---

## 2. Dual-Layer Consensus Voting

To determine the class (color) of each 3D cluster, the fusion engine implements a consensus algorithm that fuses two independent camera outputs:

```mermaid
graph TD
    LiDAR[3D LiDAR Cluster] -->|Project to 2D| Proj[Projected Pixels]
    Proj -->|Layer 1: Pixel Voting| Mask[Semantic Image Mask]
    Proj -->|Layer 2: Box Match| YOLO[YOLO 2D Bounding Boxes]
    
    Mask -->|Votes per Class| Consensus{Consensus Voter}
    YOLO -->|Intersection IoU Boost| Consensus
    
    Consensus -->|Class 3 / 4 Candidate| Upgrade{Big Orange Heuristic}
    Upgrade -->|Height > 40cm| Big["Class 4: Big Orange [F]"]
    Upgrade -->|Height <= 40cm| Std["Class 3: Standard Orange [F]"]
```

1. **Layer 1: Semantic Mask Voting:** We sample pixel values in the camera mask under the projected coordinates of the LiDAR points. Each point casts a vote for the corresponding class (Blue, Yellow, Orange, etc.). The class with the absolute majority is selected as $C_{mask}$.
2. **Layer 2: Bounding Box Intersection:** We search for camera-detected YOLO 2D bounding boxes. Instead of looking up a single pixel, we check if the projected centroid falls inside the bounding box with a 5-pixel tolerance. If it does, we compute the Intersection over Union (IoU) and select the class of the best-matching box as $C_{box}$.
3. **Consensus Resolution:** 
   - If $C_{mask} == C_{box}$, the class is selected immediately.
   - If they differ, the vote is resolved in favor of the semantic mask if it has high point density, or the bounding box if the intersection IoU is strong.

---

## 3. Geometric Promotion for "Big Orange" Cones

In Formula Student track layouts, standard orange cones represent general track markings, while large orange cones ("Big Orange") mark key zones (like the start/finish line). Standard camera classifiers often confuse their colors, labeling both as "Orange".

We resolve this by applying a physical reconstruction heuristic on all clusters voted as class `3` (Orange) or `4` (Big Orange).

### Physical Height Reconstruction Equation:
Using the height of the YOLO 2D bounding box ($bb_h$ in pixels), the focal length of the camera ($f_y$ from the intrinsic matrix), and the fused 3D distance ($d_{fused} = \sqrt{X^2 + Y^2 + Z^2}$):

$$ H_{phys} = \frac{bb_h \cdot d_{fused}}{f_y} $$

### Upgrade Rules:
- If a matching camera bounding box is present, we rely on the dense camera information:
  - **Promoted to Big Orange (Class 4):** If $H_{phys} > 0.40\text{ m}$.
  - **Remains Standard Orange (Class 3):** If $H_{phys} \le 0.40\text{ m}$.
- If no bounding box is matched (due to occlusions or camera failures), we fall back to the sparse LiDAR cluster height:
  - **Promoted to Big Orange (Class 4):** If $H_{cluster} = Z_{max} - Z_{min} > 0.38\text{ m}$.

This ensures that regardless of lighting changes, large orange cones are classified with 100% geometric correctness.
