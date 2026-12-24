# LiDAR-Camera Fusion Specification

The node matches the cone clusters of the LiDAR with the cones segmented by the camera. The LiDAR gives the
position, the camera the class. This document describes the code after the revision of December 2026; the version
described in the thesis is in the git history (commit `e83cf5c`).

| Topic | Type | Content |
| :--- | :--- | :--- |
| `/perception/cone_points` (in) | `PointCloud2` | points of every cone cluster, intensity = cluster number |
| `/perception/obstacles` (in) | `PointCloud2` | every non-ground point |
| `/perception/camera_mask_canvas` (in) | `Image` mono8 | semantic mask: 0 = background, otherwise class |
| `/perception/camera_instance_mask` (in, optional) | `Image` mono8 | 0 = background, otherwise detection |
| CameraInfo (in) | `CameraInfo` | projection matrix and image size |
| `/fusion/cones` (out, reliable) | `PointCloud2` | `x y z confidence` (float32), `class_id source` (uint8), LiDAR frame |
| `/fusion/markers` (out, reliable) | `MarkerArray` | the same cones for RViz and Foxglove |
| `/fusion/debug_projection` (out) | `Image` | HUD, computed only with a subscriber or `write_video` |

`class_id` follows the names stored in the model: 0 unknown, 1 blue, 2 knocked over, **3 big orange, 4 orange**,
5 yellow. `source`: 0 LiDAR only (class unknown), 1 fused, 2 camera only. `confidence` is the fraction of the points
of the cluster on the mask for fused cones, one minus the relative depth error for camera-only cones, 0 without class.

---

## 1. Synchronisation

A scan is processed once, when both LiDAR clouds with its timestamp have arrived. The time of the scan in the clock
of the camera is

$$
t = t_{\text{lidar}} + t_{\text{shift}}
$$

where the stamps are already aligned by the LiDAR node and $`t_{\text{shift}}`$ (`timeshift_ms`) is the remaining
constant offset, -15 ms on the April bag. The mask closest to $`t`$ is used if it is within `mask_window_ms`.
Without a mask or `CameraInfo` the LiDAR cones are still published, without class.

If the time goes back by more than a second (a bag restarted), every cache and the TF buffer are cleared.

## 2. Projection and ego motion

Between the scan and the image the car moves: at 20 m/s, 17 ms are 0.33 m. The transform is

$$
T = T_{\text{cam}(t_{\text{mask}}) \leftarrow \text{cam}(t)} \cdot T_{\text{camera} \leftarrow \text{lidar}}
$$

The first factor comes from the odometry of the ZED through one fixed frame (`odom`, or `map`). The same time
$`t`$ is used to choose the mask and to compute the motion. The lookup waits at most `tf_timeout_ms`; if the
odometry is late, the motion over the same interval ending at the last pose is used (at most 0.3 s earlier); without
odometry only the extrinsics are applied, with a warning. The three cases are counted in the final report.

The extrinsics have no default: they come from `lidar_camera_calibration/config/extrinsics.yaml`, loaded by the
launch files, and the node stops if they are missing.

## 3. Association

1. **Cones in the image.** With the instance mask every detection is a cone. Otherwise the connected components of
   *each class* are used, so that touching cones of different colours stay separate. Masks smaller than
   `min_mask_area` pixels are ignored.
2. **Votes.** Every point of a cluster votes for the cone at its pixel, or for the nearest one within 2 pixels, which
   absorbs small calibration errors. A point cannot vote for a cone if it is much farther than a cone of that size in
   pixels could be: $`Z > 0.55 f_y / h + 2`$ m.
3. **Overlap.** At least `min_overlap` (60%) of the points must vote; the cone with more votes wins.
4. **Uniqueness.** If several clusters choose the same cone, the closest one keeps it.

Clusters without a cone are published with class 0. They include cones the camera missed and false positives of the
LiDAR (vegetation, poles): a consumer that wants only confirmed cones can use `source != 0`.

**Big orange cones.** A standard orange cone whose cluster is higher than 0.38 m becomes big orange. The opposite
never happens: few rings hit a far cone and its height is underestimated.

## 4. Cones seen only by the camera

The obstacle points inside the mask of an unmatched cone are sorted by depth and split where the gap exceeds
`camera_depth_clustering_tol`. The expected distance is

$$
d = \frac{H f_y}{h}
$$

with $`H`$ = 0.505 m (big orange), 0.228 m (knocked over) or 0.325 m. The group whose median depth is closest to
$`d`$ is chosen, if the relative error is below `camera_depth_coherence_tol`, and the centroid of the mask is
back-projected at that depth.

If an unclassified cluster is within `merge_distance`, it is the same cone: it keeps the LiDAR position and takes the
class. Within 0.25 m of a cone that already has a class the detection is a duplicate and is dropped.

## 5. Metrics

Printed when the node stops, and saved to `profile_path` if set:

* **Fused / LiDAR cones in view**: fused / (fused + LiDAR only).
* **Classified / cones in view**: (fused + camera only) / all cones.

Both consider only cones inside the image, skip scans without any, and are at most 100%. The denominator includes the
false positives of the LiDAR, so 100% is not expected: without labelled cones these are measures of agreement
between the sensors, not of precision or recall. The latency is reported without the HUD.

### Results on `20260415_Acceleration_Fusion` (417 scans)

| | TensorRT masks recorded on the car | Masks of `best_yolo26.pt`, with instances |
| :--- | :---: | :---: |
| Fused / LiDAR cones in view, mean (median) | 67.2% (72.7%) | 79.4% (84.6%) |
| Classified / cones in view, mean (median) | 70.0% (75.0%) | 81.7% (86.7%) |
| Fused, camera-only, LiDAR-only cones per scan | 6.35, 1.16, 2.87 | 7.57, 1.97, 1.64 |

Measured in Docker on an Apple M2 Pro; mean latency without HUD 1.5 ms, P99 3.5 ms (the first column was recorded with
the video on). Not comparable with the table of the thesis, which used other extrinsics and another definition of the
ratio: there, scans in which the camera saw nothing had their clusters deleted, and the enhanced ratio could exceed 100%.

## 6. HUD

Only the LiDAR points on a mask are drawn, with the mask the fusion used and on the image it was computed from. Boxes
come directly from the association. Labels: `[F]` fused, `[CAM]` camera only, `[L]` LiDAR only. The video is encoded
in a background thread; when it cannot keep up, frames are dropped and counted.
