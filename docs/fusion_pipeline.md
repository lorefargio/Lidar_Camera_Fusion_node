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
| `/fusion/cones` (out, reliable) | `PointCloud2` | `x y z confidence` (float32), `class_id source` (uint8), `sigma_range sigma_lateral` (float32), LiDAR frame. Cones of one scan |
| `/fusion/tracked_cones` (out, reliable) | `PointCloud2` | `x y z confidence` (float32), `class_id` (uint8), `id observations` (uint32), `cov_xx cov_xy cov_yy` (float32), odometry frame. Cones followed over time |
| `/fusion/markers` (out, reliable) | `MarkerArray` | the same cones for RViz and Foxglove |
| `/fusion/debug_projection` (out) | `Image` | HUD, computed only with a subscriber or `write_video` |

`class_id` follows the names stored in the model: 0 unknown, 1 blue, 2 knocked over, **3 big orange, 4 orange**,
5 yellow. `source`: 0 LiDAR only (class unknown), 1 fused, 2 camera placed with
the LiDAR points, 3 camera placed by its size in the image. `confidence` is the fraction of the points
of the cluster on the mask for fused cones, one minus the relative depth error for camera-only cones, 0 without class.
`sigma_range` and `sigma_lateral` are standard deviations in metres, along and across the line of sight.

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
LiDAR (vegetation, poles): a consumer that wants only cones seen by both sensors can use `source` 1 and 2.

**Big orange cones.** A standard orange cone whose cluster is higher than 0.38 m becomes big orange. The opposite
never happens: few rings hit a far cone and its height is underestimated.

## 4. Cones seen only by the camera

### With LiDAR points

The obstacle points inside the mask of an unmatched cone are sorted by depth and split where the gap exceeds
`camera_depth_clustering_tol`. The expected distance is

$$
d = \frac{H f_y}{h}
$$

with $`H`$ = 0.505 m (big orange), 0.228 m (knocked over) or 0.325 m. The group whose median depth is closest to
$`d`$ is chosen, if the relative error is below `camera_depth_coherence_tol` or $`4\sigma`$ (below), whichever is larger, and the centroid of the mask is
back-projected at that depth.

If an unclassified cluster is within `merge_distance`, it is the same cone: it keeps the LiDAR position and takes the
class. Within 0.25 m of a cone that already has a class the detection is a duplicate and is dropped.

### Without LiDAR points

Beyond about 24 m most cones have no LiDAR points. They are published with `source` 3 at the distance $`d`$, up to
`max_visual_depth`, if the whole cone is visible: at least `min_visual_height` pixels high, not cut by the border of the
image and not hidden by a closer cone. A LiDAR-only cluster in the same direction, within $`3\sigma`$ in distance, is
the same cone and keeps the LiDAR position.

The uncertainty is

$$
\frac{\sigma}{d} = \sqrt{0.02^2 + \left(\frac{1}{h}\right)^2}
$$

with $`h`$ in pixels of the mask (0.05 instead of 0.02 for a fallen cone). The confidence of these cones is $`1 - \sigma/d`$. `scripts/evaluate_distance.py` compares it with
the LiDAR. On the April bag, 2985 cones seen by both sensors:

| Distance | Median error | P90 | Relative (median / P90) | Within 2 sigma |
| :--- | :---: | :---: | :---: | :---: |
| 0-5 m | 0.08 m | 0.33 m | 2.0% / 8.6% | 81% |
| 5-8 m | 0.13 m | 0.28 m | 2.3% / 4.3% | 92% |
| 8-12 m | 0.17 m | 0.48 m | 1.8% / 4.7% | 97% |
| 12-16 m | 0.30 m | 0.82 m | 2.1% / 6.0% | 98% |
| 16-20 m | 0.82 m | 1.91 m | 4.4% / 10.4% | 100% |
| 20-26 m | 0.96 m | 2.31 m | 4.4% / 10.2% | 96% |

Below 5 m the model is optimistic: almost all the large errors there are in the part of the bag where the car moves.
It matters little, because a cone that close has LiDAR points. Beyond 26 m nothing could be checked. The distance is
**not** averaged with the LiDAR one of the fused cones: the LiDAR is 5 to 50 times more precise.

## 5. Tracker

`ConeTracker` (`use_tracker`) keeps one Kalman filter for each cone, in the frame of the odometry, where cones do not move.

* **Uncertainty.** An ellipse aligned with the line of sight, so a distance estimated from the size does not move a cone
  measured by the LiDAR. The error of the size is the same scan after scan: the filter never trusts the mean of many
  scans more than 0.7 times the sigma of one.
* **Association.** Closest pairs first (Mahalanobis distance), one cone for each track, at most 0.5 m away across
  the line of sight and 0.7 m along it (2 m for the distances estimated from the size).
* **Jumps of the odometry.** On the April bag the ZED odometry jumps by 0.25-0.65 m between some scans, and all the
  cones with it. When at least 4 cones, and half of them, show the same displacement, the tracks are moved together.
  A jump of more than 40 m/s, or 0.5 rad per scan, starts the tracker again. Identifiers are never reused.
* **Class.** Votes weighted by the confidence. A LiDAR-only cone takes the class of its track.
* **Life.** Published after `track_confirmations` scans and for `track_max_missed` scans without being seen; remembered
  for `track_memory_s`. An object the camera keeps looking at without recognising a cone stays without class, and its
  confidence goes down from 0.5.

Without odometry `/fusion/tracked_cones` is not published; `/fusion/cones` does not depend on the tracker.

## 6. Metrics

Printed when the node stops, and saved to `profile_path` if set:

* **Fused / LiDAR cones in view**: fused / (fused + LiDAR only).
* **Classified / cones in view**: (fused + camera only) / all cones.

Cones placed by their size are counted apart and are not in the ratios. Both consider only cones inside the image, skip scans without any, and are at most 100%. The denominator includes the
false positives of the LiDAR, so 100% is not expected: without labelled cones these are measures of agreement
between the sensors, not of precision or recall. The latency is reported without the HUD.

### Results on the acceleration bag of 15 April 2026 (417 scans)

| | TensorRT masks in `20260415_Acceleration_Fusion_With_Perception` | Masks of `best_yolo26.pt`, with instances |
| :--- | :---: | :---: |
| Fused / LiDAR cones in view, mean (median) | 67.2% (72.7%) | 80.1% (84.6%) |
| Classified / cones in view, mean (median) | 69.8% (75.0%) | 82.1% (86.7%) |
| Fused, camera-only, LiDAR-only cones per scan | 6.86, 1.14, 3.04 | 8.21, 1.92, 1.69 |
| Cones placed by their size, per scan | 0.47 | 0.55 |
| Mean latency (P99) | 3.7 ms (5.7) | 1.6 ms (3.2) |

The TensorRT masks were recorded while replaying the bag on 6 July 2026, with the camera node of that time; the masks of
the second column were computed on the images of `20260415_Acceleration_Fusion_Synced`.
The first column is slower because without the instance mask the connected components are computed.

The tracker, on the cones between 2 and 18 m in front of the car, against a map built offline from the LiDAR cones:

| | TensorRT, one scan | TensorRT, tracker | PyTorch, one scan | PyTorch, tracker |
| :--- | :---: | :---: | :---: | :---: |
| With the right class | 72.8% | 82.2% | 71.1% | 72.6% |
| With a wrong class | 0.03% | 0.31% | 0.05% | 0.33% |
| Missing between the first and the last sight | 1.4% | 0.5% | 0.8% | 0.4% |
| Changes of identifier | | 11 in 2714 | | 11 in 2873 |

Without the correction of the odometry jumps the identifiers changed 97 times. The first row cannot reach 100%: some
cones are hidden. The map comes from the same sensors, so these are measures of consistency, not of accuracy.

Measured in Docker on an Apple M2 Pro, latency without the HUD. Not comparable with the table of the thesis, which used other extrinsics and another definition of the
ratio: there, scans in which the camera saw nothing had their clusters deleted, and the enhanced ratio could exceed 100%.

## 7. HUD

Only the LiDAR points on a mask are drawn, with the mask the fusion used and on the image it was computed from. Boxes
come directly from the association. Labels: `[F]` fused, `[CAM]` camera with LiDAR points, `[VIS]` camera only, with
its uncertainty, `[L]` LiDAR only. The video is encoded
in a background thread; when it cannot keep up, frames are dropped and counted.
