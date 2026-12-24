#!/usr/bin/env python3
"""How reliable is the distance of a cone estimated from its size in the image?

Compares it with the LiDAR on the cones seen by both sensors, and checks the error model used by
FusionEngine::sizeDepth(): sigma / depth = sqrt(model^2 + (pixels / height)^2).
Run it again after a new calibration or with a new segmentation model.

    python3 evaluate_distance.py BAG [BAG ...] [--extrinsics extrinsics.yaml] [--timeshift-ms -15]

The bags must contain, together:
    /perception/cone_points, /perception/camera_mask_canvas, camera_info and /tf
    /perception/camera_instance_mask is optional, but touching cones are left out without it.
"""
import argparse
import os

import cv2
import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_msgs.msg import TFMessage

CONES, SEMANTIC, INSTANCE, TF = ('/perception/cone_points', '/perception/camera_mask_canvas',
                                 '/perception/camera_instance_mask', '/tf')
NAMES = {1: 'blue', 2: 'fallen', 3: 'big orange', 4: 'orange', 5: 'yellow'}
HEIGHT = {1: 0.325, 2: 0.228, 3: 0.505, 4: 0.325, 5: 0.325}  # as physicalHeight() in fusion_engine.cpp
RANGES = [0, 5, 8, 12, 16, 20, 26]
# ZED 2i: optical frame of the left camera in zed_camera_link
OPTICAL_AXES = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
OPTICAL_ORIGIN = np.array([-0.01, 0.05995845, 0.015])


def ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def read(path, topics):
    with open(os.path.join(path, 'metadata.yaml'), encoding='utf-8') as f:
        storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    while reader.has_next():
        yield reader.read_next()[:2]


def points(msg):
    offsets = {f.name: f.offset for f in msg.fields}
    data = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    return np.stack([data[:, offsets[n]:offsets[n] + 4].copy().view('<f4')[:, 0].astype(float)
                     for n in ('x', 'y', 'z', 'intensity')], 1)


class Poses:
    """Pose of the camera optical frame in the odometry."""

    def __init__(self, transforms):
        self.times = np.array(sorted(transforms))
        if len(self.times) < 2:
            raise SystemExit('No odometry of zed_camera_link in /tf')
        self.positions = np.array([transforms[t][0] for t in self.times])
        self.seconds = (self.times - self.times[0]) * 1e-9
        self.rotations = Slerp(self.seconds, Rotation.from_quat([transforms[t][1] for t in self.times]))

    def at(self, t):
        s = np.clip((t - self.times[0]) * 1e-9, 0, self.seconds[-1])
        rotation = self.rotations(s).as_matrix()
        position = np.array([np.interp(s, self.seconds, self.positions[:, i]) for i in range(3)])
        return rotation @ OPTICAL_AXES, position + rotation @ OPTICAL_ORIGIN


def load(bags, info_topic):
    masks, instances, clouds, transforms, info = {}, {}, {}, {}, None
    for bag in bags:
        for topic, data in read(bag, [CONES, SEMANTIC, INSTANCE, TF, info_topic]):
            if topic == TF:
                for t in deserialize_message(data, TFMessage).transforms:
                    if t.child_frame_id == 'zed_camera_link':
                        p, q = t.transform.translation, t.transform.rotation
                        transforms[ns(t.header.stamp)] = ((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
            elif topic == CONES:
                msg = deserialize_message(data, PointCloud2)
                clouds[ns(msg.header.stamp)] = points(msg)
            elif topic == info_topic:
                info = info or deserialize_message(data, CameraInfo)
            else:
                msg = deserialize_message(data, Image)
                image = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
                (masks if topic == SEMANTIC else instances)[ns(msg.header.stamp)] = image
    if info is None or not masks or not clouds:
        raise SystemExit(f'Missing data: {len(masks)} masks, {len(clouds)} scans, camera_info {"found" if info else "missing"}')
    return masks, instances, clouds, Poses(transforms), info


def objects(semantic, instance):
    """Labels and (class, box) of the cones that are fully visible."""
    if instance is None:
        labels, count = np.zeros(semantic.shape, np.int32), 0
        for c in np.unique(semantic[semantic > 0]):
            n, components = cv2.connectedComponents((semantic == c).astype(np.uint8))
            labels[components > 0] = components[components > 0] + count
            count += n - 1
    else:
        labels = np.where(semantic > 0, instance, 0).astype(np.int32)
    height, width = semantic.shape
    boxes = {}
    for label in np.unique(labels[labels > 0]):
        v, u = np.nonzero(labels == label)
        if len(u) >= 15:
            boxes[label] = (int(np.bincount(semantic[v, u]).argmax()), u.min(), v.min(), u.max() + 1, v.max() + 1)
    whole = {}
    for label, (c, left, top, right, bottom) in boxes.items():
        cut = left <= 1 or top <= 1 or right >= width - 1 or bottom >= height - 1
        hidden = any(o != label and l < right + 2 and r > left - 2 and t < bottom + 2 and b > top - 2 and b >= bottom
                     for o, (_, l, t, r, b) in boxes.items())
        if not cut and not hidden and c in HEIGHT:
            whole[label] = (c, bottom - top)
    return labels, whole


def measure(data, R, t, timeshift_ns):
    """Rows (stamp, class, mask height, distance from the size, distance from the LiDAR)."""
    masks, instances, clouds, poses, info = data
    fx, cx, fy, cy = info.p[0], info.p[2], info.p[5], info.p[6]
    mask_times = np.array(sorted(masks))
    rows = []
    for stamp in sorted(clouds):
        scan_time = stamp + timeshift_ns
        mask_time = int(mask_times[np.abs(mask_times - scan_time).argmin()])
        if abs(mask_time - scan_time) > 60e6 or not len(clouds[stamp]):
            continue
        labels, whole = objects(masks[mask_time], instances.get(mask_time))
        scale_x, scale_y = labels.shape[1] / info.width, labels.shape[0] / info.height
        (R_scan, p_scan), (R_mask, p_mask) = poses.at(scan_time), poses.at(mask_time)
        in_camera = ((clouds[stamp][:, :3] @ R.T + t) @ R_scan.T + p_scan - p_mask) @ R_mask
        z = np.maximum(in_camera[:, 2], 1e-6)
        u = ((fx * in_camera[:, 0] / z + cx) * scale_x).astype(int)
        v = ((fy * in_camera[:, 1] / z + cy) * scale_y).astype(int)
        inside = (in_camera[:, 2] > 0.1) & (u >= 0) & (u < labels.shape[1]) & (v >= 0) & (v < labels.shape[0])
        hit = np.zeros(len(u), np.int32)
        hit[inside] = labels[v[inside], u[inside]]
        closest = {}
        for cone in np.unique(clouds[stamp][:, 3]):
            mine = clouds[stamp][:, 3] == cone
            votes = np.bincount(hit[mine], minlength=1)
            votes[0] = 0
            label = int(votes.argmax())
            depth = in_camera[mine, 2].mean()
            if label in whole and votes[label] >= 0.6 * mine.sum() and depth < closest.get(label, np.inf):
                size = HEIGHT[whole[label][0]] * fy * scale_y / whole[label][1]
                if depth <= 1.7 * size + 2.0:  # not something in the background
                    closest[label] = depth
        for label, depth in closest.items():
            class_id, height = whole[label]
            rows.append((stamp, class_id, height, HEIGHT[class_id] * fy * scale_y / height, depth))
    return np.array(rows)


def fit(height, error):
    """Maximum likelihood of the error model, without the worst 2%."""
    keep = np.abs(error) <= np.percentile(np.abs(error), 98)
    best = None
    for model in np.arange(0.0, 0.101, 0.0025):
        for pixels in np.arange(0.0, 3.01, 0.05):
            sigma = np.hypot(np.hypot(model, 1e-3), pixels / height[keep])
            cost = np.sum(np.log(sigma) + 0.5 * (error[keep] / sigma)**2)
            if best is None or cost < best[0]:
                best = (cost, model, pixels)
    return best[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bags', nargs='+')
    parser.add_argument('--extrinsics', help='default: the file of lidar_camera_calibration')
    parser.add_argument('--timeshift-ms', type=float, default=-15.0)
    parser.add_argument('--camera-info', default='/zed/zed_node/rgb/color/rect/camera_info')
    parser.add_argument('--sigma', type=float, nargs=2, default=(0.02, 1.0), metavar=('MODEL', 'PIXELS'),
                        help='error model to check (default: the one of the fusion node)')
    args = parser.parse_args()

    path = args.extrinsics
    if not path:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('lidar_camera_calibration'), 'config', 'extrinsics.yaml')
    with open(path, encoding='utf-8') as f:
        extrinsics = yaml.safe_load(f)['/**']['ros__parameters']
    R = np.array(extrinsics['extrinsic_rotation'], float).reshape(3, 3)
    t = np.array(extrinsics['extrinsic_translation'], float)

    rows = measure(load(args.bags, args.camera_info), R, t, int(args.timeshift_ms * 1e6))
    if len(rows) < 50:
        raise SystemExit(f'Only {len(rows)} cones seen by both sensors: not enough.')
    stamp, class_id, height, size, lidar = rows.T
    error = size - lidar
    sigma = size * np.hypot(args.sigma[0], args.sigma[1] / height)

    print(f'{len(rows)} cones seen by both sensors in {len(np.unique(stamp))} scans\n')
    print('Distance (m)      n    bias   median |e|   P90 |e|   median %    P90 %   within 1s   2s   3s')
    for low, high in zip(RANGES[:-1], RANGES[1:]):
        s = (lidar >= low) & (lidar < high)
        if s.sum() < 10:
            continue
        e, r, q = np.abs(error[s]), np.abs(error[s] / lidar[s]) * 100, np.abs(error[s] / sigma[s])
        print(f'{low:5d} -{high:3d}   {s.sum():6d}  {np.median(error[s]):+6.2f}   {np.median(e):8.2f}   {np.percentile(e, 90):7.2f}'
              f'   {np.median(r):8.1f}   {np.percentile(r, 90):6.1f}      {(q < 1).mean():4.0%}  {(q < 2).mean():4.0%} {(q < 3).mean():4.0%}')
    print('\nSize / LiDAR distance by class (1 = no bias; the reference is the visible surface)')
    for c, name in NAMES.items():
        s = class_id == c
        if s.sum() >= 10:
            low, middle, high = np.percentile(size[s] / lidar[s], [16, 50, 84])
            print(f'  {name:<11}{s.sum():6d}   {middle:.3f}   (P16 {low:.3f}, P84 {high:.3f})')

    # Fit on one half of the time, check on the other: the same cones appear in many scans
    print('\nError model fitted on one half of the bag and checked on the other')
    first = stamp < np.median(stamp)
    for name, train, test in (('first', first, ~first), ('second', ~first, first)):
        model, pixels = fit(height[train], error[train] / size[train])
        q = np.abs(error[test] / size[test]) / np.hypot(model, pixels / height[test])
        print(f'  fitted on the {name} half: {model:.3f}, {pixels:.2f} px   other half within 2 sigma: {(q < 2).mean():.0%}')


if __name__ == '__main__':
    main()
