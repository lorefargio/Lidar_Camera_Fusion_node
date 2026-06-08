# Rigidbody Kinematics & Point Cloud Deskewing

High-rate vehicle motions introduce physical distortions in LiDAR scans. Because a LiDAR sensor sweeps its beams sequentially (rolling shutter effect), the vehicle moves and rotates during the 100ms duration of a single sweep. This sheet details the kinematic formulations and point-by-point deskewing engine utilized to compensate for this motion.

---

## 1. The LiDAR Rolling Shutter Distortion

As a vehicle navigates a track, it experiences linear velocity $v = [v_x, v_y, v_z]^T$ and angular velocity $\omega = [\omega_x, \omega_y, \omega_z]^T$. 

A LiDAR scan starting at time $t_0$ collects points over a sweep interval $[t_0, t_0 + \Delta T]$ (where $\Delta T \approx 100\text{ ms}$). If a point $i$ is scanned at timestamp $t_i$, the physical position of the vehicle has translated by $\delta x_i$ and rotated by $\delta \theta_i$:

$$ \delta x_i = \int_{t_0}^{t_i} v(t) dt, \quad \delta \theta_i = \int_{t_0}^{t_i} \omega(t) dt $$

If left uncompensated, the point cloud appears warped or "skewed", causing cone coordinates to displace by up to $1.0\text{ meter}$, resulting in misalignments when projecting 3D points onto 2D camera images.

---

## 2. Velocity Estimation via High-Rate IMU

To correct point coordinates, we estimate the exact velocity of the vehicle at any scan time $t_i$. High-rate IMU data (accelerometer $a(t)$ and gyroscope $\omega(t)$) are interpolated and integrated.

We estimate linear velocities using a **5-point symmetric polynomial sliding window linear regression** over our pose cache:

$$ v(t) = \frac{dx(t)}{dt} \approx \sum_{j=-2}^{2} c_j \cdot x(t + j\Delta t) $$

This provides a smooth, filtered estimate of the vehicle's linear velocity, suppressing high-frequency sensor noise.

---

## 3. The Deskewing Transformation

For every individual point $p_i = [x_i, y_i, z_i]^T$ scanned at time $t_i$, we calculate the relative time offset from the scan start:

$$ dt_i = t_i - t_0 $$

We compute the translation increment:
$$ T_i = v_{vehicle} \cdot dt_i $$

We compute the rotation angle and axis from the angular velocity $\omega$:
- **Rotation Vector:** $\theta_v = \omega_{vehicle} \cdot dt_i$
- **Rotation Angle:** $\theta = \|\theta_v\|$
- **Rotation Axis (Unit Vector):** $u = \frac{\theta_v}{\|\theta_v\|}$

We then apply **Rodrigues' Rotation Formula** to compensate for the angular displacement:

$$ p_{rot} = p_i \cos\theta + (u \times p_i) \sin\theta + u(u \cdot p_i)(1 - \cos\theta) $$

Finally, we apply translation compensation to yield the deskewed coordinates in the rigid vehicle base link:

$$ p_{deskewed} = p_{rot} + T_i $$

---

## 4. Angular Velocity Coordinate Frame Consistency

A rigid body in motion experiences the **exact same angular velocity vector** at every point when expressed in the same reference frame. 

Because `/zed/zed_node/imu/data` reports IMU measurements directly in the rigid vehicle body frame (`zed_camera_link`), the angular velocities measured by the gyroscope apply globally to the entire vehicle, including the LiDAR sensor. 

In our deskewing engine, we set:

$$ \omega_{lidar} = \omega_{imu} $$

This ensures rotational sign consistency and prevents double-rotation coordinate errors during high-speed cornering, leading to exceptionally stable projections in the visual HUD under high yaw-rate maneuvers.
