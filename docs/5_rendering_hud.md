# High-Performance HUD Visualization & Video Encoding

Visual debugging is crucial for verifying sensor calibration and fusion correctness during track testing. However, projecting and drawing thousands of points per frame is computationally expensive, often bottlenecking the real-time execution loop. This document details the visualizer HUD design, physics-based diagram signs, and the asynchronous background thread video writer.

---

## 1. Lightweight Masked Point Cloud Projections

Projecting an entire LiDAR point cloud (typically 20,000+ points per sweep) onto a 1280x720 image frame and drawing colored circles for each point takes **15-25ms** per frame, which violates the 100ms real-time constraint.

To solve this, our visualizer implements an **exclusive masking filter**:
1. Points are projected to 2D image coordinates $(u, v)$ as normal.
2. We look up the corresponding pixel value inside the camera **semantic mask canvas**.
3. If the pixel value is `0` (representing background, sky, ground, or walls), we **discard** the point immediately.
4. If the pixel value is $>0$ (representing a camera-detected cone), we project and render the point using its class-specific color.

By restricting rendering strictly to points inside the camera-detected cone masks, the number of drawn points drops from 20,000 to less than 200 per frame. This achieves a **$10\times$ speedup**, reducing rendering latency to **< 1.5ms**.

---

## 2. Physics-Aligned G-G Diagram HUD

The HUD features a neon-styled G-G diagram representing the instantaneous lateral and longitudinal G-forces experienced by the vehicle.

```text
       Braking (G_long < 0)
             ^ (Forward)
             |
   Left <----+----> Right (Turning Left, G_lat > 0)
 (ay > 0)    |    (ay < 0)
             v (Backward)
     Acceleration (G_long > 0)
```

### Mathematical Formulations:
Raw accelerations from the IMU ($a_x$, $a_y$) are normalized by standard gravity ($g = 9.80665\text{ m/s}^2$):

$$ G_{long} = \frac{a_x}{9.80665}, \quad G_{lat} = \frac{a_y}{9.80665} $$

To match standard vehicle dynamics and physical intuition, we map the G-force dot position inside the HUD circle with the correct physical signs:
- **Accelerating Forward ($a_x > 0$):** Inertia pushes the driver/dot **backward** (downward in the image: `+G_long`).
- **Braking ($a_x < 0$):** Inertia pushes the driver/dot **forward** (upward in the image: `-G_long`).
- **Turning Right ($a_y < 0$):** Inertia pushes the driver/dot **leftward** (left in the image: `+G_lat` in camera coordinates).
- **Turning Left ($a_y > 0$):** Inertia pushes the driver/dot **rightward** (right in the image: `-G_lat` in camera coordinates).

---

## 3. Premium Class-Colored Badges & Labels

To make the HUD highly readable and premium:
1. **Bounding Boxes:** Drawn directly around the camera connected components in their class-specific color.
2. **Glassmorphic Badges:** Distance labels are rendered on a dark, semi-transparent background (`cv::Scalar(15,15,15)`).
3. **Class-Colored Borders:** A 1-pixel border of the exact class color is drawn around the label background to clearly badge each detection.
4. **Text Labels:** Drawn in the class color, indicating the exact classified color name, physical 3D distance, and a fusion source indicator:
   - `[F]` (Fused): The cone was successfully aligned and verified by both LiDAR and Camera.
   - `[CAM]` (Camera-only): The cone was detected by the camera but has no matching LiDAR points (distance is estimated from the depth buffer).

---

## 4. Multi-Threaded Asynchronous Video Encoding

OpenCV `VideoWriter::write` is a blocking call that compresses BGR frames into H.264/MP4 formats on the CPU. Performing this in the main thread introduces a **10-15ms** latency spike per frame.

We decouple this completely using a **producer-consumer background thread pipeline**:

```text
[Main Thread Callback] 
       │
       ▼ (Draw HUD)
[Finished Debug Frame] ──► queueFrame() ──► [std::queue<cv::Mat>] (Thread-Safe)
                                                    │
                                                    ▼ (Lock-free pop)
                                           [Background Worker Thread]
                                                    │
                                                    ▼ (Blocking CPU compress)
                                           [OpenCV VideoWriter (MP4V)]
```

### Deterministic 1-to-1 Frame Sync:
To resolve time drift when bags are played at variable frame rates, we enforce a strict 1-to-1 sync. The background worker writes queued frames at a constant rate specified by the `video_fps` parameter (matching the LiDAR frequency, default `10.0` Hz). 

This ensures that a bag containing 417 LiDAR scans produces a video file of exactly 417 frames, running for exactly 41.7 seconds at 10Hz, with zero lag or duration drift.
