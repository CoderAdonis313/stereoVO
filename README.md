# Stereo Visual Odometry

This project estimates the path of a moving vehicle from KITTI stereo images. The left and right cameras give each scene point a depth. Tracking those points into the next image reveals how far the camera moved and how it turned. Repeating that calculation builds a 3D trajectory, which we can compare with KITTI’s ground truth.

## Trajectory overlay

[![Eight-second preview of the drive showing the estimated path in orange and ground truth in green](./overlay-preview.gif)](./overlay.mp4)

[Watch the full two-minute overlay (MP4)](./overlay.mp4)

The **orange** line shows the estimated path and the **green** line shows ground truth. Each camera image shows the upcoming portion of both paths projected onto the road view. Where the lines separate, you can see how the estimate has drifted.

## How it works

![Stereo visual odometry algorithm steps](./image-1.png)

1. **Measure depth.** Match pixels between the current left and right images. Use their horizontal displacement and the camera calibration to calculate depth in meters.
2. **Track features.** Find distinctive points in the current left image and match them to points in the next left image.
3. **Estimate motion.** Pair each feature’s current 3D position with its next 2D pixel location. OpenCV’s `solvePnPRansac` uses those pairs to estimate rotation and translation while rejecting inconsistent matches.
4. **Build the trajectory.** Combine the frame-to-frame movements into camera poses relative to the starting frame. Save one pose per frame to `output.csv`.

## Run it

Install the Python dependencies from the repository root.

```bash
python3 -m pip install numpy opencv-python pandas matplotlib pyyaml
```

Download the grayscale stereo images, camera calibration, and ground-truth poses from the [KITTI Odometry Benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). Set the paths, sequence number, and frame range in `config.yaml`. The image directory should contain `sequences/`, and the pose directory should contain `dataset/poses/`.

```bash
# Estimate the trajectory for the configured frame range
python3 visual_odometry.py --config config.yaml

# Compare the paths from above and plot 3D position error over time
python3 plot_trajectory.py --config config.yaml

# Render both paths on the left-camera images
python3 overlay_trajectory.py --config config.yaml --out overlay.mp4
```