import argparse
from pathlib import Path

import cv2
import numpy as np

from plot_trajectory import load_run


GREEN = (80, 220, 80)  # OpenCV uses BGR.
ORANGE = (0, 150, 255)


def read_intrinsics(sequence_dir):
    for line in (sequence_dir / "calib.txt").read_text().splitlines():
        name, _, values = line.partition(":")
        if name.strip() == "P0":
            projection = np.fromstring(values, sep=" ").reshape(3, 4)
            return projection[:, :3]  # Rectified KITTI left camera.
    raise ValueError("Missing P0 in calib.txt")


def draw_path(image, points, center, orientation, K, height, color, width):
    # Transform both paths into the actual camera frame for this image.
    # Points are row vectors, so the rotation multiplies on the right.
    camera = (points - center) @ orientation

    # KITTI camera y points down. Shift the camera-center trajectory
    # toward the road for display. This approximates a level road.
    camera[:, 1] += height
    pixels = camera @ K.T

    h, w = image.shape[:2]
    previous = None
    for pixel, z in zip(pixels, camera[:, 2]):
        if z < 1.0:
            previous = None
            continue

        xy = tuple(map(int, np.rint(pixel[:2] / pixel[2])))
        if previous is not None:
            visible, a, b = cv2.clipLine((0, 0, w, h), previous, xy)
            if visible:
                cv2.line(image, a, b, color, width, cv2.LINE_AA)
        previous = xy


def main():
    parser = argparse.ArgumentParser(description="Overlay VO and ground truth on KITTI images")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--frame", type=int, help="Render one absolute KITTI frame as a PNG")
    parser.add_argument("--out", help="Output filename (.mp4 for video or .png for one frame)")
    parser.add_argument("--lookahead", type=int, default=35, help="Future frames to draw")
    parser.add_argument("--height", type=float, default=1.65, help="Display offset downward in meters")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()

    if args.lookahead < 1 or args.fps <= 0:
        parser.error("--lookahead and --fps must be positive")

    images, start, estimate, truth, rotations = load_run(args.config)
    K = read_intrinsics(images)
    end = start + len(truth) - 1

    single = args.frame is not None
    if single and not start <= args.frame <= end:
        parser.error(f"--frame must be between {start} and {end}")

    output = args.out or (f"overlay_{args.frame:06d}.png" if single else "overlay.mp4")
    suffix = ".png" if single else ".mp4"
    if Path(output).suffix.lower() != suffix:
        parser.error(f"Expected a {suffix} output for this mode")

    frames = [args.frame] if single else range(start, end + 1)
    writer = None
    try:
        for frame in frames:
            i = frame - start
            path = images / "image_0" / f"{frame:06d}.png"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)

            future = slice(i, i + args.lookahead + 1)

            # A thin orange line over a wide green line keeps agreement visible.
            for track, color, width in ((truth, GREEN, 6), (estimate, ORANGE, 2)):
                draw_path(
                    image, track[future], truth[i], rotations[i], K,
                    args.height, color, width,
                )

            cv2.rectangle(image, (0, 0), (342, 32), (25, 25, 25), -1)
            labels = (
                (f"Frame {frame}", 8, (255, 255, 255)),
                ("Ground truth", 139, GREEN),
                ("VO", 290, ORANGE),
            )
            for label, x, color in labels:
                cv2.putText(
                    image, label, (x, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 1, cv2.LINE_AA,
                )

            if single:
                if not cv2.imwrite(output, image):
                    raise OSError(f"Could not write {output}")
            else:
                if writer is None:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(
                        output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h)
                    )
                    if not writer.isOpened():
                        raise OSError(f"Could not open {output} for video output")
                writer.write(image)
    finally:
        if writer is not None:
            writer.release()

    print(f"Saved {output}")


if __name__ == "__main__":
    main()