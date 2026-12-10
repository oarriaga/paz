# Scene optimization, regression and SONIC are the tiles of
# `tile_rendering.py`, `tile_inference.py` and `tile_robotics.py` written
# with `--width 640 --height 480`; every other name has a `gallery_` script.
import argparse

import numpy as np
import paz

GALLERY = ["scene_optimization", "gradients", "patterns", "regression",
           "mixture", "detection", "segmentation", "human_pose", "depth",
           "tracking", "matching", "sonic", "flower", "hierarchical",
           "change_point", "ising", "lotka_volterra", "funnel",
           "robust_switch", "bijector", "ellipsoid", "plane",
           "pix2pose_pipeline", "pix2pose_randomization", "pix2pose_pose",
           "implicit_orientation"]


if __name__ == "__main__":
    description = "Join the README gallery images into one sheet"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--directory", default=".")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--gap", type=int, default=12)
    parser.add_argument("--output", default="gallery_sheet.png")
    args = parser.parse_args()
    paths = [f"{args.directory}/gallery_{name}.png" for name in GALLERY]
    images = [paz.image.load(path) for path in paths]
    num_rows = -(-len(images) // args.columns)
    blank = np.full_like(images[0], 255)
    images += [blank] * (num_rows * args.columns - len(images))
    grid = (num_rows, args.columns)
    sheet = paz.draw.mosaic(np.stack(images), grid, args.gap, 255)
    paz.image.write(args.output, sheet)
