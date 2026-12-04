import argparse

import numpy as np
import paz

TILES = ["rendering", "inference", "vision", "foundation", "robotics"]


if __name__ == "__main__":
    description = "Join the README tiles into one row to preview them"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--directory", default=".")
    parser.add_argument("--gap", type=int, default=12)
    parser.add_argument("--output", default="tiles_row.png")
    args = parser.parse_args()
    paths = [f"{args.directory}/tile_{name}.png" for name in TILES]
    tiles = np.stack([paz.image.load(path) for path in paths])
    row = paz.draw.mosaic(tiles, (1, len(TILES)), args.gap, 255)
    paz.image.write(args.output, row)
