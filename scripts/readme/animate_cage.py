import argparse

import numpy as np
import paz

from animation import write_gif
from dither import dither_frames
from gallery_cage import build_deformation, draw_panel


def draw_frames(H, W, num_frames):
    deformation = build_deformation((H, W))
    phases = np.arange(num_frames) / num_frames
    amounts = 0.5 - 0.5 * np.cos(2.0 * np.pi * phases)
    frames = [draw_panel(deformation, amount, (H, W)) for amount in amounts]
    return [paz.to_numpy(frame) for frame in frames]


if __name__ == "__main__":
    description = "Animate the README cage twist"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--output", default="cage_twist.gif")
    args = parser.parse_args()
    frames = draw_frames(args.height, args.width, args.num_frames)
    write_gif(dither_frames(frames), args.output, fps=10)
