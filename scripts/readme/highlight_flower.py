# Reads the rollout video that `examples/flower/demo_libero_mujoco.py`
# writes, `flower_libero_rollout.mp4` by default.
import argparse

import numpy as np
import paz

from animation import write_gif
from gallery_flower import read_frames, crop_instruction
from style import downsample


def subsample_rollout(path, H, W, num_frames):
    frames = read_frames(path)
    args = np.linspace(0, len(frames) - 1, num_frames).astype(int)
    shown = []
    for arg in args:
        # LIBERO agent-view frames are stored bottom row first.
        frame = crop_instruction(frames[arg])[::-1]
        frame = paz.image.normalize(frame)
        shown.append(paz.to_numpy(downsample(frame, (H, W))))
    return shown


if __name__ == "__main__":
    description = "Animate the README FLOWER highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--video", default="flower_libero_rollout.mp4")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--num_frames", type=int, default=36)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output", default="flower.gif")
    args = parser.parse_args()
    shape_args = args.video, args.height, args.width, args.num_frames
    frames = subsample_rollout(*shape_args)
    frames = frames + [frames[-1]] * args.fps
    write_gif(frames, args.output, args.fps)
