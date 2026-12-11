# Reads the rollout video that `examples/flower/demo_libero_mujoco.py`
# writes, `flower_libero_rollout.mp4` by default.
import argparse

import cv2
import jax.numpy as jp
import numpy as np
import paz

from style import GALLERY_SIZE, BORDER, downsample, tile_panels


def draw_rollout(path, H, W, num_panels):
    frames = read_frames(path)
    args = np.linspace(0, len(frames) - 1, num_panels).astype(int)
    panel_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    panels = []
    for arg in args:
        # The rollout video predates the demo's vertical flip, so its scene
        # is upside down; the instruction text it crops away is not.
        panel = paz.image.normalize(crop_instruction(frames[arg])[::-1])
        panels.append(downsample(panel, panel_shape))
    return tile_panels(jp.stack(panels), (2, 2))


def crop_instruction(frame):
    # The bottom rows hold the instruction text drawn by the demo.
    height, width = frame.shape[:2]
    bottom = height - 24
    return frame[bottom - (3 * width) // 4:bottom]


def read_frames(path):
    capture = cv2.VideoCapture(path)
    frames = []
    received, frame = capture.read()
    while received:
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        received, frame = capture.read()
    capture.release()
    return frames


if __name__ == "__main__":
    description = "Draw the README FLOWER gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--video", default="flower_libero_rollout.mp4")
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_flower.png")
    args = parser.parse_args()
    args = args.video, args.height, args.width, 4
    paz.image.write(parser.parse_args().output, draw_rollout(*args))
