import argparse

import jax
import jax.numpy as jp
import paz
from paz.models.foundation.sam2.video import Prompt

from style import DANDELION, TEAL, CORAL, to_uint8
from animation import write_gif
from gallery_tracking import build_camera_pose, render_frame, project
from gallery_tracking import draw_masks


def track_orbit(H, W, num_frames):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.62, H, W)
    angles = jp.linspace(-1.1, 1.1, num_frames)
    poses = [build_camera_pose(angle) for angle in angles]
    render = jax.jit(paz.lock(render_frame, (H, W), intrinsics))
    frames = [paz.to_numpy(render(pose)) for pose in poses]
    track = paz.applications.TrackSAMHieraSmall21(draw=False)
    prompts = build_prompts(poses[0], intrinsics)
    colors = [(0, 0, 0)] + [to_uint8(color) for color in [TEAL, CORAL]]
    colors = colors + [to_uint8(DANDELION)]
    overlays = []
    for frame, masks in track(frames, prompts):
        overlays.append(draw_masks(frames[frame], masks, colors))
    return overlays


def build_prompts(world_to_camera, intrinsics):
    centers = jp.array([[-2.8, 1.1, -0.2], [0.2, 0.9, -0.6], [3.0, 0.9, -0.4]])
    points = project(centers, world_to_camera, intrinsics)
    prompts = []
    for object_arg, point in enumerate(points):
        prompts.append(Prompt(0, object_arg + 1, points=[point], labels=[1]))
    return prompts


if __name__ == "__main__":
    description = "Animate the README video tracking highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--num_frames", type=int, default=24)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output", default="tracking.gif")
    args = parser.parse_args()
    frames = track_orbit(args.height, args.width, args.num_frames)
    frames = frames + [frames[-1]] * args.fps
    write_gif(frames, args.output, args.fps)
