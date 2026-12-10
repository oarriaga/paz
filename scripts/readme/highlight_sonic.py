# The Unitree G1 scene, the reference motions and the SONIC actor weights
# are the ones `examples/sonic` downloads to `~/.keras/paz/models/sonic`.
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from paz.models.foundation.sonic import pretrained

from animation import write_gif
from tile_robotics import build_plant, track_motion, simulation


def animate_motion(H, W, motion_name, frames):
    model = build_plant(pretrained.fetch_scene_assets())
    clips = simulation.load_motion_set(pretrained.fetch_motion_assets())
    clip = next(clip for clip in clips if clip.name == motion_name)
    states = track_motion(model, pretrained.SONIC(), clip, frames)
    renderer = mujoco.Renderer(model, H, W)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    pelvis = model.body("pelvis").id
    images = []
    for state in states:
        camera = build_follow_camera(state.xpos[pelvis])
        renderer.update_scene(state, camera, option)
        images.append(renderer.render().copy())
    renderer.close()
    return images


def build_follow_camera(pelvis_position):
    camera = mujoco.MjvCamera()
    camera.lookat = np.array([*pelvis_position[:2], 0.6])
    camera.distance, camera.azimuth, camera.elevation = 2.2, 150.0, -12.0
    return camera


if __name__ == "__main__":
    description = "Animate the README SONIC humanoid highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--motion", default="neutral_kick_R_001__A543")
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output", default="sonic.gif")
    args = parser.parse_args()
    frames = list(range(0, args.num_frames * args.stride, args.stride))
    images = animate_motion(args.height, args.width, args.motion, frames)
    images = images + [images[-1]] * args.fps
    write_gif(images, args.output, args.fps)
