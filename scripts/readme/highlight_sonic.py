# The Unitree G1 scene, the reference motions and the SONIC actor weights
# are the ones `examples/sonic` downloads to `~/.keras/paz/models/sonic`.
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
from paz.models.foundation.sonic import pretrained

from animation import write_gif
from tile_robotics import build_plant, track_motion, build_camera, simulation


def animate_motion(H, W, motion_name, frames):
    model = build_plant(pretrained.fetch_scene_assets())
    clips = simulation.load_motion_set(pretrained.fetch_motion_assets())
    clip = next(clip for clip in clips if clip.name == motion_name)
    states = track_motion(model, pretrained.SONIC(), clip, frames)
    renderer = mujoco.Renderer(model, H, W)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    images = []
    for state in states:
        renderer.update_scene(state, build_camera(), option)
        images.append(renderer.render().copy())
    renderer.close()
    return images


if __name__ == "__main__":
    description = "Animate the README SONIC humanoid highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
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
