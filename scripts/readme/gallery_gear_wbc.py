# Walks the G1 plant of a GR00T-WholeBodyControl checkout (its meshes pulled
# from git-lfs) with the GEAR-WBC weights that `examples/gear_wbc` downloads.
import argparse
import copy
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import paz
from paz.models import GearWBC
from paz.models.foundation.gear_wbc.model import ACTION_DIM

from style import GROUND, GALLERY_SIZE, downsample

sys.path.append(str(Path(__file__).parents[2] / "examples/gear_wbc"))
import simulation


def render_walk(scene_path, speed, frames, H, W):
    model, data = simulation.build_plant(scene_path)
    style_plant(model)
    states = walk(model, data, speed, frames)
    image = render_states(model, states, (2 * H, 2 * W))
    return downsample(paz.image.normalize(image), (H, W))


def style_plant(model):
    floor = model.geom("floor").id
    model.geom_matid[floor] = -1
    model.geom_rgba[floor] = np.append(paz.to_numpy(GROUND), 1.0)
    model.light_diffuse[0] = 0.4
    model.vis.headlight.ambient = 0.5
    model.vis.headlight.diffuse = 0.3
    model.vis.quality.shadowsize = 8192
    model.vis.global_.offwidth = 2048
    model.vis.global_.offheight = 2048


def walk(model, data, speed, frames):
    # Control as `examples/gear_wbc/mujoco_demo.py`, one frame per policy tick.
    actors = simulation.compile_actors(GearWBC(weights="pretrained"))
    command = simulation.build_command(speed)
    history = simulation.build_history()
    action = np.zeros(ACTION_DIM, "float32")
    target_angles = simulation.LOWER_BODY_ANGLES.copy()
    states = []
    for tick in range(max(frames) + 1):
        for _ in range(simulation.CONTROL_DECIMATION):
            data.ctrl[:] = simulation.compute_control(data, target_angles)
            mujoco.mj_step(model, data)
        frame = simulation.build_observation_frame(data, command, action)
        observation = simulation.update_history(history, frame)
        action = simulation.compute_action(actors, observation, command)
        target_angles = simulation.compute_target_angles(action)
        if tick in frames:
            states.append(copy.copy(data))
    print(f"travelled {data.qpos[0]:.2f} m, base at {data.qpos[2]:.2f} m")
    return states


def render_states(model, states, shape):
    renderer = mujoco.Renderer(model, *shape)
    option, perturbation = mujoco.MjvOption(), mujoco.MjvPerturb()
    camera = build_camera(states)
    renderer.update_scene(states[0], camera, option)
    args = option, perturbation, mujoco.mjtCatBit.mjCAT_DYNAMIC
    for state in states[1:]:
        mujoco.mjv_addGeoms(model, state, *args, renderer.scene)
    image = renderer.render()
    renderer.close()
    return image


def build_camera(states):
    # A side view centred on the stretch of floor the snapshots cover.
    camera = mujoco.MjvCamera()
    x_positions = [state.qpos[0] for state in states]
    middle = (min(x_positions) + max(x_positions)) / 2.0
    camera.lookat = np.array([middle, 0.0, 0.45])
    camera.distance, camera.azimuth, camera.elevation = 3.6, 70.0, -30.0
    return camera


if __name__ == "__main__":
    description = "Render the README GEAR-WBC gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--speed", type=float, default=0.5)
    frames = [100, 160, 220, 280, 340]
    parser.add_argument("--frames", type=int, nargs="+", default=frames)
    parser.add_argument("--output", default="gallery_gear_wbc.png")
    args = parser.parse_args()
    scene_path = Path(args.scene_dir) / "g1_gear_wbc.xml"
    args = scene_path, args.speed, args.frames, args.height, args.width
    paz.image.write(parser.parse_args().output, render_walk(*args))
