import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz

from animation import write_gif
from style import TEAL, CORAL, BORDER, downsample, tile_panels
from tile_rendering import Parameters, fit
from tile_rendering import build_camera_pose, build_scene, build_key_light


def animate_optimization(H, W, num_frames, num_hold):
    panel_shape = (H, (W - BORDER) // 2)
    fit_shape = (H // 2, panel_shape[1] // 2)
    target = Parameters(TEAL, jp.array([-0.6, 1.0, 0.4]))
    guess = Parameters(CORAL, jp.array([0.8, 0.9, 0.1]))
    render = jax.jit(paz.lock(render_scene, fit_shape))
    trace = fit(render, render(target), guess, 300)
    draw = jax.jit(paz.lock(draw_panel, panel_shape))
    target_panel = draw(target)
    frames = []
    for step in select_steps(len(trace), num_frames):
        panels = jp.stack([target_panel, draw(trace[step])])
        frames.append(tile_panels(panels, (1, 2)))
    return frames + [frames[-1]] * num_hold


def select_steps(num_steps, num_frames):
    steps = np.geomspace(1, num_steps, num_frames) - 1
    return np.unique(steps.astype(int))


def draw_panel(parameters, shape):
    H, W = shape
    return downsample(render_scene(parameters, (2 * H, 2 * W)), shape)


def render_scene(parameters, shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.5, *shape)
    args = shape, intrinsics, build_camera_pose(), build_scene(parameters)
    args += None, build_key_light(60.0 * parameters.light), (1, 1), 2**12
    image, _ = paz.graphics.render(*args, shadows=True)
    return image


if __name__ == "__main__":
    description = "Animate the README scene optimization highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--num_hold", type=int, default=12)
    parser.add_argument("--output", default="scene_optimization.gif")
    args = parser.parse_args()
    shape_args = args.height, args.width, args.num_frames, args.num_hold
    frames = animate_optimization(*shape_args)
    write_gif([paz.to_numpy(frame) for frame in frames], args.output)
