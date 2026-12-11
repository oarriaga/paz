import argparse
from collections import namedtuple

import jax
import jax.numpy as jp
import numpy as np
import optax
import paz
from jax.scipy.special import logit

from animation import write_gif
from dither import dither_frames
from style import GROUND, DANDELION, TEAL, CORAL, INK, BORDER
from style import downsample, tile_panels, to_uint8
from hero import build_ground, rest_on_ground

# Colors and specular are stored as logits so they stay in (0, 1) without a
# clip, whose zero gradient outside the range would freeze them.
Parameters = namedtuple("Parameters", ["colors", "specular", "light"])
LIGHT_SCALE = 20.0


def animate_optimization(H, W, num_steps, num_frames, num_hold):
    panel_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    fit_shape = (panel_shape[0] // 2, panel_shape[1] // 2)
    render = jax.jit(paz.lock(render_scene, fit_shape))
    trace, losses = fit(render, render(build_target()), num_steps)
    draw = jax.jit(paz.lock(draw_panel, panel_shape))
    target = draw(build_target())
    frames = []
    for step in select_steps(len(trace), num_frames):
        estimate = draw(trace[step])
        args = target, estimate, losses, step, panel_shape
        frames.append(draw_frame(*args))
    return frames + [frames[-1]] * num_hold


def build_target():
    colors = logit(jp.stack([TEAL, CORAL, DANDELION]))
    specular = logit(jp.array([0.9, 0.05, 0.4]))
    light = jp.array([-14.0, 12.0, -3.5]) / LIGHT_SCALE
    return Parameters(colors, specular, light)


def build_guess():
    colors = logit(jp.full((3, 3), 0.55))
    specular = logit(jp.full(3, 0.02))
    light = jp.array([10.0, 12.0, 6.0]) / LIGHT_SCALE
    return Parameters(colors, specular, light)


def fit(render, target_image, num_steps):
    def compute_loss(parameters):
        return jp.mean(jp.abs(render(parameters) - target_image))

    trace = []
    callbacks = [paz.optimization.TraceParameters(trace)]
    learning_rate = optax.cosine_decay_schedule(0.05, num_steps)
    args = build_guess(), compute_loss, optax.adam(learning_rate), num_steps
    _, _, history = paz.optimization.minimize(*args, callbacks=callbacks)
    jax.effects_barrier()
    losses = paz.optimization.history.trim_trace(history).losses
    return trace, np.asarray(losses)


def select_steps(num_steps, num_frames):
    steps = np.geomspace(1, num_steps, num_frames) - 1
    return np.unique(steps.astype(int))


def draw_frame(target, estimate, losses, step, panel_shape):
    difference = jp.abs(target.astype(float) - estimate.astype(float))
    difference = jp.clip(2.0 * difference, 0, 255).astype(jp.uint8)
    curve = draw_losses(losses, step, panel_shape)
    target = label(target, "target")
    estimate = label(estimate, f"estimate, step {step}")
    difference = label(difference, "|target - estimate|", (255, 255, 255))
    panels = jp.stack([target, estimate, difference, curve])
    return tile_panels(panels, (2, 2))


def label(panel, message, color=None):
    color = to_uint8(INK) if color is None else color
    return paz.draw.text(paz.to_numpy(panel), message, (10, 24), 0.6, color, 1)


def draw_losses(losses, step, panel_shape):
    H, W = panel_shape
    image = np.full((H, W, 3), to_uint8(GROUND), np.uint8)
    points = build_curve_points(losses, H, W)
    for point_A, point_B in zip(points[:step], points[1:step + 1]):
        image = paz.draw.line(image, point_A, point_B, to_uint8(CORAL), 2)
    image = paz.draw.dot(image, points[step], to_uint8(TEAL), 5)
    return label(image, "loss")


def build_curve_points(losses, H, W):
    values = np.log(losses)
    values = (values - values.min()) / (values.max() - values.min())
    x = np.linspace(14, W - 14, len(losses))
    y = 40 + (1.0 - values) * (H - 60)
    return [(int(x_value), int(y_value)) for x_value, y_value in zip(x, y)]


def draw_panel(parameters, shape):
    H, W = shape
    image = render_scene(parameters, (2 * H, 2 * W))
    return downsample(image, shape)


def render_scene(parameters, shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.42, *shape)
    args = shape, intrinsics, build_camera_pose(), build_scene(parameters)
    args += None, build_key_light(LIGHT_SCALE * parameters.light), (1, 1)
    image, _ = paz.graphics.render(*args, 2**12, shadows=True)
    return image


def build_camera_pose():
    position = paz.SE3.translation(jp.array([0.0, 5.0, 13.0]))
    camera_to_world = position @ paz.SE3.rotation_x(-0.32)
    return paz.SE3.invert(camera_to_world)


def build_key_light(corner):
    edge_1 = jp.array([5.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 5.0])
    args = jp.ones(3), corner, edge_1, edge_2, 4, 4, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


def build_scene(parameters):
    materials = []
    colors = jax.nn.sigmoid(parameters.colors)
    speculars = jax.nn.sigmoid(parameters.specular)
    for color, specular in zip(colors, speculars):
        args = color, 0.3, 0.7, specular, 60.0
        materials.append(paz.graphics.Material(*args))
    sphere_pose = rest_on_ground(-1.9, 0.0, jp.full(3, 1.0))
    cube_pose = rest_on_ground(0.6, -0.8, jp.full(3, 0.8))
    cube_pose = cube_pose @ paz.SE3.rotation_y(0.6)
    cone_pose = paz.SE3.translation(jp.array([2.6, 0.9, 0.4]))
    cone_pose = cone_pose @ paz.SE3.scaling(jp.array([0.8, 0.9, 0.8]))
    nodes = [build_ground()]
    nodes.append(paz.graphics.Sphere(sphere_pose, materials[0]))
    nodes.append(paz.graphics.Cube(cube_pose, materials[1]))
    nodes.append(paz.graphics.Cone(cone_pose, materials[2]))
    return paz.graphics.Scene(nodes)


if __name__ == "__main__":
    description = "Animate the README scene optimization highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--num_steps", type=int, default=400)
    parser.add_argument("--num_frames", type=int, default=40)
    parser.add_argument("--num_hold", type=int, default=12)
    parser.add_argument("--output", default="scene_optimization.gif")
    args = parser.parse_args()
    shape_args = args.height, args.width, args.num_steps
    frames = animate_optimization(*shape_args, args.num_frames, args.num_hold)
    write_gif(dither_frames(frames), args.output)
