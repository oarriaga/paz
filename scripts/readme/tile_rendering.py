import argparse
from collections import namedtuple

import jax
import jax.numpy as jp
import optax
import paz

from style import GROUND, DANDELION, TEAL, CORAL, TILE_SIZE, BORDER
from style import downsample, tile_panels

Parameters = namedtuple("Parameters", ["color", "light"])


def render_optimization(H, W):
    panel_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    target = Parameters(TEAL, jp.array([-0.6, 1.0, 0.4]))
    guess = Parameters(CORAL, jp.array([0.8, 0.9, 0.1]))
    render = jax.jit(paz.lock(render_scene, panel_shape))
    trace = fit(render, render(target), guess, 300)
    steps = [target, trace[0], trace[12], trace[-1]]
    draw = jax.jit(paz.lock(draw_panel, panel_shape))
    panels = jp.stack([draw(parameters) for parameters in steps])
    return tile_panels(panels, (2, 2))


def draw_panel(parameters, shape):
    H, W = shape
    return downsample(render_scene(parameters, (2 * H, 2 * W)), shape)


def fit(render, target_image, guess, num_steps):
    def compute_loss(parameters):
        return jp.mean((render(parameters) - target_image) ** 2)

    trace = []
    callbacks = [paz.optimization.TraceParameters(trace)]
    args = guess, compute_loss, optax.adam(0.3), num_steps
    paz.optimization.minimize(*args, callbacks=callbacks)
    jax.effects_barrier()
    return trace


def render_scene(parameters, shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *shape)
    args = shape, intrinsics, build_camera_pose(), build_scene(parameters)
    args += None, build_key_light(60.0 * parameters.light), (1, 1), 2**12
    image, _ = paz.graphics.render(*args, shadows=True)
    return image


def build_camera_pose():
    position = paz.SE3.translation(jp.array([0.0, 4.6, 11.5]))
    camera_to_world = position @ paz.SE3.rotation_x(-0.31)
    return paz.SE3.invert(camera_to_world)


def build_key_light(corner):
    edge_1 = jp.array([8.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 8.0])
    args = jp.ones(3), corner, edge_1, edge_2, 4, 4, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


def build_scene(parameters):
    ground_material = paz.graphics.Material(GROUND, 0.6, 0.52, 0.0)
    ground = paz.graphics.Plane(material=ground_material)
    pose = paz.SE3.translation(jp.array([0.7, 1.0, 0.0]))
    material = paz.graphics.Material(parameters.color, 0.42, 0.62, 0.12, 40.0)
    sphere = paz.graphics.Sphere(pose, material)
    return paz.graphics.Scene([ground, sphere, build_cube()])


def build_cube():
    pose = paz.SE3.translation(jp.array([-1.0, 0.55, -1.0]))
    pose = pose @ paz.SE3.rotation_y(0.5) @ paz.SE3.scaling(jp.full(3, 0.55))
    material = paz.graphics.Material(DANDELION, 0.42, 0.62, 0.12, 40.0)
    return paz.graphics.Cube(pose, material)


if __name__ == "__main__":
    description = "Render the README differentiable rendering tile"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=TILE_SIZE[1])
    parser.add_argument("--height", type=int, default=TILE_SIZE[0])
    parser.add_argument("--output", default="tile_rendering.png")
    args = parser.parse_args()
    image = render_optimization(args.height, args.width)
    paz.image.write(args.output, image)
