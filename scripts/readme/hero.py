import argparse

import jax
import jax.numpy as jp
import paz

from style import GROUND, DANDELION, TEAL, CORAL, HERO_SIZE, downsample


def render_still_life(H, W):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *shape)
    args = shape, intrinsics, build_camera_pose(), build_scene(), None
    args += build_key_light(), (4, 4), 2**12, True, None, 3
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_camera_pose():
    position = paz.SE3.translation(jp.array([0.0, 1.9, 10.5]))
    camera_to_world = position @ paz.SE3.rotation_x(-0.1)
    return paz.SE3.invert(camera_to_world)


def build_key_light():
    corner = jp.array([-18.0, 10.0, -3.5])
    edge_1 = jp.array([6.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 6.0])
    args = jp.ones(3), corner, edge_1, edge_2, 12, 12, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


def build_scene():
    nodes = [build_ground(), build_wall(), build_sphere(), build_cube()]
    nodes += [build_cone(), build_mirror_sphere()]
    return paz.graphics.Scene(nodes)


def build_ground():
    material = paz.graphics.Material(GROUND, 0.55, 0.8, 0.0)
    return paz.graphics.Plane(material=material)


def build_wall():
    shift = paz.SE3.translation(jp.array([0.0, 0.0, -6.0]))
    pose = shift @ paz.SE3.rotation_x(jp.pi / 2)
    material = paz.graphics.Material(0.86 * GROUND, 0.8, 0.5, 0.0)
    return paz.graphics.Plane(pose, material)


def build_sphere():
    pose = rest_on_ground(-2.8, -0.2, jp.full(3, 1.1))
    return paz.graphics.Sphere(pose, build_matte(TEAL))


def build_cube():
    scale = jp.full(3, 0.9)
    pose = rest_on_ground(0.2, -0.6, scale) @ paz.SE3.rotation_y(0.5)
    return paz.graphics.Cube(pose, build_matte(CORAL))


def build_cone():
    scale = paz.SE3.scaling(jp.array([0.8, 0.9, 0.8]))
    pose = paz.SE3.translation(jp.array([3.0, 0.9, -0.4])) @ scale
    return paz.graphics.Cone(pose, build_matte(DANDELION))


def build_mirror_sphere():
    pose = rest_on_ground(-1.2, 2.8, jp.full(3, 0.7))
    args = jp.full(3, 0.9), 0.05, 0.1, 0.9, 300.0, 0.85
    return paz.graphics.Sphere(pose, paz.graphics.Material(*args))


def rest_on_ground(x, z, scale):
    shift = paz.SE3.translation(jp.array([x, scale[1], z]))
    return shift @ paz.SE3.scaling(scale)


def build_matte(color):
    return paz.graphics.Material(color, 0.5, 0.62, 0.12, 40.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the README hero")
    parser.add_argument("--width", type=int, default=HERO_SIZE[1])
    parser.add_argument("--height", type=int, default=HERO_SIZE[0])
    parser.add_argument("--output", default="hero.png")
    args = parser.parse_args()
    image = render_still_life(args.height, args.width)
    paz.image.write(args.output, image)
