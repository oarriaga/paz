import argparse

import jax
import jax.numpy as jp
import paz

from style import DANDELION, TEAL, CORAL, downsample
from animation import write_gif
from dither import dither_frames
from hero import build_ground, rest_on_ground, build_matte


def draw_frames(H, W, num_frames):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.55, *shape)
    # The orbit looks at the origin, so the stage is lowered to put the
    # middle of the objects there.
    lower = paz.SE3.translation(jp.array([0.0, -0.9, 0.0]))
    stage = paz.graphics.Group([build_ground()] + build_ring(), lower)
    scene = paz.graphics.Scene([stage])
    eye = jp.array([0.0, 4.5, 12.0])
    # The orbit ends where it starts, so one extra view is dropped.
    args = shape, intrinsics, scene, build_light(), True, eye, num_frames + 1
    frames = paz.graphics.render_orbit(*args)[:-1]
    return [paz.to_numpy(downsample(frame, (H, W))) for frame in frames]


def build_ring():
    # The hero objects stand on a circle around the orbit center, so no
    # view brings one much closer to the camera than the others.
    sphere_pose = rest_on_ground(-2.2, 0.0, jp.full(3, 1.0))
    sphere = paz.graphics.Sphere(sphere_pose, build_matte(TEAL))
    cube_pose = rest_on_ground(0.0, 2.2, jp.full(3, 0.8))
    cube_pose = cube_pose @ paz.SE3.rotation_y(0.5)
    cube = paz.graphics.Cube(cube_pose, build_matte(CORAL))
    cone_scale = paz.SE3.scaling(jp.array([0.8, 0.9, 0.8]))
    cone_pose = paz.SE3.translation(jp.array([2.2, 0.9, 0.0])) @ cone_scale
    cone = paz.graphics.Cone(cone_pose, build_matte(DANDELION))
    mirror_pose = rest_on_ground(0.0, -2.2, jp.full(3, 0.8))
    mirror = paz.graphics.Material(jp.full(3, 0.9), 0.05, 0.1, 0.9, 300.0, 0.85)
    return [sphere, cube, cone, paz.graphics.Sphere(mirror_pose, mirror)]


def build_light():
    corner = jp.array([-9.0, 10.0, 3.0])
    edge_1 = jp.array([4.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 4.0])
    args = jp.ones(3), corner, edge_1, edge_2, 8, 8, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


if __name__ == "__main__":
    description = "Animate a camera orbit around the README hero scene"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--num_frames", type=int, default=36)
    parser.add_argument("--output", default="orbit.gif")
    args = parser.parse_args()
    frames = draw_frames(args.height, args.width, args.num_frames)
    write_gif(dither_frames(frames), args.output)
