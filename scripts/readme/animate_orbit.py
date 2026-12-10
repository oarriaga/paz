import argparse

import jax
import jax.numpy as jp
import paz

from style import downsample
from animation import write_gif
from dither import dither_frames
from hero import build_ground, build_sphere, build_cube, build_cone
from hero import build_mirror_sphere


def draw_frames(H, W, num_frames):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.55, *shape)
    nodes = [build_sphere(), build_cube(), build_cone(), build_mirror_sphere()]
    # The orbit circles the origin, so the hero objects are centered on it.
    center = paz.SE3.translation(jp.array([-0.1, 0.0, -1.15]))
    group = paz.graphics.Group(nodes, center)
    scene = paz.graphics.Scene([build_ground(), group])
    eye = jp.array([0.0, 6.0, 13.0])
    # The orbit ends where it starts, so one extra view is dropped.
    args = shape, intrinsics, scene, build_light(), True, eye, num_frames + 1
    frames = paz.graphics.render_orbit(*args)[:-1]
    return [paz.to_numpy(downsample(frame, (H, W))) for frame in frames]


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
