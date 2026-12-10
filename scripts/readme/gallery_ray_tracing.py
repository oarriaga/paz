import argparse

import jax
import jax.numpy as jp
import paz
from paz import SE3

from style import GROUND, DANDELION, TEAL, CORAL, INK, GALLERY_SIZE
from style import downsample

# The example `ray_tracing.py` renders at import time, so its diagram is
# rebuilt here in the README palette. The camera and axes models are the
# assets written by the examples `camera.py` and `axes.py`.
UP = jp.array([0.0, 1.0, 0.0])
LAMP = 0.88 * 0.5 * jp.array([3.0, 5.0, -3.65])
LENS = 0.88 * 1.8 * jp.array([-1.0, 1.0, -2.0])
FLAT = paz.graphics.Material(jp.zeros(3), 0.85, 0.1, 0.0, 100.0)


def render_diagram(H, W, assets):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.62, *shape)
    eye, target = jp.array([1.2, 5.0, 6.2]), jp.array([-0.2, 0.75, -0.9])
    camera = SE3.view_transform(eye, target, UP)
    light = paz.graphics.PointLight(jp.full(3, 1.1), LAMP / 0.88)
    scene, shadow_mask = build_scene(assets)
    args = shape, intrinsics, camera, scene, None, light, (1, 1), 2**12
    args += True, shadow_mask
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def build_scene(assets):
    sphere_pose = SE3.translation(jp.array([1.0, 0.35, 0.7]))
    sphere_pose = sphere_pose @ SE3.scaling(jp.full(3, 0.35))
    shapes = [load_camera(assets), build_image_plane(), load_axes(assets)]
    shapes += [build_floor()] + build_lamp() + [build_sphere(sphere_pose)]
    shapes += [build_cone()] + build_rays(sphere_pose)
    shadow_mask = jp.array([True] + 5 * [False] + 2 * [True] + 4 * [False])
    return paz.graphics.Scene(shapes), shadow_mask


def load_camera(assets):
    camera = paz.graphics.load(f"{assets}/camera")
    pose = SE3.invert(SE3.view_transform(LENS / 0.88, jp.zeros(3), UP))
    size = SE3.scaling(jp.full(3, 0.2))
    return camera._replace(transform=pose @ SE3.rotation_y(jp.pi) @ size)


def load_axes(assets):
    axes = paz.graphics.load(f"{assets}/axes")
    shift = SE3.translation(jp.array([0.0, 0.2, 0.0]))
    return axes._replace(transform=shift @ SE3.scaling(jp.full(3, 0.15)))


def build_image_plane():
    grid = build_grid(50, 5, 6, 6, 0.6 * INK + 0.4, jp.ones(3))
    for row, column in [(2, 4), (3, 2)]:
        y, x = 5 + row * 55, 5 + column * 55
        grid = grid.at[y:y + 50, x:x + 50].set(0.6 * TEAL + 0.4)
    size = SE3.scaling(jp.array([1.0, 0.05, 1.0]))
    pose = SE3.invert(SE3.view_transform(0.6 * LENS / 0.88, jp.zeros(3), UP))
    transform = pose @ SE3.rotation_x(jp.pi / 2.0) @ size
    return paz.graphics.Cube(transform, FLAT, build_planar_pattern(grid))


def build_floor():
    grid = build_grid(50, 5, 10, 10, TEAL, GROUND)
    size = SE3.scaling(jp.array([1.5, 0.1, 1.5]))
    material = paz.graphics.Material(jp.full(3, 0.85), 0.4, 0.1, 0.0, 100.0)
    return paz.graphics.Cube(size, material, build_planar_pattern(grid))


def build_lamp():
    material = paz.graphics.Material(DANDELION, 0.9, 0.0, 0.0, 100.0)
    pose = SE3.translation(LAMP) @ SE3.scaling(jp.full(3, 0.2))
    lamp = paz.graphics.Sphere(pose, material)
    x, height, z = LAMP
    shift = SE3.translation(jp.array([x, height / 2.0, z]))
    scale = SE3.scaling(jp.array([0.05, height / 2.0, 0.05]))
    stand_material = paz.graphics.Material(INK, 0.9, 0.0, 0.0, 200.0)
    return [lamp, paz.graphics.Cylinder(shift @ scale, stand_material)]


def build_sphere(pose):
    pattern = paz.graphics.SphericalPattern(build_checker(8))
    return paz.graphics.Sphere(pose, FLAT, pattern)


def build_cone():
    shift = SE3.translation(jp.array([-0.6, 0.45, -0.4]))
    pose = shift @ SE3.scaling(jp.full(3, 0.45))
    pattern = paz.graphics.PlanarPattern(build_checker(4))
    return paz.graphics.Cone(pose, FLAT, pattern)


def build_rays(sphere_pose):
    ray = paz.graphics.Material(INK, 0.9, 0.0, 0.0, 100.0)
    shadow = paz.graphics.Material(CORAL, 0.9, 0.0, 0.0, 100.0)
    hit_0 = sample_sphere_point(sphere_pose, jp.pi / 10, 5 * jp.pi / 4)
    hit_1 = jp.array([-1.4, 0.1, 0.15])
    rays = [build_ray(LENS, hit_0, ray), build_ray(LENS, hit_1, ray)]
    for hit in [hit_0, hit_1]:
        end = LAMP - 0.2 * paz.algebra.normalize(LAMP - hit)
        rays.append(build_ray(hit, end, shadow, 0.016, 0.12))
    return rays


def sample_sphere_point(pose, theta, phi):
    x = jp.sin(theta) * jp.cos(phi)
    z = jp.sin(theta) * jp.sin(phi)
    return (pose @ jp.array([x, jp.cos(theta), z, 1.0]))[:3]


def build_ray(start, end, material, width=0.02, head=0.15):
    direction, length = paz.algebra.normalize_and_norm(end - start)
    transform = build_ray_transform(start, direction)
    head = jp.minimum(head, 0.5 * length)
    shaft = length - head
    shaft_shift = SE3.translation(jp.array([0.0, shaft / 2.0, 0.0]))
    shaft_scale = SE3.scaling(jp.array([width, shaft / 2.0, width]))
    shaft_pose = transform @ shaft_shift @ shaft_scale
    head_shift = SE3.translation(jp.array([0.0, shaft + head / 2.0, 0.0]))
    head_scale = SE3.scaling(jp.array([2.5 * width, head / 2.0, 2.5 * width]))
    head_pose = transform @ head_shift @ head_scale
    shapes = [paz.graphics.Cylinder(shaft_pose, material)]
    shapes.append(paz.graphics.Cone(head_pose, material))
    return paz.graphics.Group(shapes)


def build_ray_transform(start, y_axis):
    x_axis = paz.algebra.normalize(jp.cross(y_axis, UP))
    z_axis = jp.cross(x_axis, y_axis)
    return SE3.to_affine_matrix(jp.stack([x_axis, y_axis, z_axis], 1), start)


def build_grid(box_size, line_width, rows, columns, line_color, fill_color):
    step = box_size + line_width
    shape = (rows * step + line_width, columns * step + line_width)
    y, x = jp.indices(shape)
    is_line = ((x % step) < line_width) | ((y % step) < line_width)
    return jp.where(is_line[..., None], line_color, fill_color)


def build_checker(size):
    checker = jp.indices((size, size)).sum(axis=0) % 2
    checker = jp.kron(checker, jp.ones((50, 50)))[..., None]
    return checker * TEAL + (1.0 - checker) * jp.ones(3)


def build_planar_pattern(image):
    shift = SE3.translation(jp.array([1.0, 0.0, 1.0]))
    scale = SE3.scaling(jp.full(3, 2.0))
    return paz.graphics.PlanarPattern(image, shift @ scale)


if __name__ == "__main__":
    description = "Render the README ray tracing gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--assets", default="assets")
    parser.add_argument("--output", default="gallery_ray_tracing.png")
    args = parser.parse_args()
    image = render_diagram(args.height, args.width, args.assets)
    paz.image.write(args.output, image)
