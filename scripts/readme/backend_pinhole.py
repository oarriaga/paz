import argparse
from collections import namedtuple

import jax
import jax.numpy as jp
import numpy as np
import paz

from style import GROUND, DANDELION, TEAL, CORAL, INK, BORDER, to_uint8
from panels import label
from hero import build_ground
from highlight_tracking import build_colored_objects

# paz.graphics cameras look along -z with y up, paz.pinhole cameras look
# along +z with y down.
TO_OPENCV = jp.diag(jp.array([1.0, -1.0, -1.0, 1.0]))
COLORS = [TEAL, CORAL, DANDELION]

Camera = namedtuple("Camera", ["shape", "intrinsics", "world_to_camera"])


def draw_pinhole_figure(H, W):
    top_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    bottom_shape = (H - top_shape[0] - BORDER, 2 * top_shape[1] + BORDER)
    objects = build_colored_objects()
    camera_A = build_camera(top_shape, 0.9, build_view())
    image_A = render(camera_A, objects)
    vertices = []
    for shape, maximum in zip(objects, [1.0, 1.0, 0.0]):
        extents = -jp.ones(3), jp.array([1.0, maximum, 1.0])
        vertices.append(compute_vertices(shape.transform, *extents))
    boxes = draw_boxes(image_A, camera_A, vertices)
    boxes = label(boxes, "project_to_2D + draw.cube")
    oriented = draw_oriented(image_A, camera_A, vertices[1])
    oriented = label(oriented, "compute_AABB vs compute_OBB")
    camera_B = build_camera(bottom_shape, 0.7, build_second_view())
    frustum = draw_frustum(render(camera_B, objects), camera_B, camera_A)
    frustum = label(frustum, "camera frustum + build_frustum_grid")
    top = join([boxes, oriented], 1)
    return join([top, frustum], 0)


def build_view():
    eye, target = jp.array([0.0, 8.0, 5.0]), jp.array([0.1, 0.5, -0.8])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_second_view():
    eye, target = jp.array([15.0, 11.0, 9.0]), jp.array([0.0, 1.5, -2.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


def build_camera(shape, y_FOV, view):
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    world_to_camera = paz.SE3.view_transform(*view)
    return Camera(shape, intrinsics, world_to_camera)


def render(camera, objects):
    scene = paz.graphics.Scene([build_ground()] + objects)
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = camera.shape, camera.intrinsics, camera.world_to_camera, scene
    args = args + (None, light, (1, 1), 2**12)
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return paz.to_numpy(paz.image.denormalize(jp.clip(image, 0.0, 1.0)))


def compute_vertices(object_to_world, minimum, maximum):
    # The canonical paz.graphics cone spans y in [-1, 0].
    corners = paz.pinhole.build_cube_corners(minimum, maximum)
    return paz.algebra.transform_points(object_to_world, corners)


def project(camera, points3D):
    world_to_camera = TO_OPENCV @ camera.world_to_camera
    args = camera.intrinsics, world_to_camera
    matrix = paz.pinhole.make_camera_matrix(*args)
    project_point = jax.vmap(paz.pinhole.project_to_2D, (None, 0))
    points2D = project_point(matrix, points3D)
    return np.asarray(jp.round(points2D)).astype(int)


def draw_boxes(image, camera, vertices):
    image = image.copy()
    for object_vertices in vertices:
        corners = project(camera, object_vertices)
        image = paz.draw.cube(image, corners, to_uint8(INK), 2, 3)
    return image


def draw_oriented(image, camera, vertices):
    aligned = project(camera, paz.pinhole.compute_AABB(vertices))
    oriented = project(camera, paz.pinhole.compute_OBB(vertices)[0])
    image = paz.draw.cube(image.copy(), aligned, to_uint8(INK), 4, 2)
    return paz.draw.cube(image, oriented, (255, 255, 255), 1, 2)


def draw_frustum(image, camera, observed):
    camera_to_world = paz.SE3.invert(observed.world_to_camera)
    center = camera_to_world[:3, 3]
    world_to_camera = TO_OPENCV @ observed.world_to_camera
    args = observed.intrinsics, None, world_to_camera
    rays = paz.pinhole.build_corner_rays(*args)
    up = jp.array([0.0, 1.0, 0.0])
    origins = jp.tile(center, (4, 1))
    corners = paz.plane.intersect_rays(jp.zeros(3), up, origins, rays)
    grid = paz.pinhole.build_frustum_grid(corners, 12, 12)
    colors = [to_uint8(INK)] * len(grid)
    image = paz.draw.keypoints(image, project(camera, grid), colors, 2)
    center2D = tuple(project(camera, center[None])[0])
    corners2D = [tuple(corner) for corner in project(camera, corners)]
    for corner_arg, corner in enumerate(corners2D):
        next_corner = corners2D[(corner_arg + 1) % 4]
        image = paz.draw.line(image, center2D, corner, (255, 255, 255), 1)
        image = paz.draw.line(image, corner, next_corner, (255, 255, 255), 1)
    return paz.draw.keypoint(image, center2D, to_uint8(CORAL), 6)


def join(images, axis):
    size = images[0].shape[1 - axis]
    shape = (size, BORDER, 3) if axis == 1 else (BORDER, size, 3)
    line = np.full(shape, to_uint8(0.9 * GROUND), np.uint8)
    return np.concatenate([images[0], line, images[1]], axis=axis)


if __name__ == "__main__":
    description = "Draw the README paz.pinhole figure"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output", default="backend_pinhole.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_pinhole_figure(args.height, args.width))
