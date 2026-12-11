import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.graphics.mesh import Mesh, build_sphere, compute_vertex_normals

from style import GROUND, DANDELION, TEAL, CORAL, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from hero import build_ground
from tile_foundation import color_ramp
from gallery_phong_realism import label

# The example `render_large_mesh.py` runs at import time, so its icosphere
# and its gradient of a depth loss with respect to the vertices are rebuilt
# here. The loss compares the depth of the sphere with that of a bumpy
# target and each vertex is colored by its gradient along the normal.


def draw_gradients(H, W):
    shape = (H, (W - BORDER) // 2)
    vertices, faces, edges = build_sphere(1.0, 5)
    target = build_bumps(vertices)
    target_depth = render_depth(target, faces, edges)
    loss = paz.lock(compute_loss, target_depth, faces, edges)
    gradient = jax.jit(jax.grad(loss))(vertices)
    normals = compute_vertex_normals(vertices, faces)
    density = jp.sum(gradient * normals, 1) / compute_areas(vertices, faces)
    render = jax.jit(paz.lock(render_image, faces, edges, shape))
    image = render(target, jp.tile(DANDELION, (len(vertices), 1)))
    image = label(image, "target mesh")
    gradient = render(vertices, draw_signed(density))
    gradient = label(gradient, "d loss / d vertices")
    return tile_panels(np.stack([image, gradient]), (1, 2))


def build_bumps(vertices):
    x, y, z = vertices.T
    bumps = jp.sin(5.0 * x) * jp.sin(5.0 * y) * jp.cos(5.0 * z)
    return vertices * (1.0 + 0.12 * bumps)[:, None]


def compute_loss(vertices, target_depth, faces, edges):
    # Pixels where only one surface is hit hold no shape information.
    errors = render_depth(vertices, faces, edges) - target_depth
    is_shared = jp.abs(errors) < 0.5
    return jp.sum(jp.where(is_shared, errors**2, 0.0))


def draw_signed(signed):
    limit = jp.percentile(jp.abs(signed), 92.0)
    signed = 0.5 + 0.5 * jp.clip(signed / limit, -1.0, 1.0)
    return color_ramp(signed, [CORAL, GROUND, TEAL])


def compute_areas(vertices, faces):
    # The icosphere vertices own unequal areas; dividing by them keeps its
    # twelve valence-5 vertices out of the gradient image.
    corners = vertices[faces]
    edges = corners[:, 1:] - corners[:, :1]
    areas = jp.linalg.norm(jp.cross(edges[:, 0], edges[:, 1]), axis=1)
    vertex_areas = jp.zeros(len(vertices)).at[faces.ravel()]
    return vertex_areas.add(jp.repeat(areas / 6.0, 3))


def render_depth(vertices, faces, edges):
    mesh = build_mesh(vertices, jp.zeros_like(vertices), faces, edges)
    shape = (240, 160)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.85, *shape)
    args = shape, intrinsics, build_camera_pose(), paz.graphics.Scene([mesh])
    args += None, build_light(), (4, 4), 2**10
    _, depth = paz.graphics.render(*args)
    return depth


def render_image(vertices, colors, faces, edges, shape):
    mesh = build_mesh(vertices, colors, faces, edges)
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.85, *render_shape)
    scene = paz.graphics.Scene([build_ground(), mesh])
    args = render_shape, intrinsics, build_camera_pose(), scene, None
    args += build_light(), (1, 1), 2**12, True
    image, _ = paz.graphics.render(*args)
    return downsample(image, shape)


def build_mesh(vertices, colors, faces, edges):
    material = paz.graphics.Material(jp.zeros(3), 0.4, 0.65, 0.15, 60.0)
    pose = paz.SE3.translation(jp.array([0.0, 1.0, 0.0]))
    return Mesh(vertices, colors, pose, material, faces, edges)


def build_camera_pose():
    eye, target = jp.array([0.0, 2.6, 4.2]), jp.array([0.0, 0.9, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def build_light():
    return paz.graphics.PointLight(jp.full(3, 0.8), jp.array([-4.0, 8.0, 6.0]))


if __name__ == "__main__":
    description = "Render the README mesh gradient gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_mesh_gradients.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_gradients(args.height, args.width))
