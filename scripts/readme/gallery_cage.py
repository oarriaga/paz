import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
import trimesh
from paz.graphics.mesh import Mesh, build_sphere, compute_vertex_normals
from paz.graphics.mesh.silhouette import project_to_pixels
from paz.graphics.camera import compute_intrinsics

from style import GROUND, TEAL, CORAL, GALLERY_SIZE, BORDER
from style import downsample, tile_panels, to_uint8
from hero import build_ground, build_wall
from gallery_phong_realism import label

# A cage of stacked square rings twists a striped ellipsoid through its
# mean value coordinates: the rings turn more the higher they are.
NUM_RINGS = 9
HALF_WIDTH = 1.0
HEIGHT = 3.2
TWIST = jp.deg2rad(300.0)
STRETCH = 0.3


def draw_twists(H, W):
    shape = (H, (W - BORDER) // 2)
    deform = build_deformation(shape, 0.9)
    rest = label(draw_panel(deform, 0.0, shape), "rest")
    twisted = label(draw_panel(deform, 1.0, shape), "300 degree twist")
    return tile_panels(np.stack([rest, twisted]), (1, 2))


def build_deformation(shape, y_FOV):
    vertices, faces, _ = build_sphere(1.0, 4)
    vertices = vertices * jp.array([0.95, 1.55, 0.95])
    vertices = vertices + jp.array([0.0, 1.58, 0.0])
    cage, cage_faces = build_cage()
    weights = paz.cage.compute_mesh_weights(vertices, cage, cage_faces)
    colors = build_stripes(vertices)
    render = jax.jit(paz.lock(render_mesh, shape, y_FOV, faces, colors))
    return weights, cage, render, y_FOV


def draw_panel(deformation, amount, shape):
    weights, cage, render, y_FOV = deformation
    moved_cage = twist_cage(cage, amount)
    vertices = paz.cage.control_mesh(weights, moved_cage)
    image = paz.to_numpy(render(vertices))
    points = project(moved_cage, shape, y_FOV)
    args = image, points, build_cage_edges(), to_uint8(CORAL), 2, 3
    return paz.to_jax(paz.draw.mesh2D(*args, edge_scale=1.0))


def build_cage():
    corners = jp.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * HALF_WIDTH
    heights = jp.linspace(-0.05, HEIGHT, NUM_RINGS)
    rings = []
    for height in heights:
        y = jp.full((4, 1), height)
        rings.append(jp.concatenate([corners[:, :1], y, corners[:, 1:]], 1))
    vertices = jp.concatenate(rings)
    mesh = trimesh.Trimesh(np.asarray(vertices), build_cage_faces())
    mesh.fix_normals()
    return vertices, jp.array(mesh.faces)


def build_cage_faces():
    faces = [[0, 1, 2], [0, 2, 3]]
    top = 4 * (NUM_RINGS - 1)
    faces += [[top, top + 2, top + 1], [top, top + 3, top + 2]]
    for ring in range(NUM_RINGS - 1):
        for corner in range(4):
            a, b = 4 * ring + corner, 4 * ring + (corner + 1) % 4
            faces += [[a, b, b + 4], [a, b + 4, a + 4]]
    return np.array(faces)


def build_cage_edges():
    # Only the corner lines and the end squares are drawn; the corner lines
    # turn into spirals that show the twist.
    top = 4 * (NUM_RINGS - 1)
    edges = []
    for corner in range(4):
        edges += [(corner, (corner + 1) % 4)]
        edges += [(top + corner, top + (corner + 1) % 4)]
        for ring in range(NUM_RINGS - 1):
            edges.append((4 * ring + corner, 4 * ring + corner + 4))
    return np.array(edges)


def twist_cage(cage, amount):
    height = cage[:, 1] / HEIGHT
    angles = amount * TWIST * height
    cosines, sines = jp.cos(angles), jp.sin(angles)
    x = cosines * cage[:, 0] + sines * cage[:, 2]
    z = -sines * cage[:, 0] + cosines * cage[:, 2]
    y = cage[:, 1] * (1.0 + amount * STRETCH)
    return jp.stack([x, y, z], axis=1)


def build_stripes(vertices):
    longitude = jp.arctan2(vertices[:, 2], vertices[:, 0])
    teal = jp.clip(0.5 + 2.0 * jp.sin(4.0 * longitude), 0.0, 1.0)[:, None]
    return teal * TEAL + (1.0 - teal) * GROUND


def project(points, shape, y_FOV):
    intrinsics = paz.graphics.camera.compute_intrinsics(y_FOV, *shape)
    points = paz.algebra.transform_points(build_camera_pose(), points)
    return np.asarray(project_to_pixels(points, intrinsics)[0]).astype(int)


def render_mesh(vertices, shape, y_FOV, faces, colors):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = compute_intrinsics(y_FOV, *render_shape)
    material = paz.graphics.Material(jp.zeros(3), 0.45, 0.62, 0.2, 40.0)
    normals = compute_vertex_normals(vertices, faces)
    mesh_args = vertices, colors, jp.eye(4), material, faces, None
    mesh = Mesh(*mesh_args, vertex_normals=normals)
    scene = paz.graphics.Scene([build_ground(), build_wall(), mesh])
    light = paz.graphics.PointLight(jp.full(3, 0.85), jp.array([-4, 9, 7.0]))
    args = render_shape, intrinsics, build_camera_pose(), scene, None, light
    image, _ = paz.graphics.render(*args, (1, 1), 2**12, True)
    return downsample(image, shape)


def build_camera_pose():
    eye, target = jp.array([2.6, 5.4, 8.6]), jp.array([0.0, 2.1, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


if __name__ == "__main__":
    description = "Render the README cage deformation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_cage.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_twists(args.height, args.width))
