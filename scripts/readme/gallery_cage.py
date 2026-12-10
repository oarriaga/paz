import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.graphics.mesh import Mesh, build_cube, build_sphere
from paz.graphics.mesh.silhouette import project_to_pixels

from style import TEAL, CORAL, GALLERY_SIZE, BORDER
from style import downsample, tile_panels, to_uint8
from hero import build_ground
from gallery_phong_realism import label

# A cube cage moves an icosphere through its mean value coordinates.


def draw_cage(H, W):
    shape = (H, (W - BORDER) // 2)
    vertices, faces, edges = build_sphere(1.0, 4)
    cage, cage_faces, _ = build_cube(2.6)
    cage = cage + jp.array([0.0, 0.25, 0.0])
    weights = paz.cage.compute_mesh_weights(vertices, cage, cage_faces)
    moved_cage = move_cage(cage)
    moved = paz.cage.control_mesh(weights, moved_cage)
    render = jax.jit(paz.lock(render_mesh, faces, edges, shape))
    before = draw_panel(render, vertices, cage, shape, "cage")
    after = draw_panel(render, moved, moved_cage, shape, "moved cage")
    return tile_panels(np.stack([before, after]), (1, 2))


def move_cage(cage):
    is_top = cage[:, 1] > 0.5
    lifted = cage + jp.array([0.0, 0.7, 0.0])
    twisted = paz.algebra.transform_points(paz.SE3.rotation_y(0.7), lifted)
    pinched = cage * jp.array([0.7, 1.0, 0.7])
    return jp.where(is_top[:, None], twisted, pinched)


def draw_panel(render, vertices, cage, shape, message):
    pose = compute_rest_pose(vertices)
    image = paz.to_numpy(render(vertices, pose))
    points = project(cage, pose, shape)
    args = image, points, build_box_edges(), to_uint8(CORAL), 2, 4
    image = paz.to_jax(paz.draw.mesh2D(*args, edge_scale=1.0))
    return label(image, message)


def compute_rest_pose(vertices):
    lift = -jp.min(vertices[:, 1])
    return paz.SE3.translation(jp.array([0.0, lift, 0.0]))


def build_box_edges():
    corners = np.asarray(build_cube(1.0)[0])
    edges = []
    for start in range(len(corners)):
        for end in range(start + 1, len(corners)):
            num_shared = np.sum(corners[start] == corners[end])
            if num_shared == 2:
                edges.append((start, end))
    return np.array(edges)


def project(points, pose, shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.8, *shape)
    world_to_camera = build_camera_pose() @ pose
    points = paz.algebra.transform_points(world_to_camera, points)
    return np.asarray(project_to_pixels(points, intrinsics)[0]).astype(int)


def render_mesh(vertices, pose, faces, edges, shape):
    render_shape = (2 * shape[0], 2 * shape[1])
    intrinsics = paz.graphics.camera.compute_intrinsics(0.8, *render_shape)
    colors = jp.tile(TEAL, (len(vertices), 1))
    material = paz.graphics.Material(jp.zeros(3), 0.45, 0.62, 0.15, 40.0)
    mesh = Mesh(vertices, colors, pose, material, faces, edges)
    scene = paz.graphics.Scene([build_ground(), mesh])
    light = paz.graphics.PointLight(jp.full(3, 0.85), jp.array([-4, 9, 7.0]))
    args = render_shape, intrinsics, build_camera_pose(), scene, None, light
    image, _ = paz.graphics.render(*args, (1, 1), 2**12, True)
    return downsample(image, shape)


def build_camera_pose():
    eye, target = jp.array([2.2, 5.4, 7.4]), jp.array([0.0, 1.5, 0.0])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


if __name__ == "__main__":
    description = "Render the README cage deformation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_cage.png")
    args = parser.parse_args()
    paz.image.write(args.output, draw_cage(args.height, args.width))
