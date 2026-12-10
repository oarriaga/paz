import argparse
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz
import trimesh
from paz.graphics.mesh import compute_vertex_normals

from style import downsample
from hero import build_ground, build_wall

# Keenan Crane's "Spot" (CC0), copied from the PyTorch3D tutorial data:
# https://dl.fbaipublicfiles.com/pytorch3d/data/cow_mesh/cow.obj
# https://dl.fbaipublicfiles.com/pytorch3d/data/cow_mesh/cow_texture.png


def render_cow(H, W, mesh_directory):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *shape)
    nodes = [build_ground(), build_wall(), load_cow(mesh_directory)]
    args = shape, intrinsics, build_camera_pose(), paz.graphics.Scene(nodes)
    args += None, build_key_light(), (8, 8), 2**12, True
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def load_cow(mesh_directory):
    path = Path(mesh_directory) / "cow.obj"
    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = place_on_ground(jp.array(mesh.vertices, dtype=jp.float32))
    faces = jp.array(mesh.faces, dtype=jp.int32)
    texture = paz.image.load(Path(mesh_directory) / "cow_texture.png")
    texture = paz.image.normalize(texture)
    pattern = paz.graphics.Pattern(jp.eye(4), paz.graphics.NO_PATTERN, texture)
    uvs = jp.array(np.asarray(mesh.visual.uv), dtype=jp.float32)
    normals = compute_seamless_normals(vertices, faces)
    material = paz.graphics.Material(jp.zeros(3), 0.35, 0.75, 0.15, 40.0)
    colors = jp.ones_like(vertices)
    edges = jp.array(mesh.edges_unique, dtype=jp.int32)
    args = vertices, colors, jp.eye(4), material, faces, edges
    return paz.graphics.Mesh(*args, pattern, uvs, normals)


def compute_seamless_normals(vertices, faces):
    # UV seams duplicate vertices; averaging over shared positions hides them.
    args = dict(axis=0, return_inverse=True)
    positions, inverse = np.unique(np.asarray(vertices), **args)
    inverse = jp.array(inverse.reshape(-1))
    normals = compute_vertex_normals(jp.array(positions), inverse[faces])
    return normals[inverse]


def place_on_ground(vertices):
    center = jp.mean(vertices, axis=0)
    vertices = 1.1 * (vertices - center) / jp.max(jp.abs(vertices - center))
    rotation = paz.SO3.rotation_y(2.5)
    vertices = vertices @ rotation.T
    return vertices - jp.array([0.0, jp.min(vertices[:, 1]), 0.0])


def build_camera_pose():
    position = paz.SE3.translation(jp.array([0.0, 2.3, 10.5]))
    camera_to_world = position @ paz.SE3.rotation_x(-0.14)
    return paz.SE3.invert(camera_to_world)


def build_key_light():
    corner = jp.array([-14.0, 11.0, -2.0])
    edge_1 = jp.array([8.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 8.0])
    intensity = jp.full(3, 0.85)
    args = intensity, corner, edge_1, edge_2, 12, 12, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


if __name__ == "__main__":
    description = "Render the README textured mesh highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--mesh_directory", required=True)
    parser.add_argument("--output", default="mesh_render.png")
    args = parser.parse_args()
    image = render_cow(args.height, args.width, args.mesh_directory)
    paz.image.write(args.output, image)
