import argparse

import jax
import jax.numpy as jp
import paz
import trimesh
from paz.graphics.mesh import compute_vertex_normals

from style import GROUND, CORAL, downsample

# Stanford Bunny, Stanford Computer Graphics Laboratory, free to use with
# attribution: http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz
# (bunny/reconstruction/bun_zipper_res2.ply).


def render_bunny(H, W, mesh_path):
    shape = (2 * H, 2 * W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.36, *shape)
    nodes = [build_ground(), build_wall(), load_bunny(mesh_path)]
    args = shape, intrinsics, build_camera_pose(), paz.graphics.Scene(nodes)
    args += None, build_key_light(), (8, 8), 2**12, True
    image, _ = jax.jit(paz.lock(paz.graphics.render, *args))()
    return downsample(image, (H, W))


def load_bunny(mesh_path):
    mesh = trimesh.load(mesh_path, force="mesh")
    vertices = place_on_ground(jp.array(mesh.vertices, dtype=jp.float32))
    faces = jp.array(mesh.faces, dtype=jp.int32)
    normals = compute_vertex_normals(vertices, faces)
    colors = jp.tile(CORAL, (len(vertices), 1))
    edges = jp.array(mesh.edges_unique, dtype=jp.int32)
    args = vertices, colors, jp.eye(4), build_glaze(), faces, edges
    return paz.graphics.Mesh(*args, vertex_normals=normals)


def build_glaze():
    args = jp.zeros(3), 0.15, 0.08, 0.12
    return paz.graphics.CookTorranceMaterial(*args)


def place_on_ground(vertices):
    center = jp.mean(vertices, axis=0)
    height = jp.max(vertices[:, 1]) - jp.min(vertices[:, 1])
    vertices = 2.2 * (vertices - center) / height
    vertices = vertices @ paz.SO3.rotation_y(0.35).T
    return vertices - jp.array([0.0, jp.min(vertices[:, 1]), 0.0])


def build_ground():
    args = GROUND, 0.04, 0.04, 0.7
    material = paz.graphics.CookTorranceMaterial(*args)
    return paz.graphics.Plane(material=material)


def build_wall():
    shift = paz.SE3.translation(jp.array([0.0, 0.0, -6.0]))
    pose = shift @ paz.SE3.rotation_x(jp.pi / 2)
    args = 0.86 * GROUND, 0.16, 0.04, 0.9
    material = paz.graphics.CookTorranceMaterial(*args)
    return paz.graphics.Plane(pose, material)


def build_camera_pose():
    position = paz.SE3.translation(jp.array([0.0, 2.3, 10.5]))
    camera_to_world = position @ paz.SE3.rotation_x(-0.14)
    return paz.SE3.invert(camera_to_world)


def build_key_light():
    corner = jp.array([-12.0, 12.0, -3.0])
    edge_1 = jp.array([9.0, 0.0, 0.0])
    edge_2 = jp.array([0.0, 0.0, 9.0])
    args = jp.full(3, 3.0), corner, edge_1, edge_2, 12, 12, jax.random.key(0)
    return paz.graphics.AreaLight(*args)


if __name__ == "__main__":
    description = "Render the README Stanford bunny highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--mesh_path", required=True)
    parser.add_argument("--output", default="bunny_render.png")
    args = parser.parse_args()
    image = render_bunny(args.height, args.width, args.mesh_path)
    paz.image.write(args.output, image)
