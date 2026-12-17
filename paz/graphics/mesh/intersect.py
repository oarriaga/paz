import jax
import jax.numpy as jp
from functools import partial

from paz.graphics.constants import FARAWAY
import paz

from .geometry import build_edges, extract_points


EPSILON = 1e-8


def compute_f(edges_AC, edges_AB, ray_directions):
    directions_cross_edges_AC = jp.cross(ray_directions, edges_AC)
    determinants = paz.algebra.dot(edges_AB, directions_cross_edges_AC)
    valid = jp.abs(determinants) > EPSILON
    safe_determinants = jp.where(valid, determinants, 1.0)
    f = jp.where(valid, 1.0 / safe_determinants, 0.0)
    return f, directions_cross_edges_AC


def intersect_canonical_mesh(vertices, faces, ray_origins, ray_directions):
    args = vertices, faces, ray_origins, ray_directions
    hit_mask, depth, u, v = solve_canonical_mesh(*args)
    depth = jp.where(hit_mask, depth, FARAWAY)
    return hit_mask, depth, u, v


def solve_canonical_mesh(vertices, faces, ray_origins, ray_directions):
    edges_AC, edges_AB, points_A = build_edges(vertices, faces)
    f, directions_cross_edges_AC = compute_f(edges_AC, edges_AB, ray_directions)
    points_1_to_origin = ray_origins - points_A
    u = f * paz.algebra.dot(points_1_to_origin, directions_cross_edges_AC)
    origins_cross_edge_1 = jp.cross(points_1_to_origin, edges_AB)
    v = f * paz.algebra.dot(ray_directions, origins_cross_edge_1)
    hit_mask_u = jp.logical_not(jp.logical_or(u < 0.0, u > 1.0))
    hit_mask_v = jp.logical_not(jp.logical_or(v < 0.0, (u + v) > 1.0))
    hit_mask = jp.logical_and(hit_mask_u, hit_mask_v)
    depth = f * paz.algebra.dot(edges_AC, origins_cross_edge_1)
    hit_mask = jp.logical_and(hit_mask, depth > EPSILON)
    return hit_mask, depth, u, v


def _pad_to_chunks(faces, face_chunk_size):
    remainder = faces.shape[0] % face_chunk_size
    if remainder == 0:
        return faces
    pad_size = face_chunk_size - remainder
    last = jp.repeat(faces[-1:], pad_size, axis=0)
    return jp.concatenate([faces, last], axis=0)


def _select_closest(hit_mask, depth, u, v):
    best = jp.argmin(depth, axis=0).astype(jp.int32)
    idx = jp.expand_dims(best, 0)
    take = lambda x: jp.take_along_axis(x, idx, 0)[0]
    return take(hit_mask), take(depth), take(u), take(v), best


def _update_best(carry, closest, offset):
    mask, depth, u, v, face_idx = carry
    c_mask, c_depth, c_u, c_v, c_local = closest
    closer = c_depth < depth
    global_idx = offset + c_local
    new_mask = jp.where(closer, c_mask, mask)
    new_depth = jp.where(closer, c_depth, depth)
    new_u = jp.where(closer, c_u, u)
    new_v = jp.where(closer, c_v, v)
    new_idx = jp.where(closer, global_idx, face_idx)
    return new_mask, new_depth, new_u, new_v, new_idx


@jax.checkpoint
def _chunk_intersect(vertices, chunk_faces, rays):
    args = (vertices, chunk_faces, *rays)
    return intersect_canonical_mesh(*args)


def _chunk_step(carry, xs, vertices, rays):
    chunk_faces, chunk_mask, offset = xs
    hit_mask, depth, u, v = _chunk_intersect(vertices, chunk_faces, rays)
    hit_mask = jp.logical_and(hit_mask, jp.expand_dims(chunk_mask, 1))
    depth = jp.where(hit_mask, depth, FARAWAY)
    closest = _select_closest(hit_mask, depth, u, v)
    return _update_best(carry, closest, offset), None


def _init_carry(num_rays):
    mask = jp.zeros(num_rays, dtype=bool)
    depth = jp.full(num_rays, FARAWAY)
    u = jp.zeros(num_rays)
    v = jp.zeros(num_rays)
    idx = jp.zeros(num_rays, dtype=jp.int32)
    return mask, depth, u, v, idx


def intersect_chunked(vertices, faces, rays, face_chunk_size=1024):
    face_mask = jp.ones(faces.shape[0], dtype=bool)
    args = vertices, faces, face_mask, rays, face_chunk_size
    return intersect_masked(*args)


def intersect_masked(vertices, faces, face_mask, rays, face_chunk_size):
    num_faces = faces.shape[0]
    padded = _pad_to_chunks(faces, face_chunk_size)
    padded_mask = _pad_to_chunks(face_mask, face_chunk_size)
    num_chunks = padded.shape[0] // face_chunk_size
    chunks = jp.reshape(padded, (num_chunks, face_chunk_size, 3))
    chunk_masks = jp.reshape(padded_mask, (num_chunks, face_chunk_size))
    offsets = jp.arange(num_chunks, dtype=jp.int32) * face_chunk_size
    init = _init_carry(rays[0].shape[0])
    step = partial(_chunk_step, vertices=vertices, rays=rays)
    carry, _ = jax.lax.scan(step, init, (chunks, chunk_masks, offsets))
    mask, depth, u, v, idx = carry
    idx = jp.minimum(idx, num_faces - 1)
    return mask, depth, u, v, idx


def intersect_triangles(triangles, face_mask, rays, trace_faces):
    hit_mask, depth, u, v, face_index = trace_faces(face_mask, rays)
    ray_origins, ray_directions = rays
    points = ray_origins + jp.expand_dims(depth, -1) * ray_directions
    normal_args = triangles.corner_normals, face_index, u, v
    normals = paz.graphics.mesh.interpolate_corner_normals(*normal_args)
    return hit_mask, depth, points, normals, -ray_directions, face_index, u, v


def compute_bounds(vertices, faces):
    """Computes the `(num_faces, 3)` lower and upper box corners of faces."""
    points = jp.stack(extract_points(vertices, faces))
    return jp.min(points, axis=0), jp.max(points, axis=0)


def gather_leaf_corners(vertices, faces, tree):
    """Gathers face corners into `(num_leaves, max_leaf_size, 3, 3)`."""
    corners = jax.lax.stop_gradient(vertices)[faces]
    return paz.graphics.bvh.gather_leaves(tree, corners)


def intersect_tree(vertices, faces, face_mask, rays, tree, leaf_corners):
    """Intersects rays with faces like `intersect_masked`, using a tree.

    The tree from `paz.graphics.bvh.build` over `compute_bounds` selects
    the closest face of each ray without gradients. The depth and the
    barycentric coordinates of that face are then computed again, so the
    returned values are differentiable.

    # Arguments
    - `tree`: `paz.graphics.bvh.Tree` built from `compute_bounds`.
    - `leaf_corners`: Array from `gather_leaf_corners`.

    The remaining arguments are the ones of `intersect_masked`.

    # Returns
    Tuple `(mask, depth, u, v, face_index)` with shape `(num_rays,)` each.
    """
    leaf_mask = paz.graphics.bvh.gather_leaves(tree, face_mask)
    search_args = tree, compute_leaf_depths, (leaf_corners, leaf_mask)
    search = paz.graphics.bvh.find_closest(*search_args, *rays)
    is_found, face_index, _ = search
    corners = vertices[faces[face_index]]
    _, depth, u, v = jax.vmap(solve_corners)(corners, *rays)
    depth = jp.where(is_found, depth[:, 0], FARAWAY)
    u = jp.where(is_found, u[:, 0], 0.0)
    v = jp.where(is_found, v[:, 0], 0.0)
    return is_found, depth, u, v, face_index


def compute_leaf_depths(leaf_data, origin, direction):
    corners, face_mask = leaf_data
    hit_mask, depth, _, _ = solve_corners(corners, origin, direction)
    hit_mask = jp.logical_and(hit_mask, face_mask)
    return jp.where(hit_mask, depth, FARAWAY)


def solve_corners(corners, origin, direction):
    # Corners of shape `(num_faces, 3, 3)` or `(3, 3)` against one ray.
    vertices = corners.reshape(-1, 3)
    faces = jp.arange(len(vertices)).reshape(-1, 3)
    rays = jp.expand_dims(origin, 0), jp.expand_dims(direction, 0)
    result = solve_canonical_mesh(vertices, faces, *rays)
    return tuple(field[:, 0] for field in result)


def intersect_mesh(mesh, ray_origins, ray_directions, face_chunk_size=1024):
    world_to_shape = jp.linalg.inv(mesh.transform)
    args = (world_to_shape, ray_origins, ray_directions)
    rays = paz.algebra.transform_rays(*args)
    args = mesh.vertices, mesh.faces, rays, face_chunk_size
    return intersect_chunked(*args)
