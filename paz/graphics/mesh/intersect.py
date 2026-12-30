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
    edges = build_edges(vertices, faces)
    depth, u, v = intersect_edges(*edges, ray_origins, ray_directions)
    hit_mask = compute_hit_mask(depth, u, v)
    depth = jp.where(hit_mask, depth, FARAWAY)
    return hit_mask, depth, u, v


def intersect_edges(edges_AC, edges_AB, points_A, ray_origins, ray_directions):
    f, directions_cross_edges_AC = compute_f(edges_AC, edges_AB, ray_directions)
    points_1_to_origin = ray_origins - points_A
    u = f * paz.algebra.dot(points_1_to_origin, directions_cross_edges_AC)
    origins_cross_edge_1 = jp.cross(points_1_to_origin, edges_AB)
    v = f * paz.algebra.dot(ray_directions, origins_cross_edge_1)
    depth = f * paz.algebra.dot(edges_AC, origins_cross_edge_1)
    return depth, u, v


def compute_hit_mask(depth, u, v):
    hit_mask_u = jp.logical_not(jp.logical_or(u < 0.0, u > 1.0))
    hit_mask_v = jp.logical_not(jp.logical_or(v < 0.0, (u + v) > 1.0))
    hit_mask = jp.logical_and(hit_mask_u, hit_mask_v)
    return jp.logical_and(hit_mask, depth > EPSILON)


def intersect_chunked(vertices, faces, rays, face_chunk_size=1024):
    face_mask = jp.ones(faces.shape[0], dtype=bool)
    args = vertices, faces, face_mask, rays, face_chunk_size
    return intersect_masked(*args)


def intersect_masked(vertices, faces, face_mask, rays, face_chunk_size):
    # Only the closest face shapes a ray's result, so the search over all
    # faces runs without gradient and the hit is recomputed on that face.
    constants = jax.lax.stop_gradient((vertices, rays))
    search_args = constants[0], faces, face_mask, constants[1]
    hit_mask, face_index = find_closest(*search_args, face_chunk_size)
    hit_faces = faces[face_index]
    depth, u, v = intersect_closest(vertices, hit_faces, rays, hit_mask)
    return hit_mask, depth, u, v, face_index


def find_closest(vertices, faces, face_mask, rays, face_chunk_size):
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
    hit_mask, _, face_index = carry
    return hit_mask, jp.minimum(face_index, num_faces - 1)


def _pad_to_chunks(faces, face_chunk_size):
    remainder = faces.shape[0] % face_chunk_size
    if remainder == 0:
        return faces
    pad_size = face_chunk_size - remainder
    last = jp.repeat(faces[-1:], pad_size, axis=0)
    return jp.concatenate([faces, last], axis=0)


def _init_carry(num_rays):
    mask = jp.zeros(num_rays, dtype=bool)
    depth = jp.full(num_rays, FARAWAY)
    idx = jp.zeros(num_rays, dtype=jp.int32)
    return mask, depth, idx


def _chunk_step(carry, xs, vertices, rays):
    chunk_faces, chunk_mask, offset = xs
    args = vertices, chunk_faces, *rays
    hit_mask, depth, _, _ = intersect_canonical_mesh(*args)
    hit_mask = jp.logical_and(hit_mask, jp.expand_dims(chunk_mask, 1))
    depth = jp.where(hit_mask, depth, FARAWAY)
    closest = _select_closest(hit_mask, depth)
    return _update_best(carry, closest, offset), None


def _select_closest(hit_mask, depth):
    best = jp.argmin(depth, axis=0).astype(jp.int32)
    idx = jp.expand_dims(best, 0)
    take = lambda x: jp.take_along_axis(x, idx, 0)[0]
    return take(hit_mask), take(depth), best


def _update_best(carry, closest, offset):
    mask, depth, face_idx = carry
    c_mask, c_depth, c_local = closest
    closer = c_depth < depth
    new_mask = jp.where(closer, c_mask, mask)
    new_depth = jp.where(closer, c_depth, depth)
    new_idx = jp.where(closer, offset + c_local, face_idx)
    return new_mask, new_depth, new_idx


def intersect_closest(vertices, hit_faces, rays, hit_mask):
    points_A, points_B, points_C = extract_points(vertices, hit_faces)
    edges = points_C - points_A, points_B - points_A, points_A
    depth, u, v = intersect_edges(*edges, *rays)
    depth = jp.where(hit_mask, depth, FARAWAY)
    u = jp.where(hit_mask, u, 0.0)
    v = jp.where(hit_mask, v, 0.0)
    return depth, u, v


def intersect_triangles(triangles, face_mask, rays, face_chunk_size):
    args = triangles.vertices, triangles.faces, face_mask, rays
    args = args + (face_chunk_size,)
    hit_mask, depth, u, v, face_index = intersect_masked(*args)
    ray_origins, ray_directions = rays
    points = ray_origins + jp.expand_dims(depth, -1) * ray_directions
    normal_args = triangles.corner_normals, face_index, u, v
    normals = paz.graphics.mesh.interpolate_corner_normals(*normal_args)
    return hit_mask, depth, points, normals, -ray_directions, face_index, u, v


def intersect_mesh(mesh, ray_origins, ray_directions, face_chunk_size=1024):
    world_to_shape = jp.linalg.inv(mesh.transform)
    args = (world_to_shape, ray_origins, ray_directions)
    rays = paz.algebra.transform_rays(*args)
    args = mesh.vertices, mesh.faces, rays, face_chunk_size
    return intersect_chunked(*args)
