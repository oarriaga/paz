from collections import namedtuple

import jax
import jax.numpy as jp

import paz

from paz.graphics.composite import compute_scene_hit_mask
from paz.graphics.geometry import transform_rays
from paz.graphics.renderer.intersect import (
    SHAPE_FIELDS,
    intersect_shadow_groups,
)

SHADOW_ORIGIN_EPSILON = 1e-5
SHADOW_SELF_HIT_EPSILON = 1e-5
# A shadow ray leaving a mesh surface can still re-hit its own triangle at
# a grazing angle, beyond the distance where float error explains it, so
# the receiving face is rejected by identity as shapes already are.
TRIANGLE_SELF_HIT_EPSILON = 1e-3
NO_SHAPE = -1
NO_FACE = -1

RECEIVER_NAMES = ["points", "normals", "indices", "faces"]
Receiver = namedtuple("Receiver", RECEIVER_NAMES)


def build_shape_receiver(closest, indices):
    faces = jp.full(len(closest.point), NO_FACE, dtype=jp.int32)
    return Receiver(closest.point, closest.normal, indices, faces)


def build_triangle_receiver(triangle_hit):
    indices = jp.full(len(triangle_hit.points), NO_SHAPE)
    args = triangle_hit.points, triangle_hit.normals, indices
    return Receiver(*args, triangle_hit.face_index)


def compute_occlusion(compiled, receiver, light, tracers):
    directions, distance = compute_light_directions(light, receiver.points)
    origins = compute_shadow_ray_origins(receiver.points, receiver.normals)
    rows = []
    if len(compiled.shapes) > 0:
        rows.append(tracers.shape_blockers(receiver, origins, directions))
    if compiled.triangles is not None:
        blocker_args = compiled, receiver, (origins, directions)
        blocker_args += (tracers.faces,)
        rows.append(compute_triangle_blockers(*blocker_args))
    masks = jp.concatenate([row[0] for row in rows], axis=0)
    depths = jp.concatenate([row[1] for row in rows], axis=0)
    return compute_occlusion_mask(masks, depths, distance)


def compute_light_directions(light, points):
    vector = light.position - points
    norm = paz.algebra.compute_norms(vector, 1)
    return vector / norm, jp.squeeze(norm, axis=1)


def compute_shape_blockers(compiled, receiver, origins, directions):
    shadow_args = compiled.shapes, origins, directions
    intersections = intersect_shadow_groups(*shadow_args)
    hit_masks, depths, _, _, _, casters = intersections
    masks = resolve_shadow_masks(compiled, hit_masks)
    depth_args = masks, depths, casters, receiver.indices
    depth_args += receiver.normals, directions
    return select_shadow_depths(*depth_args)


def compute_shape_tree_blockers(compiled, receiver, origins, directions, tree):
    fields = paz.graphics.shapes.field_merge(compiled.shapes, SHAPE_FIELDS)
    world_to_shapes = jp.linalg.inv(fields.transform)
    casters = jp.arange(len(compiled.shapes))
    shape_data = world_to_shapes, fields.type
    shape_data += compute_casting_shapes(compiled), casters
    leaf_data = paz.graphics.bvh.gather_leaves(tree, shape_data)
    rays = origins, directions, receiver.indices, receiver.normals
    search_args = tree, compute_leaf_blocker_depths, leaf_data, rays
    is_found, index, _ = paz.graphics.bvh.find_closest(*search_args)
    blockers = jax.tree.map(lambda values: values[index], shape_data)
    depth = jax.vmap(compute_blocker_depth)(*blockers, *rays)
    return jp.expand_dims(is_found, 0), jp.expand_dims(depth, 0)


def compute_leaf_blocker_depths(leaf_data, *ray):
    return jax.vmap(paz.lock(compute_blocker_depth, *ray))(*leaf_data)


def compute_blocker_depth(world_to_shape, type, is_casting, caster, *ray):
    origin, direction, receiver, normal = jax.tree.map(expand_ray, ray)
    rays_shape = transform_rays(world_to_shape, origin, direction)
    cases = paz.graphics.shapes.intersection_cases
    hit_mask, depths, _ = jax.lax.switch(type, cases, *rays_shape)
    hit_mask = jp.logical_and(hit_mask, is_casting)
    shape_args = hit_mask[None], depths[None], caster[None]
    depth_args = *shape_args, receiver, normal, direction
    return select_shadow_depths(*depth_args)[1][0, 0]


def expand_ray(values):
    return jp.expand_dims(values, 0)


def compute_triangle_blockers(compiled, receiver, rays, trace_faces):
    face_mask = compute_casting_faces(compiled)
    hit_mask, depth, _, _, face_index = trace_faces(face_mask, rays)
    hit_mask = jp.logical_and(hit_mask, face_index != receiver.faces)
    hit_mask = jp.logical_and(hit_mask, depth > TRIANGLE_SELF_HIT_EPSILON)
    depth = jp.where(hit_mask, depth, paz.graphics.FARAWAY)
    return jp.expand_dims(hit_mask, 0), jp.expand_dims(depth, 0)


def compute_casting_faces(compiled):
    if compiled.triangle_shadow_mask is None:
        casting = compiled.triangle_mask
    else:
        shadow_mask = compiled.triangle_shadow_mask
        casting = jp.logical_and(compiled.triangle_mask, shadow_mask)
    return casting[compiled.triangles.primitive_index]


def compute_shadow_ray_origins(points, normals):
    over_point, _ = compute_surface_points(points, normals)
    return over_point


def compute_surface_points(point, normal):
    over_point = point + normal * SHADOW_ORIGIN_EPSILON
    under_point = point - normal * SHADOW_ORIGIN_EPSILON
    return over_point, under_point


def resolve_shadow_masks(compiled, hit_masks):
    is_casting = jp.expand_dims(compute_casting_shapes(compiled), 1)
    return jp.where(is_casting, hit_masks, False)


def compute_casting_shapes(compiled):
    is_transparent = compute_transparencies(compiled.shapes) > 0.0
    is_opaque = jp.logical_and(compiled.mask, ~is_transparent)
    if compiled.shadow_mask is None:
        casting = is_opaque
    else:
        casting = jp.logical_and(is_opaque, compiled.shadow_mask)
    return casting


def compute_transparencies(shapes):
    return jp.array([shape.material.transparency for shape in shapes])


def select_shadow_depths(
    hit_masks, depths, casters, receivers, normals, directions
):
    same_shape = casters[:, None] == receivers[None, :]
    front_args = same_shape, normals, directions
    front_side_hits = compute_front_side_shadow_mask(*front_args)
    root_args = hit_masks, depths, same_shape, front_side_hits
    valid_roots = compute_valid_roots(*root_args)
    depths = jp.where(valid_roots, depths, paz.graphics.FARAWAY)
    return jp.any(valid_roots, axis=1), jp.min(depths, axis=1)


def compute_front_side_shadow_mask(same_shape, normals, directions):
    front_side = paz.algebra.dot(normals, directions) >= 0.0
    return jp.logical_and(same_shape, front_side[None, :])


def compute_valid_roots(hit_masks, depths, same_shape, front_side_hits):
    thresholds = compute_shadow_depth_thresholds(same_shape)
    valid_roots = depths > thresholds[:, None, :]
    valid_roots = jp.logical_and(valid_roots, depths < paz.graphics.FARAWAY)
    valid_roots = jp.logical_and(jp.expand_dims(hit_masks, 1), valid_roots)
    return jp.logical_and(valid_roots, ~front_side_hits[:, None, :])


def compute_shadow_depth_thresholds(same_shape):
    return jp.where(same_shape, SHADOW_SELF_HIT_EPSILON, paz.graphics.EPSILON)


def compute_occlusion_mask(hit_masks, depths, light_lengths):
    closest_depths = jp.where(hit_masks, depths, paz.graphics.FARAWAY)
    closest_depths = jp.min(closest_depths, axis=0)
    scene_hit_mask = compute_scene_hit_mask(hit_masks)
    blockers = closest_depths <= light_lengths
    blocker_mask = jp.logical_and(scene_hit_mask, blockers)
    return jp.where(blocker_mask, 1.0, 0.0)
