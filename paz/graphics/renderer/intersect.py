from collections import namedtuple

import jax
import jax.numpy as jp

import paz

from paz.graphics.composite import find_closest_intersection_args, take_closest
from paz.graphics.types import Surfaces

TRIANGLE_HIT_NAMES = "hit_mask depth points normals eyes albedo primitive "
TRIANGLE_HIT_NAMES += "face_index"
TriangleHit = namedtuple("TriangleHit", TRIANGLE_HIT_NAMES.split())
SHAPE_FIELDS = ["transform", "type"]


def find_closest_hit(compiled, rays, triangle_hit, trace_shapes):
    rows, indices = [], []
    if len(compiled.shapes) > 0:
        shape_hit = trace_shapes(rays)
        rows.append(build_shape_row(shape_hit))
        indices.append(shape_hit.primitive_index)
    if triangle_hit is not None:
        rows.append(build_triangle_row(triangle_hit))
        num_rays = len(triangle_hit.depth)
        indices.append(jp.full(num_rays, len(compiled.shapes)))
    joined = tuple(jp.concatenate(fields, axis=0) for fields in zip(*rows))
    hit_masks, depths, points, normals, eyes, is_inside = joined
    surfaces = Surfaces(points, normals, eyes)
    closest = find_closest(hit_masks, depths, surfaces, is_inside)
    primitive_index = take_closest(jp.stack(indices), closest.primitive_index)
    return closest._replace(primitive_index=primitive_index)


def build_shape_row(shape_hit):
    fields = shape_hit[:-1]
    return tuple(jp.expand_dims(field, 0) for field in fields)


def intersect_shape_rows(compiled, rays):
    rows = intersect_shapes(compiled.shapes, rays, compiled.mask)
    hit_masks, depths, points, normals, eyes, is_inside = rows
    surfaces = Surfaces(points, normals, eyes)
    return find_closest(hit_masks, depths, surfaces, is_inside)


def intersect_shape_tree(compiled, rays, tree):
    fields = paz.graphics.shapes.field_merge(compiled.shapes, SHAPE_FIELDS)
    world_to_shapes = jp.linalg.inv(fields.transform)
    shape_data = world_to_shapes, fields.type, compiled.mask
    leaf_data = paz.graphics.bvh.gather_leaves(tree, shape_data)
    search_args = tree, compute_leaf_depths, leaf_data, rays
    is_found, index, _ = paz.graphics.bvh.find_closest(*search_args)
    closest = world_to_shapes[index], fields.type[index]
    hit_mask, *fields = jax.vmap(intersect_one_ray)(*closest, *rays)
    hit_mask = jp.logical_and(is_found, hit_mask)
    return paz.graphics.Hit(hit_mask, *fields, index)


def compute_leaf_depths(leaf_data, origin, direction):
    world_to_shapes, types, mask = leaf_data
    shape_data = world_to_shapes, types
    compute_depths = paz.graphics.shapes.compute_leaf_depths
    depths = compute_depths(shape_data, origin, direction)
    return jp.where(mask, depths, paz.graphics.FARAWAY)


def intersect_one_ray(world_to_shape, type, origin, direction):
    rays = jp.expand_dims(origin, 0), jp.expand_dims(direction, 0)
    intersect = paz.graphics.shapes.intersect_inverted
    result = intersect(world_to_shape, type, *rays)
    return tuple(field[0] for field in result)


def build_shape_tree(shapes, max_leaf_size):
    fields = paz.graphics.shapes.field_merge(shapes, SHAPE_FIELDS)
    bounds = paz.graphics.shapes.compute_bounds(*fields)
    return paz.graphics.bvh.build(*bounds, max_leaf_size)


def intersect_shapes(shapes, rays, mask):
    merged = paz.graphics.shapes.field_merge(shapes, SHAPE_FIELDS)
    intersect_fun = paz.lock(paz.graphics.shapes.intersect, *rays)
    hit_masks, *fields = jax.vmap(intersect_fun)(merged)
    hit_masks = jp.where(jp.expand_dims(mask, 1), hit_masks, False)
    return hit_masks, *fields


def build_triangle_row(triangle_hit):
    depth = jp.expand_dims(triangle_hit.depth, -1)
    normals, eyes = triangle_hit.normals, triangle_hit.eyes
    is_inside = paz.algebra.dot(normals, eyes) < 0.0
    fields = triangle_hit.hit_mask, depth, triangle_hit.points
    fields += normals, eyes, is_inside
    return tuple(jp.expand_dims(field, 0) for field in fields)


def find_closest(hit_masks, depths, surfaces, is_inside):
    indices = find_closest_intersection_args(hit_masks, depths)
    fields = hit_masks, depths, *surfaces, is_inside
    closest = tuple(take_closest(field, indices) for field in fields)
    return paz.graphics.Hit(*closest, indices)


def compute_triangle_hit(compiled, rays, trace_faces):
    if compiled.triangles is None:
        triangle_hit = None
    else:
        triangle_hit = build_triangle_hit(compiled, rays, trace_faces)
    return triangle_hit


def build_triangle_hit(compiled, rays, trace_faces):
    triangles = compiled.triangles
    face_mask = compiled.triangle_mask[triangles.primitive_index]
    args = triangles, face_mask, rays, trace_faces
    result = paz.graphics.mesh.intersect_triangles(*args)
    hit_mask, depth, points, normals, eyes, face_index, u, v = result
    primitive = triangles.primitive_index[face_index]
    albedo_args = triangles, face_index, u, v
    albedo = paz.graphics.albedo.compute_triangle_albedo(*albedo_args)
    args = hit_mask, depth, points, normals, eyes, albedo, primitive
    return TriangleHit(*args, face_index)


def intersect_shadow_groups(shapes, origins, directions):
    intersect_all = paz.graphics.shapes.intersect_all
    intersect_group = jax.vmap(paz.lock(intersect_all, origins, directions))
    rows = []
    for group, start_arg, final_arg in iterate_shape_groups(shapes):
        indices = jp.arange(start_arg, final_arg)
        rows.append((*intersect_group(group), indices))
    return tuple(jp.concatenate(fields, axis=0) for fields in zip(*rows))


def iterate_shape_groups(shapes):
    start_arg = 0
    for group in paz.graphics.shapes.group_by_pattern_size(shapes).values():
        final_arg = start_arg + len(group)
        yield paz.graphics.shapes.merge(*group), start_arg, final_arg
        start_arg = final_arg
