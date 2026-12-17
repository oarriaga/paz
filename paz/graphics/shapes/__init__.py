from collections import namedtuple
from collections import defaultdict
import jax
import paz
import jax.numpy as jp
from paz.backend.algebra import transform_points
from paz.graphics.geometry import transform_rays, compute_points3D

from .sphere import intersect_canonical_sphere
from .cube import intersect_canonical_cube
from .cylinder import intersect_canonical_cylinder
from .cone import intersect_canonical_cone
from .plane import intersect_canonical_plane

from .sphere import compute_canonical_normals_sphere
from .cube import compute_canonical_normals_cube
from .cylinder import compute_canonical_normals_cylinder
from .cone import compute_canonical_normals_cone
from .plane import compute_canonical_normals_plane

from ..constants import EPSILON


intersection_cases = [
    intersect_canonical_sphere,
    intersect_canonical_cube,
    intersect_canonical_cylinder,
    intersect_canonical_cone,
    intersect_canonical_plane,
]

normal_cases = [
    lambda points, depths: compute_canonical_normals_sphere(points),
    lambda points, depths: compute_canonical_normals_cube(points),
    compute_canonical_normals_cylinder,
    compute_canonical_normals_cone,
    lambda points, depths: compute_canonical_normals_plane(points),
]


def field_merge(list_of_shapes, fields):
    ShapeSubset = namedtuple("FieldMerge", fields)
    merged_data = {}
    for field in fields:
        values = [getattr(shape, field) for shape in list_of_shapes]
        merged_data[field] = jp.stack(values)
    return ShapeSubset(**merged_data)


def _merge(*leafs):
    concatenated_leafs = []
    for leaf in leafs:
        concatenated_leafs.append(leaf)
    return jp.array(concatenated_leafs)


def merge(*shapes):
    return jax.tree.map(_merge, *shapes)


def _expand_leafs(leaf):
    return jp.expand_dims(jp.array(leaf), 0)


def expand(shape):
    return jax.tree.map(_expand_leafs, shape)


def get_num_shapes(shapes):
    """Computes the number of shapes from a merged or expanded Shape PyTree."""
    return shapes.transform.shape[0]


def _append(leaf_A, leaf_B):
    leaf_B = jp.expand_dims(leaf_B, axis=0)
    return jp.concatenate([leaf_A, leaf_B], axis=0)


def append(shapes, shape):
    return jax.tree.map(_append, shapes, shape)


def _concatenate(*leaves):
    return jp.concatenate(list(leaves), axis=0)


def concatenate(*batched_shapes):
    return jax.tree.map(_concatenate, *batched_shapes)


def split(shape):
    """Splits a batched Shape object into a list of N shapes with batch 1."""
    num = shape.transform.shape[0]
    return [jax.tree.map(lambda x: x[i : (i + 1)], shape) for i in range(num)]


def intersect(shape, ray_origins, ray_directions):
    world_to_shape = jp.linalg.inv(shape.transform)
    args = world_to_shape, shape.type, ray_origins, ray_directions
    return intersect_inverted(*args)


def intersect_inverted(world_to_shape, type, ray_origins, ray_directions):
    rays_shape = transform_rays(world_to_shape, ray_origins, ray_directions)
    intersections = jax.lax.switch(type, intersection_cases, *rays_shape)
    hit_mask, sorted_depths, depth = intersections
    world_points = compute_points3D(ray_origins, ray_directions, depth)
    shape_points = transform_points(world_to_shape, world_points)
    normal_args = shape_points, sorted_depths
    shape_normals = jax.lax.switch(type, normal_cases, *normal_args)
    world_normals = transform_points(world_to_shape.T, shape_normals)
    world_normals = paz.algebra.normalize(world_normals)
    eyes = compute_eyes(ray_directions)
    world_normals, is_inside = invert_inside_normals(eyes, world_normals)
    return hit_mask, depth, world_points, world_normals, eyes, is_inside


def intersect_all(shape, ray_origins, ray_directions):
    world_to_shape = jp.linalg.inv(shape.transform)
    rays_shape = transform_rays(world_to_shape, ray_origins, ray_directions)
    intersections = jax.lax.switch(shape.type, intersection_cases, *rays_shape)
    hit_mask, depths, depth = intersections
    world_points = compute_points3D(ray_origins, ray_directions, depth)
    shape_points = transform_points(world_to_shape, world_points)
    shape_normals = jax.lax.switch(shape.type, normal_cases, shape_points, depths)
    world_normals = transform_points(world_to_shape.T, shape_normals)
    world_normals = paz.algebra.normalize(world_normals)
    eyes = compute_eyes(ray_directions)
    world_normals, _ = invert_inside_normals(eyes, world_normals)
    return hit_mask, depths, world_points, world_normals, eyes


def compute_bounds(transforms, types):
    """Computes world boxes that bound shapes with the given transforms.

    Every shape but the plane lies inside the canonical cube, so the box
    of the transformed cube bounds it. A plane is unbounded and gets an
    infinite box.

    # Arguments
    - `transforms`: Array of shape `(num_shapes, 4, 4)`.
    - `types`: Int array of shape `(num_shapes,)`.

    # Returns
    Tuple `(lower, upper)` with shape `(num_shapes, 3)` each.
    """
    centers = transforms[:, :3, 3]
    extents = jp.sum(jp.abs(transforms[:, :3, :3]), axis=2)
    is_plane = jp.expand_dims(types == paz.graphics.PLANE, 1)
    extents = jp.where(is_plane, jp.inf, extents)
    return centers - extents, centers + extents


def find_closest(transforms, types, rays, tree):
    """Finds the closest shape hit by each ray using a tree.

    # Arguments
    - `transforms`: Array of shape `(num_shapes, 4, 4)`.
    - `types`: Int array of shape `(num_shapes,)`.
    - `rays`: Tuple `(origins, directions)` of shape `(num_rays, 3)` each.
    - `tree`: `paz.graphics.bvh.Tree` built from `compute_bounds`.

    # Returns
    Tuple `(hit_mask, depth, shape_index)` with shape `(num_rays,)` each.
    The depth is differentiable; the selection of the shape is not.
    """
    world_to_shapes = jp.linalg.inv(transforms)
    shape_data = world_to_shapes, types
    leaf_data = paz.graphics.bvh.gather_leaves(tree, shape_data)
    search_args = tree, compute_leaf_depths, leaf_data, rays
    hit_mask, index, _ = paz.graphics.bvh.find_closest(*search_args)
    closest = world_to_shapes[index], types[index]
    depth = jax.vmap(compute_depth)(*closest, *rays)
    return hit_mask, jp.where(hit_mask, depth, paz.graphics.FARAWAY), index


def compute_leaf_depths(leaf_data, origin, direction):
    return jax.vmap(paz.lock(compute_depth, origin, direction))(*leaf_data)


def compute_depth(world_to_shape, type, origin, direction):
    rays = jp.expand_dims(origin, 0), jp.expand_dims(direction, 0)
    rays_shape = transform_rays(world_to_shape, *rays)
    _, _, depth = jax.lax.switch(type, intersection_cases, *rays_shape)
    return depth[0, 0]


def compute_eyes(ray_directions):
    eyes = -ray_directions
    return eyes


def invert_inside_normals(eyes, normals):
    is_inside = paz.algebra.dot(normals, eyes) < 0
    normals = jp.where(jp.expand_dims(is_inside, 1), -normals, normals)
    return normals, is_inside


def group_by_pattern_size(shapes_list):
    """Groups a list of Shape objects by the size of their pattern's image."""
    grouped_shapes = defaultdict(list)
    for shape in shapes_list:
        image_size_key = shape.pattern.image.shape[:2]
        grouped_shapes[image_size_key].append(shape)
    return dict(grouped_shapes)


def pad_depths(depths, hit_mask, num_pad_rows):
    hit_mask = jp.expand_dims(hit_mask, axis=0)  # (2, N)
    depths = jp.where(hit_mask, depths, paz.graphics.FARAWAY)
    if num_pad_rows != 0:
        mask_shape = (num_pad_rows, depths.shape[1])
        mask = jp.full(mask_shape, paz.graphics.FARAWAY)
        depths = jp.vstack([depths, mask])
    return depths
