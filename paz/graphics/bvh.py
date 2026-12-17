from collections import namedtuple

import jax
import jax.numpy as jp

import paz
from paz.graphics.constants import FARAWAY

NO_NODE = -1

TREE_NAMES = "lower upper hit_next miss_next leaf_primitives"
Tree = namedtuple("Tree", TREE_NAMES.split())


def build(lower, upper, max_leaf_size):
    """Builds a linear bounding volume hierarchy over primitive boxes.

    Primitives are sorted along a Morton curve and split into leaves of
    `max_leaf_size` consecutive primitives. The binary tree over the leaves
    follows Karras 2012 and is stored for stackless traversal: a ray moves
    to `hit_next` when it intersects the box of a node and to `miss_next`
    when it does not. Internal nodes come first, leaves after them, and
    the root is node 0.

    # Arguments
    - `lower`: Array of shape `(num_primitives, 3)` with box minima.
    - `upper`: Array of shape `(num_primitives, 3)` with box maxima. An
      unbounded primitive takes `-inf` and `inf`.
    - `max_leaf_size`: Int. Number of primitives per leaf.

    # Returns
    `Tree` with `lower` and `upper` of shape `(num_nodes, 3)`, `hit_next`
    and `miss_next` of shape `(num_nodes,)` and `leaf_primitives` of shape
    `(num_leaves, max_leaf_size)` holding primitive indices.
    """
    lower, upper = jax.lax.stop_gradient(pad_boxes(lower, upper))
    codes = compute_morton_codes(0.5 * (lower + upper))
    order = jp.argsort(codes, stable=True).astype(jp.int32)
    leaf_primitives = split_leaves(order, max_leaf_size)
    leaf_lower = jp.min(lower[leaf_primitives], axis=1)
    leaf_upper = jp.max(upper[leaf_primitives], axis=1)
    keys = codes[leaf_primitives[:, 0]]
    if len(keys) == 1:
        links = jp.full((1,), NO_NODE), jp.full((1,), NO_NODE)
        tree = Tree(leaf_lower, leaf_upper, *links, leaf_primitives)
    else:
        tree = link_leaves(keys, leaf_lower, leaf_upper, leaf_primitives)
    return tree


def pad_boxes(lower, upper):
    # Slab tests round, so boxes grow by a margin that keeps them
    # conservative for hits lying exactly on a box face.
    maximum = jp.max(jp.where(jp.isfinite(upper), upper, -jp.inf), axis=0)
    minimum = jp.min(jp.where(jp.isfinite(lower), lower, jp.inf), axis=0)
    extent = jp.max(maximum - minimum)
    margin = 1e-5 * jp.maximum(extent, 0.0) + 1e-7
    return lower - margin, upper + margin


def compute_morton_codes(centers):
    # An unbounded box has no center and is placed amid the bounded ones.
    middle = jp.nan_to_num(jp.nanmean(centers, axis=0))
    centers = jp.where(jp.isnan(centers), middle, centers)
    minimum = jp.min(centers, axis=0)
    extent = jp.maximum(jp.max(jp.max(centers, axis=0) - minimum), 1e-12)
    cells = jp.clip(1024.0 * (centers - minimum) / extent, 0.0, 1023.0)
    x, y, z = spread_bits(cells.astype(jp.uint32)).T
    return (x << 2) | (y << 1) | z


def spread_bits(x):
    x = (x * jp.uint32(0x00010001)) & jp.uint32(0xFF0000FF)
    x = (x * jp.uint32(0x00000101)) & jp.uint32(0x0F00F00F)
    x = (x * jp.uint32(0x00000011)) & jp.uint32(0xC30C30C3)
    return (x * jp.uint32(0x00000005)) & jp.uint32(0x49249249)


def split_leaves(order, max_leaf_size):
    num_leaves = -(-len(order) // max_leaf_size)
    num_padded = num_leaves * max_leaf_size - len(order)
    padding = jp.repeat(order[-1:], num_padded)
    padded = jp.concatenate([order, padding])
    return padded.reshape(num_leaves, max_leaf_size)


def link_leaves(keys, leaf_lower, leaf_upper, leaf_primitives):
    num_leaves = len(keys)
    steps = build_search_steps(num_leaves)
    nodes = jp.arange(num_leaves - 1, dtype=jp.int32)
    first, last, split = jax.vmap(paz.lock(compute_range, keys, steps))(nodes)
    left = jp.where(first == split, split + num_leaves - 1, split)
    leaves = jp.arange(num_leaves, dtype=jp.int32)
    node_escapes = compute_escapes(last, keys)
    leaf_escapes = compute_escapes(leaves, keys)
    hit_next = jp.concatenate([left, leaf_escapes])
    miss_next = jp.concatenate([node_escapes, leaf_escapes])
    lower = reduce_ranges(leaf_lower, first, last, jp.minimum)
    upper = reduce_ranges(leaf_upper, first, last, jp.maximum)
    lower = jp.concatenate([lower, leaf_lower])
    upper = jp.concatenate([upper, leaf_upper])
    return Tree(lower, upper, hit_next, miss_next, leaf_primitives)


def build_search_steps(num_leaves):
    num_bits = (num_leaves - 1).bit_length()
    return tuple(2**bit for bit in reversed(range(num_bits)))


def compute_range(node, keys, steps):
    after = compute_prefix(node, node + 1, keys)
    before = compute_prefix(node, node - 1, keys)
    direction = jp.where(after > before, 1, -1)
    prefix = compute_prefix(node, node - direction, keys)
    length = search_length(node, direction, prefix, keys, steps)
    other = node + length * direction
    prefix = compute_prefix(node, other, keys)
    offset = search_length(node, direction, prefix, keys, steps)
    split = node + offset * direction + jp.minimum(direction, 0)
    return jp.minimum(node, other), jp.maximum(node, other), split


def search_length(node, direction, prefix, keys, steps):
    length = 0
    for step in steps:
        other = node + (length + step) * direction
        is_longer = compute_prefix(node, other, keys) > prefix
        length = jp.where(is_longer, length + step, length)
    return length


def compute_prefix(arg_A, arg_B, keys):
    # Equal Morton codes fall back to the leaf index, which keeps every
    # key unique as the tree construction requires.
    is_inside = (arg_B >= 0) & (arg_B < len(keys))
    arg_B = jp.clip(arg_B, 0, len(keys) - 1)
    key_A, key_B = keys[arg_A], keys[arg_B]
    key_bits = jax.lax.clz(key_A ^ key_B).astype(jp.int32)
    index_bits = 32 + jax.lax.clz(arg_A ^ arg_B)
    prefix = jp.where(key_A == key_B, index_bits, key_bits)
    return jp.where(is_inside, prefix, -1)


def compute_escapes(last, keys):
    num_leaves = len(keys)
    arg = jp.minimum(last + 1, num_leaves - 1)
    after = compute_prefix(arg, arg + 1, keys)
    before = compute_prefix(arg, arg - 1, keys)
    escape = jp.where(after > before, arg, arg + num_leaves - 1)
    return jp.where(last == num_leaves - 1, NO_NODE, escape)


def reduce_ranges(values, first, last, reduce):
    # A node covers consecutive leaves, so its box is a range reduction
    # answered from a table of power of two windows.
    table = build_range_table(values, reduce)
    level = 31 - jax.lax.clz(last - first + 1)
    final = last - (1 << level) + 1
    return reduce(table[level, first], table[level, final])


def build_range_table(values, reduce):
    table = [values]
    for level in range(len(values).bit_length() - 1):
        table.append(reduce(table[-1], shift_rows(table[-1], 2**level)))
    return jp.stack(table)


def shift_rows(values, shift):
    last = jp.repeat(values[-1:], shift, axis=0)
    return jp.concatenate([values[shift:], last])


def gather_leaves(tree, primitive_data):
    """Gathers per primitive arrays into `(num_leaves, max_leaf_size, ...)`."""
    take = lambda values: values[tree.leaf_primitives]
    return jax.tree.map(take, primitive_data)


def find_closest(tree, compute_depths, leaf_data, rays):
    """Finds the closest primitive hit by each ray.

    The search only selects a primitive and carries no gradients; callers
    recompute the intersection with the returned index to differentiate.
    Equal depths resolve to the lowest primitive index.

    # Arguments
    - `tree`: `Tree` from `build`.
    - `compute_depths`: Function taking the data of one leaf and the
      entries of one ray. It returns the hit depths with shape
      `(max_leaf_size,)`, using `FARAWAY` for a miss.
    - `leaf_data`: Primitive data from `gather_leaves`.
    - `rays`: Tuple of arrays with one row per ray. The first two are
      the origins and directions of shape `(num_rays, 3)`; any further
      ones are only passed on to `compute_depths`.

    # Returns
    Tuple `(hit_mask, indices, num_steps)` with shape `(num_rays,)` each.
    `num_steps` counts the visited nodes of every ray.
    """
    scene = jax.lax.stop_gradient((tree, leaf_data))
    rays = jax.lax.stop_gradient(tuple(rays))
    visit = jax.vmap(paz.lock(visit_node, *scene, compute_depths))
    state = initialize_search(rays[0])
    for num_active, num_remaining in build_search_stages(len(rays[0])):
        stage_args = state, rays, visit, num_active, num_remaining
        state = search_stage(*stage_args)
    _, depth, index, num_steps = state
    return depth < FARAWAY, index, num_steps


def initialize_search(origins):
    num_rays = len(origins)
    node = jp.zeros(num_rays, dtype=jp.int32)
    depth = jp.full(num_rays, FARAWAY, dtype=origins.dtype)
    return node, depth, node, node


def build_search_stages(num_rays):
    # Rays advance together, so a stage ends once a quarter of its rays
    # remain and the next one continues with only those.
    sizes = [num_rays]
    while sizes[-1] >= 1024:
        sizes.append(sizes[-1] // 4)
    return list(zip(sizes, sizes[1:] + [0]))


def search_stage(state, rays, visit, num_active, num_remaining):
    order = jp.argsort(state[0] == NO_NODE, stable=True)[:num_active]
    take = lambda values: values[order]
    stage_rays = jax.tree.map(take, rays)
    is_running = lambda stage: count_active(stage) > num_remaining
    step = lambda stage: visit(stage, stage_rays)
    stage = jax.lax.while_loop(is_running, step, jax.tree.map(take, state))
    put = lambda values, updates: values.at[order].set(updates)
    return jax.tree.map(put, state, stage)


def count_active(state):
    return jp.sum(state[0] != NO_NODE)


def visit_node(state, ray, tree, leaf_data, compute_depths):
    node, depth, index, num_steps = state
    origin, direction = ray[:2]
    is_active = node != NO_NODE
    box = tree.lower[node], tree.upper[node]
    is_hit = intersects_box(*box, origin, direction, depth)
    is_hit = jp.logical_and(is_hit, is_active)
    num_internal = len(tree.leaf_primitives) - 1
    leaf = jp.maximum(node - num_internal, 0)
    data = jax.tree.map(lambda values: values[leaf], leaf_data)
    depths = compute_depths(data, *ray)
    is_tested = jp.logical_and(is_hit, node >= num_internal)
    depths = jp.where(is_tested, depths, FARAWAY)
    primitives = tree.leaf_primitives[leaf]
    depth, index = select_closest(depth, index, depths, primitives)
    next_node = jp.where(is_hit, tree.hit_next[node], tree.miss_next[node])
    node = jp.where(is_active, next_node, NO_NODE)
    return node, depth, index, num_steps + is_active


def intersects_box(lower, upper, origin, direction, max_depth):
    # Every comparison is false for NaN, so a ray lying on a box face
    # counts as a hit.
    inverse = 1.0 / direction
    depths_A = (lower - origin) * inverse
    depths_B = (upper - origin) * inverse
    enter = jp.max(jp.minimum(depths_A, depths_B))
    leave = jp.min(jp.maximum(depths_A, depths_B)) * (1.0 + 1e-6)
    is_missed = jp.logical_or(enter > leave, leave < 0.0)
    is_missed = jp.logical_or(is_missed, enter > max_depth)
    return jp.logical_not(is_missed)


def select_closest(depth, index, depths, primitives):
    closest_depth = jp.min(depths)
    is_closest = depths == closest_depth
    closest = jp.min(jp.where(is_closest, primitives, jp.iinfo(jp.int32).max))
    is_lower = jp.logical_and(closest_depth == depth, closest < index)
    is_closer = jp.logical_or(closest_depth < depth, is_lower)
    depth = jp.where(is_closer, closest_depth, depth)
    return depth, jp.where(is_closer, closest, index)
