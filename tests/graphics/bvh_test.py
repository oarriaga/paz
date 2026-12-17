import jax
import jax.numpy as jp
import numpy as np
import pytest

from paz.graphics import bvh
from paz.graphics.constants import FARAWAY


def build_boxes(num_boxes, seed=0):
    key_A, key_B = jax.random.split(jax.random.PRNGKey(seed))
    lower = jax.random.uniform(key_A, (num_boxes, 3), minval=-1.0)
    sizes = jax.random.uniform(key_B, (num_boxes, 3), maxval=0.2)
    return lower, lower + sizes


def walk_hit_links(tree):
    node, visited = 0, []
    while node != bvh.NO_NODE:
        visited.append(node)
        node = int(tree.hit_next[node])
    return np.array(visited)


def collect_leaves(tree, node):
    num_internal = len(tree.leaf_primitives) - 1
    stop, leaves = int(tree.miss_next[node]), []
    while node != stop:
        if node >= num_internal:
            leaves.append(node - num_internal)
        node = int(tree.hit_next[node])
    return np.array(leaves)


def compute_box_depths(boxes, origin, direction):
    # Depth at which the ray enters each primitive box, as a stand-in
    # primitive for testing the search.
    lower, upper = boxes
    inverse = 1.0 / direction
    depths_A = (lower - origin) * inverse
    depths_B = (upper - origin) * inverse
    enter = jp.max(jp.minimum(depths_A, depths_B), axis=1)
    leave = jp.min(jp.maximum(depths_A, depths_B), axis=1)
    is_hit = jp.logical_and(enter <= leave, enter > 0.0)
    return jp.where(is_hit, enter, FARAWAY)


def find_closest(lower, upper, origins, directions, max_leaf_size):
    tree = bvh.build(lower, upper, max_leaf_size)
    leaf_data = bvh.gather_leaves(tree, (lower, upper))
    args = tree, compute_box_depths, leaf_data, (origins, directions)
    return bvh.find_closest(*args), tree


def find_closest_brute_force(lower, upper, origins, directions):
    compute_depths = jax.vmap(compute_box_depths, (None, 0, 0))
    depths = compute_depths((lower, upper), origins, directions)
    return jp.min(depths, axis=1) < FARAWAY, jp.argmin(depths, axis=1)


def build_rays(num_rays, seed=1):
    key_A, key_B = jax.random.split(jax.random.PRNGKey(seed))
    origins = jax.random.uniform(key_A, (num_rays, 3), minval=-3.0, maxval=3.0)
    targets = jax.random.uniform(key_B, (num_rays, 3), minval=-1.0)
    directions = targets - origins
    norms = jp.linalg.norm(directions, axis=1, keepdims=True)
    return origins, directions / norms


@pytest.mark.parametrize("max_leaf_size", [1, 3, 8])
@pytest.mark.parametrize("num_boxes", [2, 5, 64, 1000])
def test_every_primitive_is_in_one_leaf(num_boxes, max_leaf_size):
    lower, upper = build_boxes(num_boxes)
    tree = bvh.build(lower, upper, max_leaf_size)
    primitives = np.unique(np.array(tree.leaf_primitives))
    assert np.array_equal(primitives, np.arange(num_boxes))
    num_slots = tree.leaf_primitives.size
    assert num_slots - num_boxes < max_leaf_size


@pytest.mark.parametrize("max_leaf_size", [1, 4])
@pytest.mark.parametrize("num_boxes", [1, 2, 3, 100, 1000])
def test_hit_links_visit_every_node_once(num_boxes, max_leaf_size):
    tree = bvh.build(*build_boxes(num_boxes), max_leaf_size)
    visited = walk_hit_links(tree)
    assert np.array_equal(np.sort(visited), np.arange(len(tree.lower)))


@pytest.mark.parametrize("max_leaf_size", [1, 4])
def test_node_boxes_bound_their_primitives(max_leaf_size):
    lower, upper = build_boxes(300)
    tree = bvh.build(lower, upper, max_leaf_size)
    for node in range(len(tree.lower)):
        leaves = collect_leaves(tree, node)
        primitives = np.array(tree.leaf_primitives)[leaves].reshape(-1)
        assert jp.all(tree.lower[node] <= lower[primitives])
        assert jp.all(tree.upper[node] >= upper[primitives])


def test_leaf_escape_is_miss_link():
    tree = bvh.build(*build_boxes(50), 2)
    num_internal = len(tree.leaf_primitives) - 1
    leaf_hits = tree.hit_next[num_internal:]
    assert jp.array_equal(leaf_hits, tree.miss_next[num_internal:])


def test_build_handles_identical_boxes():
    lower = jp.zeros((33, 3))
    tree = bvh.build(lower, lower + 1.0, 2)
    visited = walk_hit_links(tree)
    assert np.array_equal(np.sort(visited), np.arange(len(tree.lower)))


def test_build_with_leaf_larger_than_primitives():
    tree = bvh.build(*build_boxes(5), 16)
    assert tree.leaf_primitives.shape == (1, 16)
    assert int(tree.hit_next[0]) == bvh.NO_NODE


def test_build_is_jit_compatible():
    lower, upper = build_boxes(100)
    build = jax.jit(bvh.build, static_argnums=2)
    tree, expected = build(lower, upper, 4), bvh.build(lower, upper, 4)
    assert jp.array_equal(tree.hit_next, expected.hit_next)
    assert jp.array_equal(tree.miss_next, expected.miss_next)


@pytest.mark.parametrize("max_leaf_size", [1, 4, 16])
@pytest.mark.parametrize("num_boxes", [1, 10, 500])
@pytest.mark.parametrize("num_rays", [400, 5000])
def test_find_closest_matches_brute_force(num_rays, num_boxes, max_leaf_size):
    lower, upper = build_boxes(num_boxes)
    rays = build_rays(num_rays)
    search, tree = find_closest(lower, upper, *rays, max_leaf_size)
    hit_mask, indices, num_steps = search
    expected = find_closest_brute_force(lower, upper, *rays)
    assert jp.array_equal(hit_mask, expected[0])
    assert jp.array_equal(indices[hit_mask], expected[1][hit_mask])
    assert jp.all(num_steps <= len(tree.lower))


def test_find_closest_prefers_lowest_index_on_ties():
    lower = jp.tile(jp.array([[-1.0, -1.0, 2.0]]), (9, 1))
    origins, directions = jp.zeros((1, 3)), jp.array([[0.0, 0.0, 1.0]])
    search, _ = find_closest(lower, lower + 2.0, origins, directions, 2)
    assert bool(search[0][0])
    assert int(search[1][0]) == 0


def test_find_closest_handles_axis_aligned_rays():
    lower, upper = build_boxes(200)
    origins = jp.array([[0.0, 0.0, -5.0], [0.0, 5.0, 0.0], [-5.0, 0.0, 0.0]])
    directions = jp.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    negative_zeros = jp.where(directions == 0.0, -0.0, directions)
    directions = jp.concatenate([directions, negative_zeros])
    origins = jp.concatenate([origins, origins])
    search, _ = find_closest(lower, upper, origins, directions, 4)
    expected = find_closest_brute_force(lower, upper, origins, directions)
    assert jp.array_equal(search[0], expected[0])
    assert jp.array_equal(search[1][search[0]], expected[1][expected[0]])


def test_find_closest_reports_all_misses():
    lower, upper = build_boxes(50)
    origins = jp.full((8, 3), 10.0)
    directions = jp.tile(jp.array([[1.0, 0.0, 0.0]]), (8, 1))
    search, _ = find_closest(lower, upper, origins, directions, 4)
    assert not jp.any(search[0])
    assert jp.all(search[1] == 0)


def test_find_closest_is_jit_compatible():
    lower, upper = build_boxes(300)
    rays = build_rays(2000)
    search = jax.jit(find_closest, static_argnums=4)
    expected = find_closest(lower, upper, *rays, 4)[0]
    for actual, wanted in zip(search(lower, upper, *rays, 4)[0], expected):
        assert jp.array_equal(actual, wanted)


def compute_depths_with_unbounded(boxes, origin, direction):
    # A primitive with an infinite box is hit by every ray at depth 2.
    depths = compute_box_depths(boxes, origin, direction)
    return jp.where(jp.isinf(boxes[0][:, 0]), 2.0, depths)


def test_find_closest_tests_unbounded_boxes():
    lower, upper = build_boxes(40, 3)
    rays = build_rays(500, 4)
    is_hit, index = find_closest_brute_force(lower, upper, *rays)
    compute_depths = jax.vmap(compute_box_depths, (None, 0, 0))
    depths = jp.min(compute_depths((lower, upper), *rays), axis=1)
    unbounded = jp.full((1, 3), jp.inf)
    lower = jp.concatenate([lower, -unbounded])
    upper = jp.concatenate([upper, unbounded])
    tree = bvh.build(lower, upper, 2)
    leaf_data = bvh.gather_leaves(tree, (lower, upper))
    search_args = tree, compute_depths_with_unbounded, leaf_data, rays
    actual_hit, actual_index, _ = bvh.find_closest(*search_args)
    assert jp.any(depths < 2.0) and jp.any(depths > 2.0)
    assert jp.all(actual_hit)
    assert jp.array_equal(actual_index, jp.where(depths < 2.0, index, 40))
    finite_upper = jp.where(jp.isfinite(tree.upper), tree.upper, 0.0)
    assert jp.max(finite_upper) < jp.max(upper[:40]) + 1e-3
