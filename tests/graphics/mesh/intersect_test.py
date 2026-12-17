import jax
import jax.numpy as jp
import pytest

import paz
from paz.graphics import bvh, mesh
from paz.graphics.constants import FARAWAY
from paz.graphics.mesh.intersect import intersect_canonical_mesh


def make_triangle():
    vertices = jp.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    faces = jp.array([[0, 2, 1]])
    return vertices, faces


def test_intersect_canonical_mesh_hit():
    vertices, faces = make_triangle()
    origins = jp.array([[0.25, 0.25, -1.0]])
    directions = jp.array([[0.0, 0.0, 1.0]])
    args = vertices, faces, origins, directions
    hit_mask, depth, _, _ = intersect_canonical_mesh(*args)
    assert hit_mask[0, 0]
    assert jp.allclose(depth[0, 0], 1.0, atol=1e-5)


def test_intersect_canonical_mesh_miss():
    vertices, faces = make_triangle()
    origins = jp.array([[5.0, 5.0, -1.0]])
    directions = jp.array([[0.0, 0.0, 1.0]])
    args = vertices, faces, origins, directions
    hit_mask, depth, _, _ = intersect_canonical_mesh(*args)
    assert not hit_mask[0, 0]
    assert jp.allclose(depth[0, 0], FARAWAY)


def test_intersect_canonical_mesh_rejects_negative_depth():
    vertices, faces = make_triangle()
    origins = jp.array([[0.25, 0.25, 1.0]])
    directions = jp.array([[0.0, 0.0, 1.0]])
    args = vertices, faces, origins, directions
    hit_mask, depth, _, _ = intersect_canonical_mesh(*args)
    assert not hit_mask[0, 0]
    assert jp.allclose(depth[0, 0], FARAWAY)


def test_intersect_canonical_mesh_rejects_parallel_ray():
    vertices, faces = make_triangle()
    origins = jp.array([[0.25, 0.25, -1.0]])
    directions = jp.array([[1.0, 0.0, 0.0]])
    args = vertices, faces, origins, directions
    hit_mask, depth, _, _ = intersect_canonical_mesh(*args)
    assert not hit_mask[0, 0]
    assert jp.allclose(depth[0, 0], FARAWAY)


def build_soup(num_faces, seed=0):
    key_A, key_B = jax.random.split(jax.random.PRNGKey(seed))
    centers = jax.random.uniform(key_A, (num_faces, 1, 3), minval=-1.0)
    offsets = 0.1 * jax.random.normal(key_B, (num_faces, 3, 3))
    vertices = (centers + offsets).reshape(-1, 3)
    return vertices, jp.arange(3 * num_faces).reshape(-1, 3)


def build_sphere(subdivisions):
    vertices, faces, _ = mesh.build_sphere(1.0, subdivisions)
    return vertices, faces


def build_rays(num_rays, seed=1):
    key_A, key_B = jax.random.split(jax.random.PRNGKey(seed))
    origins = jax.random.uniform(key_A, (num_rays, 3), minval=-3.0, maxval=3.0)
    targets = jax.random.uniform(key_B, (num_rays, 3), minval=-1.0)
    return origins, paz.algebra.normalize(targets - origins)


def intersect_with_tree(vertices, faces, face_mask, rays, max_leaf_size):
    bounds = mesh.compute_bounds(vertices, faces)
    tree = bvh.build(*bounds, max_leaf_size)
    corners = mesh.gather_leaf_corners(vertices, faces, tree)
    args = vertices, faces, face_mask, rays, tree, corners
    return mesh.intersect_tree(*args)


def assert_matches_brute_force(vertices, faces, face_mask, rays, leaf_size):
    args = vertices, faces, face_mask, rays
    expected = mesh.intersect_masked(*args, 128)
    actual = intersect_with_tree(*args, leaf_size)
    assert jp.array_equal(actual[0], expected[0])
    assert jp.array_equal(actual[4], expected[4])
    assert jp.allclose(actual[1], expected[1], rtol=1e-4, atol=1e-4)
    assert jp.allclose(actual[2], expected[2], atol=1e-4)
    assert jp.allclose(actual[3], expected[3], atol=1e-4)


@pytest.mark.parametrize("max_leaf_size", [1, 4, 16])
@pytest.mark.parametrize("num_faces", [1, 7, 3000])
def test_intersect_tree_matches_brute_force_on_soup(num_faces, max_leaf_size):
    vertices, faces = build_soup(num_faces)
    face_mask = jp.ones(num_faces, dtype=bool)
    rays = build_rays(3000)
    args = vertices, faces, face_mask, rays, max_leaf_size
    assert_matches_brute_force(*args)


@pytest.mark.parametrize("max_leaf_size", [2, 8])
def test_intersect_tree_matches_brute_force_on_sphere(max_leaf_size):
    vertices, faces = build_sphere(4)
    face_mask = jp.ones(len(faces), dtype=bool)
    rays = build_rays(3000)
    args = vertices, faces, face_mask, rays, max_leaf_size
    assert_matches_brute_force(*args)


def test_intersect_tree_from_inside_closed_mesh():
    vertices, faces = build_sphere(3)
    face_mask = jp.ones(len(faces), dtype=bool)
    key = jax.random.PRNGKey(2)
    directions = paz.algebra.normalize(jax.random.normal(key, (500, 3)))
    rays = jp.zeros((500, 3)), directions
    assert_matches_brute_force(vertices, faces, face_mask, rays, 4)
    assert jp.all(intersect_with_tree(vertices, faces, face_mask, rays, 4)[0])


def test_intersect_tree_respects_face_mask():
    vertices, faces = build_soup(2000)
    face_mask = jp.arange(len(faces)) % 3 != 0
    rays = build_rays(2000)
    assert_matches_brute_force(vertices, faces, face_mask, rays, 4)
    result = intersect_with_tree(vertices, faces, face_mask, rays, 4)
    assert jp.all(face_mask[result[4]][result[0]])


def test_intersect_tree_all_masked_matches_brute_force():
    vertices, faces = build_soup(100)
    face_mask = jp.zeros(len(faces), dtype=bool)
    rays = build_rays(200)
    assert_matches_brute_force(vertices, faces, face_mask, rays, 4)


def test_intersect_tree_with_axis_aligned_rays_and_faces():
    vertices, faces, _ = mesh.build_cube(1.0)
    face_mask = jp.ones(len(faces), dtype=bool)
    axes = jp.concatenate([jp.eye(3), -jp.eye(3)])
    origins = -3.0 * axes + jp.array([0.21, 0.13, 0.17]) * (1 - jp.abs(axes))
    rays = origins, axes
    assert_matches_brute_force(vertices, faces, face_mask, rays, 2)
    result = intersect_with_tree(vertices, faces, face_mask, rays, 2)
    assert jp.all(result[0])


def test_intersect_tree_with_duplicate_and_degenerate_faces():
    vertices, faces = build_soup(200)
    flat = jp.array([[0, 0, 1]])
    faces = jp.concatenate([faces[100:], faces, flat, faces[:50]])
    face_mask = jp.ones(len(faces), dtype=bool)
    rays = build_rays(3000)
    assert_matches_brute_force(vertices, faces, face_mask, rays, 4)


def test_intersect_tree_next_to_shared_vertices():
    vertices, faces = build_sphere(2)
    face_mask = jp.ones(len(faces), dtype=bool)
    key = jax.random.PRNGKey(0)
    offsets = 1e-3 * jax.random.normal(key, vertices.shape)
    origins = 3.0 * vertices
    rays = origins, paz.algebra.normalize(vertices + offsets - origins)
    assert_matches_brute_force(vertices, faces, face_mask, rays, 4)


def test_intersect_tree_through_shared_vertices():
    # The triangle test is not watertight at a vertex: rounding decides
    # whether a face owns the ray, and it changes with how the test is
    # compiled. Such a ray hits the front, leaks to the back or misses.
    vertices, faces = build_sphere(2)
    face_mask = jp.ones(len(faces), dtype=bool)
    origins = 3.0 * vertices
    rays = origins, paz.algebra.normalize(0.999 * vertices - origins)
    args = vertices, faces, face_mask, rays, 4
    _, depth, _, _, _ = intersect_with_tree(*args)
    is_front = jp.abs(depth - 2.0) < 1e-3
    is_back = jp.abs(depth - 4.0) < 1e-3
    assert jp.all(is_front | is_back | (depth == FARAWAY))
    assert jp.mean(is_front) > 0.5


def test_intersect_tree_reports_misses_like_brute_force():
    vertices, faces = build_sphere(2)
    face_mask = jp.ones(len(faces), dtype=bool)
    origins = jp.full((16, 3), 5.0)
    directions = jp.tile(jp.array([[0.0, 1.0, 0.0]]), (16, 1))
    rays = origins, directions
    result = intersect_with_tree(vertices, faces, face_mask, rays, 4)
    assert not jp.any(result[0])
    assert jp.allclose(result[1], FARAWAY)
    assert jp.all(result[4] == 0)


def test_intersect_tree_is_invariant_to_face_order():
    vertices, faces = build_sphere(3)
    face_mask = jp.ones(len(faces), dtype=bool)
    rays = build_rays(2000)
    order = jax.random.permutation(jax.random.PRNGKey(3), len(faces))
    result = intersect_with_tree(vertices, faces, face_mask, rays, 4)
    shuffled = intersect_with_tree(vertices, faces[order], face_mask, rays, 4)
    assert jp.array_equal(result[0], shuffled[0])
    assert jp.allclose(result[1], shuffled[1], atol=1e-5)


def test_intersect_tree_gradient_matches_brute_force():
    vertices, faces = build_sphere(3)
    face_mask = jp.ones(len(faces), dtype=bool)
    rays = build_rays(1500)

    def sum_tree_depth(vertices):
        result = intersect_with_tree(vertices, faces, face_mask, rays, 4)
        return jp.sum(jp.where(result[0], result[1], 0.0))

    def sum_brute_depth(vertices):
        result = mesh.intersect_masked(vertices, faces, face_mask, rays, 128)
        return jp.sum(jp.where(result[0], result[1], 0.0))

    gradient = jax.grad(sum_tree_depth)(vertices)
    expected = jax.grad(sum_brute_depth)(vertices)
    assert jp.all(jp.isfinite(gradient))
    assert jp.any(gradient != 0.0)
    assert jp.allclose(gradient, expected, rtol=1e-3, atol=1e-3)
