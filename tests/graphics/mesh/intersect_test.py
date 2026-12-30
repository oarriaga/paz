import jax
import jax.numpy as jp
import numpy as np
import pytest

import paz

from paz.graphics.constants import FARAWAY
from paz.graphics.mesh.builders import build_sphere
from paz.graphics.mesh.intersect import intersect_canonical_mesh
from paz.graphics.mesh.intersect import intersect_chunked
from paz.graphics.mesh.intersect import intersect_edges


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


def test_intersect_chunked_depth_gradient_is_barycentric_weights():
    vertices, faces = make_triangle()
    origins = jp.array([[0.5, 0.25, -1.0]])
    directions = jp.array([[0.0, 0.0, 1.0]])

    def compute_depth(vertices):
        rays = origins, directions
        return jp.sum(intersect_chunked(vertices, faces, rays, 4)[1])

    gradient = jax.grad(compute_depth)(vertices)
    assert jp.allclose(gradient[:, 2], jp.array([0.25, 0.5, 0.25]), atol=1e-5)


def build_sphere_rays(num_side=4):
    # Uneven offsets keep the rays off the sphere's symmetric edges.
    x_offsets = jp.linspace(-0.31, 0.23, num_side)
    x, y = jp.meshgrid(x_offsets, x_offsets + 0.07)
    targets = jp.stack([x, y, jp.zeros_like(x)], axis=-1).reshape(-1, 3)
    origins = jp.full_like(targets, 0.05).at[:, 2].set(-3.0)
    directions = targets - origins
    norms = jp.linalg.norm(directions, axis=-1, keepdims=True)
    return origins, directions / norms


def compute_sphere_loss(vertices, origins, directions, faces):
    rays = origins, directions
    hit_mask, depth, u, v, _ = intersect_chunked(vertices, faces, rays, 32)
    return jp.sum(jp.where(hit_mask, depth + u + (2.0 * v), 0.0))


def assert_directional_gradient(loss_fn, value, epsilon=1e-3):
    step = jp.sin(jp.arange(value.size, dtype=value.dtype) + 1.0)
    step = jp.reshape(step, value.shape)
    upper = loss_fn(value + (epsilon * step))
    lower = loss_fn(value - (epsilon * step))
    finite = (upper - lower) / (2.0 * epsilon)
    slope = jp.sum(jax.grad(loss_fn)(value) * step)
    assert jp.abs(slope) > 1e-2
    assert jp.allclose(slope, finite, rtol=1e-2)


def test_intersect_chunked_vertex_gradient_matches_finite_difference():
    vertices, faces, _ = build_sphere(1.0, 1)
    origins, directions = build_sphere_rays()
    loss_fn = lambda x: compute_sphere_loss(x, origins, directions, faces)
    assert_directional_gradient(loss_fn, vertices)


def test_intersect_chunked_origin_gradient_matches_finite_difference():
    vertices, faces, _ = build_sphere(1.0, 1)
    origins, directions = build_sphere_rays()
    loss_fn = lambda x: compute_sphere_loss(vertices, x, directions, faces)
    assert_directional_gradient(loss_fn, origins)


def test_intersect_chunked_direction_gradient_matches_finite_difference():
    vertices, faces, _ = build_sphere(1.0, 1)
    origins, directions = build_sphere_rays()
    loss_fn = lambda x: compute_sphere_loss(vertices, origins, x, faces)
    assert_directional_gradient(loss_fn, directions)


def test_intersect_chunked_miss_keeps_outputs_and_zero_gradient():
    vertices, faces, _ = build_sphere(1.0, 1)
    origins, directions = build_sphere_rays()
    rays = origins, -directions
    hit_mask, depth, u, v, face_index = intersect_chunked(vertices, faces, rays)
    assert not jp.any(hit_mask)
    assert jp.all(depth == FARAWAY)
    assert jp.all(u == 0.0) and jp.all(v == 0.0) and jp.all(face_index == 0)
    loss_fn = lambda x: compute_sphere_loss(x, *rays, faces)
    assert jp.all(jax.grad(loss_fn)(vertices) == 0.0)


@pytest.fixture
def x64():
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def intersect_stacked(edges_AC, edges_AB, points_A, origins, directions):
    directions_cross_AC = jp.cross(directions, edges_AC)
    f = 1.0 / paz.algebra.dot(edges_AB, directions_cross_AC)
    A_to_origins = origins - points_A
    origins_cross_AB = jp.cross(A_to_origins, edges_AB)
    u = f * paz.algebra.dot(A_to_origins, directions_cross_AC)
    v = f * paz.algebra.dot(directions, origins_cross_AB)
    depth = f * paz.algebra.dot(edges_AC, origins_cross_AB)
    return depth, u, v


def test_intersect_edges_matches_stacked_formula(x64):
    random = np.random.default_rng(0)
    edges_AC, edges_AB, points_A = jp.array(random.normal(size=(3, 5, 1, 3)))
    origins, directions = jp.array(random.normal(size=(2, 7, 3)))
    args = edges_AC, edges_AB, points_A, origins, directions
    values = intersect_edges(*args)
    expected = intersect_stacked(*args)
    for value, expected_value in zip(values, expected):
        assert value.shape == (5, 7)
        assert jp.allclose(value, expected_value, rtol=1e-12, atol=1e-12)
