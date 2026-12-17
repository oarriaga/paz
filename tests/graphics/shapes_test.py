from collections import namedtuple

import pytest
import jax
import jax.numpy as jp
import paz
from paz.graphics.types import Material, Shape, Pattern


@pytest.fixture
def material():
    return Material()


@pytest.fixture
def pattern_256():
    return Pattern(image=jp.zeros((256, 256, 3)))


@pytest.fixture
def pattern_512():
    return Pattern(image=jp.zeros((512, 512, 3)))


@pytest.fixture
def shape_256_A(material, pattern_256):
    return Shape(
        transform=jp.eye(4),
        type=paz.graphics.SPHERE,
        material=material,
        pattern=pattern_256,
    )


@pytest.fixture
def shape_256_B(material, pattern_256):
    return Shape(
        transform=jp.eye(4).at[0, 3].set(1.0),
        type=paz.graphics.CUBE,
        material=material,
        pattern=pattern_256,
    )


@pytest.fixture
def shape_512(material, pattern_512):
    return Shape(
        transform=jp.eye(4),
        type=paz.graphics.PLANE,
        material=material,
        pattern=pattern_512,
    )


@pytest.fixture
def shape_default(material):
    """Provides a shape that uses the default 1x1 pattern."""
    return Shape(
        transform=jp.eye(4),
        type=paz.graphics.CONE,
        material=material,
        pattern=Pattern(),
    )


def test_group_by_pattern_size_with_empty_list():
    result = paz.graphics.shapes.group_by_pattern_size([])
    assert result == {}


def test_group_by_pattern_size_with_homogenous_list(shape_256_A, shape_256_B):
    shapes_list = [shape_256_A, shape_256_B]
    result = paz.graphics.shapes.group_by_pattern_size(shapes_list)

    assert len(result) == 1
    assert (256, 256) in result

    result_list = result[(256, 256)]
    assert len(result_list) == 2

    # `is` avoids the ValueError raised by comparing shapes holding arrays.
    assert result_list[0] is shape_256_A
    assert result_list[1] is shape_256_B


def test_group_by_pattern_size_with_heterogeneous_list(shape_256_A, shape_512):
    shapes_list = [shape_256_A, shape_512]
    result = paz.graphics.shapes.group_by_pattern_size(shapes_list)

    assert len(result) == 2
    assert (256, 256) in result
    assert (512, 512) in result
    assert result[(256, 256)] == [shape_256_A]
    assert result[(512, 512)] == [shape_512]


def test_group_by_pattern_size_with_default_pattern(shape_default):
    shapes_list = [shape_default]
    result = paz.graphics.shapes.group_by_pattern_size(shapes_list)

    assert len(result) == 1
    assert (1, 1) in result
    assert result[(1, 1)] == [shape_default]


def test_group_by_pattern_size_with_complex_mixed_list(
    shape_256_A, shape_512, shape_default, shape_256_B
):
    shapes_list = [shape_256_A, shape_512, shape_default, shape_256_B]
    result = paz.graphics.shapes.group_by_pattern_size(shapes_list)

    assert len(result) == 3
    assert (256, 256) in result
    assert (512, 512) in result
    assert (1, 1) in result

    group_256 = result[(256, 256)]
    assert len(group_256) == 2
    assert len(result[(512, 512)]) == 1
    assert len(result[(1, 1)]) == 1

    assert group_256[0] is shape_256_A
    assert group_256[1] is shape_256_B
    assert result[(512, 512)][0] is shape_512
    assert result[(1, 1)][0] is shape_default


def build_random_shapes(num_shapes, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    positions = jax.random.uniform(keys[0], (num_shapes, 3), minval=-1.0)
    positions = 4.0 * positions
    scales = jax.random.uniform(keys[1], (num_shapes, 3), minval=0.2)
    angles = jax.random.uniform(keys[2], (num_shapes,), maxval=jp.pi)
    types = jax.random.randint(keys[3], (num_shapes,), 0, 4)
    shapes = []
    for position, scale, angle in zip(positions, scales, angles):
        transform = paz.SE3.translation(position) @ paz.SE3.rotation_x(angle)
        shapes.append(transform @ paz.SE3.scaling(scale))
    return jp.stack(shapes), types


def build_shape_rays(num_rays, seed=1):
    key_A, key_B = jax.random.split(jax.random.PRNGKey(seed))
    origins = 20.0 * jax.random.uniform(key_A, (num_rays, 3), minval=-1.0)
    targets = 4.0 * jax.random.uniform(key_B, (num_rays, 3), minval=-1.0)
    return origins, paz.algebra.normalize(targets - origins)


def intersect_brute_force(transforms, types, rays):
    Subset = namedtuple("Subset", ["transform", "type"])
    intersect = paz.lock(paz.graphics.shapes.intersect, *rays)
    result = jax.vmap(intersect)(Subset(transforms, types))
    hit_masks, depths, points = result[0], result[1][..., 0], result[2]
    index = jp.argmin(depths, axis=0)
    take = lambda values: jp.take_along_axis(values, index[None], 0)[0]
    return take(hit_masks), take(depths), index, points


@pytest.mark.parametrize("max_leaf_size", [1, 4])
@pytest.mark.parametrize("num_shapes", [1, 3, 300])
def test_find_closest_matches_brute_force(num_shapes, max_leaf_size):
    transforms, types = build_random_shapes(num_shapes)
    rays = build_shape_rays(2000)
    bounds = paz.graphics.shapes.compute_bounds(transforms, types)
    tree = paz.graphics.bvh.build(*bounds, max_leaf_size)
    args = transforms, types, rays, tree
    hit_mask, depth, index = paz.graphics.shapes.find_closest(*args)
    expected = intersect_brute_force(transforms, types, rays)
    assert jp.any(expected[0])
    assert jp.array_equal(hit_mask, expected[0])
    assert jp.array_equal(index[hit_mask], expected[2][hit_mask])
    assert jp.allclose(depth, expected[1], rtol=1e-4, atol=1e-4)


def test_compute_bounds_contain_hit_points():
    transforms, types = build_random_shapes(40)
    rays = build_shape_rays(3000)
    lower, upper = paz.graphics.shapes.compute_bounds(transforms, types)
    hit_mask, _, index, points = intersect_brute_force(transforms, types, rays)
    points = jp.take_along_axis(points, index[None, :, None], 0)[0]
    is_above = points >= lower[index] - 1e-3
    is_below = points <= upper[index] + 1e-3
    assert jp.all(jp.all(is_above & is_below, axis=1)[hit_mask])


def test_find_closest_depth_is_differentiable():
    transforms, types = build_random_shapes(30)
    rays = build_shape_rays(500)

    def sum_depth(transforms):
        bounds = paz.graphics.shapes.compute_bounds(transforms, types)
        tree = paz.graphics.bvh.build(*bounds, 2)
        args = transforms, types, rays, tree
        hit_mask, depth, _ = paz.graphics.shapes.find_closest(*args)
        return jp.sum(jp.where(hit_mask, depth, 0.0))

    gradient = jax.grad(sum_depth)(transforms)
    assert jp.all(jp.isfinite(gradient))
    assert jp.any(gradient != 0.0)
