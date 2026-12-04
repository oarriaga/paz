from functools import partial

import pytest
import jax
import jax.numpy as jp

import paz
from paz.graphics.mesh.tile import assemble
from paz.graphics.mesh.tile import assert_exact_tile_side
from paz.graphics.mesh.tile import build_tile_rays
from paz.graphics.mesh.tile import make_tile_coordinates


def build_calibrated_intrinsics():
    rows = [[70.0, 0.0, 30.0], [0.0, 65.0, 20.0], [0.0, 0.0, 1.0]]
    return jp.array(rows)


def test_assert_exact_tile_side_valid():
    assert_exact_tile_side(100, 2)
    assert_exact_tile_side(100, 5)
    assert_exact_tile_side(100, 10)


def test_assert_exact_tile_side_invalid():
    with pytest.raises(ValueError):
        assert_exact_tile_side(100, 3)


def test_make_tile_coordinates_lists_tiles_row_by_row():
    coordinates = make_tile_coordinates(2, 3)
    expected = [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]
    assert jp.array_equal(coordinates, jp.array(expected))


def test_build_tile_rays_match_full_image_block():
    H, W = 48, 64
    intrinsics = build_calibrated_intrinsics()
    pose = paz.SE3.translation(jp.array([0.5, -1.0, 2.0]))
    _, directions = paz.graphics.camera.build_rays((H, W), intrinsics, pose)
    args = H, W, 2, 4, intrinsics, pose, jp.array([3, 1])
    origins, tile_directions = build_tile_rays(*args)
    block = directions.reshape(H, W, 3)[24:48, 48:64].reshape(-1, 3)
    assert origins.shape == (24 * 16, 3)
    assert jp.allclose(tile_directions, block, atol=1e-6)


def test_jitted_tile_rays_match_full_image_block_for_a_rotated_camera():
    H, W = 24, 24
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 4, H, W)
    origin, up = jp.array([0.0, 0.7, -2.5]), jp.array([0.0, 1.0, 0.0])
    pose = paz.SE3.view_transform(origin, jp.zeros(3), up)
    build_rays = jax.jit(paz.graphics.camera.build_rays, static_argnums=0)
    directions = build_rays((H, W), intrinsics, pose)[1]
    build_tile = jax.jit(partial(build_tile_rays, H, W, 2, 4))
    tile_directions = build_tile(intrinsics, pose, jp.array([0, 0]))[1]
    block = directions.reshape(H, W, 3)[:12, :6].reshape(-1, 3)
    assert jp.allclose(tile_directions, block, atol=1e-6)


def test_assemble_reconstructs_image():
    image = jp.arange(24.0).reshape(4, 6, 1)
    top = [image[:2, :3], image[:2, 3:]]
    bottom = [image[2:, :3], image[2:, 3:]]
    blocks = jp.stack(top + bottom)
    assert jp.array_equal(assemble(4, 6, 2, 2, blocks), image)
