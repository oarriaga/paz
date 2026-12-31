import jax
import jax.numpy as jp
import numpy as np
import paz


def test_resize_intrinsics_keeps_rays():
    rows = [[611.1, 0.0, 315.5], [0.0, 610.0, 237.7], [0.0, 0.0, 1.0]]
    intrinsics = jp.array(rows)
    resized = paz.pinhole.resize_intrinsics(intrinsics, 0.5)
    pixels = jp.array([[0.0, 0.0], [10.0, 7.0], [319.0, 239.0]])
    full_pixels = (pixels + 0.5) * 2.0 - 0.5
    with jax.default_matmul_precision("highest"):
        args = resized, pixels, jp.eye(4)
        _, small = paz.graphics.camera.build_pixel_rays(*args)
        args = intrinsics, full_pixels, jp.eye(4)
        _, full = paz.graphics.camera.build_pixel_rays(*args)
    assert jp.allclose(small, full, atol=1e-5)


def make_chessboard(num_rows=7, num_columns=10, square_size=40):
    board = np.full((num_rows + 2, num_columns + 2), 255, np.uint8)
    board[1:-1:2, 1:-1:2] = 0
    board[2:-1:2, 2:-1:2] = 0
    return np.kron(board, np.ones((square_size, square_size), np.uint8))


def test_calibrate_accepts_RGB_images():
    gray = make_chessboard()
    RGB = np.repeat(gray[..., None], 3, axis=-1)
    gray_matrix, gray_distortion = paz.pinhole.calibrate([gray, gray], (6, 9))
    RGB_matrix, RGB_distortion = paz.pinhole.calibrate([RGB, RGB], (6, 9))
    assert RGB_matrix.shape == (3, 3)
    assert np.allclose(RGB_matrix, gray_matrix)
    assert np.allclose(RGB_distortion, gray_distortion)


def build_rotated_rectangle_points(angle, length, width):
    x_range = np.linspace(-length / 2, length / 2, 9)
    x, z = np.meshgrid(x_range, [-width / 2, 0.0, width / 2])
    points = jp.stack([x.ravel(), jp.zeros(x.size), z.ravel()], axis=1)
    rotation = paz.SE3.rotation_y(angle)
    translation = paz.SE3.translation(jp.array([1.0, 0.0, 2.0]))
    return paz.algebra.transform_points(translation @ rotation, points)


def test_compute_OBB_encloses_rotated_rectangle():
    points = build_rotated_rectangle_points(0.5, 4.0, 1.0)
    corners, box_to_world = paz.pinhole.compute_OBB(points)
    world_to_box = jp.linalg.inv(box_to_world)
    box_corners = paz.algebra.transform_points(world_to_box, corners)
    box_points = paz.algebra.transform_points(world_to_box, points)
    low = jp.min(box_corners, axis=0) - 1e-4
    high = jp.max(box_corners, axis=0) + 1e-4
    assert jp.all((box_points > low) & (box_points < high))
    extents = jp.sort(jp.ptp(box_corners, axis=0))
    assert jp.allclose(extents, jp.array([0.0, 1.0, 4.0]), atol=1e-4)


def test_crop_intrinsics_projects_to_pixels_from_the_crop_corner():
    rows = [[611.1, 0.0, 315.5], [0.0, 610.0, 237.7], [0.0, 0.0, 1.0]]
    intrinsics = jp.array(rows)
    cropped = paz.pinhole.crop_intrinsics(intrinsics, top=140, left=220)
    point3D = jp.array([0.1, -0.05, 1.2])
    pixel = (intrinsics @ point3D)[:2] / point3D[2]
    crop_pixel = (cropped @ point3D)[:2] / point3D[2]
    assert jp.allclose(crop_pixel, pixel - jp.array([220.0, 140.0]), atol=1e-4)


def test_crop_intrinsics_moves_only_the_optical_center():
    rows = [[611.1, 0.0, 315.5], [0.0, 610.0, 237.7], [0.0, 0.0, 1.0]]
    intrinsics = jp.array(rows)
    cropped = paz.pinhole.crop_intrinsics(intrinsics, top=140, left=220)
    expected = intrinsics.at[0, 2].set(95.5).at[1, 2].set(97.7)
    assert jp.allclose(cropped, expected, atol=1e-4)


def test_crop_intrinsics_accepts_a_numpy_matrix():
    rows = [[611.1, 0.0, 315.5], [0.0, 610.0, 237.7], [0.0, 0.0, 1.0]]
    cropped = paz.pinhole.crop_intrinsics(np.array(rows), top=140, left=220)
    assert jp.allclose(cropped[:2, 2], jp.array([95.5, 97.7]), atol=1e-4)
