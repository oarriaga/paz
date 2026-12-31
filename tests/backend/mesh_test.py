import jax
import jax.numpy as jp
import paz

from paz.backend.mesh import build_laplacian, compute_volume
from paz.backend.mesh import compute_face_areas, compute_vertex_areas


def legacy_build_laplacian(vertices, faces):
    yzx = faces[:, [1, 2, 0]].flatten()
    zxy = faces[:, [2, 0, 1]].flatten()
    yzx_zxy = jp.concatenate((yzx, zxy))
    zxy_yzx = jp.concatenate((zxy, yzx))
    pairs = jp.stack([yzx_zxy, zxy_yzx], axis=0)
    pairs = jp.unique(pairs, axis=1)
    ones = jp.ones(pairs.shape[1])
    diag_args = pairs[0]
    diag_pairs = jp.stack((diag_args, diag_args), axis=0)
    idx = jp.concatenate((pairs, diag_pairs), axis=1)
    values = jp.concatenate((-ones, ones))
    laplacian = jp.zeros((len(vertices), len(vertices)))
    for row, col, value in zip(idx[0], idx[1], values):
        prev = laplacian[row, col]
        laplacian = laplacian.at[row, col].set(jp.add(prev, value))
    return laplacian


def test_build_laplacian_matches_legacy():
    face_sets = [
        (3, jp.array([[0, 1, 2]], dtype=jp.int32)),
        (4, jp.array([[0, 1, 2], [0, 2, 3]], dtype=jp.int32)),
        (5, jp.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]], dtype=jp.int32)),
    ]
    for num_vertices, faces in face_sets:
        vertices = jp.zeros((num_vertices, 3))
        result = build_laplacian(vertices, faces)
        expected = legacy_build_laplacian(vertices, faces)
        assert jp.array_equal(result, expected)


def test_build_laplacian_single_triangle():
    vertices = jp.zeros((3, 3))
    faces = jp.array([[0, 1, 2]], dtype=jp.int32)
    result = build_laplacian(vertices, faces)
    row0 = [2.0, -1.0, -1.0]
    row1 = [-1.0, 2.0, -1.0]
    row2 = [-1.0, -1.0, 2.0]
    expected = jp.array((row0, row1, row2))
    assert jp.array_equal(result, expected)


def test_build_laplacian_has_expected_graph_properties():
    vertices = jp.zeros((4, 3))
    faces = jp.array([[0, 1, 2], [0, 2, 3]], dtype=jp.int32)
    laplacian = build_laplacian(vertices, faces)
    expected_degree = jp.array([3.0, 2.0, 3.0, 2.0])
    row_sums = jp.sum(laplacian, axis=1)
    diagonal = jp.diag(laplacian)
    assert jp.array_equal(laplacian, laplacian.T)
    assert jp.allclose(row_sums, jp.zeros_like(row_sums))
    assert jp.array_equal(diagonal, expected_degree)


def test_compute_volume_matches_cube_volume():
    vertices, faces, _ = paz.graphics.mesh.build_cube(2.0)
    result = compute_volume(vertices, faces)
    assert jp.allclose(result, 8.0)


def test_compute_volume_is_invariant_to_face_winding():
    vertices, faces, _ = paz.graphics.mesh.build_cube(2.0)
    reversed_faces = faces[:, ::-1]
    volume = compute_volume(vertices, faces)
    reversed_volume = compute_volume(vertices, reversed_faces)
    assert jp.allclose(volume, reversed_volume)


def test_compute_volume_keeps_sphere_volume_after_face_flip():
    vertices, faces, _ = paz.graphics.mesh.build_sphere(1.0, 2)
    reversed_faces = faces[:, ::-1]
    volume = compute_volume(vertices, faces)
    reversed_volume = compute_volume(vertices, reversed_faces)
    assert jp.allclose(volume, reversed_volume)


def build_unit_square():
    rows = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    return jp.array(rows), jp.array([[0, 1, 2], [0, 2, 3]])


def test_compute_face_areas_of_a_right_triangle():
    vertices = jp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    areas = compute_face_areas(vertices, jp.array([[0, 1, 2]]))
    assert jp.allclose(areas, jp.array([6.0]))


def test_compute_face_areas_ignores_face_winding():
    vertices, faces = build_unit_square()
    areas = compute_face_areas(vertices, faces)
    assert jp.allclose(areas, compute_face_areas(vertices, faces[:, ::-1]))


def test_compute_vertex_areas_shares_each_face_among_its_corners():
    # vertices 0 and 2 lie on both faces of area 1 / 2, vertices 1 and 3
    # on one
    vertices, faces = build_unit_square()
    areas = compute_vertex_areas(vertices, faces)
    expected = jp.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0])
    assert jp.allclose(areas, expected)


def test_compute_vertex_areas_add_up_to_the_sphere_area():
    vertices, faces, _ = paz.graphics.mesh.build_sphere(1.0, 3)
    vertex_area = jp.sum(compute_vertex_areas(vertices, faces))
    face_area = jp.sum(compute_face_areas(vertices, faces))
    assert jp.allclose(vertex_area, face_area, rtol=1e-5)
    assert jp.allclose(vertex_area, 4.0 * jp.pi, rtol=2e-2)


def test_compute_vertex_areas_has_a_gradient_at_a_face_of_no_area():
    vertices = jp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    faces = jp.array([[0, 1, 2]])

    def compute_area(vertices):
        return jp.sum(compute_vertex_areas(vertices, faces))

    assert jp.all(jp.isfinite(jax.grad(compute_area)(vertices)))


def test_compute_face_areas_of_a_small_right_triangle():
    # legs of 30 and 40 micrometers
    vertices = jp.array([[0.0, 0.0, 0.0], [3e-5, 0.0, 0.0], [0.0, 4e-5, 0.0]])
    areas = compute_face_areas(vertices, jp.array([[0, 1, 2]]))
    assert jp.allclose(areas, jp.array([6e-10]), rtol=1e-5, atol=0.0)


def test_compute_vertex_areas_add_up_to_the_area_of_a_small_sphere():
    radius = 1e-4
    vertices, faces, _ = paz.graphics.mesh.build_sphere(radius, 3)
    area = jp.sum(compute_vertex_areas(vertices, faces))
    assert jp.allclose(area, 4.0 * jp.pi * (radius**2), rtol=2e-2, atol=0.0)


def test_compute_face_areas_does_not_underflow():
    # the squared cross product, 1.44e-42, is below float32's smallest
    # normal number
    vertices = jp.array([[0.0, 0.0, 0.0], [3e-11, 0.0, 0.0], [0.0, 4e-11, 0.0]])
    faces = jp.array([[0, 1, 2]])

    def compute_area(vertices):
        return jp.sum(compute_face_areas(vertices, faces))

    assert jp.allclose(compute_area(vertices), 6e-22, rtol=1e-5, atol=0.0)
    gradient = jax.grad(compute_area)(vertices)
    expected = jp.array([[-2e-11, -1.5e-11, 0.0], [2e-11, 0.0, 0.0]])
    assert jp.allclose(gradient[:2], expected, rtol=1e-5, atol=0.0)
