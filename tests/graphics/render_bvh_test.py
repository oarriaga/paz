import jax
import jax.numpy as jp
import pytest

import paz
from paz.backend.lie import SE3
from paz.graphics import Material, Mesh, PointLight, Scene
from paz.graphics.mesh import build_cube, build_sphere


def build_mesh(vertices, faces, color, transform, material=Material()):
    colors = jp.repeat(jp.array([color]), len(vertices), axis=0)
    return Mesh(vertices, colors, transform, material, faces, None)


def build_sphere_mesh(vertices, material=Material()):
    faces = build_sphere(0.8, 3)[1]
    transform = SE3.translation(jp.array([0.5, 0.2, -0.3]))
    return build_mesh(vertices, faces, [0.1, 0.4, 0.8], transform, material)


def build_cube_mesh(material=Material()):
    vertices, faces, _ = build_cube(1.0)
    transform = SE3.translation(jp.array([-0.7, 0.0, 0.3]))
    return build_mesh(vertices, faces, [0.7, 0.3, 0.1], transform, material)


def build_floor_mesh():
    vertices, faces, _ = build_cube(1.0)
    transform = SE3.translation(jp.array([0.0, -1.0, 0.0]))
    transform = transform @ SE3.scaling(jp.array([8.0, 0.2, 8.0]))
    return build_mesh(vertices, faces, [0.6, 0.6, 0.6], transform)


def build_camera(shape=(32, 32)):
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 3.0, *shape)
    origin, up = jp.array([0.5, 1.8, -4.0]), jp.array([0.0, 1.0, 0.0])
    return shape, intrinsics, SE3.view_transform(origin, jp.zeros(3), up)


def build_lights():
    light_A = PointLight(jp.ones(3), jp.array([1.0, 5.0, -2.0]))
    light_B = PointLight(0.5 * jp.ones(3), jp.array([-3.0, 4.0, -1.0]))
    return [light_A, light_B]


def build_scene(vertices, material=Material()):
    meshes = [build_sphere_mesh(vertices, material), build_cube_mesh()]
    return Scene(meshes + [build_floor_mesh()])


def build_mixed_scene(vertices):
    sphere = paz.graphics.Sphere(SE3.translation(jp.array([-0.5, 1.2, 0.0])))
    plane = paz.graphics.Plane(SE3.translation(jp.array([0.0, -1.5, 0.0])))
    meshes = [build_sphere_mesh(vertices), build_cube_mesh()]
    return Scene(meshes + [sphere, plane])


def render_both(scene, mask=None, tiles=(1, 1), chunk_size=1024, **kwargs):
    args = *build_camera(), scene, mask, build_lights(), tiles, chunk_size
    expected = paz.graphics.render(*args, **kwargs)
    actual = paz.graphics.render_bvh(*args, **kwargs)
    return actual, expected


def assert_same_render(actual, expected):
    assert jp.any(expected[1] > 0.0)
    assert jp.allclose(actual[0], expected[0], atol=1e-4)
    assert jp.allclose(actual[1], expected[1], atol=1e-4)


@pytest.fixture
def vertices():
    return build_sphere(0.8, 3)[0]


def test_render_bvh_matches_render(vertices):
    assert_same_render(*render_both(build_scene(vertices)))


@pytest.mark.parametrize("max_leaf_size", [1, 2, 16])
def test_render_bvh_is_invariant_to_leaf_size(vertices, max_leaf_size):
    args = *build_camera(), build_scene(vertices), None, build_lights()
    expected = paz.graphics.render_bvh(*args, (1, 1), 1024)
    kwargs = {"max_leaf_size": max_leaf_size}
    actual = paz.graphics.render_bvh(*args, (1, 1), 1024, **kwargs)
    assert_same_render(actual, expected)


def test_render_bvh_matches_render_with_tiles_and_chunks(vertices):
    scene = build_scene(vertices)
    assert_same_render(*render_both(scene, None, (2, 4), 13))


def test_render_bvh_matches_render_with_mask(vertices):
    mask = jp.array([False, True, True])
    assert_same_render(*render_both(build_scene(vertices), mask))


def test_render_bvh_matches_render_with_shadows(vertices):
    assert_same_render(*render_both(build_scene(vertices), shadows=True))


def test_render_bvh_matches_render_with_shadow_mask(vertices):
    kwargs = {"shadows": True, "shadow_mask": jp.array([False, True, True])}
    assert_same_render(*render_both(build_scene(vertices), **kwargs))


def test_render_bvh_matches_render_with_reflections(vertices):
    mirror = Material(jp.zeros(3), 0.1, 0.9, 0.1, 100, 0.8)
    scene = build_scene(vertices, mirror)
    assert_same_render(*render_both(scene, num_bounces=3))


def test_render_bvh_matches_render_with_transparency(vertices):
    glass = Material(jp.zeros(3), 0.1, 0.9, 0.1, 100, 0.0, 0.8, 1.5)
    scene = build_scene(vertices, glass)
    assert_same_render(*render_both(scene, num_bounces=3))


def test_render_bvh_matches_render_with_shapes(vertices):
    scene = build_mixed_scene(vertices)
    assert_same_render(*render_both(scene, shadows=True))


def test_render_bvh_without_meshes_matches_render():
    scene = Scene([paz.graphics.Sphere(), paz.graphics.Cube()])
    assert_same_render(*render_both(scene))


def compute_loss(vertices, render):
    args = *build_camera((16, 16)), build_scene(vertices), None, build_lights()
    image, depth = render(*args, (2, 2), 64, True)
    return jp.sum(image) + jp.sum(depth)


def test_render_bvh_gradient_matches_render(vertices):
    gradient = jax.grad(compute_loss)(vertices, paz.graphics.render_bvh)
    expected = jax.grad(compute_loss)(vertices, paz.graphics.render)
    assert jp.all(jp.isfinite(gradient))
    assert jp.any(gradient != 0.0)
    assert jp.allclose(gradient, expected, rtol=1e-3, atol=1e-3)


def test_render_bvh_forward_gradient_matches_reverse(vertices):
    tangent = jp.ones_like(vertices)
    loss = paz.lock(compute_loss, paz.graphics.render_bvh)
    _, forward = jax.jvp(loss, (vertices,), (tangent,))
    reverse = jp.sum(jax.grad(loss)(vertices) * tangent)
    assert jp.allclose(forward, reverse, rtol=1e-3, atol=1e-3)


def test_render_bvh_jit_does_not_recompile(vertices):
    def render(vertices):
        args = *build_camera(), build_scene(vertices), None, build_lights()
        return paz.graphics.render_bvh(*args, (1, 1), 1024)

    render_jit = jax.jit(render)
    expected = render(vertices)
    assert_same_render(render_jit(vertices), expected)
    render_jit(1.1 * vertices)
    assert render_jit._cache_size() == 1
