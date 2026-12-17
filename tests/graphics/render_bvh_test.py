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


@pytest.fixture(autouse=True)
def use_tree_for_any_shape_count(monkeypatch):
    monkeypatch.setattr(paz.graphics.renderer, "MIN_TREE_SHAPES", 1)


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


def build_checkered_image():
    cells = jp.indices((4, 4)).sum(axis=0) % 2
    values = jp.kron(cells, jp.ones((4, 4)))
    return jp.stack([values, 0.5 * values, 1.0 - values], axis=-1)


def build_shape_scene(offset, sphere_material=Material()):
    pattern = paz.graphics.SphericalPattern(build_checkered_image())
    stripes = paz.graphics.CylindricalPattern(build_checkered_image())
    black = Material(jp.zeros(3), 0.3, 0.6, 0.2, 50.0)
    sphere_pose = SE3.translation(jp.array([0.0, 0.3, 0.0]) + offset)
    cube_pose = SE3.translation(jp.array([-1.6, 0.0, 0.6]))
    cube_pose = cube_pose @ SE3.rotation_y(0.5) @ SE3.scaling(jp.full(3, 0.6))
    cylinder_pose = SE3.translation(jp.array([1.5, -0.5, 0.4]))
    cylinder_pose = cylinder_pose @ SE3.scaling(jp.full(3, 0.5))
    cone_pose = SE3.translation(jp.array([0.8, -1.0, -1.2]))
    cone_pose = cone_pose @ SE3.scaling(jp.full(3, 0.4))
    sphere = paz.graphics.Sphere(sphere_pose, sphere_material)
    ball_pose = SE3.translation(jp.array([-0.6, -0.6, -1.3]))
    ball_pose = ball_pose @ SE3.scaling(jp.full(3, 0.4))
    ball = paz.graphics.Sphere(ball_pose, black, pattern)
    cube = paz.graphics.Cube(cube_pose)
    cylinder = paz.graphics.Cylinder(cylinder_pose, black, stripes)
    cone = paz.graphics.Cone(cone_pose)
    plane = paz.graphics.Plane(SE3.translation(jp.array([0.0, -1.0, 0.0])))
    return Scene([sphere, ball, cube, cylinder, cone, plane])


def build_many_shapes(num_shapes):
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    positions = jax.random.uniform(keys[0], (num_shapes, 3), minval=-1.0)
    scales = jax.random.uniform(keys[1], (num_shapes,), minval=0.1, maxval=0.3)
    colors = jax.random.uniform(keys[2], (num_shapes, 3))
    builders = [paz.graphics.Sphere, paz.graphics.Cube, paz.graphics.Cylinder]
    shapes = [paz.graphics.Plane(SE3.translation(jp.array([0.0, -1.5, 0.0])))]
    for arg in range(num_shapes):
        pose = SE3.translation(2.0 * positions[arg])
        pose = pose @ SE3.scaling(jp.full(3, scales[arg]))
        shapes.append(builders[arg % 3](pose, Material(colors[arg])))
    return Scene(shapes)


@pytest.mark.parametrize("max_leaf_size", [1, 2, 8])
def test_render_bvh_matches_render_for_shapes(max_leaf_size):
    args = *build_camera(), build_shape_scene(jp.zeros(3)), None
    args += build_lights(), (1, 1), 1024
    expected = paz.graphics.render(*args)
    actual = paz.graphics.render_bvh(*args, max_leaf_size=max_leaf_size)
    assert_same_render(actual, expected)


def test_render_bvh_matches_render_for_shape_shadows():
    scene = build_shape_scene(jp.zeros(3))
    actual, expected = render_both(scene, shadows=True)
    assert_same_render(actual, expected)
    unshadowed = render_both(scene)[1]
    assert jp.any(jp.abs(expected[0] - unshadowed[0]) > 1e-2)


def test_render_bvh_matches_render_for_shape_masks():
    scene = build_shape_scene(jp.zeros(3))
    mask = jp.array([True, False, True, True, False, True])
    shadow_mask = jp.array([False, True, True, False, True, True])
    kwargs = {"shadows": True, "shadow_mask": shadow_mask}
    assert_same_render(*render_both(scene, mask, **kwargs))


def test_render_bvh_matches_render_for_shape_bounces():
    glass = Material(jp.ones(3), 0.1, 0.2, 0.9, 200.0, 0.3, 0.6, 1.5)
    scene = build_shape_scene(jp.zeros(3), glass)
    kwargs = {"shadows": True, "num_bounces": 3}
    assert_same_render(*render_both(scene, **kwargs))


def test_render_bvh_matches_render_for_many_shapes():
    # The per ray intersection rounds differently from the batched one,
    # which shows at grazing hits, so the tolerance is wider here.
    scene = build_many_shapes(60)
    kwargs = {"shadows": True, "num_bounces": 2}
    actual, expected = render_both(scene, **kwargs)
    assert jp.any(expected[1] > 0.0)
    assert jp.allclose(actual[0], expected[0], atol=1e-3)
    assert jp.allclose(actual[1], expected[1], atol=1e-3)


def compute_shape_loss(offset, render):
    scene = build_shape_scene(offset)
    args = *build_camera(), scene, None, build_lights(), (1, 1), 1024
    image, depth = render(*args, shadows=True)
    return jp.sum(image) + jp.sum(depth)


def test_render_bvh_shape_gradient_matches_render():
    offset = jp.array([0.1, 0.0, -0.1])
    compute_gradient = jax.grad(compute_shape_loss)
    expected = compute_gradient(offset, paz.graphics.render)
    actual = compute_gradient(offset, paz.graphics.render_bvh)
    assert jp.all(jp.isfinite(actual))
    assert jp.any(expected != 0.0)
    assert jp.allclose(actual, expected, rtol=1e-3, atol=1e-3)


def test_render_bvh_keeps_a_plane_translated_far_along_itself():
    far = SE3.translation(jp.array([1500.0, -1.0, 0.0]))
    scene = Scene([paz.graphics.Plane(far), paz.graphics.Sphere()])
    assert_same_render(*render_both(scene, shadows=True))


def test_render_bvh_matches_render_with_only_planes():
    wall = SE3.translation(jp.array([0.0, 0.0, 4.0])) @ SE3.rotation_x(1.2)
    floor = SE3.translation(jp.array([0.0, -1.0, 0.0]))
    scene = Scene([paz.graphics.Plane(wall), paz.graphics.Plane(floor)])
    assert_same_render(*render_both(scene, shadows=True))


def test_render_bvh_uses_brute_force_shapes_below_threshold(monkeypatch):
    monkeypatch.setattr(paz.graphics.renderer, "MIN_TREE_SHAPES", 16)
    scene = build_shape_scene(jp.zeros(3))
    lights = build_lights()
    compiled = paz.graphics.scene.compile(scene, lights, None)
    tracers = paz.graphics.renderer.build_tree_tracers(compiled, 1)
    intersect = paz.graphics.renderer.intersect
    assert tracers.shapes.func is intersect.intersect_shape_rows
    assert_same_render(*render_both(scene, shadows=True))


def test_render_without_lights_returns_black_mesh(vertices):
    args = *build_camera(), build_scene(vertices), None, [], (1, 1), 1024
    for render in [paz.graphics.render, paz.graphics.render_bvh]:
        image, depth = render(*args)
        assert jp.any(depth > 0.0)
        assert jp.all(jp.isfinite(image))


def test_render_bvh_matches_render_with_scalar_material_color():
    grey = Material(color=0.5)
    cube = paz.graphics.Cube(SE3.translation(jp.array([1.5, 0.0, 0.0])), grey)
    scene = Scene([paz.graphics.Sphere(jp.eye(4), grey), cube])
    actual, expected = render_both(scene)
    assert_same_render(actual, expected)
    assert jp.any(jp.abs(expected[0] - 1.0) > 1e-2)
