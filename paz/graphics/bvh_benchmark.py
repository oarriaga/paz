"""Times `paz.graphics.render` against `paz.graphics.render_bvh`.

Run it once per device, for example with `JAX_PLATFORMS=cpu`, and compare
the printed speedups. Brute force renders that would take too long are
extrapolated from the last measured cost per ray and face.
"""

import argparse
import json
import time
from collections import namedtuple
from functools import partial

import jax
import jax.numpy as jp

import paz
from paz.graphics import Material, Mesh, PointLight, Scene, bvh, mesh, shapes

Camera = namedtuple("Camera", ["shape", "intrinsics", "pose"])
Case = namedtuple("Case", ["name", "build_scene", "vertices", "kwargs"])
FACE_CHUNK_SIZES = [128, 1024]


def build_camera(size, distance=3.0):
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 3, size, size)
    origin, up = jp.array([0.6, 0.9, -distance]), jp.array([0.0, 1.0, 0.0])
    pose = paz.SE3.view_transform(origin, jp.zeros(3), up)
    return Camera((size, size), intrinsics, pose)


def build_lights(num_lights):
    lights = []
    for light_arg in range(num_lights):
        position = jp.array([2.0 - light_arg, 4.0, -2.0 + light_arg])
        lights.append(PointLight(jp.ones(3) / num_lights, position))
    return lights


def build_mesh(vertices, faces, transform=jp.eye(4), material=Material()):
    colors = jp.full_like(vertices, 0.5)
    return Mesh(vertices, colors, transform, material, faces, None)


def build_floor():
    vertices, faces, _ = mesh.build_cube(1.0)
    transform = paz.SE3.translation(jp.array([0.0, -1.2, 0.0]))
    transform = transform @ paz.SE3.scaling(jp.array([20.0, 0.2, 20.0]))
    return build_mesh(vertices, faces, transform)


def build_sphere_case(subdivisions, name="sphere", **kwargs):
    vertices, faces, _ = mesh.build_sphere(1.0, subdivisions)
    build_scene = lambda vertices: Scene([build_mesh(vertices, faces)])
    return Case(name, build_scene, vertices, kwargs)


def build_floor_case(subdivisions, name, material=Material(), **kwargs):
    vertices, faces, _ = mesh.build_sphere(1.0, subdivisions)

    def build_scene(vertices):
        sphere = build_mesh(vertices, faces, jp.eye(4), material)
        return Scene([sphere, build_floor()])

    return Case(name, build_scene, vertices, kwargs)


def build_mixed_case(subdivisions, **kwargs):
    vertices, faces, _ = mesh.build_sphere(1.0, subdivisions)
    ball = paz.graphics.Sphere(paz.SE3.translation(jp.array([1.8, 0.0, 0.5])))
    box = paz.graphics.Cube(paz.SE3.translation(jp.array([-2.2, 0.0, 0.5])))
    plane = paz.graphics.Plane(paz.SE3.translation(jp.array([0.0, -1.2, 0.0])))

    def build_scene(vertices):
        return Scene([build_mesh(vertices, faces), ball, box, plane])

    return Case("mixed", build_scene, vertices, kwargs)


def build_many_meshes_case(num_meshes, **kwargs):
    vertices, faces, _ = mesh.build_sphere(1.0, 2)
    key_A, key_B = jax.random.split(jax.random.PRNGKey(0))
    positions = jax.random.uniform(key_A, (num_meshes, 3), minval=-1.0)
    radius = 1.0 / num_meshes ** (1 / 3)
    transforms = []
    for position in 1.5 * positions:
        scale = paz.SE3.scaling(jp.full(3, radius))
        transforms.append(paz.SE3.translation(position) @ scale)

    def build_scene(vertices):
        return Scene([build_mesh(vertices, faces, x) for x in transforms])

    return Case("many meshes", build_scene, vertices, kwargs)


def build_soup_case(num_faces, **kwargs):
    # Random triangles whose sizes span two orders of magnitude.
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    centers = jax.random.uniform(keys[0], (num_faces, 1, 3), minval=-1.0)
    sizes = 10.0 ** jax.random.uniform(keys[1], (num_faces, 1, 1), minval=-3)
    offsets = 0.3 * sizes * jax.random.normal(keys[2], (num_faces, 3, 3))
    vertices = (centers + offsets).reshape(-1, 3)
    faces = jp.arange(3 * num_faces).reshape(-1, 3)
    build_scene = lambda vertices: Scene([build_mesh(vertices, faces)])
    return Case("soup", build_scene, vertices, kwargs)


def count_faces(case):
    lights = build_lights(1)
    scene = case.build_scene(case.vertices)
    compiled = paz.graphics.scene.compile(scene, lights, None)
    return len(compiled.triangles.faces)


def measure(function, *args, num_calls=5):
    start = time.perf_counter()
    jax.block_until_ready(function(*args))
    first = time.perf_counter() - start
    mean, _ = paz.log.time(function, num_calls, 0, True, *args)
    return mean, first - mean


def lock_render(render, case, camera, num_lights, tiles, chunk_size, **kwargs):
    lights = build_lights(num_lights)

    def render_vertices(vertices):
        scene = case.build_scene(vertices)
        args = *camera, scene, None, lights, tiles, chunk_size
        return render(*args, **case.kwargs, **kwargs)

    return jax.jit(render_vertices)


def lock_depth_gradient(render, *lock_args, **kwargs):
    case, camera, num_lights, tiles, chunk_size = lock_args
    lights = build_lights(num_lights)

    def sum_depth(vertices):
        scene = case.build_scene(vertices)
        args = *camera, scene, None, lights, tiles, chunk_size
        return jp.sum(render(*args, **case.kwargs, **kwargs)[1])

    return jax.jit(jax.grad(sum_depth))


def count_steps(case, camera, max_leaf_size):
    rays = paz.graphics.camera.build_rays(*camera)
    scene = case.build_scene(case.vertices)
    triangles = paz.graphics.scene.compile(scene, [], None).triangles
    mesh_args = triangles.vertices, triangles.faces
    tree = bvh.build(*mesh.compute_bounds(*mesh_args), max_leaf_size)
    corners = mesh.gather_leaf_corners(*mesh_args, tree)
    face_mask = jp.ones(len(triangles.faces), dtype=bool)
    leaf_data = corners, bvh.gather_leaves(tree, face_mask)
    search_args = tree, mesh.intersect.compute_leaf_depths, leaf_data
    num_steps = bvh.find_closest(*search_args, rays)[2]
    return float(jp.mean(num_steps)), int(jp.max(num_steps))


def time_brute_force(lock, case, num_pairs, max_pairs, rate):
    # Returns seconds and whether they were extrapolated from `rate`.
    if num_pairs > max_pairs:
        seconds, is_measured = rate * num_pairs, False
    else:
        times = []
        for face_chunk_size in FACE_CHUNK_SIZES:
            render = lock(paz.graphics.render, face_chunk_size=face_chunk_size)
            times.append(measure(render, case.vertices)[0])
        seconds, is_measured = min(times), True
    return seconds, is_measured


def time_tree(lock, case, leaf_sizes):
    results = {}
    for max_leaf_size in leaf_sizes:
        render = lock(paz.graphics.render_bvh, max_leaf_size=max_leaf_size)
        results[max_leaf_size] = measure(render, case.vertices)
    return results


def run_case(case, camera, settings, lock_function, rate):
    num_lights, tiles, chunk_size, leaf_sizes, max_pairs = settings
    lock_args = case, camera, num_lights, tiles, chunk_size
    lock = paz.lock(lock_function, *lock_args)
    num_faces = count_faces(case)
    num_pairs = num_faces * camera.shape[0] * camera.shape[1]
    brute_args = lock, case, num_pairs, max_pairs, rate
    brute, is_measured = time_brute_force(*brute_args)
    tree = time_tree(lock, case, leaf_sizes)
    best = min(tree, key=lambda leaf_size: tree[leaf_size][0])
    steps = count_steps(case, camera, best)
    row = {"case": case.name, "faces": num_faces, "pixels": camera.shape[0]}
    row.update(brute=brute, brute_measured=is_measured, leaf=best)
    row.update(tree=tree[best][0], compile=tree[best][1], steps=steps)
    row.update(speedup=brute / tree[best][0], lights=num_lights)
    row.update(all_leaves={k: v[0] for k, v in tree.items()})
    row.update(tiles=tiles, chunk_size=chunk_size, kwargs=str(case.kwargs))
    return row, brute / num_pairs


def run_sweep(title, cases, rate, camera, settings, lock_function):
    print("\n" + title, flush=True)
    rows = []
    for case in cases:
        row, case_rate = run_case(case, camera, settings, lock_function, rate)
        rate = case_rate if row["brute_measured"] else rate
        rows.append(dict(row, sweep=title))
        print_row(row)
    return rows, rate


def print_row(row):
    mark = "" if row["brute_measured"] else "~"
    fields = row["case"], row["faces"], row["pixels"], mark, row["brute"]
    text = "%-12s faces %7d  px %4d  brute %s%9.4f s" % fields
    fields = row["tree"], row["leaf"], row["speedup"], *row["steps"]
    text += "  tree %8.4f s (leaf %2d)  x%7.1f  steps %5.1f/%4d" % fields
    print(text + "  compile %.1f s" % row["compile"], flush=True)


def build_random_shapes(num_shapes):
    keys = jax.random.split(jax.random.PRNGKey(2), 4)
    positions = jax.random.uniform(keys[0], (num_shapes, 3), minval=-1.0)
    scales = jax.random.uniform(keys[1], (num_shapes, 3), minval=0.5)
    scales = scales / num_shapes ** (1 / 3)
    angles = jax.random.uniform(keys[2], (num_shapes,), maxval=jp.pi)
    types = jax.random.randint(keys[3], (num_shapes,), 0, 4)
    build = jax.vmap(build_shape_transform)
    return build(1.5 * positions, scales, angles), types


def build_shape_transform(position, scale, angle):
    rotation = paz.SE3.rotation_x(angle)
    return paz.SE3.translation(position) @ rotation @ paz.SE3.scaling(scale)


def find_closest_shape_brute_force(transforms, types, rays):
    world_to_shapes = jp.linalg.inv(transforms)

    def compute_ray_depth(origin, direction):
        compute = paz.lock(shapes.compute_depth, origin, direction)
        depths = jax.vmap(compute)(world_to_shapes, types)
        return jp.min(depths), jp.argmin(depths)

    compute = lambda ray: compute_ray_depth(*ray)
    return jax.lax.map(compute, rays, batch_size=512)


def find_closest_shape(transforms, types, rays, max_leaf_size):
    bounds = shapes.compute_bounds(transforms, types)
    tree = bvh.build(*bounds, max_leaf_size)
    return shapes.find_closest(transforms, types, rays, tree)


def run_shape_sweep(camera, shape_counts, leaf_sizes, max_pairs):
    print("\nmany analytic shapes, closest hit query", flush=True)
    rays = paz.graphics.camera.build_rays(*camera)
    rows, rate = [], 0.0
    for num_shapes in shape_counts:
        transforms, types = build_random_shapes(num_shapes)
        args = transforms, types, rays
        num_pairs = num_shapes * len(rays[0])
        if num_pairs > max_pairs:
            brute, is_measured = rate * num_pairs, False
        else:
            brute_force = jax.jit(find_closest_shape_brute_force)
            brute, is_measured = measure(brute_force, *args)[0], True
            rate = brute / num_pairs
        find = jax.jit(find_closest_shape, static_argnums=3)
        tree = {k: measure(find, *args, k)[0] for k in leaf_sizes}
        best = min(tree, key=tree.get)
        row = {"sweep": "shapes", "shapes": num_shapes, "brute": brute}
        row.update(brute_measured=is_measured, tree=tree[best], leaf=best)
        row.update(speedup=brute / tree[best], all_leaves=tree)
        rows.append(row)
        mark = "" if is_measured else "~"
        fields = num_shapes, mark, brute, tree[best], best, row["speedup"]
        template = "shapes %6d  brute %s%9.4f s  tree %8.4f s (leaf %2d)"
        print(template % fields[:5] + "  x%7.1f" % fields[5], flush=True)
    return rows


def render_shapes(transforms, types, render, camera, chunk_size):
    floor = paz.SE3.translation(jp.array([0.0, -2.0, 0.0]))
    nodes = [paz.graphics.Plane(floor)]
    for transform, type in zip(transforms, types):
        nodes.append(paz.graphics.Shape(transform, type, Material()))
    args = *camera, Scene(nodes), None, build_lights(1), (1, 1), chunk_size
    return render(*args, shadows=True)


def run_shape_render_sweep(camera, chunk_size, shape_counts, leaf_sizes):
    print("\nmany analytic shapes, render with shadows", flush=True)
    rows = []
    for num_shapes in shape_counts:
        transforms, types = build_random_shapes(num_shapes)
        time_args = transforms, types, camera, chunk_size
        brute = time_shape_render(paz.graphics.render, *time_args)
        tree = {}
        for leaf in leaf_sizes:
            render = partial(paz.graphics.render_bvh, max_leaf_size=leaf)
            tree[leaf] = time_shape_render(render, *time_args)
        best = min(tree, key=tree.get)
        row = {"sweep": "shape render", "shapes": num_shapes, "brute": brute}
        row.update(tree=tree[best], leaf=best, all_leaves=tree)
        row.update(speedup=brute / tree[best])
        rows.append(row)
        fields = num_shapes, brute, tree[best], best, row["speedup"]
        template = "shapes %6d  brute  %9.4f s  tree %8.4f s (leaf %2d)"
        print(template % fields[:4] + "  x%7.1f" % fields[4], flush=True)
    return rows


def time_shape_render(render, transforms, types, camera, chunk_size):
    lock_args = types.tolist(), render, camera, chunk_size
    render_transforms = jax.jit(paz.lock(render_shapes, *lock_args))
    return measure(render_transforms, transforms)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--output", default="bvh_benchmark.json", type=str)
    add("--size", default=256, type=int, help="Image side in pixels.")
    add("--chunk_size", default=65536, type=int)
    add("--max_subdivisions", default=7, type=int)
    add("--max_pairs", default=2e10, type=float,
        help="Largest rays times primitives measured with brute force.")
    add("--leaf_sizes", default=[1, 2, 4, 8], type=int, nargs="+")
    args = parser.parse_args()

    print(jax.devices(), "jax", jax.__version__, flush=True)
    camera = build_camera(args.size)
    leaves, pairs = args.leaf_sizes, args.max_pairs
    settings = 1, (1, 1), args.chunk_size, leaves, pairs
    subdivisions = range(1, args.max_subdivisions + 1)
    # Brute force over a thousand shapes needs half of a 16 GB device,
    # so this sweep runs before the others leave memory in use.
    render_args = camera, args.chunk_size, [4, 16, 64, 256, 1024], leaves
    rows = run_shape_render_sweep(*render_args)

    sweep = paz.lock(run_sweep, camera, settings, lock_render)
    cases = [build_sphere_case(arg) for arg in subdivisions]
    sweep_rows, rate = sweep("single mesh, primary rays", cases, 0.0)
    rows += sweep_rows

    cases = [build_many_meshes_case(num) for num in [10, 100, 1000]]
    rows += sweep("many meshes in one scene", cases, rate)[0]

    cases = [build_soup_case(num) for num in [1000, 10000, 100000]]
    cases += [build_floor_case(arg, "sphere+floor") for arg in [4, 6]]
    rows += sweep("uneven triangle sizes", cases, rate)[0]

    cases = [build_floor_case(arg, "shadows", shadows=True) for arg in [4, 6]]
    rows += sweep("shadows, one light", cases, 2 * rate)[0]
    four_lights = 4, (1, 1), args.chunk_size, leaves, pairs
    sweep_args = cases, 5 * rate, camera, four_lights, lock_render
    rows += run_sweep("shadows, four lights", *sweep_args)[0]

    mirror = Material(jp.zeros(3), 0.1, 0.9, 0.1, 100, 0.6)
    kwargs = {"material": mirror, "num_bounces": 3, "shadows": True}
    cases = [build_floor_case(arg, "3 bounces", **kwargs) for arg in [4, 6]]
    rows += sweep("reflections with shadows", cases, 6 * rate)[0]

    cases = [build_mixed_case(arg, shadows=True) for arg in [4, 6]]
    rows += sweep("meshes with analytic shapes", cases, 3 * rate)[0]

    # Brute force keeps every ray and face pair for the reverse pass, so
    # larger meshes do not fit in memory and are extrapolated.
    cases = [build_sphere_case(arg) for arg in [3, 5, 6]]
    gradient_settings = 1, (1, 1), 4096, leaves, min(pairs, 2e8)
    sweep_args = cases, 3 * rate, camera, gradient_settings
    sweep_args += (lock_depth_gradient,)
    rows += run_sweep("gradient of depth w.r.t. vertices", *sweep_args)[0]

    case = [build_sphere_case(6)]
    for size in [64, 256, 512]:
        chunk_size = min(args.chunk_size, size * size)
        size_settings = 1, (1, 1), chunk_size, leaves, pairs
        size_args = build_camera(size), size_settings, lock_render
        sweep_args = case, rate, *size_args
        rows += run_sweep("resolution %d" % size, *sweep_args)[0]
    for chunk_size in [4096, 16384, 65536]:
        chunk_settings = 1, (1, 1), chunk_size, leaves, pairs
        sweep_args = case, rate, camera, chunk_settings, lock_render
        rows += run_sweep("ray chunk %d" % chunk_size, *sweep_args)[0]
    tile_settings = 1, (4, 4), (args.size // 4) ** 2, leaves, pairs
    sweep_args = case, rate, camera, tile_settings, lock_render
    rows += run_sweep("tiles 4x4", *sweep_args)[0]

    shape_counts = [8, 64, 512, 4096, 32768]
    rows += run_shape_sweep(camera, shape_counts, leaves, pairs / 20)

    with open(args.output, "w") as filedata:
        json.dump(rows, filedata, indent=1)
