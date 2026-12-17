from collections import namedtuple

import jax
import jax.numpy as jp

import paz

from paz.graphics.renderer import shadow
from paz.graphics.renderer.intersect import iterate_shape_groups

SURFACE_NAMES = ["albedo", "material", "points", "normals", "eyes"]
SurfaceHit = namedtuple("SurfaceHit", SURFACE_NAMES)


def compute_hit_colors(compiled, closest, shadows, triangle_hit, tracers):
    if len(compiled.shapes) == 0:
        triangle_args = compiled, triangle_hit, shadows, tracers
        colors = compute_triangle_colors(*triangle_args)
    elif triangle_hit is None:
        colors = compute_shape_colors(compiled, closest, shadows, tracers)
    else:
        args = compiled, closest, shadows, triangle_hit, tracers
        colors = blend_hit_colors(*args)
    return colors


def blend_hit_colors(compiled, closest, shadows, triangle_hit, tracers):
    # TODO a mixed scene shades both paths for every ray and throws one
    # away. Joining the two surface hits first needs one material type
    # for shapes and meshes.
    shape_colors = compute_shape_colors(compiled, closest, shadows, tracers)
    triangle_args = compiled, triangle_hit, shadows, tracers
    triangle_colors = compute_triangle_colors(*triangle_args)
    is_triangle = closest.primitive_index == len(compiled.shapes)
    is_triangle = jp.expand_dims(is_triangle, -1)
    return jp.where(is_triangle, triangle_colors, shape_colors)


def compute_shape_colors(compiled, closest, shadows, tracers):
    shapes = compiled.shapes
    indices = jp.minimum(closest.primitive_index, len(shapes) - 1)
    surface = build_shape_surface(shapes, closest, indices)
    shader = select_shader(shapes[0].material)
    if shadows:
        receiver = shadow.build_shape_receiver(closest, indices)
        shadow_args = compiled, receiver, tracers
        colors = color_with_shadows(shader, surface, *shadow_args)
    else:
        colors = color_without_shadows(shader, surface, compiled.lights)
    return colors


def compute_triangle_colors(compiled, triangle_hit, shadows, tracers):
    surface = build_triangle_surface(compiled.triangles, triangle_hit)
    shader = select_shader(compiled.triangles.materials)
    if shadows:
        receiver = shadow.build_triangle_receiver(triangle_hit)
        shadow_args = compiled, receiver, tracers
        colors = color_with_shadows(shader, surface, *shadow_args)
    else:
        colors = color_without_shadows(shader, surface, compiled.lights)
    return colors


def build_shape_surface(shapes, closest, indices):
    albedo = compute_hit_albedo(shapes, indices, closest.point)
    materials = [shape.material for shape in shapes]
    materials = paz.graphics.shapes.merge(*materials)
    material = gather_material(materials, indices)
    surface_args = closest.point, closest.normal, closest.eye
    return SurfaceHit(albedo, material, *surface_args)


def build_triangle_surface(triangles, triangle_hit):
    material = gather_material(triangles.materials, triangle_hit.primitive)
    surface_args = triangle_hit.points, triangle_hit.normals
    surface_args += (triangle_hit.eyes,)
    return SurfaceHit(triangle_hit.albedo, material, *surface_args)


def compute_hit_albedo(shapes, indices, points):
    colors = jp.zeros_like(points)
    compute_colors = paz.graphics.albedo.compute_hit_pattern_colors
    for group, start_arg, final_arg in iterate_shape_groups(shapes):
        group_indices = jp.clip(indices - start_arg, 0, len(group.type) - 1)
        group_colors = compute_colors(group, group_indices, points)
        is_member = (indices >= start_arg) & (indices < final_arg)
        is_member = jp.expand_dims(is_member, -1)
        colors = jp.where(is_member, group_colors, colors)
    material_colors = [jp.full(3, shape.material.color) for shape in shapes]
    return colors + jp.stack(material_colors)[indices]


def gather_material(materials, indices):
    material = jax.tree.map(lambda field: field[indices], materials)
    return jax.tree.map(expand_scalar_field, material)


def expand_scalar_field(field):
    if field.ndim == 1:
        field = jp.expand_dims(field, -1)
    return field


def select_shader(material):
    if isinstance(material, paz.graphics.CookTorranceMaterial):
        shader = paz.graphics.cook_torrance
    else:
        shader = paz.graphics.phong
    return shader


def color_without_shadows(shader, surface, lights):
    step = paz.lock(add_light_colors, shader, surface)
    return sum_light_colors(step, surface, lights)


def sum_light_colors(step, surface, lights):
    colors = jp.zeros_like(surface.albedo)
    if len(lights) > 0:
        lights = paz.graphics.shapes.merge(*lights)
        colors = jax.lax.scan(step, colors, lights)[0]
    return colors


def add_light_colors(colors, light, shader, surface):
    return colors + shader.compute_colors(*surface, light), None


def color_with_shadows(shader, surface, compiled, receiver, tracers):
    step_args = shader, surface, compiled, receiver, tracers
    step = paz.lock(add_shadowed_light_colors, *step_args)
    return sum_light_colors(step, surface, compiled.lights)


def add_shadowed_light_colors(colors, light, shader, surface, *shadow_args):
    compiled, receiver, tracers = shadow_args
    is_shadow = shadow.compute_occlusion(compiled, receiver, light, tracers)
    compute_colors = shader.compute_colors_with_shadow
    return colors + compute_colors(*surface, light, is_shadow), None
