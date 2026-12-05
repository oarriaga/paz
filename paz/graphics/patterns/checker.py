import jax.numpy as jp


def compute_colors(points3D, color_A, color_B):
    floor_points = jp.floor(points3D)
    floor_points = jp.sum(floor_points, axis=1, keepdims=True)
    is_odd = jp.remainder(floor_points, 2).astype('bool')
    stripe_colors = jp.where(is_odd, color_B, color_A)
    return stripe_colors


def compute_checker_colors(u, v, color_A, color_B, H, W):
    u = jp.floor(u * W)
    v = jp.floor(v * H)
    is_odd = jp.remainder(u + v, 2).astype('bool')
    checkered_pattern_colors = jp.where(is_odd, color_B, color_A)
    return checkered_pattern_colors
