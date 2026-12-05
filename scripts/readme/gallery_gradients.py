import argparse

import jax
import jax.numpy as jp
import paz

from style import GROUND, DANDELION, TEAL, CORAL, GALLERY_SIZE, BORDER
from style import downsample, tile_panels
from hero import build_ground, rest_on_ground, build_matte
from tile_foundation import color_ramp


def draw_gradients(H, W):
    panel_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    shape = (2 * panel_shape[0], 2 * panel_shape[1])
    render = jax.jit(paz.lock(render_scene, shape))
    compute_jacobian = jax.jit(jax.jacfwd(paz.lock(render_scene, shape)))
    shift = jp.zeros(3)
    jacobian = jp.moveaxis(compute_jacobian(shift), -1, 0)
    panels = [jp.clip(render(shift), 0.0, 1.0)]
    panels += [draw_signed(gradient) for gradient in jacobian]
    panels = [downsample(panel, panel_shape) for panel in panels]
    return tile_panels(jp.stack(panels), (2, 2))


def draw_signed(gradient):
    signed = gradient @ jp.array([0.2126, 0.7152, 0.0722])
    limit = jp.percentile(jp.abs(signed), 99.5)
    signed = 0.5 + 0.5 * jp.clip(signed / limit, -1.0, 1.0)
    return color_ramp(signed, [CORAL, GROUND, TEAL])


def render_scene(shift, shape):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.42, *shape)
    pose = rest_on_ground(0.0, 0.0, jp.full(3, 1.2))
    pose = paz.SE3.translation(shift) @ pose
    sphere = paz.graphics.Sphere(pose, build_matte(DANDELION))
    scene = paz.graphics.Scene([build_ground(), sphere])
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-6.0, 10.0, 8.0]))
    camera = paz.SE3.view_transform(*build_camera())
    args = shape, intrinsics, camera, scene, None, light, (1, 1), 2**12
    image, _ = paz.graphics.render(*args, shadows=True)
    return image


def build_camera():
    eye = jp.array([0.0, 6.0, 7.0])
    target = jp.array([0.0, 1.0, 0.0])
    return eye, target, jp.array([0.0, 1.0, 0.0])


if __name__ == "__main__":
    description = "Draw the README image gradient gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--output", default="gallery_gradients.png")
    args = parser.parse_args()
    image = draw_gradients(args.height, args.width)
    paz.image.write(args.output, image)
