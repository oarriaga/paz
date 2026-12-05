import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.graphics.mesh.silhouette import project_to_pixels
from paz.models.foundation.sam2.video import Prompt

from style import DANDELION, TEAL, CORAL, GROUND, GALLERY_SIZE, BORDER
from style import downsample, tile_panels, to_uint8
from hero import build_ground, rest_on_ground, build_matte


def draw_tracks(H, W, num_frames, shown):
    shape = (H, W)
    intrinsics = paz.graphics.camera.compute_intrinsics(0.62, *shape)
    angles = jp.linspace(-1.1, 1.1, num_frames)
    poses = [build_camera_pose(angle) for angle in angles]
    render = jax.jit(paz.lock(render_frame, shape, intrinsics))
    frames = [paz.to_numpy(render(pose)) for pose in poses]
    centers = jp.array([[-2.8, 1.1, -0.2], [0.2, 0.9, -0.6], [3.0, 0.9, -0.4]])
    points = project(centers, poses[0], intrinsics)
    prompts = []
    for object_arg, point in enumerate(points):
        prompts.append(Prompt(0, object_arg + 1, points=[point], labels=[1]))
    track = paz.applications.TrackSAMHieraSmall21(draw=False)
    colors = [(0, 0, 0)] + [to_uint8(color) for color in [TEAL, CORAL]]
    colors = colors + [to_uint8(DANDELION)]
    panel_shape = ((H - BORDER) // 2, (W - BORDER) // 2)
    panels = []
    for frame, masks in track(frames, prompts):
        if frame in shown:
            panel = draw_masks(frames[frame], masks, colors)
            panels.append(downsample(paz.image.normalize(panel), panel_shape))
    return tile_panels(jp.stack(panels), (2, 2))


def draw_masks(frame, masks, colors):
    class_map = np.zeros(frame.shape[:2], np.int32)
    for mask_arg, mask in enumerate(masks):
        class_map[mask] = mask_arg + 1
    overlay = paz.draw.overlay_masks(frame, class_map, colors, 0.6)
    return np.where((class_map > 0)[..., None], overlay, frame)


def project(centers, world_to_camera, intrinsics):
    homogeneous = jp.concatenate([centers, jp.ones((len(centers), 1))], 1)
    camera_points = (world_to_camera @ homogeneous.T).T[:, :3]
    pixels, _ = project_to_pixels(camera_points, intrinsics)
    return [tuple(int(value) for value in pixel) for pixel in pixels]


def render_frame(world_to_camera, shape, intrinsics):
    scene = paz.graphics.Scene([build_ground()] + build_objects(0.9 * GROUND))
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = shape, intrinsics, world_to_camera, scene, None, light, (2, 2)
    image, _ = paz.graphics.render(*args, 2**12, shadows=True)
    return paz.image.denormalize(jp.clip(image, 0.0, 1.0))


def build_objects(color):
    sphere_pose = rest_on_ground(-2.8, -0.2, jp.full(3, 1.1))
    cube_pose = rest_on_ground(0.2, -0.6, jp.full(3, 0.9))
    cube_pose = cube_pose @ paz.SE3.rotation_y(0.5)
    cone_scale = paz.SE3.scaling(jp.array([0.8, 0.9, 0.8]))
    cone_pose = paz.SE3.translation(jp.array([3.0, 0.9, -0.4])) @ cone_scale
    material = build_matte(color)
    sphere = paz.graphics.Sphere(sphere_pose, material)
    cube = paz.graphics.Cube(cube_pose, material)
    return [sphere, cube, paz.graphics.Cone(cone_pose, material)]


def build_camera_pose(angle):
    eye = jp.array([11.0 * jp.sin(angle), 4.0, 11.0 * jp.cos(angle)])
    target = jp.array([0.0, 1.8, -0.4])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


if __name__ == "__main__":
    description = "Draw the README video tracking gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--num_frames", type=int, default=24)
    parser.add_argument("--output", default="gallery_tracking.png")
    args = parser.parse_args()
    shown = [0, 8, 16, args.num_frames - 1]
    args = args.height, args.width, args.num_frames, shown
    paz.image.write(parser.parse_args().output, draw_tracks(*args))
