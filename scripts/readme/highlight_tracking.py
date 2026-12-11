import argparse

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.models.foundation.sam2.video import Prompt

from style import DANDELION, TEAL, CORAL, GROUND, INK, BORDER, to_uint8
from style import downsample
from animation import write_gif
from hero import build_ground
from gallery_tracking import build_objects

NAMES = ["sphere", "cube", "cone"]
COLORS = [TEAL, CORAL, DANDELION]


def track_orbit(H, W, angles):
    intrinsics = paz.graphics.camera.compute_intrinsics(0.8, H, W)
    poses = [build_orbit_pose(angle) for angle in angles]
    render = jax.jit(paz.lock(render_frame, (H, W), intrinsics))
    frames = [paz.to_numpy(render(pose)) for pose in poses]
    boxes = build_boxes(poses[0], intrinsics, (H, W))
    prompts = []
    for object_arg, box in enumerate(boxes):
        prompts.append(Prompt(0, object_arg + 1, box=box))
    track = paz.applications.TrackSAMHieraSmall21(draw=False)
    tracks = [masks for _, masks in track(frames, prompts)]
    return frames, tracks, boxes


def build_boxes(world_to_camera, intrinsics, shape):
    scene = paz.graphics.Scene([build_ground()] + build_colored_objects())
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = shape, intrinsics, world_to_camera, scene, light, (0.1, 50.0)
    masks = paz.graphics.render_masks(*args, (2, 2), 2**12)[1:, ..., 0]
    return [np.asarray(paz.mask.to_box(mask > 0.5, True)) for mask in masks]


def render_frame(world_to_camera, shape, intrinsics):
    scene = paz.graphics.Scene([build_ground()] + build_colored_objects())
    light = paz.graphics.PointLight(jp.ones(3), jp.array([-8.0, 12.0, 6.0]))
    args = shape, intrinsics, world_to_camera, scene, None, light, (2, 2)
    image, _ = paz.graphics.render(*args, 2**12, shadows=True)
    return paz.image.denormalize(jp.clip(image, 0.0, 1.0))


def build_colored_objects():
    objects = []
    for object_arg, color in enumerate(COLORS):
        objects.append(build_objects(color)[object_arg])
    return objects


def build_orbit_pose(angle):
    eye = jp.array([8.0 * jp.sin(angle), 3.6, 8.0 * jp.cos(angle)])
    target = jp.array([0.0, 0.4, -0.4])
    return paz.SE3.view_transform(eye, target, jp.array([0.0, 1.0, 0.0]))


def compose(frames, tracks, boxes, panel_shape):
    num_frames = len(frames)
    caption = f"prompt: 3 boxes on frame 0 -> tracked through {num_frames}"
    first = draw_pair(frames[0], tracks[0], boxes, panel_shape, caption)
    composed = [first] * 6
    for frame, masks in zip(frames, tracks):
        composed.append(draw_pair(frame, masks, [], panel_shape, caption))
    return composed


def draw_pair(frame, masks, boxes, panel_shape, caption):
    left = draw_prompts(resize(frame, panel_shape), boxes, frame.shape)
    right = draw_tracks(frame, masks, panel_shape)
    left = draw_corner_label(left, "input video")
    right = draw_corner_label(right, "SAM 2 masks")
    line = np.full((panel_shape[0], BORDER, 3), to_uint8(GROUND), np.uint8)
    pair = np.concatenate([left, line, right], axis=1)
    return draw_caption(pair, caption)


def draw_prompts(image, boxes, frame_shape):
    scale = image.shape[0] / frame_shape[0]
    for box in boxes:
        box = (np.asarray(box) * scale).astype(int)
        image = paz.draw.box(image.copy(), box, (255, 255, 255), 3)
        image = paz.draw.box(image, box, to_uint8(INK), 1)
    return image


def draw_tracks(frame, masks, panel_shape):
    gray = paz.image.RGB_to_GRAY(frame).repeat(3, -1)
    image = np.asarray(0.5 * gray + 0.5 * 255, np.uint8)
    for object_arg, mask in enumerate(masks):
        color = np.array(to_uint8(COLORS[object_arg]))
        image[mask] = (0.45 * image[mask] + 0.55 * color).astype(np.uint8)
        outline = np.asarray(mask) & ~np.asarray(paz.mask.erode(mask, 2))
        image[outline] = color
    image = resize(image, panel_shape)
    scale = panel_shape[0] / frame.shape[0]
    for object_arg, mask in enumerate(masks):
        image = draw_object_label(image, mask, object_arg, scale)
    return image


def draw_object_label(image, mask, object_arg, scale):
    if np.any(mask):
        labeled = draw_label(image, mask, object_arg, scale)
    else:
        labeled = image
    return labeled


def draw_label(image, mask, object_arg, scale):
    x_min, y_min, x_max, y_max = np.asarray(paz.mask.to_box(mask, True))
    corner = (int(x_min * scale), max(int(y_min * scale) - 4, 10))
    color = to_uint8(COLORS[object_arg])
    message = f"{object_arg + 1} {NAMES[object_arg]}"
    image = paz.draw.text(image, message, corner, 0.4, to_uint8(INK), 3)
    return paz.draw.text(image, message, corner, 0.4, color, 1)


def draw_corner_label(image, message):
    image = paz.draw.text(image, message, (6, 16), 0.45, to_uint8(INK), 3)
    return paz.draw.text(image, message, (6, 16), 0.45, (255, 255, 255), 1)


def draw_caption(image, caption):
    band = np.full((22, image.shape[1], 3), to_uint8(INK), np.uint8)
    band = paz.draw.text(band, caption, (8, 16), 0.45, (255, 255, 255), 1)
    return np.concatenate([image, band], axis=0)


def resize(image, shape):
    return paz.to_numpy(downsample(paz.image.normalize(image), shape))


if __name__ == "__main__":
    description = "Animate the README video tracking highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=352)
    parser.add_argument("--height", type=int, default=264)
    parser.add_argument("--num_frames", type=int, default=32)
    parser.add_argument("--angles", type=float, nargs=2, default=(-0.4, 1.45))
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--output", default="tracking.gif")
    args = parser.parse_args()
    angles = jp.linspace(*args.angles, args.num_frames)
    frames, tracks, boxes = track_orbit(args.height, args.width, angles)
    panel_shape = (180, 238)
    frames = compose(frames, tracks, boxes, panel_shape)
    frames = frames + [frames[-1]] * args.fps
    write_gif(frames, args.output, args.fps)
