import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.applications.pose_estimators import Pose6D, build_cube_corners
from paz.applications.pose_estimators import draw_boxes3D

from style import GROUND, DANDELION, GALLERY_SIZE, downsample, to_uint8

sys.path.append(str(Path(__file__).parents[2] / "examples" / "pix2pose"))
import pipeline
import scenes


def draw_pose(key, H, W, scale, thickness):
    size = (H // scale, W // scale)
    intrinsics = paz.graphics.camera.compute_intrinsics(jp.pi / 4, *size)
    mesh = scenes.build_mesh(scenes.download_power_drill(), 20000)
    extents = np.asarray(scenes.object_extents(mesh))
    args = (mesh, size, 0.4, intrinsics, 4096, (2, 2))
    render_image = scenes.build_image_renderer(*args)
    coordinate_args = (mesh, size, intrinsics)
    render_coordinates = scenes.build_coordinate_renderer(*coordinate_args)
    pose = scenes.sample_pose(key, (0.35, 0.45))
    image = paz.image.normalize(render_image(pose))
    nocs, mask = map(np.asarray, render_coordinates(pose))
    camera = pipeline.build_camera(intrinsics)
    pose_args = (nocs, mask > 0.5, extents, camera)
    rotation, translation = pipeline.solve_pose_from_nocs(*pose_args)
    rotation_vector = paz.SO3.vee(paz.SO3.log(jp.asarray(rotation)))
    pose6D = Pose6D(np.asarray(rotation_vector), translation)
    image = jp.where(mask[..., None] > 0.5, image, GROUND)
    image = np.array(downsample(image, (H, W)))
    upscale = jp.diag(jp.array([scale, scale, 1.0]))
    camera = pipeline.build_camera(upscale @ intrinsics)
    cube = paz.to_numpy(build_cube_corners(*extents))
    box_args = ([pose6D], cube, camera, to_uint8(DANDELION), thickness)
    return draw_boxes3D(image, *box_args, thickness)


if __name__ == "__main__":
    description = "Draw the README Pix2Pose pose estimation gallery image"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--width", type=int, default=GALLERY_SIZE[1])
    parser.add_argument("--height", type=int, default=GALLERY_SIZE[0])
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--thickness", type=int, default=6)
    parser.add_argument("--output", default="gallery_pix2pose_pose.png")
    args = parser.parse_args()
    key = jax.random.PRNGKey(args.seed)
    draw_args = (args.scale, args.thickness)
    image = draw_pose(key, args.height, args.width, *draw_args)
    paz.image.write(args.output, image)
