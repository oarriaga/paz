import argparse
import sys
from argparse import Namespace
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import paz
from paz.graphics.mesh import compute_vertex_normals

from animation import write_gif
from dither import dither_frames
from style import BORDER, downsample, tile_panels, to_uint8, INK

# Fits a sphere to multi-view renders of Keenan Crane's "Spot" (CC0) with
# examples/multi_view_mesh_optimization and renders the trace at a higher
# resolution with smooth normals. Mesh files from the PyTorch3D tutorial:
# https://dl.fbaipublicfiles.com/pytorch3d/data/cow_mesh/cow.obj
# https://dl.fbaipublicfiles.com/pytorch3d/data/cow_mesh/cow_texture.png
EXAMPLE = Path(__file__).parents[2] / "examples/multi_view_mesh_optimization"
sys.path.insert(0, str(EXAMPLE))
import optimize_mesh as example  # noqa: E402


def animate_fit(mesh_directory, panel_size, num_frames, num_hold):
    config = build_config()
    cow, _, _ = example.load_cow_mesh(mesh_directory)
    sphere = example.build_sphere_mesh()
    trace, best_arg = fit(cow, sphere, config)
    display = Namespace(**{**vars(config), "image_size": 2 * panel_size})
    pose = example.build_camera_poses(2.7, config.num_views)[1]
    render = jax.jit(paz.lock(render_panel, pose, display, panel_size))
    target = label(render(add_normals(cow)), "target")
    frames = []
    for step in select_steps(best_arg + 1, num_frames):
        mesh = example.build_predicted_mesh(trace[step], sphere)
        estimate = label(render(add_normals(mesh)), f"estimate, step {step}")
        frames.append(tile_panels(jp.stack([target, estimate]), (1, 2)))
    return frames + [frames[-1]] * num_hold


def build_config():
    config = dict(max_steps=2000, seed=777, image_size=128, num_views=20)
    config.update(y_fov=jp.pi / 3.0, mask_sigma=1e-4, mask_bin_size=16)
    config.update(max_faces_per_bin=4608, rgb_weight=1.0, edge_weight=1.0)
    config.update(silhouette_weight=1.0, normal_weight=0.01)
    config.update(laplacian_weight=1.0)
    return Namespace(**config)


def fit(cow, sphere, config):
    poses = example.build_camera_poses(2.7, config.num_views)
    images = example.render_target_views(cow, poses, config)
    masks = example.render_target_masks(cow, poses, config)
    views = example.Views(images, masks, poses)
    face_pairs = example.build_face_pairs(sphere)
    degrees = example.build_vertex_degrees(sphere)
    schedule = example.build_view_schedule(config)
    args = sphere, views, face_pairs, degrees, schedule, config
    loss_fn = example.build_loss(*args)
    initial = example.build_initial_parameters(sphere)
    _, best_arg, trace, _ = example.optimize(initial, loss_fn, config)
    return trace, best_arg


def add_normals(mesh):
    normals = compute_vertex_normals(mesh.vertices, mesh.faces)
    return mesh._replace(vertex_normals=normals)


def render_panel(mesh, pose, display, panel_size):
    image = example.render_mesh(mesh, pose, display)
    return downsample(image, (panel_size, panel_size))


def label(panel, message):
    panel = paz.to_numpy(panel)
    return paz.draw.text(panel, message, (10, 26), 0.7, to_uint8(INK), 1)


def select_steps(num_steps, num_frames):
    steps = np.geomspace(1, num_steps, num_frames) - 1
    return np.unique(steps.astype(int))


if __name__ == "__main__":
    description = "Animate the README multi-view mesh optimization highlight"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--mesh_directory", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--num_frames", type=int, default=40)
    parser.add_argument("--num_hold", type=int, default=12)
    parser.add_argument("--output", default="mesh_optimization.gif")
    args = parser.parse_args()
    panel_size = (args.width - BORDER) // 2
    shape_args = args.mesh_directory, panel_size, args.num_frames
    frames = animate_fit(*shape_args, args.num_hold)
    write_gif(dither_frames(frames), args.output)
